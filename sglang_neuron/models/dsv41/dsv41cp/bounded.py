"""Decoder SWA bounded replay (vLLM's swa_bounded_replay rule for the layers past the last KV-source layer), behind
DSV41CP_BOUNDED_REPLAY (default ON since cp_split7b; =0 exact). Defined by P alone (hit == cold, chunking-invariant):

  for every tail layer L in 20..39, a query at position q attends the sliding-window keys
      { k : max(q - 127, P - 128) <= k <= q }      (P <= 128: unchanged, the floor is <= 0)
  plus its compressed / sparse context exactly as before; only the outputs of q in [P - 128, P) are used (win_tail,
  dspark_win, x_last). The encoder layers 0-19 stay exact (their window KV of earlier positions is in the stores).
  vLLM (models/deepseek_v41/decoder_replay_layers.py, nvidia/model_state.py:135-137): the replay layers run on each
  prefill's last 128 rows and read no window KV below max(replay_start, seq_len - 128) = P - 128 on a final step; on a hit
  vLLM also floors the ENCODER layers' windows at replay_start = hit - 128 (it caches no window KV) -- we do not (exact).

First implementation (accuracy validation): today's tail shapes; the bound is applied to the tail's window-row indices
(a host-side input), rows q < P - 128 keep only their own key (their outputs are unused; never an empty window)."""
import os

import torch

ON = os.environ.get("DSV41CP_BOUNDED_REPLAY", "1") == "1"
WIN = 128


def bound(win_rows: torch.Tensor, pos: torch.Tensor, P: int) -> torch.Tensor:
    """win_rows [R, 128] (keys q-127 .. q of each residual row at position pos[r]; -1 = none) -> the bounded rows."""
    if not ON or P <= WIN:
        return win_rows
    floor = P - WIN
    kpos = pos.to(torch.int64)[:, None] - (WIN - 1) + torch.arange(WIN, dtype=torch.int64)[None, :]
    lo = torch.minimum(pos.to(torch.int64), torch.full_like(pos.to(torch.int64), floor))[:, None]
    return torch.where(kpos >= lo, win_rows, torch.full_like(win_rows, -1))
