"""Per-request sampling for the DSv4.1 target GK (host side).

The kernel's head (glm53_mtp_greedy_tail ``sample``) draws argmax(logits * inv + neg * log(-log(u))) over the full
vocabulary: inv = 1/T and neg = -1 for a sampled row (the Gumbel-max draw of softmax(logits / T)); inv = 1, neg = 0 for
a greedy row (exact argmax, bit-identical to the plain greedy head). The noise u is SGLang-neuron's murmur-style hash of
(row key, global token id) (sglang_neuron.sampling.gumbel_noise), and the row key is noise_row_keys(fold_seeds(seed),
position of the row's input token): a pure function of (request seed, position, token id), so a seeded request is
reproducible, every slot / row / step gets its own noise field, and a draft accepted against the sample at row j is
exactly the token the request would have drawn at that position.

The default kernel applies temperature only (top_k all, top_p 1, min_p 0: SGLang's unfiltered sampling, what AgentX
and the AIME x8 evals send). With DSV41_SAMPLE_FILTER=1 the target compiles head_sample's top_k / top_p filter
(top_k <= POOL; top_p exact while the nucleus fits the POOL-token pool); min_p is never applied (rejected).
"""

from __future__ import annotations

import hashlib

import numpy as np

LANE = 0x7FFFFFFF
_C1, _C2 = 0x05EBCA6B, 0x42B2AE35
COLUMN_SALT = 0x1E3779B9
GREEDY_TEMPERATURE = 1e-5  # below: greedy (sglang_neuron GK_TAIL_GREEDY_TEMPERATURE; SGLang's own rule is 1e-6)
TOP_K_ALL = 1 << 30


def mix31(h: np.ndarray) -> np.ndarray:
    """sglang_neuron.sampling._mix31 on int64 numpy lanes (values kept in [0, 2**31))."""
    h = np.asarray(h, dtype=np.int64) & LANE
    h = h ^ (h >> 16)
    h = (h * _C1) & LANE
    h = h ^ (h >> 13)
    h = (h * _C2) & LANE
    return h ^ (h >> 16)


def fold_seed(seed: int) -> int:
    """sglang_neuron.sampling.fold_seeds for one int64 seed."""
    s = int(seed) & ((1 << 64) - 1)
    word = (s ^ (s >> 32)) & 0xFFFFFFFF
    return (word ^ (word >> 31)) & LANE


def default_seed(tag) -> int:
    """A stable seed for a request without one (sglang_neuron.sampling.request_seed hashes the rid the same way)."""
    return int.from_bytes(hashlib.blake2b(str(tag).encode(), digest_size=8).digest(), "little") & ((1 << 63) - 1)


def row_keys(folded_seed: int, positions: np.ndarray) -> np.ndarray:
    """noise_row_keys: mix31(mix31(folded seed) ^ position) -> int32."""
    return mix31(mix31(np.int64(folded_seed)) ^ (np.asarray(positions, dtype=np.int64) & LANE)).astype(np.int32)


def gumbel_noise(keys: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Reference noise G [R, V'] (float64 here) of rows' keys at global token ids (tests)."""
    h = mix31(np.asarray(keys, np.int64).reshape(-1, 1) ^ mix31(np.asarray(ids, np.int64) ^ COLUMN_SALT).reshape(1, -1))
    u = ((h & 0x7FFFFF).astype(np.float64) + 0.5) / 8388608.0
    return -np.log(-np.log(u))


def column_tables(rank: int, v_shard: int, vocab: int, rows: int = 128):
    """Resident per-rank tables: colhash [rows, V_s] int32 = mix31(id ^ salt), colbias [rows, V_s] fp32 (-inf on
    padding ids), pre-replicated to the head rows."""
    ids = rank * v_shard + np.arange(v_shard, dtype=np.int64)
    ch = mix31(ids ^ COLUMN_SALT).astype(np.int32).reshape(1, -1)
    cb = np.where(ids >= vocab, -np.inf, 0.0).astype(np.float32).reshape(1, -1)
    return (np.ascontiguousarray(np.broadcast_to(ch, (rows, v_shard))),
            np.ascontiguousarray(np.broadcast_to(cb, (rows, v_shard))))


POOL = 32  # head_sample.POOL: the in-kernel top_k / top_p candidate pool


def validate(temperature: float, top_p: float = 1.0, top_k: int = -1, min_p: float = 0.0, filter_pool: int = 0) -> None:
    """Raise for sampling the kernel does not apply exactly. filter_pool: 0 = temperature-only kernel (no top_k /
    top_p), else the filter variant's pool (top_k <= pool; top_p exact while the nucleus fits the pool)."""
    if temperature is None or temperature < GREEDY_TEMPERATURE or top_k == 1:
        return  # greedy
    unrestricted_k = top_k is None or top_k <= 0 or top_k >= TOP_K_ALL
    if not unrestricted_k and not (filter_pool and top_k <= filter_pool):
        raise ValueError(f"top_k={top_k} is not applied by the DSv4.1 decode GK sampler "
                         f"({'top_k <= %d' % filter_pool if filter_pool else 'launch with DSV41_SAMPLE_FILTER=1'})")
    if top_p is not None and not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p={top_p} must be in (0, 1]")
    if top_p is not None and top_p < 1.0 and not filter_pool:
        raise ValueError(f"top_p={top_p} needs the filter kernel (launch with DSV41_SAMPLE_FILTER=1)")
    if min_p:
        raise ValueError(f"min_p={min_p} is not applied by the DSv4.1 decode GK sampler (temperature only)")


def is_greedy(temperature, top_k=-1) -> bool:
    return temperature is None or temperature < GREEDY_TEMPERATURE or top_k == 1
