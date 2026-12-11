"""stage.py: the host staging layout of the SGLang 1P1D hand-off (milestone 1, host bounce).

One shared-memory file a side, NS fixed-size slot records, every region at a fixed byte offset (page aligned), rows
at their absolute positions (comp_r2 / idxk_r2 row j = positions 2j, 2j+1), so a push of rows [rows_from, P) writes
the same offsets on both sides:
  decode  /dev/shm/dsv41_dstage  NS = 16 (record q = GK slot q = SGLang req_pool_idx - 1)
  prefill /dev/shm/dsv41_pstage  NS = prefill staging slots (the prefill runtime's choice)
Regions (bf16 stored as its 2-byte words):
  meta        int64 [16]            see META
  win         bf16  [40, 136, 512]  p % 136 ring
  dspark_win  bf16  [3, 136, 512]   p % 136 ring
  carry_r2    f32   [3, 1, 1024]
  main_hidden f32   [3, 5120]
  comp_r2     bf16  [3, CTX // 2, 512]
  idxk_r2     bf16  [3, CTX // 2, 128]
  comp_r1     bf16  [CTX, 512]
  idxk_r1     bf16  [CTX, 128]
A record is valid when meta[SEQ] == meta[SEQ_END] != 0 and meta[ROOM] is the request's bootstrap room: the pusher
writes the regions, then meta (SEQ_END last is the transfer layer's business: one meta write after the data).
"""
from __future__ import annotations

import mmap
import os

import numpy as np

CTX = int(os.environ.get("DSV41_STAGE_CTX", str(1 << 20)))
PAGE = 4096
META = dict(MAGIC=0, ROOM=1, P=2, ROWS_FROM=3, FIRST_TOKEN=4, SEQ=5, SEQ_END=6, KV_FMT=7)  # KV_FMT: 0 bf16 caches, 1 FP8 records in kv_stage (xfer_p3.XFER_FP8)
MAGIC = 0x44535634  # "DSV4"


def regions(ctx: int = CTX):
    """[(name, numpy dtype, shape)] of one record, in order."""
    u2 = np.uint16
    return [("meta", np.int64, (16,)),
            ("win", u2, (40, 136, 512)),
            ("dspark_win", u2, (3, 136, 512)),
            ("carry_r2", np.float32, (3, 1, 1024)),
            ("main_hidden", np.float32, (3, 5120)),
            ("comp_r2", u2, (3, ctx // 2, 512)),
            ("idxk_r2", u2, (3, ctx // 2, 128)),
            ("comp_r1", u2, (ctx, 512)),
            ("idxk_r1", u2, (ctx, 128))]


def layout(ctx: int = CTX):
    """({name: (offset, dtype, shape, row_bytes)}, record bytes). row_bytes: bytes of one row along the row axis
    (axis 1 for the 3-D comp_r2 / idxk_r2, whose source layer j starts at offset + j * (ctx // 2) * row_bytes)."""
    out, off = {}, 0
    for name, dt, shape in regions(ctx):
        nb = int(np.prod(shape)) * np.dtype(dt).itemsize
        rb = int(np.prod(shape[2:] if len(shape) == 3 and name.endswith("_r2") else shape[1:])) * np.dtype(dt).itemsize
        out[name] = (off, dt, shape, rb)
        off += (nb + PAGE - 1) // PAGE * PAGE
    return out, off


class Stage:
    """The staging file of one side: Stage(path, ns, create=True) on the owner, Stage(path, ns) elsewhere."""

    def __init__(self, path: str, ns: int, ctx: int = CTX, create: bool = False):
        self.path, self.ns, self.ctx = path, ns, ctx
        self.lay, self.rec = layout(ctx)
        size = ns * self.rec
        fd = os.open(path, os.O_RDWR | (os.O_CREAT if create else 0), 0o666)
        try:
            if create and os.fstat(fd).st_size != size:
                os.ftruncate(fd, size)
            self.mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        self.buf = np.frombuffer(self.mm, dtype=np.uint8)

    def base(self) -> int:
        """The mapping's host address (for a NIXL DRAM registration of the whole file)."""
        import ctypes

        return ctypes.addressof(ctypes.c_char.from_buffer(self.mm))

    def view(self, s: int, name: str):
        off, dt, shape, _ = self.lay[name]
        o = s * self.rec + off
        nb = int(np.prod(shape)) * np.dtype(dt).itemsize
        return self.buf[o:o + nb].view(dt).reshape(shape)

    def span(self, s: int, name: str, lo: int = 0, hi: int | None = None):
        """(byte offset in the file, nbytes) of rows [lo, hi) of a region (all of a non-row region); for comp_r2 /
        idxk_r2 a list of 3 spans (one a source layer), else one."""
        off, dt, shape, rb = self.lay[name]
        o = s * self.rec + off
        if name in ("comp_r1", "idxk_r1"):
            hi = shape[0] if hi is None else hi
            return [(o + lo * rb, (hi - lo) * rb)]
        if name in ("comp_r2", "idxk_r2"):
            hi = shape[1] if hi is None else hi
            return [(o + j * shape[1] * rb + lo * rb, (hi - lo) * rb) for j in range(shape[0])]
        return [(o, int(np.prod(shape)) * np.dtype(dt).itemsize)]

    def push_spans(self, s: int, P: int, rows_from: int):
        """Every byte span a hand-off of P positions from rows_from (even) writes: the whole small regions, comp_r1 /
        idxk_r1 rows [R, P), comp_r2 / idxk_r2 rows [R // 2, P // 2); meta last."""
        R = int(rows_from) & ~1
        out = []
        for name in ("win", "dspark_win", "carry_r2", "main_hidden"):
            out += self.span(s, name)
        for name in ("comp_r2", "idxk_r2"):
            out += self.span(s, name, R // 2, P // 2)
        for name in ("comp_r1", "idxk_r1"):
            out += self.span(s, name, R, P)
        return [x for x in out if x[1] > 0] + self.span(s, "meta")

    def handoff(self, s: int, P: int, rows_from: int):
        """The record's regions as the handoff dict DSv41GKCore.admit takes (bf16 torch views; comp / idxk from row 0,
        so the admit's rows_from alone selects the rows it copies)."""
        import torch

        def bf(name, n=None):
            v = self.view(s, name)
            if n is not None:
                v = v[:, :n] if v.ndim == 3 else v[:n]
            return torch.from_numpy(v).view(torch.bfloat16)

        m = self.view(s, "meta")
        return {"win": bf("win"), "dspark_win": bf("dspark_win"),
                "carry_r2": torch.from_numpy(self.view(s, "carry_r2")),
                "main_hidden": torch.from_numpy(self.view(s, "main_hidden")),
                "comp_r2": bf("comp_r2", P // 2), "idxk_r2": bf("idxk_r2", P // 2),
                "comp_r1": bf("comp_r1", P), "idxk_r1": bf("idxk_r1", P),
                "first_token": int(m[META["FIRST_TOKEN"]]), "rows_from": 0}
