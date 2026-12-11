"""In-kernel (NKI) collectives of the dsv41pf per-chunk path (DSV41PF_NKI_COLL).

Every kernel runs on an LNC2 logical core (wrap_nki(...)[2]) and moves 2D HBM tensors along dim 0 (the only
collective dim nki.collectives supports on HBM). Replica groups are static kernel arguments given as the FULL
partition (`cells`, a tuple of rank tuples, global torch.distributed ranks): the NEFF is rank-independent, so the
engine's compile-once-on-ranks-0..3 scheme keeps working.

LNC2 rules:
  - entry: sync_inputs() on every XLA-produced input before the collective reads it (the other core may still be
    writing its half);
  - exit: core_barrier on every output (the collective's completion is per core; LNC2 consumers split rows);
  - every shared_hbm buffer gets an explicit name built from a static `tag` (no global counter: the two programs
    trace separately and must agree on the names).

Both programs issue every collective (as the decode GK and Hy4's prefill gathers do): in nki.simulate a collective
issued by program 0 only deadlocks, so `issue` "p0" exists for experiments only and is never used. `stage` "direct" lets the collective read the kernel input / write the
kernel output; "copy" bounces through named internal HBM buffers (kaena's collectives.py says IO tensors cannot be
collective operands on some toolchains). The unit test (tests/test_coll.py) measures both.
"""
import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from dsv41pf.kernels.lnc import sync_inputs

_CORES = (0, 1)


def _rg(cells):
    return ncc.ReplicaGroup([list(c) for c in cells])


def _hbm(shape, dtype, name, buf=None):
    return nl.ndarray(shape, dtype=dtype, buffer=buf or nl.shared_hbm, name=name)


def _issue(issue):
    return issue != "p0" or nl.program_id(0) == 0


def _stage_in(x, tag, stage):
    if stage == "direct":
        return x
    s = _hbm(x.shape, x.dtype, f"{tag}_src")
    if nl.program_id(0) == 0:
        nisa.dma_copy(dst=s, src=x)
    nisa.core_barrier(s, _CORES)
    return s


def _stage_out(d, out, stage):
    if stage != "direct":
        if nl.program_id(0) == 0:
            nisa.dma_copy(dst=out, src=d)
    nisa.core_barrier(out, _CORES)


# ---- plain collectives ---------------------------------------------------------------------------------------------
@nki.jit
def all_gather_kernel(x, cells, tag, issue="both", stage="direct"):
    """x [r, W] -> [G r, W] (rank-list order), G = len(cells[0])."""
    r, W = x.shape
    G = len(cells[0])
    sync_inputs(x)
    out = _hbm((G * r, W), x.dtype, f"{tag}_out")
    if issue.startswith("pieces") and r % int(issue[6:] or 2) == 0:  # k sequential gathers of row pieces [h, W] -> the strided [G, h, W] of the output
        k = int(issue[6:] or 2)
        h = r // k
        for p in range(k):
            ncc.all_gather(srcs=[x[p * h:(p + 1) * h, 0:W].reshape((1, h, W))],
                           dsts=[out.reshape((G, r, W))[0:G, p * h:(p + 1) * h, 0:W]], replica_group=_rg(cells),
                           collective_dim=0)
        nisa.core_barrier(out, _CORES)
        return out
    src = _stage_in(x, tag, stage)
    dst = out if stage == "direct" else _hbm((G * r, W), x.dtype, f"{tag}_dst")
    if _issue(issue):
        ncc.all_gather(srcs=[src], dsts=[dst], replica_group=_rg(cells), collective_dim=0)
    if stage != "direct":
        nisa.core_barrier(dst, _CORES)
    _stage_out(dst, out, stage)
    return out


@nki.jit
def cp_tp_gather_kernel(x, cp_cells, tp_cells):
    """World gather of KV-like rows as two group gathers: x [r, W] on rank (c, t) -> [TP, CP, r, W] as
    [TP CP r, W], block (t', c') = the rows of the rank at position c' of the CP group of this chip's TP rank t'.
    The CP all-gather goes into a kernel-internal buffer and the TP all-gather of that buffer writes the output, so
    the result needs no concatenation copy (the caller reorders the blocks to rank-major by a view).

    Unlike the kernels above this one takes its input as produced and leaves the output without an exit barrier,
    and its two HBM buffers are unnamed (allocation order names them, the same in both programs): it is the exact
    device program of the gather the release was validated with, kept as it was."""
    r, W = x.shape
    cp, tp = len(cp_cells[0]), len(tp_cells[0])
    out = nl.ndarray((tp * cp * r, W), dtype=x.dtype, buffer=nl.shared_hbm)
    mid = nl.ndarray((cp * r, W), dtype=x.dtype, buffer=nl.shared_hbm)
    ncc.all_gather(srcs=[x[0:r, 0:W]], dsts=[mid], replica_group=_rg(cp_cells), collective_dim=0)
    ncc.all_gather(srcs=[mid], dsts=[out[0:tp * cp * r, 0:W]], replica_group=_rg(tp_cells), collective_dim=0)
    return out


def _pack(xs, tag):
    """Columns of the 2D tensors xs (same rows, same dtype) side by side in one named HBM buffer (program 0 copies)."""
    r = xs[0].shape[0]
    Wt = sum(x.shape[1] for x in xs)
    pk = _hbm((r, Wt), xs[0].dtype, f"{tag}_pk")
    if nl.program_id(0) == 0:
        c0 = 0
        for x in xs:
            nisa.dma_copy(dst=pk[0:r, c0:c0 + x.shape[1]], src=x)
            c0 += x.shape[1]
    nisa.core_barrier(pk, _CORES)
    return pk


@nki.jit
def all_gather_pack_kernel(x0, x1, cells, tag):
    """Two all-gathers as one (the runtime rejects coalesced all-gathers: "ALLGATHER ... coalesced:1 is currently
    not supported"): x0 [r, W0], x1 [r, W1] (same dtype) packed by columns, gathered, unpacked by DMA."""
    r = x0.shape[0]
    G = len(cells[0])
    W0, W1 = x0.shape[1], x1.shape[1]
    sync_inputs(x0, x1)
    pk = _pack([x0, x1], tag)
    gp = _hbm((G * r, W0 + W1), x0.dtype, f"{tag}_gp")
    ncc.all_gather(srcs=[pk], dsts=[gp], replica_group=_rg(cells), collective_dim=0)
    nisa.core_barrier(gp, _CORES)
    o0 = _hbm((G * r, W0), x0.dtype, f"{tag}_o0")
    o1 = _hbm((G * r, W1), x1.dtype, f"{tag}_o1")
    if nl.program_id(0) == 0:
        nisa.dma_copy(dst=o0, src=gp[0:G * r, 0:W0])
        nisa.dma_copy(dst=o1, src=gp[0:G * r, W0:W0 + W1])
    nisa.core_barrier(o0, _CORES)
    nisa.core_barrier(o1, _CORES)
    return o0, o1


@nki.jit
def reduce_scatter_kernel(x, cells, tag, issue="both", stage="direct"):
    """x [G r, W] (fp32) -> sum over the rank list of rows [g r, (g+1) r) for list position g -> [r, W]."""
    n, W = x.shape
    G = len(cells[0])
    r = n // G
    sync_inputs(x)
    out = _hbm((r, W), x.dtype, f"{tag}_out")
    if issue.startswith("pieces") and r % int(issue[6:] or 2) == 0:  # k sequential reduce-scatters of row pieces of every chunk (strided sources)
        k = int(issue[6:] or 2)
        h = r // k
        for p in range(k):
            ncc.reduce_scatter(srcs=[x.reshape((G, r, W))[0:G, p * h:(p + 1) * h, 0:W]],
                               dsts=[out[p * h:(p + 1) * h, 0:W].reshape((1, h, W))], op=nl.add,
                               replica_group=_rg(cells), collective_dim=0)
        nisa.core_barrier(out, _CORES)
        return out
    src = _stage_in(x, tag, stage)
    dst = out if stage == "direct" else _hbm((r, W), x.dtype, f"{tag}_dst")
    if _issue(issue):
        ncc.reduce_scatter(srcs=[src], dsts=[dst], op=nl.add, replica_group=_rg(cells), collective_dim=0)
    if stage != "direct":
        nisa.core_barrier(dst, _CORES)
    _stage_out(dst, out, stage)
    return out


# ---- fused forms ---------------------------------------------------------------------------------------------------
@nki.jit
def window_gather_kernel(prior, kv, cells, tag, issue="both"):
    """win_buf = cat(prior [128, W], world all-gather of kv [r, W]) [128 + G r, W] in one kernel: the gather writes
    rows 128.. of the output directly (no XLA concatenation copy of the n-row window)."""
    p, W = prior.shape
    r = kv.shape[0]
    G = len(cells[0])
    sync_inputs(prior, kv)
    out = _hbm((p + G * r, W), kv.dtype, f"{tag}_out")
    if _issue(issue):
        ncc.all_gather(srcs=[kv], dsts=[out[p:p + G * r, 0:W]], replica_group=_rg(cells), collective_dim=0)
    if nl.program_id(0) == 0:
        nisa.dma_copy(dst=out[0:p, 0:W], src=prior)
    nisa.core_barrier(out, _CORES)
    return out


_P = 128


@nki.jit
def rs_add_bf16_kernel(yw, ys, world_cells, tp_cells, tag, issue="both"):
    """MoE combine: bf16(world_RS(yw [64 r, W] fp32) + tp_RS(ys [4 r, W] fp32)) -> [r, W] bf16 (= layer.ffn_block's
    rb(world_scatter(y) + tp_scatter(ys)), the fp32 add and the RNE cast in-kernel). LNC2: program p adds / casts
    rows [p r/2, (p+1) r/2)."""
    n, W = yw.shape
    r = n // len(world_cells[0])
    sync_inputs(yw, ys)
    a = _hbm((r, W), nl.float32, f"{tag}_rw")
    b = _hbm((r, W), nl.float32, f"{tag}_rt")
    if _issue(issue):
        ncc.reduce_scatter(srcs=[yw], dsts=[a], op=nl.add, replica_group=_rg(world_cells), collective_dim=0)
        ncc.reduce_scatter(srcs=[ys], dsts=[b], op=nl.add, replica_group=_rg(tp_cells), collective_dim=0)
    nisa.core_barrier(a, _CORES)
    nisa.core_barrier(b, _CORES)
    out = _hbm((r, W), nl.bfloat16, f"{tag}_out")
    pid = nl.program_id(0)
    half = r // 2
    WC = 2560 if W % 2560 == 0 else W
    for i in range((half + _P - 1) // _P):
        r0 = pid * half + i * _P
        rows = min(_P, half - i * _P)
        for c0 in range(0, W, WC):
            ta = nl.ndarray((_P, WC), dtype=nl.float32, buffer=nl.sbuf)
            tb = nl.ndarray((_P, WC), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ta[0:rows, 0:WC], src=a[r0:r0 + rows, c0:c0 + WC])
            nisa.dma_copy(dst=tb[0:rows, 0:WC], src=b[r0:r0 + rows, c0:c0 + WC])
            to = nl.ndarray((_P, WC), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=to[0:rows, 0:WC], data1=ta[0:rows, 0:WC], data2=tb[0:rows, 0:WC], op=nl.add)
            nisa.dma_copy(dst=out[r0:r0 + rows, c0:c0 + WC], src=to[0:rows, 0:WC])
    nisa.core_barrier(out, _CORES)
    return out


@nki.jit
def gather_into_caches_kernel(x0, x1, cache0, cache1, slots, cells, tag):
    """KV-source cache update in one kernel: one coalesced all-gather of xs = (x0, x1) [r, W_i] -> [G r, W_i], then row g of
    each gathered tensor goes to row slots[g] of caches[i] [C, W_i] (in place; = layer.py's
    caches[i].index_put_((slots,), world_gather(xs[i]))). slots [G r] int32 (any order, rows < C, distinct). LNC2:
    program p scatters the 128-row tiles p, p + 2, ...; both caches are core-barriered at exit. Returns the caches
    (wrap with alias_outputs_in_place=True)."""
    G = len(cells[0])
    caches = [cache0, cache1]
    sync_inputs(x0, x1, cache0, cache1, slots)
    r, W0, W1 = x0.shape[0], x0.shape[1], x1.shape[1]
    pk = _pack([x0, x1], tag)  # one (non-coalesced) gather of both
    gp = _hbm((G * r, W0 + W1), x0.dtype, f"{tag}_gp")
    ncc.all_gather(srcs=[pk], dsts=[gp], replica_group=_rg(cells), collective_dim=0)
    nisa.core_barrier(gp, _CORES)
    gs = [gp[0:G * r, 0:W0], gp[0:G * r, W0:W0 + W1]]
    n = G * r
    pid = nl.program_id(0)
    nt = (n + _P - 1) // _P
    for i in range(nt):
        if i % 2 != pid:
            continue
        r0 = i * _P
        rows = min(_P, n - r0)
        sl = nl.ndarray((_P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sl[0:rows, 0:1], src=slots.reshape((n, 1))[r0:r0 + rows, 0:1])
        for j, (g_, c) in enumerate(zip(gs, caches)):
            Wd, c0 = (W0, 0) if j == 0 else (W1, W0)
            tl = nl.ndarray((_P, Wd), dtype=gp.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=tl[0:rows, 0:Wd], src=gp[r0:r0 + rows, c0:c0 + Wd])
            nisa.dma_copy(dst=c.ap(pattern=[[Wd, rows], [1, Wd]], offset=0, vector_offset=sl[0:rows, 0:1],
                                   indirect_dim=0), src=tl[0:rows, 0:Wd], oob_mode=nisa.oob_mode.skip,
                          name=f"{tag}_sc{i}_{j}")
    for c in caches:
        nisa.core_barrier(c, _CORES)
    return tuple(caches)
