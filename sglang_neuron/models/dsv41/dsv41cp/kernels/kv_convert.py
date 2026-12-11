"""kv_convert.py: FP8-KV Stage A admit-time conversion on the device: the slot's kv_stage records (contract v1.1,
dsv41gk/kvstage.py) of rows [lo, hi) -> the resident bf16 compressed-KV / index-key caches. Exact (e4m3fn codes of
fake-quant grid values times their scales). Runtime loops whose counts and bases come from the lohi input, so each
kernel compiles ONCE (torch eager ops compiled one graph per chunk shape and stalled for minutes).

comp: rows [lo, hi) exactly, in 128-row steps then 16-row and 1-row tail steps (rows < lo are reused rows, row cap is
the null key row: neither is written). idx: whole pair tiles [lo // kb, ceil(hi / kb)) (the push writes whole tiles;
keys of the tile holding lo below lo are the same session's keys; keys past hi are positions >= P, written by the
decode before any read).

kv_convert_all: every region of one admit in one call on the 2 cores (core 0: cmp1, idx1, idx2_0; core 1: cmp2_0-2,
idx2_1-2). lohi int32 [1, 4] = [a, P, a // 2, P // 2]."""
import nki
import nki.isa as nisa
import nki.language as nl

# (kv_convert_all needs dsv41gk.kvstage; not vendored)

_HW = {"dge_mode": nisa.dge_mode.hwdge}


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _i32():
    return _sb((1, 1), nl.int32)


def _half(lo, hi, prg):
    """This core's half of [lo, hi) (SBUF int32 [1, 1] APs) with EQUAL lengths h = ceil((hi - lo) / 2) on both
    cores: core 0 [lo, lo + h), core 1 [hi - h, hi) (one shared row / tile when the length is odd: both write the same
    bytes). Measured: a runtime loop whose trip count differs between the two programs hangs the pair (NRT_TIMEOUT)."""
    h, t = _i32(), _i32()
    nisa.tensor_tensor(dst=t, data1=hi, data2=lo, op=nl.subtract)
    nisa.tensor_scalar(dst=t, data=t, op0=nl.add, operand0=1)
    nisa.tensor_scalar(dst=h, data=t, op0=nl.right_shift, operand0=1)
    e = _i32()
    if prg == 0:
        nisa.tensor_tensor(dst=e, data1=lo, data2=h, op=nl.add)
        return lo, e
    nisa.tensor_tensor(dst=e, data1=hi, data2=h, op=nl.subtract)
    return e, hi


def _times(x, k):
    t = _i32()
    nisa.tensor_scalar(dst=t, data=x, op0=nl.multiply, operand0=k)
    return t


COMP_R = int(__import__("os").environ.get("DSV41_KVC_COMP_R", "8"))  # rows a partition in the big comp step
IDX_G = __import__("os").environ.get("DSV41_KVC_IDX_G", "1") == "1"  # idx: 128 / (kb / 2) tiles a step
IDX_BIG = __import__("os").environ.get("DSV41_KVC_IDX_BIG", "1") == "1"  # idx: 128 tiles a step (tile a partition)


def _steps(lo, hi, shifts):
    """[lo, hi) greedily in steps of 2^shift (descending shifts) -> [(count, base)] as SBUF int32 [1, 1] tiles, then
    the remainder (count, base) in single units."""
    out, b, t = [], lo, _i32()
    for sh in shifts:
        r, n, nb = _i32(), _i32(), _i32()
        nisa.tensor_tensor(dst=r, data1=hi, data2=b, op=nl.subtract)
        nisa.tensor_scalar(dst=n, data=r, op0=nl.right_shift, operand0=sh)
        nisa.tensor_scalar(dst=t, data=n, op0=nl.left_shift, operand0=sh)
        nisa.tensor_tensor(dst=nb, data1=b, data2=t, op=nl.add)
        out.append((n, b))
        b = nb
    n = _i32()
    nisa.tensor_tensor(dst=n, data1=hi, data2=b, op=nl.subtract)
    out.append((n, b))
    return out


def _comp_rows(stage, soff: int, cache, row0: int, lo, hi, bufs):
    """stage: kv_stage as bf16 [total / 64, 32] (records at element soff, 288 elements = 9 stage rows a record);
    cache bf16 [M, 512]: cache rows row0 + [lo, hi) from records [lo, hi) (lo, hi SBUF int32 [1, 1]). Steps of
    128 x COMP_R rows (COMP_R consecutive rows a partition: one contiguous load / store), then 128, 16, 1 rows."""
    rec, out, r1, o1 = bufs
    R = COMP_R
    plan = [(128 * R, 128, R)] if R > 1 else []
    plan += [(128, 128, 1), (16, 16, 1)]
    st = _steps(lo, hi, [x.bit_length() - 1 for x, _, _ in plan])
    for (rows, sz, rr), (nt, bt) in zip(plan, st[:-1]):
        n, b, b9 = nisa.scalar_load(nt), nisa.scalar_load(bt), nisa.scalar_load(_times(bt, 9))

        def body(i, sz=sz, rr=rr, rows=rows, b=b, b9=b9):
            nisa.dma_copy(dst=rec[0:sz, 0:288 * rr], src=stage.ap(pattern=[[288 * rr, sz], [1, 288 * rr]], offset=soff,
                                                                   scalar_offset=b9 + i * (9 * rows), indirect_dim=0),
                          **_HW)
            codes = rec.view(nl.float8_e4m3)  # [128, 576 R] bytes
            for r in range(rr):
                nisa.tensor_tensor(dst=out[0:sz, 512 * r:512 * (r + 1)].reshape((sz, 32, 16)),
                                   data1=codes[0:sz, 576 * r:576 * r + 512].reshape((sz, 32, 16)),
                                   data2=rec[0:sz, 288 * r + 256:288 * (r + 1)].reshape((sz, 32, 1)).broadcast(2, 16),
                                   op=nl.multiply)
            nisa.dma_copy(dst=cache.ap(pattern=[[512 * rr, sz], [1, 512 * rr]], offset=row0 * 512,
                                       scalar_offset=b + i * rows, indirect_dim=0), src=out[0:sz, 0:512 * rr], **_HW)

        nl.fori_loop(0, n, body)
    # 1-row tail steps: the row's 32 scale blocks on 32 partitions (16 codes + 1 scale each)
    n1, b1 = st[-1]
    n, b, b9 = nisa.scalar_load(n1), nisa.scalar_load(b1), nisa.scalar_load(_times(b1, 9))

    def body1(i):
        nisa.dma_copy(dst=r1[0:32, 0:8], src=stage.ap(pattern=[[8, 32], [1, 8]], offset=soff, scalar_offset=b9 + i * 9,
                                                      indirect_dim=0), **_HW)
        nisa.dma_copy(dst=r1[0:32, 8:9], src=stage.ap(pattern=[[1, 32], [1, 1]], offset=soff + 256,
                                                      scalar_offset=b9 + i * 9, indirect_dim=0), **_HW)
        sf = _sb((32, 1), nl.float32)
        nisa.tensor_copy(dst=sf, src=r1[0:32, 8:9])
        nisa.tensor_scalar(dst=o1, data=r1.view(nl.float8_e4m3)[0:32, 0:16], op0=nl.multiply, operand0=sf)
        nisa.dma_copy(dst=cache.ap(pattern=[[16, 32], [1, 16]], offset=row0 * 512, scalar_offset=b + i, indirect_dim=0),
                      src=o1, **_HW)

    nl.fori_loop(0, n, body1)


def _idx_tiles(stage, soff: int, cache, tile0: int, t0, t1, kb: int, bufs, bufs_big=None):
    """stage: kv_stage as bf16 [total / 64, 32] (pair tiles at element soff, 66 kb elements = 2.0625 kb stage rows a
    tile); cache bf16 [T, kb, 128]: cache tiles tile0 + [t0, t1) (SBUF int32 [1, 1]). Steps of G = 128 / (kb / 2)
    tiles (partition = (tile, key pair): one load each of codes / scales, one store each of even / odd keys: the G
    tiles' key rows are contiguous), then single tiles."""
    codes, sc, ev, od = bufs
    if bufs_big is None:
        bufs_big = _idx_big_bufs()
    hp, tr, R = kb // 2, 66 * kb // 32, 66 * kb  # pairs a tile; stage rows / elements a tile
    G = 128 // hp
    plan = ([128] if IDX_BIG else []) + ([G] if IDX_G else [])
    st = _steps(t0, t1, [g.bit_length() - 1 for g in plan])
    if IDX_BIG:  # 128 tiles a step, ONE tile a partition: one load of codes, one of scales, one contiguous store
        (nt, bt), st, plan = st[0], st[1:], plan[1:]
        n, base, bs = nisa.scalar_load(nt), nisa.scalar_load(bt), nisa.scalar_load(_times(bt, tr))
        cb, sb, ob = bufs_big
        C = 64 * kb  # code elements a tile (bf16 words)

        def body_big(i):
            nisa.dma_copy(dst=cb[0:128, 0:C], src=stage.ap(pattern=[[R, 128], [1, C]], offset=soff,
                                                            scalar_offset=bs + i * (tr * 128), indirect_dim=0), **_HW)
            nisa.dma_copy(dst=sb[0:128, 0:2 * kb], src=stage.ap(pattern=[[R, 128], [1, 2 * kb]], offset=soff + C,
                                                                 scalar_offset=bs + i * (tr * 128), indirect_dim=0),
                          **_HW)
            c4 = cb.view(nl.float8_e4m3)[0:128, 0:2 * C].reshape((128, hp, 128, 2))
            o4 = ob[0:128, 0:128 * kb].reshape((128, hp, 2, 128))
            s3 = sb.view(nl.float32)[0:128, 0:kb].reshape((128, hp, 2))
            for e in range(2):
                nisa.tensor_tensor(dst=o4[0:128, 0:hp, e, 0:128], data1=c4[0:128, 0:hp, 0:128, e],
                                   data2=s3[0:128, 0:hp, e:e + 1].broadcast(2, 128), op=nl.multiply)
            nisa.dma_copy(dst=cache.ap(pattern=[[128 * kb, 128], [1, 128 * kb]], offset=tile0 * kb * 128,
                                       scalar_offset=base + i * 128, indirect_dim=0), src=ob[0:128, 0:128 * kb], **_HW)

        nl.fori_loop(0, n, body_big)
    for g, (nt, bt) in zip(plan + [1], st):
        n, base, bs = nisa.scalar_load(nt), nisa.scalar_load(bt), nisa.scalar_load(_times(bt, tr))
        P = g * hp

        def body(i, g=g, P=P, base=base, bs=bs):
            so = bs + i * (tr * g)
            for j in range(g):  # one load each a tile (a [tile][pair] 3-D HBM pattern does not lower to 128 partitions)
                nisa.dma_copy(dst=codes[j * hp:(j + 1) * hp, 0:128],
                              src=stage.ap(pattern=[[128, hp], [1, 128]], offset=soff + j * R, scalar_offset=so,
                                           indirect_dim=0), **_HW)
                nisa.dma_copy(dst=sc[j * hp:(j + 1) * hp, 0:4],
                              src=stage.ap(pattern=[[4, hp], [1, 4]], offset=soff + j * R + 64 * kb, scalar_offset=so,
                                           indirect_dim=0), **_HW)
            c8 = codes.view(nl.float8_e4m3).reshape((128, 128, 2))
            s32 = sc.view(nl.float32)  # [128, 2]
            nisa.tensor_scalar(dst=ev[0:P, 0:128], data=c8[0:P, 0:128, 0], op0=nl.multiply, operand0=s32[0:P, 0:1])
            nisa.tensor_scalar(dst=od[0:P, 0:128], data=c8[0:P, 0:128, 1], op0=nl.multiply, operand0=s32[0:P, 1:2])
            for e, t in ((0, ev), (128, od)):
                nisa.dma_copy(dst=cache.ap(pattern=[[256, P], [1, 128]], offset=tile0 * kb * 128 + e,
                                           scalar_offset=base + i * g, indirect_dim=0), src=t[0:P, 0:128], **_HW)

        nl.fori_loop(0, n, body)


def _tiles(lo, hi, kb):
    """[lo // kb, ceil(hi / kb)) as SBUF int32 [1, 1]."""
    sh = {32: 5, 16: 4}[kb]
    t0, t1 = _i32(), _i32()
    nisa.tensor_scalar(dst=t0, data=lo, op0=nl.right_shift, operand0=sh)
    nisa.tensor_scalar(dst=t1, data=hi, op0=nl.add, operand0=kb - 1)
    nisa.tensor_scalar(dst=t1, data=t1, op0=nl.right_shift, operand0=sh)
    return t0, t1


def _comp_bufs():
    return (_sb((128, 288 * COMP_R), nl.bfloat16), _sb((128, 512 * COMP_R), nl.bfloat16), _sb((32, 9), nl.bfloat16),
            _sb((32, 16), nl.bfloat16))


def _idx_bufs():
    # pair a: one 2-byte element (keys 2a, 2a+1) a d; fp32 scales of keys 2a, 2a+1 as 4 bf16 words
    return (_sb((128, 128), nl.bfloat16), _sb((128, 4), nl.bfloat16), _sb((128, 128), nl.bfloat16),
            _sb((128, 128), nl.bfloat16))


def _idx_big_bufs():
    """128 tiles a step: codes [128, 64 kb] bf16 words, scales [128, 2 kb] (kb fp32), keys out [128, 128 kb] (kb 32 max)."""
    return _sb((128, 2048), nl.bfloat16), _sb((128, 64), nl.bfloat16), _sb((128, 4096), nl.bfloat16)


def _load_lohi(lohi, w):
    lh = _sb((1, w), nl.int32)
    nisa.dma_copy(dst=lh, src=lohi)
    return lh


def _stage32(t):
    """a kv_stage-like HBM tensor (uint8 or bf16-typed) -> bf16 [elements / 32, 32] (the record APs address it by
    bf16 element; every region offset and record size is a multiple of 2 bytes)."""
    n = 1
    for d in t.shape:
        n *= d
    if t.dtype == nl.bfloat16:
        return t.reshape((n // 32, 32))
    return t.reshape((n,)).view(nl.bfloat16).reshape((n // 64, 32))


def kv_convert_all(kv_stage, comp_r1, comp_r2, idxk_r1, idxk_r2, lohi, cap: int):
    """kv_stage uint8 [total] (stage_layout(cap)), comp_r1 bf16 [cap + 1, 512], comp_r2 bf16 [3, cap / 2 + 1, 512],
    idxk_r1 bf16 [cap, 128], idxk_r2 bf16 [3, cap / 2, 128], lohi int32 [1, 4] = [a, P, a // 2, P // 2]."""
    L = stage_layout(cap)
    nc2 = cap // 2
    st = _stage32(kv_stage)
    so = {k: v[0] // 2 for k, v in L.items()}  # bf16 element offsets of the regions
    c1 = comp_r1.reshape((cap + 1, 512))
    c2 = comp_r2.reshape((3 * (nc2 + 1), 512))
    k1 = idxk_r1.reshape((cap // 32, 32, 128))
    k2 = idxk_r2.reshape((3 * nc2 // 16, 16, 128))
    lh = _load_lohi(lohi, 4)
    cb, ib = _comp_bufs(), _idx_bufs()
    prg = nl.program_id(0)
    r1 = _half(lh[0:1, 0:1], lh[0:1, 1:2], prg)
    r2 = _half(lh[0:1, 2:3], lh[0:1, 3:4], prg)
    _comp_rows(st, so["cmp1"], c1, 0, *r1, cb)
    for j in range(3):
        _comp_rows(st, so[f"cmp2_{j}"], c2, j * (nc2 + 1), *r2, cb)
    t0, t1 = _tiles(lh[0:1, 0:1], lh[0:1, 1:2], 32)
    bb = _idx_big_bufs()
    _idx_tiles(st, so["idx1"], k1, 0, *_half(t0, t1, prg), 32, ib, bb)
    t0, t1 = _tiles(lh[0:1, 2:3], lh[0:1, 3:4], 16)
    h2 = _half(t0, t1, prg)
    for j in range(3):
        _idx_tiles(st, so[f"idx2_{j}"], k2, j * (nc2 // 16), *h2, 16, ib, bb)
    for t in (comp_r1, comp_r2, idxk_r1, idxk_r2):
        nisa.core_barrier(data=t, cores=(0, 1))
    return comp_r1, comp_r2, idxk_r1, idxk_r2


def comp_convert(stage, cache, lohi):
    """stage bf16-typed [N, 288] (576 B rows: 512 code bytes, 32 bf16 scales), cache bf16 [M, 512], lohi int32 [1, 2]."""
    lh = _load_lohi(lohi, 2)
    _comp_rows(_stage32(stage), 0, cache, 0, *_half(lh[0:1, 0:1], lh[0:1, 1:2], nl.program_id(0)), _comp_bufs())
    nisa.core_barrier(data=cache, cores=(0, 1))
    return cache


def idx_convert(stage, cache, lohi, kb: int):
    """stage bf16-typed [NT, 66 kb] pair tiles, cache bf16 [NT kb, 128] key rows, lohi int32 [1, 2] (key rows)."""
    lh = _load_lohi(lohi, 2)
    t0, t1 = _tiles(lh[0:1, 0:1], lh[0:1, 1:2], kb)
    _idx_tiles(_stage32(stage), 0, cache.reshape((stage.shape[0], kb, 128)), 0, *_half(t0, t1, nl.program_id(0)), kb,
               _idx_bufs())
    nisa.core_barrier(data=cache, cores=(0, 1))
    return cache


def comp_convert_test(stage, cache, lohi):
    return comp_convert(stage, cache, lohi)


def idx_convert_test(stage, cache, lohi, kb):
    return idx_convert(stage, cache, lohi, kb)


def kv_convert_all_test(kv_stage, comp_r1, comp_r2, idxk_r1, idxk_r2, lohi, cap):
    return kv_convert_all(kv_stage, comp_r1, comp_r2, idxk_r1, idxk_r2, lohi, cap)


# ---- prefill wrappers: the decode GK's device-proven converters (v3, 5/5 bitwise) as in-place
# torch ops for the prefill readers (records of the selected local rows -> bf16 rows before today's gathers) ----------
_W = {}


@nki.jit
def _comp_k(stage, cache, lohi):
    return comp_convert(stage, cache, lohi)


@nki.jit
def _idx_k(stage, cache, lohi, kb):
    return idx_convert(stage, cache, lohi, kb)


def comp_rows(stage_bf16, lnc: int = 2):
    """bf16-typed [N, 288] comp records -> bf16 [N, 512]."""
    import torch
    from torch_neuronx.nki_hop import wrap_nki
    if "comp" not in _W:
        _W["comp"] = wrap_nki(_comp_k, alias_outputs_in_place=True)
    N = stage_bf16.shape[0]
    out = torch.zeros(N, 512, dtype=torch.bfloat16, device=stage_bf16.device)
    lohi = torch.tensor([[0, N]], dtype=torch.int32, device=stage_bf16.device)
    return _W["comp"][lnc](stage_bf16.contiguous(), out, lohi)


def idx_rows(tiles_bf16, kb: int, lnc: int = 2):
    """bf16-typed [T, 66 kb] v1.1 pair tiles -> bf16 key rows [T kb, 128]."""
    import torch
    from torch_neuronx.nki_hop import wrap_nki
    if "idx" not in _W:
        _W["idx"] = wrap_nki(_idx_k, alias_outputs_in_place=True)
    T = tiles_bf16.shape[0]
    out = torch.zeros(T * kb, 128, dtype=torch.bfloat16, device=tiles_bf16.device)
    lohi = torch.tensor([[0, T * kb]], dtype=torch.int32, device=tiles_bf16.device)
    return _W["idx"][lnc](tiles_bf16.contiguous(), out, lohi, kb=int(kb))
