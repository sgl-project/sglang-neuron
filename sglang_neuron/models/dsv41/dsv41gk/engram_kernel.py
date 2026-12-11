"""Device Engram in NKI: n-gram hash (engram_dev.py int32 limb form) + lookup in the 64-way row-sharded tables.

    engram_device(win, limb0, limb1, cc, pc, oc, sfirst, sheld, wt0, st0, wt1, st1, world_group) ->
        emb [2 layers, 2 rows, 6144] bf16 (this rank's rows 2r, 2r+1: what dsv41gk.engram.engram takes), ids

Inputs (HBM; every rank the same except the shard bounds and tables):
    win    [128, 4] int32   raw ids of the step's 128 rows (row g = 8 slot + j; col s = id at pos - s, pad 2 below 0)
    limb_l [V, 36] uint8    layer l's limb table: [id, shift * 9 + k] (engram_dev.limb_table)
    cc     [128, 2, 24, 9] int32  2^(7k) mod p of every hash column (both layers), partition-broadcast
    ic     [128, 2, 24] fp32          fp32(1 / p)
    pc     [128, 2, 24] int32     the primes;  oc: offsets (global table rows), same shape
    sfirst [128, 2, 24] int32 / sheld: this rank's shard (first global row, rows held) per layer, broadcast
    wt_l [rpr, 256] uint8 (e4m3fn bytes) / st_l [rpr, 8] uint8 (e8m0): this rank's shard of layer l's table

Work split: both programs hash all 48 columns (tiny); LNC2 program p looks up hash columns 12p .. 12p + 11 of both layers (each program issues its own reduce-
scatter, the collective call is made by both). Per program:
    1. hash (int32; every intermediate < 2^31; multiply / add / compare on int32-only tiles = native GpSimd int32;
       mod p without an integer mod: a float quotient estimate + exact int32 remainder + one correction each way)
    2. local = id - first, in = 0 <= local < held; gather the 128 x 24 bytes rows + scale rows at local * in
    3. bytes and scales (exact small integers in bf16) times in -> [128 rows, 2 x 12 x 264] bf16, reduce-scatter
       over the 64 ranks (one rank holds each row: the sum is that rank's byte, exactly) -> this rank's 2 rows
    4. decode on 48 partitions: e4m3fn byte -> fp32 by bits ((x << 20) + (120 << 23), x = byte & 127; exponent-0
       bytes are subnormal: 2 v - 2^-6), sign, times 2^(scale - 127) (bits scale << 23) -> bf16 (exact)
"""

import nki.isa as nisa
import nki.language as nl
import nki.collectives as ncc

P = 128
NS, NLIMB = 4, 9
NC = 12  # hash columns a program (of 24 a layer)
NCOL = 24
D = 256
SD = 8
RW = D + SD  # 264: bytes then scales
_DMA = {"dge_mode": nisa.dge_mode.none}
# shared-HBM names must be the same in both programs' traces: hy4 unique_name (reset at each kernel trace by
# reset_trace_names); a module counter of our own gave the two programs different buffers
from dsv41gk.nk import reset_trace_names, unique_name as _uname  # noqa: E402


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _tt(dst, a, b, op):
    nisa.tensor_tensor(dst=dst, data1=a, data2=b, op=op)
    return dst


def _modp(a, Pt, Ip):
    """a mod p for int32 tiles 0 <= a < 2^31, p < 2^24 (Pt int32, Ip = fp32(1 / p), same shape). Uses no integer
    mod / divide: q = int(fp32(a) * Ip) is off by at most 1, r = a - q p (exact int32 multiply / subtract), then one
    correction each way (int32 compares)."""
    shp = a.shape
    af = _sb(shp)
    nisa.tensor_copy(dst=af, src=a)
    nisa.tensor_tensor(dst=af, data1=af, data2=Ip, op=nl.multiply)
    q = _sb(shp, nl.int32)
    nisa.tensor_copy(dst=q, src=af)
    _tt(q, q, Pt, nl.multiply)
    r = _sb(shp, nl.int32)
    _tt(r, a, q, nl.subtract)  # in (-p, 2p)
    z = _sb(shp, nl.int32)
    nisa.memset(dst=z, value=0)
    m = _sb(shp, nl.int32)
    _tt(m, r, z, nl.less)
    _tt(m, m, Pt, nl.multiply)
    _tt(r, r, m, nl.add)
    _tt(m, r, Pt, nl.greater_equal)
    _tt(m, m, Pt, nl.multiply)
    _tt(r, r, m, nl.subtract)
    return r


def hash_columns(win, limbs, cc, pc, oc, ic):
    """-> ids [P, 2, 24] int32 global table rows of all 24 columns of both layers (SBUF; both programs)."""
    w = _sb((P, NS), nl.int32)
    nisa.dma_copy(dst=w, src=win, **_DMA)
    wu = _sb((P, NS), nl.uint32)
    nisa.tensor_copy(dst=wu, src=w)
    C = _sb((P, 2, NCOL, NLIMB), nl.int32)
    nisa.dma_copy(dst=C, src=cc, **_DMA)
    Pk = _sb((P, 2, NCOL), nl.int32)
    nisa.dma_copy(dst=Pk, src=pc, **_DMA)
    Ok = _sb((P, 2, NCOL), nl.int32)
    nisa.dma_copy(dst=Ok, src=oc, **_DMA)
    Ik = _sb((P, 2, NCOL))
    nisa.dma_copy(dst=Ik, src=ic, **_DMA)
    XB = _sb((P, 2, NCOL, NLIMB), nl.int32)  # column (i - 1) * 8 + h: the (i + 1)-gram's limbs
    for l in range(2):
        G = []
        for s in range(NS):
            g8 = _sb((P, NS * NLIMB), nl.uint8)
            nisa.dma_copy(dst=g8, src=limbs[l].ap(pattern=[[NS * NLIMB, P], [1, NS * NLIMB]], offset=0,
                                                  vector_offset=wu[0:P, s:s + 1], indirect_dim=0))
            gi = _sb((P, NLIMB), nl.int32)
            nisa.tensor_copy(dst=gi, src=g8[0:P, s * NLIMB:(s + 1) * NLIMB])
            G.append(gi)
        xi = G[0]
        for i in range(1, NS):
            xn = _sb((P, NLIMB), nl.int32)
            _tt(xn, xi, G[i], nl.bitwise_xor)
            xi = xn
            for h in range(8):
                nisa.tensor_copy(dst=XB[0:P, l, (i - 1) * 8 + h, 0:NLIMB], src=xi)
    T = _sb((P, 2, NCOL, NLIMB), nl.int32)
    _tt(T, XB, C, nl.multiply)  # < 2^7 * 2^24
    PB = _sb((P, 2, NCOL, NLIMB), nl.int32)
    IB = _sb((P, 2, NCOL, NLIMB))
    for k in range(NLIMB):
        nisa.tensor_copy(dst=PB[0:P, 0:2, 0:NCOL, k], src=Pk)
        nisa.tensor_copy(dst=IB[0:P, 0:2, 0:NCOL, k], src=Ik)
    T = _modp(T, PB, IB)  # < 2^24
    S = _sb((P, 2, NCOL), nl.int32)
    _tt(S, T[0:P, 0:2, 0:NCOL, 0], T[0:P, 0:2, 0:NCOL, 1], nl.add)
    for k in range(2, NLIMB):
        _tt(S, S, T[0:P, 0:2, 0:NCOL, k], nl.add)  # < 9 * 2^24
    S = _modp(S, Pk, Ik)
    ids = _sb((P, 2, NCOL), nl.int32)
    _tt(ids, S, Ok, nl.add)
    return ids


def decode_rows(b):
    """b [NR, 264] bf16 SBUF (e4m3fn bytes, then e8m0 scales, as small integers) -> [NR, 256] bf16 SBUF values."""
    NR = b.shape[0]
    bi = _sb((NR, RW), nl.int32)
    nisa.tensor_copy(dst=bi, src=b)
    x = _sb((NR, D), nl.int32)
    nisa.tensor_scalar(dst=x, data=bi[0:NR, 0:D], op0=nl.bitwise_and, operand0=127)
    # magnitude bits (x << 20) + (120 << 23) = 2^20 (x + 960): exact in any arithmetic
    mb = _sb((NR, D), nl.int32)
    nisa.tensor_scalar(dst=mb, data=x, op0=nl.add, operand0=960, op1=nl.multiply, operand1=1 << 20)
    mag = mb.view(nl.float32)
    sub = _sb((NR, D))
    # exponent 0: mag = 2^-7 (1 + m / 8), the subnormal m 2^-9 = 2 mag - 2^-6
    nisa.tensor_scalar(dst=sub, data=x, op0=nl.less, operand0=8)
    v = _sb((NR, D))
    nisa.tensor_tensor(dst=v, data1=sub, data2=mag, op=nl.multiply)
    nisa.tensor_tensor(dst=v, data1=v, data2=mag, op=nl.add)
    nisa.scalar_tensor_tensor(dst=v, data=sub, op0=nl.multiply, operand0=-(2.0 ** -6), op1=nl.add, operand1=v)
    sg = _sb((NR, D))
    nisa.tensor_scalar(dst=sg, data=bi[0:NR, 0:D], op0=nl.greater_equal, operand0=128)
    sf = _sb((NR, D))
    nisa.tensor_scalar(dst=sf, data=sg, op0=nl.multiply, operand0=-2.0, op1=nl.add, operand1=1.0)
    nisa.tensor_tensor(dst=v, data1=v, data2=sf, op=nl.multiply)
    sb2 = _sb((NR, SD), nl.int32)
    nisa.tensor_scalar(dst=sb2, data=bi[0:NR, D:RW], op0=nl.multiply, operand0=1 << 23)  # 2^(s - 127) bits
    scl = sb2.view(nl.float32)
    o = _sb((NR, D), nl.bfloat16)
    nisa.tensor_tensor(dst=o.reshape((NR, SD, 32)), data1=v.reshape((NR, SD, 32)),
                       data2=scl.reshape((NR, SD, 1)).broadcast(2, 32), op=nl.multiply)
    return o


def gather_masked(lk, sfirst, sheld, tables):
    """lk [P, 2, nc] int32 global rows -> [P, 2, nc, 264] bf16: the shard's bytes + scales (small integers) of the
    rows this rank holds, 0 elsewhere."""
    nc = lk.shape[2]
    # 2. shard-local rows
    fi = _sb((P, 2, nc), nl.int32)
    nisa.dma_copy(dst=fi, src=sfirst, **_DMA)
    he = _sb((P, 2, nc), nl.int32)
    nisa.dma_copy(dst=he, src=sheld, **_DMA)
    loc = _sb((P, 2, nc), nl.int32)
    _tt(loc, lk, fi, nl.subtract)
    zero = _sb((P, 2, nc), nl.int32)
    nisa.memset(dst=zero, value=0)
    ge = _sb((P, 2, nc), nl.int32)
    _tt(ge, loc, zero, nl.greater_equal)
    lt = _sb((P, 2, nc), nl.int32)
    _tt(lt, loc, he, nl.less)
    inr = _sb((P, 2, nc), nl.int32)
    _tt(inr, ge, lt, nl.multiply)
    _tt(loc, loc, inr, nl.multiply)  # out of shard -> row 0 (masked below)
    lu = _sb((P, 2, nc), nl.uint32)
    nisa.tensor_copy(dst=lu, src=loc)
    mf = _sb((P, 2, nc), nl.bfloat16)
    nisa.tensor_copy(dst=mf, src=inr)
    # 3. gather + mask -> [P, 2, 12, 264] bf16 small integers
    V = _sb((P, 2, nc, RW), nl.bfloat16)
    for l, (wt, st) in enumerate(tables):
        wb = _sb((P, nc, D), nl.uint8)
        sb_ = _sb((P, nc, SD), nl.uint8)
        for c in range(nc):  # one [P, 1]-offset row gather per column (the form the GK's other gathers use)
            nisa.dma_copy(dst=wb[0:P, c, 0:D], src=wt.ap(pattern=[[D, P], [1, D]], offset=0,
                                                         vector_offset=lu[0:P, l, c:c + 1], indirect_dim=0))
            nisa.dma_copy(dst=sb_[0:P, c, 0:SD], src=st.ap(pattern=[[SD, P], [1, SD]], offset=0,
                                                           vector_offset=lu[0:P, l, c:c + 1], indirect_dim=0))
        nisa.tensor_tensor(dst=V[0:P, l, 0:nc, 0:D], data1=wb,
                           data2=mf[0:P, l, 0:nc].reshape((P, nc, 1)).broadcast(2, D), op=nl.multiply)
        nisa.tensor_tensor(dst=V[0:P, l, 0:nc, D:RW], data1=sb_,
                           data2=mf[0:P, l, 0:nc].reshape((P, nc, 1)).broadcast(2, SD), op=nl.multiply)
    return V


def engram_device(win, limb0, limb1, cc, pc, oc, ic, sfirst, sheld, wt0, st0, wt1, st1, world_group, id_mod: int = 0,
                  dbg_out: bool = False, top: bool = False):
    """See the module docstring. Returns (emb [2, 2, 6144] bf16, ids [128, 2, 24] int32). top: called as the kernel
    itself (tests), restart the trace names."""
    if top:
        reset_trace_names()
    prg = nl.program_id(0)
    ids = hash_columns(win, (limb0, limb1), cc, pc, oc, ic)
    ids_out = nl.ndarray((P, 2, NCOL), dtype=nl.int32, buffer=nl.shared_hbm, name=_uname("eng_ids"))
    nisa.dma_copy(dst=ids_out, src=ids, **_DMA)  # the same values from both programs
    # every program looks up ALL 48 columns and reduces them (identical data in both programs: a 64-rank collective can
    # hand a program the other program's lane - hy4 mtp._gather_head_rows; with different data per program whole
    # chips got wrong columns), then decodes its own 12 columns
    lk = _sb((P, 2, NCOL), nl.int32)
    nisa.tensor_copy(dst=lk, src=ids)
    if id_mod:  # tests: a small synthetic table (lk - id_mod q, q = lk // id_mod < 2^9: exact in fp32)
        qf = _sb((P, 2, NCOL))
        nisa.tensor_copy(dst=qf, src=lk)
        nisa.tensor_scalar(dst=qf, data=qf, op0=nl.multiply, operand0=1.0 / id_mod)
        qi = _sb((P, 2, NCOL), nl.int32)
        nisa.tensor_copy(dst=qi, src=qf)
        md = _sb((P, 2, NCOL), nl.int32)
        nisa.memset(dst=md, value=id_mod)
        _tt(qi, qi, md, nl.multiply)
        _tt(lk, lk, qi, nl.subtract)
        z = _sb((P, 2, NCOL), nl.int32)
        nisa.memset(dst=z, value=0)
        m = _sb((P, 2, NCOL), nl.int32)
        _tt(m, lk, z, nl.less)
        _tt(m, m, md, nl.multiply)
        _tt(lk, lk, m, nl.add)
        _tt(m, lk, md, nl.greater_equal)
        _tt(m, m, md, nl.multiply)
        _tt(lk, lk, m, nl.subtract)
    V = gather_masked(lk, sfirst, sheld, ((wt0, st0), (wt1, st1)))
    F = 2 * NCOL * RW  # a row's both layers
    # one reduce-scatter a layer (a [128, 12672] bf16 SBUF collective fails to load: NRT collectives resources)
    FL = NCOL * RW
    bounce = nl.ndarray((2, F), dtype=nl.bfloat16, buffer=nl.private_hbm, name=_uname("eng_bounce"))
    for l in range(2):
        red = _sb((2, FL), nl.bfloat16)
        ncc.reduce_scatter(srcs=[V[0:P, l, 0:NCOL, 0:RW].reshape((P, FL))], dsts=[red], op=nl.add,
                           replica_group=world_group, collective_dim=0)
        nisa.dma_copy(dst=bounce[0:2, l * FL:(l + 1) * FL], src=red, **_DMA)
    # 4. decode on 48 partitions (row t, layer l, column c of this program) via the private-HBM bounce
    b = _sb((2 * 2 * NC, RW), nl.bfloat16)
    for t in range(2):
        for l in range(2):
            r0 = (t * 2 + l) * NC
            c0 = (l * NCOL + prg * NC) * RW
            # program-dependent HBM offsets through an explicit access pattern (as hy4 _publish_lane_half)
            nisa.dma_copy(dst=b[r0:r0 + NC, 0:RW], src=bounce.ap(pattern=[[RW, NC], [1, RW]], offset=t * F + c0),
                          **_DMA)
    o = decode_rows(b)
    # o rows (t, l, c) -> emb[l, t, (12 prg + c) * 256 ..]
    emb = nl.ndarray((2, 2, 24 * D), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=_uname("eng_emb"))
    for t in range(2):
        for l in range(2):
            r0 = (t * 2 + l) * NC
            nisa.dma_copy(dst=emb.ap(pattern=[[D, NC], [1, D]], offset=(l * 2 + t) * 24 * D + prg * NC * D),
                          src=o[r0:r0 + NC, 0:D], **_DMA)
    nisa.core_barrier(data=emb, cores=(0, 1))
    nisa.core_barrier(data=ids_out, cores=(0, 1))
    if dbg_out:
        return emb, ids_out
    return emb, ids_out
