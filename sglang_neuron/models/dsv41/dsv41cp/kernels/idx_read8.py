"""FP8-native READER of the gathered index-key tiles (contract v1.1 pair tiles, v1.2 const scale 2^-5).

idx_fp8_into_kernel: gathered pair tiles bf16-typed [NT, 66 kb] (logical tile order, tile t = keys [t kb, t kb + kb):
[kb / 2 pairs][128 d][2] e4m3fn code bytes, then kb fp32 row scales) -> the prefill indexer's FP8 key input
(dsv41pf/kernels/indexer.py contract: float8_e4m3 [Kpad, 128], KEY-MAJOR, "scale 1") as the raw code bytes. No bf16
decode: a byte de-interleave (pair a, byte e -> key 2a + e) on the integer path, then a contiguous store.

Why not a pure 2-byte dma_transpose (pitfall 16): the 16-bit word of the tile is (key 2a, key 2a + 1) at one d, so
a word transpose [pairs, 128 d] -> [128 d, pairs] gives D-MAJOR bytes [128 d][kb keys] (= the indexer's INTERNAL
key_transposed layout), not the key-major rows its input contract takes; the key-major row needs the two bytes of a
word split to two rows = a byte de-interleave, which no 2-byte DMA does. (A fork of the indexer could read the tiles
with that dma_transpose straight into key_transposed and drop its PE transposes; see the report.)

Scale: v1.2 writes every key with S = 2^-5 (code = key * 32). The reader ignores the scale words; the CALLER folds S into
the head weights: w' = w * 2^-5. Pow2 scaling commutes with every fp32 rounding (no over/underflow at these ranges),
so every score of the indexer (and of the FP32 rerank) is bitwise the bf16-key score (see tests_cp/fp8_read_ref.py).
Rows with an own scale (the writer counter kv8_bad[3] / kv_src_rec flags column 0, gate 0) are NOT handled here (v1.2
fallback: see make_idx_reader's doc).

Runtime-counted loops (counts / bases from lohi, as kv_convert), equal trip counts on both LNC programs (pitfall 13):
tiles [0, ceil(kvalid / kb)) are split by kv_convert._half; steps of 128 tiles (one tile a partition), then 128 / (kb / 2)
tiles (partition = (tile, pair)), then single tiles. Then (after a core barrier) the keys [kvalid, ceil(kvalid / 4096)
4096) are zeroed (today's bf16 path zeroes keys >= kvalid; the indexer reads whole 4096-key tiles and masks)."""
import nki
import nki.isa as nisa
import nki.language as nl

from dsv41cp.kernels.kv_convert import _HW, _half, _i32, _steps, _tiles, _times
from dsv41pf.kernels.lnc import sync_inputs

U8, BF16, F8, I32 = nl.uint8, nl.bfloat16, nl.float8_e4m3, nl.int32
D = 128
S_LOG2 = -5  # v1.2 const scale exponent
KEY_TILE = 4096  # indexer key tile (zero-fill granule)


def _sb(shape, dtype):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _deint_big(tiles, out8, kb, n, base, bufs, fo):
    """n steps of 128 tiles from tile base (registers): partition p = tile base + 128 i + p."""
    cb, ob = bufs
    hp, R, C = kb // 2, 66 * kb, 64 * kb

    def body(i):
        nisa.dma_copy(dst=cb[0:128, 0:C], src=tiles.ap(pattern=[[R, 128], [1, C]], offset=0,
                                                         scalar_offset=base + i * 128, indirect_dim=0), **_HW)
        c4 = cb.view(U8)[0:128, 0:2 * C].reshape((128, hp, D, 2))
        o4 = ob[0:128, 0:D * kb].reshape((128, hp, 2, D))
        nisa.tensor_copy(dst=o4[0:128, 0:hp, 0, 0:D], src=c4[0:128, 0:hp, 0:D, 0], engine=nisa.vector_engine)
        nisa.tensor_copy(dst=o4[0:128, 0:hp, 1, 0:D], src=c4[0:128, 0:hp, 0:D, 1], engine=nisa.gpsimd_engine)
        nisa.dma_copy(dst=out8.ap(pattern=[[D * kb, 128], [1, D * kb]], offset=0, scalar_offset=base + i * 128,
                                  indirect_dim=0), src=ob.view(fo)[0:128, 0:D * kb], **_HW)

    nl.fori_loop(0, n, body)


def _deint_g(tiles, out8, kb, g, n, base, bufs, fo):
    """n steps of g tiles (g kb / 2 <= 128 partitions, partition = (tile j, pair a)) from tile base."""
    codes, eo = bufs
    hp, R = kb // 2, 66 * kb
    P = g * hp

    def body(i):
        so = base + i * g
        for j in range(g):  # one load a tile (pitfall 15: no [tile][pair] 3-D HBM pattern onto the partitions)
            nisa.dma_copy(dst=codes[j * hp:(j + 1) * hp, 0:D],
                          src=tiles.ap(pattern=[[D, hp], [1, D]], offset=j * R, scalar_offset=so, indirect_dim=0),
                          **_HW)
        c8 = codes.view(U8)[0:P, 0:2 * D].reshape((P, D, 2))
        e3 = eo[0:P, 0:2 * D].reshape((P, 2, D))
        nisa.tensor_copy(dst=e3[0:P, 0, 0:D], src=c8[0:P, 0:D, 0], engine=nisa.vector_engine)
        nisa.tensor_copy(dst=e3[0:P, 1, 0:D], src=c8[0:P, 0:D, 1], engine=nisa.gpsimd_engine)
        # partition (j, a) -> key rows so kb + 2 (j hp + a) + {0, 1}: 256 contiguous bytes a partition
        nisa.dma_copy(dst=out8.ap(pattern=[[2 * D, P], [1, 2 * D]], offset=0, scalar_offset=so, indirect_dim=0),
                      src=eo.view(fo)[0:P, 0:2 * D], **_HW)

    nl.fori_loop(0, n, body)


def idx_fp8_body(tiles, lohi, out, kb: int):
    NT, R = tiles.shape
    assert R == 66 * kb and kb in (16, 32), (tiles.shape, kb)
    assert tuple(out.shape) == (NT * kb, D) and out.dtype in (F8, nl.float8_e4m3fn), (out.shape, out.dtype)
    fo = out.dtype  # the SBUF byte tiles are viewed as out's dtype for the stores (no DMA cast)
    assert (NT * kb) % KEY_TILE == 0
    out8 = out.reshape((NT, kb * D))  # one row a tile (scalar offsets in tiles)
    outr = out.reshape((NT * kb, D))
    hp = kb // 2
    G = 128 // hp
    lh = _sb((1, 2), I32)
    nisa.dma_copy(dst=lh, src=lohi)
    prg = nl.program_id(0)
    t0, t1 = _tiles(lh[0:1, 0:1], lh[0:1, 1:2], kb)
    a, b = _half(t0, t1, prg)
    st = _steps(a, b, [7, G.bit_length() - 1])
    big = (_sb((128, 64 * kb), BF16), _sb((128, D * kb), U8))
    small = (_sb((128, D), BF16), _sb((128, 2 * D), U8))
    (n7, b7), (ng, bg), (n1, b1) = st
    _deint_big(tiles, out8, kb, nisa.scalar_load(n7), nisa.scalar_load(b7), big, fo)
    _deint_g(tiles, out8, kb, G, nisa.scalar_load(ng), nisa.scalar_load(bg), small, fo)
    _deint_g(tiles, out8, kb, 1, nisa.scalar_load(n1), nisa.scalar_load(b1), small, fo)
    nisa.core_barrier(out, (0, 1))
    # ---- zero keys [kvalid, ceil(kvalid / 4096) 4096): the partial tile's rows (both programs, identical bytes),
    # then the whole tiles up to the 4096 boundary (split by _half) ----
    zr = _sb((32, kb * D), U8)
    nisa.memset(dst=zr, value=0)
    kv = lh[0:1, 1:2]
    tk = _times(t1, kb)  # first key after the last converted tile
    nz = _i32()
    nisa.tensor_tensor(dst=nz, data1=tk, data2=kv, op=nl.subtract)
    nzr, kvr = nisa.scalar_load(nz), nisa.scalar_load(kv)

    def zrow(i):
        nisa.dma_copy(dst=outr.ap(pattern=[[D, 1], [1, D]], offset=0, scalar_offset=kvr + i, indirect_dim=0),
                      src=zr.view(fo)[0:1, 0:D], **_HW)

    nl.fori_loop(0, nzr, zrow)
    sh = (KEY_TILE // kb).bit_length() - 1
    t4 = _i32()  # ceil(t1 / (4096 / kb)) (4096 / kb)
    nisa.tensor_scalar(dst=t4, data=t1, op0=nl.add, operand0=(KEY_TILE // kb) - 1)
    nisa.tensor_scalar(dst=t4, data=t4, op0=nl.right_shift, operand0=sh)
    nisa.tensor_scalar(dst=t4, data=t4, op0=nl.left_shift, operand0=sh)
    za, zb = _half(t1, t4, prg)
    zn = _i32()
    nisa.tensor_tensor(dst=zn, data1=zb, data2=za, op=nl.subtract)
    znr, zar = nisa.scalar_load(zn), nisa.scalar_load(za)

    def ztile(i):
        nisa.dma_copy(dst=out8.ap(pattern=[[D * kb, 1], [1, D * kb]], offset=0, scalar_offset=zar + i, indirect_dim=0),
                      src=zr.view(fo)[0:1, 0:D * kb], **_HW)

    nl.fori_loop(0, znr, ztile)
    nisa.core_barrier(out, (0, 1))
    return out


@nki.jit
def idx_fp8_into_kernel(tiles, lohi, out, kb: int):
    """tiles bf16-typed [NT, 66 kb] (gathered pair tiles, logical order), lohi int32 [1, 2] = [0, kvalid] (keys),
    out float8_e4m3 [NT kb, 128] (persistent, aliased in place) -> out: keys [0, kvalid) = their e4m3 code bytes
    (key = code * 2^-5), keys [kvalid, 4096-roundup) = 0, rows beyond untouched."""
    sync_inputs(tiles, lohi)
    return idx_fp8_body(tiles, lohi, out, kb)


_W = {}


def make_idx_reader(lnc: int = 2):
    """idx_read(tiles_bf16 [NT, 66 kb], kvalid [1] int, out fp8 [NT kb, 128], kb) -> out (in place).

    Use: keys8 = idx_read(gathered_tiles, kvalid, bufs["keys2_f8"], 16); then call the UNCHANGED indexer with
    (q, keys8, w * 2^-5, ...) (fold_w). torch dtype of out: torch.float8_e4m3fn (the NKI boundary maps it to
    nl.float8_e4m3; the codes are <= 240, where both formats share the bytes).

    v1.2 fallback (non-const scale rows; never observed, writer counter gate 0): this reader does not apply per-key
    scales. Paths, cheapest first: (a) the request-level flag = the writer's own-scale count (kv8_bad[3] / kv_src_rec
    flags[:, 0]) for the slot; when > 0 the host reruns the request's encoder groups with the bf16 decode reader
    (kv8.idx_get -> kv_convert.idx_rows, the device-proven path; both programs compiled); (b) on device, without a
    rerun: an indexer fork taking an extra fp32 per-key ratio r_k = s_k / 2^-5 (from the tile scale words, = 1 for
    const keys) and multiplying the head-summed score column by r_k before the mask (relu(s x) = s relu(x), pow2:
    bitwise), behind a runtime flag read once a layer (pitfall 13: same control flow on both programs)."""
    import torch
    from torch_neuronx.nki_hop import wrap_nki

    if "idx" not in _W:
        _W["idx"] = wrap_nki(idx_fp8_into_kernel, alias_outputs_in_place=True)

    def idx_read(tiles, kvalid, out, kb: int):
        lohi = torch.cat([torch.zeros(1, dtype=torch.int32, device=tiles.device),
                          kvalid.reshape(1).to(torch.int32)]).reshape(1, 2)
        return _W["idx"][lnc](tiles.contiguous(), lohi, out, kb=int(kb))

    return idx_read


def fold_w(w):
    """The head weights for code keys (key = code * 2^S_LOG2): exact (pow2)."""
    return w * (2.0 ** S_LOG2)
