"""Collective-destination alias guard.

The NKI allocator's liveness is this rank's program order: a buffer whose last access precedes a collective can share
addresses with the collective's destination. A peer writes this rank's destination as soon as the peer reaches the
collective, which can be before this rank's earlier accesses complete (or are even issued): a peer's h gather slice
landed in h_buf before the rank's staged copy read it (seen in a byte dump of a resume span's NaN rows).

after(dst_name) right after a collective reads one byte of each buffer listed for the destination (same layer prefix,
KEEP_AFTER) and adds it x 0 into a kept flag: the buffers stay live past the collective, so the destination cannot
take their addresses. KEEP_AFTER holds every buffer an offline alias check of the compiled programs found sharing
addresses with a collective destination, over the program variants (resume span, small program, 16K chunk, serve chunk ct0 / ct1, MXFP8 / MXFP4).

Buffers are found by name: begin() (segment start) records every named private_hbm nl.ndarray from then on.
ERGO_CC_KEEP=0 turns the guard off.
"""
import os as _os

import nki.isa as nisa
import nki.language as nl

ON = _os.environ.get("ERGO_CC_KEEP", "1") != "0"
# debug: only these destination suffixes (comma list) / drop these "dst:entry" pairs
_ONLY = set(filter(None, _os.environ.get("ERGO_CC_KEEP_ONLY", "").split(",")))
_DROP = set(filter(None, _os.environ.get("ERGO_CC_KEEP_DROP", "").split(",")))

# destination suffix (name without the "S<li>_" layer prefix) -> the buffers kept live past it: "<suffix>" (same layer)
# "-k:<suffix>" (layer li - k) or "=<name>". Generated from the checker's --risk pairs (every buffer dead before the
# collective whose last access is not ordered before the peers' writes, whatever the allocation) and FLAG lines, union
# over the program variants.
KEEP_AFTER = {
    'ars_a2a': ('KP', 'VP', 'akb', 'akh', 'ap_k', 'ap_q', 'ap_v', 'apul', 'avb', 'avh', 'ggk', 'ggv', 'gl_A_st', 'gl_M', 'gl_S', 'gl_kpc', 'gl_nm_st', 'gl_nm_take', 'gl_sr_st', 'gl_sr_take', 'gl_take', 'gl_vpc', 'halog', 'halosend', 'kbk', 'kg', 'khalo', 'lc_take', 'opart', 'pul', 'qb_qb', 'qb_src', 'rhalog', 'rsend', 'rtw', 'rx_cat', 'rx_eh', 'rx_ig', 'rx_img', 'stgk', 'stgv', 'tw', 'vbk', 'vg', 'vhalo', 'xTg', 'xblk', 'xn', 'xnT'),
    'drs_a2a': ('dp', 'x2', 'x2blk'),
    'ea': ('e16', 'eb', 'efull', 'emd_l2t', 'emd_o', 'emd_ss_all', 'emd_ss_g', 'emd_ssst', 'emd_wrst', 'ercv', 'sp', 'srows', 'srs_a2a'),
    'emd_h_all': ('emd_h', 'emd_hs', 'emd_hst', 'emd_lim', 'emd_lists', 'emd_tb_base', 'emd_ubase', 'meta', 'mg', 'sp', 'srows', 'srs_a2a', 'xg', 'xgq'),
    'emd_hs_all': ('emd_hst',),
    'emd_ss_g': ('emd_h_all', 'emd_hs_all', 'emd_hsst', 'emd_ojoin', 'emd_ss', 'emd_ssst', 'emd_ssu', 'emd_wr'),
    'ercv': ('e16', 'efull', 'emd_ftab', 'emd_h', 'emd_h_all', 'emd_hs', 'emd_hs_all', 'emd_hsst', 'emd_hst', 'emd_l2t', 'emd_lim', 'emd_lists', 'emd_o', 'emd_ojoin', 'emd_ss', 'emd_ss_all', 'emd_ss_g', 'emd_ssst', 'emd_ssu', 'emd_tb_base', 'emd_wr', 'emd_wrst', 'meta', 'mg', 'sp', 'srows', 'srs_a2a', 'x2blk', 'xg', 'xgq'),
    'ggk': ('ap_v', 'stgk'),
    'ggv': ('stgk', 'stgv'),
    'halog': ('-1:an', '-1:ap_k', '-1:ap_q', '-1:ap_v', '-1:arows', '-1:ars_a2a', '-1:dp', '-1:drows', '-1:drs_a2a', '-1:e16', '-1:ea', '-1:eb', '-1:ercv', '-1:fn', '-1:frows', '-1:h1', '-1:halog', '-1:halosend', '-1:khalo', '-1:opart', '-1:pul', '-1:rx_ig', '-1:rx_img', '-1:sn', '-1:tw', '-1:vhalo', '-1:x2', '-1:x2blk', '-1:xTg', '=sg_hin', 'halosend', 'xTg', 'xn', 'xnT'),
    'kg': ('-1:e16', '-1:ea', '-1:eb', '-1:ercv', '-1:fn', '-1:frows', '-1:h1', '-1:sn', 'ap_k', 'xTg', 'xblk', 'xn', 'xnT'),
    'mg': ('x2', 'x2q'),
    'rhalog': ('-1:akb', '-1:akh', '-1:an', '-1:ap_q', '-1:apul', '-1:arows', '-1:ars_a2a', '-1:avb', '-1:avh', '-1:dp', '-1:drows', '-1:drs_a2a', '-1:e16', '-1:ea', '-1:eb', '-1:ercv', '-1:fn', '-1:frows', '-1:h1', '-1:khalo', '-1:lc_take', '-1:opart', '-1:pul', '-1:qb_qb', '-1:qb_src', '-1:rhalog', '-1:rsend', '-1:rtw', '-1:sn', '-1:vhalo', '-1:x2', '-1:x2blk', '=sg_hin', 'ap_k', 'ap_v', 'rsend', 'xblk', 'xn'),
    'rx_ig': ('halog', 'halosend', 'rx_cat', 'rx_eh', 'rx_img', 'xTg'),
    'srs_a2a': ('emd_ftab', 'emd_lists', 'emd_o', 'emd_ss_all', 'emd_ss_g', 'emd_ssst', 'meta', 'mg', 'sp', 'x2blk'),
    'vg': ('ap_k',),
    'x2blk': ('-1:h2', '=sg_hin', 'an', 'arows', 'ars_a2a', 'opart', 'x2'),
    'xTg': ('-1:dp', '-1:drows', '-1:drs_a2a', '-1:ea', '-1:eb', '-1:fn', '-1:frows', '-1:h1', '-1:sn', 'xn', 'xnT'),
    'xblk': ('-1:dp', '-1:drows', '-1:drs_a2a', '-1:ea', '-1:eb', '-1:fn', '-1:frows', '-1:h1', '-1:sn', 'xn'),
    'xg': ('-1:h2', '=sg_hin', 'KP', 'VP', 'akb', 'akh', 'an', 'ap_k', 'ap_q', 'ap_v', 'apul', 'arows', 'ars_a2a', 'avb', 'avh', 'ggk', 'ggv', 'gl_M', 'gl_S', 'gl_kpc', 'gl_take', 'gl_vpc', 'kbk', 'kg', 'khalo', 'lc_take', 'lim_h', 'opart', 'pul', 'qb_qb', 'qb_src', 'rhalog', 'rsend', 'rtw', 'rx_ig', 'rx_img', 'stgv', 'tw', 'vbk', 'vg', 'vhalo', 'x2'),
    'xgq': ('-1:h2', '=sg_hin', 'KP', 'VP', 'akb', 'akh', 'an', 'ap_k', 'ap_q', 'ap_v', 'apul', 'arows', 'ars_a2a', 'avb', 'avh', 'ggk', 'ggv', 'gl_A_st', 'gl_M', 'gl_S', 'gl_kpc', 'gl_nm_st', 'gl_nm_take', 'gl_sr_st', 'gl_sr_take', 'gl_take', 'gl_vpc', 'halog', 'halosend', 'kbk', 'kg', 'khalo', 'lc_take', 'lim_h', 'opart', 'pul', 'qb_qb', 'qb_src', 'rhalog', 'rsend', 'rtw', 'rx_ig', 'rx_img', 'stgv', 'tw', 'vbk', 'vg', 'vhalo', 'x2', 'x2q', 'xTg'),
}

REG = {}
_WRITE_ONLY = set()     # id() of the registered buffers that are write-only join targets (name ends in "join")
_SINK = [None]
_orig_ndarray = nl.ndarray


def _ndarray(*a, **k):
    t = _orig_ndarray(*a, **k)
    nm = k.get("name")
    if nm and k.get("buffer") == nl.private_hbm:
        REG[nm] = t
        if nm.endswith("join"):
            _WRITE_ONLY.add(id(t))
    return t


def begin(flags):
    """Segment start: record named private_hbm buffers; the sink joins flags (fp32 SBUF [1, 1] list, kept)."""
    REG.clear()
    _WRITE_ONLY.clear()
    _SINK[0] = None
    if not ON:
        return
    nl.ndarray = _ndarray
    s = _orig_ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(s, 0.0)
    _SINK[0] = s
    flags.append(s)


def end():
    nl.ndarray = _orig_ndarray
    _SINK[0] = None


def keep_live(sink, tensors):
    """One static 1-byte read of each HBM tensor, x 0 into sink (fp32 SBUF [1, 1])."""
    for t_ in tensors:
        if t_ is None:
            continue
        n_ = 1
        for d_ in t_.shape[:-1]:
            n_ *= d_
        t2 = t_.reshape((n_, t_.shape[-1])) if len(t_.shape) != 2 else t_
        if t2.dtype != nl.uint8:
            t2 = t2.view(nl.uint8)
        k8 = _orig_ndarray((1, 1), dtype=nl.uint8, buffer=nl.sbuf)
        if id(t_) in _WRITE_ONLY:
            # a write-only dependency carrier (a join DMA's target): reading it fails to compile (NCC_IXDR001), and
            # its value is never used, so a second write keeps it live instead
            nisa.memset(k8, 0)
            nisa.dma_copy(dst=t2[0:1, 0:1], src=k8)
            continue
        nisa.dma_copy(dst=k8, src=t2[0:1, 0:1])
        kf = _orig_ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=kf, src=k8)
        nisa.tensor_scalar(dst=kf, data=kf, op0=nl.multiply, operand0=0.0)
        nisa.tensor_tensor(dst=sink, data1=sink, data2=kf, op=nl.add)


def after(dst_name):
    """Right after the collective writing the buffer named dst_name: keep its KEEP_AFTER buffers live past it."""
    if _SINK[0] is None or "_" not in dst_name:
        return
    pre, suf = dst_name.split("_", 1)
    ts = []
    if _ONLY and suf not in _ONLY:
        return
    for e in KEEP_AFTER.get(suf, ()):
        if f"{suf}:{e}" in _DROP:
            continue
        if e.startswith("="):           # an absolute name (e.g. the segment input copy)
            nm = e[1:]
        elif e.startswith("-"):         # "-k:<suffix>": layer li - k
            k_, e = e[1:].split(":", 1)
            if not (pre[:1] == "S" and pre[1:].isdigit() and int(pre[1:]) >= int(k_)):
                continue
            nm = f"S{int(pre[1:]) - int(k_)}_{e}"
        else:
            nm = f"{pre}_{e}"
        if nm in REG and nm != dst_name and all(t_ is not REG[nm] for t_ in ts):
            ts.append(REG[nm])
    keep_live(_SINK[0], ts)
