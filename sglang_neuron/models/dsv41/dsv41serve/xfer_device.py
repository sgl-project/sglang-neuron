"""M2 (draft): the device push of the DSv4.1 PD hand-off, prefill device hand-off buffers -> the GK decode's resident
caches, over NIXL LIBFABRIC (VRAM -> VRAM; the small host regions VRAM -> DRAM).

Geometry (this module's pure part, CPU-tested by tests/nixl_device_plan.py):
- Prefill rank k (of 64) holds, after the request's final call, eng.handoff_regions(key) = {name: (slot index,
  [device tensors], global first row, rows)}: its contiguous 1/64 share of comp_r1 / idxk_r1 rows [rows_from, P) and of
  comp_r2 / idxk_r2 rows [rows_from / 2, P / 2) (one tensor a ratio-2 source layer j), at the start of each buffer; rank
  0 also the small regions (win [40, 136, 512] and dspark_win [3, 136, 512] in p % 136 order, carry_r2 [3, 1, 1024]
  f32, main_hidden [3, 5120] f32).
- Decode slot q lives on ranks 4q .. 4q + 3, each a full replica of the slot's resident caches:
  win_cache [40, 136, 512] (p % 136), comp_r2 [3, CTX/2 + 1, 512], comp_r1 [CTX + 1, 512] (last row: a null key, never
  written), idxk_r2 [3, CTX/2, 128], idxk_r1 [CTX, 128], dwin_cache [3, 136, 512] in p % 128 order (the last
  min(P, 128) positions, remapped row by row); carry_r2 / main_hidden / meta go to a per-slot host (DRAM) record.
- So prefill rank k writes its share to each of the 4 ranks of slot q (8 contiguous spans: 3 + 3 + 1 + 1), and rank 0
  also the small regions (win 1 span, dwin 3 x min(P, 128) row spans of 1 KiB, the host record 3 spans).

Rank mapping (decode side): every decode rank targets all 64 prefill ranks (each holds a share of every slot's rows):
required_dst_info_num = 64 (decode ranks) on each prefill rank, required_prefill_response_num = 64. Only the slot's 4
ranks get data; the rest conclude with none. The decode's poll is all-reduced over its ranks and each prefill rank
concludes after its own handles, so admission after Success sees every share.
"""
from __future__ import annotations

from dataclasses import dataclass

W136, W128 = 136, 128
BF16, F32 = 2, 4


@dataclass(frozen=True)
class Span:
    src: int      # source address (prefill device / host)
    dst: int      # destination address (decode device / host)
    nbytes: int
    kind: str     # "vram" (decode device cache) | "dram" (decode host record)


def decode_ranks(slot: int, d_cp: int = 4) -> list:
    return [slot * d_cp + d for d in range(d_cp)]


def big_spans(regions: dict, dst: dict, ctx: int) -> list:
    """The share spans of one prefill rank into one decode rank: regions = {name: (_, [src addr a layer], first row,
    rows)} (src rows from the buffer start), dst = {name: base address of the resident cache}. Row bytes: comp 1024,
    idxk 256; layer strides on the decode: comp_r2 (CTX/2 + 1) rows, idxk_r2 CTX/2 rows."""
    geo = {"comp_r2": (1024, ctx // 2 + 1), "idxk_r2": (256, ctx // 2), "comp_r1": (1024, None),
           "idxk_r1": (256, None)}
    out = []
    for name, (rb, layer_rows) in geo.items():
        if name not in regions:
            continue
        _, srcs, first, rows = regions[name]
        if rows <= 0:
            continue
        for j, s in enumerate(srcs):
            d = dst[name] + ((j * layer_rows if layer_rows else 0) + first) * rb
            out.append(Span(int(s), int(d), rows * rb, "vram"))
    return out


def small_spans(src: dict, dst: dict, host: dict, P: int) -> list:
    """Prefill rank 0's small regions into one decode rank of the slot: win whole (same p % 136 ring); the DSpark window
    of the last min(P, 128) positions, p % 136 -> p % 128, row by row for each of its 3 layers; carry_r2 (+ meta) into
    the slot's host record (host = {name: address}, written once, by the push to the slot's first rank). main_hidden
    is not sent: the GK's first step after admission runs without drafts."""
    out = [Span(src["win"], dst["win_cache"], 40 * W136 * 512 * BF16, "vram")]
    row = 512 * BF16
    for j in range(3):
        for p in range(max(0, P - W128), P):
            out.append(Span(src["dspark_win"] + (j * W136 + p % W136) * row,
                            dst["dwin_cache"] + (j * W136 + p % W128) * row, row, "vram"))
    if host:
        out.append(Span(src["carry_r2"], host["carry_r2"], 3 * 1024 * F32, "dram"))
        if "meta" in host and "meta" in src:  # last in the list: the host record's meta (after its data)
            out.append(Span(src["meta"], host["meta"], 16 * 8, "dram"))
    return out


def merge(spans: list) -> list:
    """Adjacent spans (src and dst both contiguous, same kind) as one."""
    out = []
    for s in sorted(spans, key=lambda x: (x.kind, x.src)):
        if out and out[-1].kind == s.kind and out[-1].src + out[-1].nbytes == s.src and \
                out[-1].dst + out[-1].nbytes == s.dst:
            o = out[-1]
            out[-1] = Span(o.src, o.dst, o.nbytes + s.nbytes, o.kind)
        else:
            out.append(s)
    return out


def plan(prefill_rank: int, regions: dict, src_small: dict, dst_by_rank: dict, host_by_slot: dict, slot: int,
         P: int, ctx: int) -> dict:
    """{decode rank: [Span]} prefill rank ``prefill_rank`` writes for one hand-off into ``slot``: its shares to each of
    the slot's 4 ranks, and (rank 0) the small regions to each of them plus the host record once."""
    out = {}
    for i, r in enumerate(decode_ranks(slot)):
        sp = big_spans(regions, dst_by_rank[r], ctx)
        if prefill_rank == 0:
            sp += small_spans(src_small, dst_by_rank[r], host_by_slot.get(slot, {}) if i == 0 else {}, P)
        out[r] = merge(sp)
    return out


# ---- NIXL side (draft: needs the runtimes' accessors below; not run yet) ------------------------------------------
# decode: dsv41serve.worker.resident_caches() -> {name: device tensor} of this rank's slot (slot = rank // 4):
#         win_cache, comp_r2, comp_r1, idxk_r2, idxk_r1, dwin_cache; host record: the M1 dstage file's small regions
#         (record q: carry_r2, main_hidden, meta), registered as DRAM by decode rank 0.
# prefill: dsv41serve.prefill_host.ENGINE (the PrefillEngine, enable_handoff_slots done before the KV manager starts)
#         and PREFILL_DEVICE[room] = (key, P, rows_from) on EVERY rank (set before the room's last chunk), released by
#         record_done(room) after this rank's pushes to the slot's 4 ranks.
RESIDENT = ("win_cache", "comp_r2", "comp_r1", "idxk_r2", "idxk_r1", "dwin_cache")


def addr(t) -> int:
    """A tensor's device virtual address (sglang_neuron device_io.device_address: torch-neuronx's data_ptr() is a
    placeholder NIXL cannot register); data_ptr() on the host."""
    if t.device.type != "neuron":
        return int(t.data_ptr())
    from sglang_neuron.backend.device_io import device_address

    return int(device_address(t))


def check_dev(mgr):
    """The NIXL VRAM device id this rank registers with: kv_args.gpu_id, which must be the rank (SGLang's TP-64 ranks
    run gpu_id = tp_rank on core = rank, every core visible; the probe registered core 5 with device id 5). Set
    DSV41_XFER_ALLOW_DEV_MISMATCH=1 to skip the check (tests that play several ranks on other cores)."""
    import os

    dev, rank = int(mgr.kv_args.gpu_id), int(mgr.kv_args.engine_rank)
    if dev != rank and os.environ.get("DSV41_XFER_ALLOW_DEV_MISMATCH") != "1":
        raise RuntimeError(f"DSv4.1 device hand-off: rank {rank} has gpu_id {dev}; the VRAM registration assumes "
                           "gpu_id == rank == its NeuronCore")
    return dev


def tensor_reg(t, dev_id):
    return (addr(t), int(t.numel() * t.element_size()), int(dev_id), "")


def decode_register(mgr, frame: dict) -> dict:
    """Register this decode rank's resident caches as VRAM, ONCE per manager (the registration message is rebuilt for
    every prefill that bootstraps, e.g. a restarted prefill: a second registration of the same memory makes the
    agent's metadata unloadable, NIXL_ERR_NOT_ALLOWED in the prefill's loadRemoteMD), and add their base addresses
    to the frame."""
    fields = getattr(mgr, "_dsv41_dev_fields", None)
    if fields is None:
        from dsv41serve import worker

        res = worker.resident_caches()
        dev = check_dev(mgr)
        from dsv41serve import xfer_p3

        names = RESIDENT + (("kv_stage",) if xfer_p3.XFER_FP8 else ())  # FP8-KV Stage A: the staging buffer too
        if xfer_p3.XFER_FP8 and "kv_stage" not in res:
            raise RuntimeError("DSv4.1 PD hand-off: DSV41_XFER_FP8=1 but the GK has no kv_stage (worker.resident_caches)")
        regs = [tensor_reg(res[n], dev) for n in names]
        mgr._dsv41_vram_reg = mgr.agent.register_memory(regs, "VRAM")
        fields = mgr._dsv41_dev_fields = dict(slot=int(mgr.kv_args.engine_rank) // 4, dev=dev,
                                              rctx=int(res["idxk_r1"].shape[0]), kv_fmt=xfer_p3.KV_FMT,
                                              **{n: r[0] for n, r in zip(names, regs)})
        if xfer_p3.XFER_FP8:
            t = res["kv_stage"]
            fields["kv_stage_bytes"] = int(t.numel() * t.element_size())
            # the layout this rank's conversion kernel reads (dsv41gk.kvstage at this rank's capacity), published so
            # the prefill addresses kv_stage by the decode's own offsets and needs no dsv41gk on its node
            from dsv41gk import kvstage

            lay = kvstage.stage_layout(fields["rctx"])
            if lay["_total"][0] != fields["kv_stage_bytes"]:
                raise RuntimeError(f"DSv4.1 PD hand-off: kv_stage is {fields['kv_stage_bytes']} B, stage_layout("
                                   f"{fields['rctx']}) needs {lay['_total'][0]}")
            fields["kv_stage_layout"] = {k: [int(x) for x in v] for k, v in lay.items()}
    frame.update(fields)
    return frame


def resolve_rank_mapping_all(mgr, info):
    """Every decode rank targets every prefill rank (each prefill rank holds a share of every slot's rows)."""
    n = int(info.attn_tp_size)
    info.target_tp_rank = None
    info.target_tp_ranks = list(range(n))
    info.target_cp_ranks = [mgr.attn_cp_rank]
    info.target_pp_ranks = list(range(info.pp_size))
    info.required_dst_info_num = int(mgr.attn_tp_size)
    info.required_prefill_response_num = n * int(info.pp_size)


def _post(mgr, peer_name, local, lkind, remote, rkind, what):
    """One WRITE (local [(addr, n, dev)] -> remote [(addr, n, dev)]) posted, not waited for: its handle."""
    h = mgr.agent.initialize_xfer("WRITE", mgr.agent.get_xfer_descs(local, lkind),
                                  mgr.agent.get_xfer_descs(remote, rkind), peer_name)
    if not h:
        raise RuntimeError(f"DSv4.1 device hand-off: NIXL refused the {what}")
    if mgr.agent.transfer(h) == "ERR":
        raise RuntimeError(f"DSv4.1 device hand-off: NIXL could not post the {what}")
    return h


def wait_handles(mgr, handles, what, timeout=60.0):
    """Poll posted handles until all are DONE (not released: the caller / upstream's worker owns them)."""
    import time

    t0 = time.time()
    pending = list(handles)
    while pending:
        st = mgr.agent.check_xfer_state(pending[-1])
        if st == "DONE":
            pending.pop()
        elif st == "ERR":
            raise RuntimeError(f"DSv4.1 device hand-off: NIXL {what} failed")
        elif time.time() - t0 > timeout:
            raise RuntimeError(f"DSv4.1 device hand-off: NIXL {what} still running after {timeout:.0f} s")


def _xfer(mgr, peer_name, local, lkind, remote, rkind, what):
    """One WRITE (local [(addr, n, dev)] -> remote [(addr, n, dev)]), waited for."""
    import time

    h = mgr.agent.initialize_xfer("WRITE", mgr.agent.get_xfer_descs(local, lkind),
                                  mgr.agent.get_xfer_descs(remote, rkind), peer_name)
    if not h:
        raise RuntimeError(f"DSv4.1 device hand-off: NIXL refused the {what}")
    t0, st = time.time(), mgr.agent.transfer(h)
    while st != "DONE":
        if st == "ERR":
            raise RuntimeError(f"DSv4.1 device hand-off: NIXL {what} failed")
        if time.time() - t0 > 60:
            raise RuntimeError(f"DSv4.1 device hand-off: NIXL {what} still running after 60 s")
        st = mgr.agent.check_xfer_state(h)
    mgr.agent.release_xfer_handle(h)


_META = {}


def _meta_buf(mgr):
    """Prefill rank 0's host meta source (16 int64), registered as DRAM once per NIXL agent."""
    import numpy as np

    if "buf" not in _META:
        raw = np.zeros(4096 // 8 * 2, np.int64)
        off = (-raw.ctypes.data) % 4096 // 8
        _META["raw"], _META["buf"] = raw, raw[off:off + 16]
    if _META.get("agent") is not mgr.agent:
        _META["reg"] = mgr.agent.register_memory([(int(_META["buf"].ctypes.data), 4096, 0, "")], "DRAM")
        _META["agent"] = mgr.agent
    return _META["buf"]


def push_room(mgr, peer_name, fr: dict, room, entry, slot: int, host0):
    """This prefill rank's part of ``room``'s hand-off to decode peer ``fr``: the cache write posted (its handle, not
    waited for), the host record (carry, then meta) written synchronously. Returns (bytes, handle or None).
    entry = prefill_host.PREFILL_DEVICE[room] = (key, P, rows_from[, first_token]). host0 = (decode rank 0's
    frame, its NIXL name) for the host record (dstage record ``slot``: carry_r2, then meta), written by prefill rank 0
    when ``fr`` is decode rank 0."""
    from dsv41serve import prefill_host
    from dsv41serve import stage as ST

    key, P, rows_from = entry[:3]
    first_token = int(entry[3]) if len(entry) > 3 else 0
    reg = prefill_host.ENGINE.handoff_regions(key)
    rank = int(mgr.kv_args.engine_rank)
    dev = int(mgr.kv_args.gpu_id)
    nb, handle = 0, None
    if int(fr["slot"]) == slot:  # one of the slot's 4 replicas
        regions = {n: (i, [addr(t) for t in ts], first, rows) for n, (i, ts, first, rows) in reg.items()
                   if n in ("comp_r1", "idxk_r1", "comp_r2", "idxk_r2")}
        sp = big_spans(regions, {n: int(fr[n]) for n in RESIDENT}, int(fr["ctx"]))
        if rank == 0:
            small = {n: addr(reg[n][1][0]) for n in ("win", "dspark_win")}
            sp += small_spans(small, {n: int(fr[n]) for n in RESIDENT}, {}, int(P))
        sp = merge(sp)
        if sp:
            handle = _post(mgr, peer_name, [(x.src, x.nbytes, dev) for x in sp], "VRAM",
                           [(x.dst, x.nbytes, int(fr["dev"])) for x in sp], "VRAM", f"cache write of room {room}")
            nb += sum(x.nbytes for x in sp)
    if rank == 0 and int(fr["rank"]) == 0:  # the host record (decode rank 0 registered the dstage file)
        lay, rec = ST.layout()
        base = int(fr["base"]) + slot * int(fr["rec"])
        c = reg["carry_r2"][1][0]
        _xfer(mgr, peer_name, [(addr(c), int(c.numel() * c.element_size()), dev)], "VRAM",
              [(base + lay["carry_r2"][0], int(c.numel() * c.element_size()), 0)], "DRAM", f"carry of room {room}")
        m = _meta_buf(mgr)
        M = ST.META
        m[:] = 0
        _META["seq"] = _META.get("seq", 0) + 1
        m[M["MAGIC"]], m[M["ROOM"]], m[M["P"]], m[M["ROWS_FROM"]] = ST.MAGIC, int(room), int(P), int(rows_from)
        m[M["FIRST_TOKEN"]] = first_token
        m[M["SEQ"]] = m[M["SEQ_END"]] = _META["seq"]
        _xfer(mgr, peer_name, [(int(m.ctypes.data), 128, 0)], "DRAM", [(base + lay["meta"][0], 128, 0)], "DRAM",
              f"meta of room {room}")
        nb += int(c.numel() * c.element_size()) + 128
    return nb, handle


def prefill_register(mgr):
    """Register this prefill rank's hand-off slot buffers (eng.handoff_buffers()) as VRAM, once."""
    if getattr(mgr, "_dsv41_vram_reg", None) is not None:
        return
    from dsv41serve import prefill_host

    dev = check_dev(mgr)
    regs = [tensor_reg(t, dev) for _, _, _, t in prefill_host.ENGINE.handoff_buffers()]
    mgr._dsv41_vram_reg = mgr.agent.register_memory(regs, "VRAM")

# Open before the first device run: the NIXL VRAM device id of a Neuron tensor (kv_args.gpu_id assumed), checked by a
# 1-rank probe on a scheduled NeuronCore.
