# SPDX-License-Identifier: Apache-2.0
"""PD KV transfer over Mooncake's EFA transport (``--disaggregation-transfer-backend mooncake``).

SGLang's ``MooncakeKVManager`` registers the buffers the KV pools publish (``get_contiguous_buf_infos``: Neuron HBM
device addresses, ``backend.device_io.device_address``) with Mooncake's ``TransferEngine``. Mooncake's EFA transport
(mooncake-transfer-engine-non-cuda 0.3.14 or later) recognizes Neuron HBM by its ``/dev/neuron<N>`` mapping and
registers it with libfabric as ``FI_HMEM_NEURON``, so the prefill writes each page straight from its HBM into the
decode's HBM, as NIXL's LIBFABRIC backend does. The rank runtime maps HBM for that already (``NEURON_RT_MAP_HBM=1``,
``model_executor.runtime_init``), and the image's ``LD_LIBRARY_PATH`` puts the Neuron SDK's and EFA's libraries first,
which libfabric needs to load its Neuron HMEM support.

The plugin's other PD patches are written against ``NixlKVManager`` (the head-major slice transfer, DCP, PP, the
token context-parallel scatter, the kernel-cache hand-offs and the recurrent-state components). None of them applies
to ``MooncakeKVManager``, so a Mooncake launch is served only where upstream's own transfer is correct for the Neuron
pools: a model of ``SERVED_PACKAGES`` without PP, attention CP or a declared decode layout, and a prefill and a
decode of the same attention TP; under DCP, peers of one DCP size of a model of ``DCP_SERVED_PACKAGES``
(``refuse_other_dcp``: upstream's page-for-page transfer), or a DCP decode from a prefill without DCP (below). The
attention TP is checked per peer (``refuse_head_slice``), since a prefill learns its decode's attention TP only when
the decode registers.

A DCP decode of an MHA pool is served the way sglang_patches.dcp_page_transfer serves it over NIXL, from a prefill
without DCP: the decode announces its pool's DCP run in a trailing registration frame (``decode_registration``), the
prefill reads it (``register_info_from_zmq``), refuses a decode it cannot send whole pages to (``publish_peer``:
the room fails with the reason, as upstream's state-layout rejection does), and sends each request page whole to the
DCP rank that keeps it (``send_kvcache_dcp``, dcp_page_transfer.build_dcp_page_transfer_plan). The window state of a
hybrid SWA pool goes as upstream's SWA state component, in the window pool's blocks (sglang_patches.dcp_window_pool).
dcp_page_transfer's decode- and prefill-side hooks on SGLang's common classes run under both backends.

Each buffer region is registered alone and retried (``register_buffers``): with every rank registering on every EFA
device at once, fi_mr_reg intermittently fails a small host buffer with ENOMEM, and upstream's batch registration only
logs that at debug level, leaving the rank to fail every transfer that touches it."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

BACKEND = "mooncake"
# Mooncake's transport (SGLang's MOONCAKE_PROTOCOL, default "rdma"): EFA is the only one that moves Neuron HBM. TCP
# would copy from the device addresses on the host, and Trainium hosts have no other RDMA NIC.
PROTOCOL = "efa"
# The model packages whose PD pools upstream's Mooncake transfer moves as they are: one MHA pool of head-major pages,
# K entries then V entries per layer, paired positionally between peers of the same attention TP
SERVED_PACKAGES = (
    "sglang_neuron.models.qwen3",
    "sglang_neuron.models.qwen3_moe",
    "sglang_neuron.models.glm4",
    "sglang_neuron.models.hy_v3",
    # the hybrid SWA pool's two MHA pools (full and window), the window state as upstream's SWA state component, and
    # the MTP layers' KV as SGLang's draft entries (SGLANG_NEURON_MIMO_PD_MTP_KV on the prefill)
    "sglang_neuron.models.mimo_v2",
)
# The model packages served under --dcp-size between a prefill and a decode of the same DCP size and attention TP:
# rank r's pool holds the same DCP share of every request on both sides (memory_pool dcp_interleave), so upstream's
# page-for-page transfer (requires_dcp_relayout False) moves it as it is, the page side buffers (Hy3's sparse
# summaries, memory_pool.PAGE_SIDE_BUFFERS) and the MTP layer's KV with it. Other DCP pairings (a prefill without DCP,
# or of another DCP size: the page and stripe hand-offs of sglang_patches/dcp_page_transfer) are NIXL's.
DCP_SERVED_PACKAGES = ("sglang_neuron.models.hy_v3",)
# libfabric loads its Neuron HMEM support from the Neuron SDK's libraries
NEURON_LIB_DIR = "/opt/aws/neuron/lib"

_SEND_SLICE = "MooncakeKVManager.send_kvcache_slice"
_CONN = "sglang.srt.disaggregation.mooncake.conn"
# (module, qualified name): md5 of the source the guard wraps
_TARGETS_MD5 = {
    (_CONN, _SEND_SLICE): "91f19f7de0490210cf66bad09a2d0102",
    # where the transfer worker picks the slice path and fails the room on a nonzero return
    (_CONN, "MooncakeKVManager.transfer_worker"): "0b7a713e13d1037299f1ba9443cd506f",
    # replaced by register_buffers: the regions it registers (_registerable_regions) in one batch_register
    (_CONN, "MooncakeKVManager.register_buffer_to_engine"): "d2ddd3884248852b1620eb287f703718",
}
# the DCP page transfer's targets: the decode's registration message (21 frames, read by index, so a trailing frame
# is past what KVArgsRegisterInfo.from_zmq reads), its parse, the prefill's peer registration (returns the rejection
# reason, kept in state_layout_rejections, which fails the session's rooms) and the DCP send the transfer worker calls
# for a peer requires_dcp_relayout marks (with the request's whole decode page list, its chunk's start and prefix)
_DCP_TARGETS_MD5 = {
    (_CONN, "MooncakeKVManager.build_receiver_registration_message"): "e6ba4712a1129d1293001101c598aada",
    (_CONN, "KVArgsRegisterInfo.from_zmq"): "fb312425d7b78a6ba28a3353e5515aa3",
    (_CONN, "MooncakeKVManager._publish_peer_registration"): "7c732b51f7df63bb42eb2bbb787947e4",
    (_CONN, "MooncakeKVManager.send_kvcache_dcp"): "aaff8e95cc88b44aabaf5914564595f2",
    (_CONN, "MooncakeKVManager.send_kvcache"): "3b4215b2f4ecc77eade50b4da0023e0e",
}


def launch_problems(server_args, policy, spec, environ=os.environ) -> list:
    """Every reason a Mooncake prefill or decode launch is not served, in the launching process."""
    problems = []
    package = getattr(spec, "package", "") if spec is not None else ""
    if package not in SERVED_PACKAGES:
        problems.append(f"the model ({package or 'unknown'}) moves its KV with NIXL only; Mooncake serves "
                        + ", ".join(p.rsplit(".", 1)[-1] for p in SERVED_PACKAGES))
    if policy.pp_size > 1:
        problems.append(f"--pp-size {policy.pp_size}: a pipelined server's stage transfers are NIXL's")
    if policy.dcp_size > 1 and package not in DCP_SERVED_PACKAGES and policy.role != "decode":
        problems.append(f"--dcp-size {policy.dcp_size} on a prefill: the DCP page transfer of this model is NIXL's (a "
                        "DCP decode is served, its prefill without DCP sending it whole pages)")
    if int(getattr(server_args, "attn_cp_size", 1) or 1) > 1:
        problems.append(f"--attn-cp-size {server_args.attn_cp_size}: the context-parallel KV scatter is NIXL's")
    if policy.decode_layout:
        problems.append(f"the declared decode layout {policy.decode_layout} hands its KV off over NIXL")
    if policy.giga_decode:
        problems.append("the giga-kernel decode keeps its KV in its kernel's caches, handed off over NIXL")
    if spec is not None and (spec.kv_handoff or spec.megakernel is not None):
        problems.append("the model's decode keeps its KV in its kernel's caches, handed off over NIXL")
    if environ.get("SGLANG_DISAGG_STAGING_BUFFER", "").strip().lower() in ("1", "true"):
        problems.append("SGLANG_DISAGG_STAGING_BUFFER: the staging buffer is a CUDA buffer; launch without it")
    protocol = environ.get("MOONCAKE_PROTOCOL")
    if protocol is not None and protocol.strip() != PROTOCOL:
        problems.append(f"MOONCAKE_PROTOCOL={protocol}: Neuron HBM moves over Mooncake's EFA transport only "
                        f"(MOONCAKE_PROTOCOL={PROTOCOL})")
    if environ.get("MC_FORCE_TCP") == "1":
        problems.append("MC_FORCE_TCP=1: Mooncake's TCP transport cannot read Neuron HBM")
    if NEURON_LIB_DIR not in environ.get("LD_LIBRARY_PATH", "").split(":"):
        problems.append(f"LD_LIBRARY_PATH has no {NEURON_LIB_DIR}: libfabric then refuses to register Neuron HBM "
                        "(fi_mr_regattr -> ENOSYS)")
    try:
        import mooncake.engine  # noqa: F401
    except ImportError:
        problems.append("mooncake is not installed: pip install mooncake-transfer-engine-non-cuda>=0.3.14")
    return problems


def apply_launch_settings(server_args, set_launch_setting) -> None:
    """Refuse a Mooncake launch that is not served, then fix the transport every scheduler's engine starts with."""
    from sglang_neuron import serving_policy
    from sglang_neuron.models import catalog

    problems = launch_problems(server_args, serving_policy.current(), catalog.served_spec())
    if problems:
        raise ValueError("--disaggregation-transfer-backend mooncake: " + "; ".join(problems))
    set_launch_setting("MOONCAKE_PROTOCOL", PROTOCOL, "Neuron HBM moves over Mooncake's EFA transport only")


def refuse_head_slice(original_fn, self, mooncake_session_id, prefill_kv_indices, dst_kv_ptrs, dst_kv_indices,
                      dst_tp_rank, dst_attn_tp_size, dst_kv_item_len, executor, dst_layer_ids=None):
    """AROUND MooncakeKVManager.send_kvcache_slice: refuse the transfer to a decode of another attention TP.

    Upstream's slice path cuts each page into token rows of head slices, as for token-major pages; a Neuron page is
    head-major (``[heads, page, dim]``), so the slices would land on the wrong bytes. A nonzero return fails the room,
    and the transfer worker marks the session failed."""
    logger.error("[neuron] Mooncake: prefill attention TP %s cannot send to decode attention TP %s (session %s): the "
                 "Neuron KV page is head-major and upstream's Mooncake head-slice transfer is token-major; launch the "
                 "decode at the prefill's attention TP, or use --disaggregation-transfer-backend nixl",
                 self.attn_tp_size, dst_attn_tp_size, mooncake_session_id)
    return 1


# The Neuron driver gives EFA 2 MiB pages for a registration only when it is at least 256 MiB
# (NEURON_P2P_HUGE_PAGE_SZ_USAGE_THRESHOLD) and its length, VA and PA are 2 MiB-aligned; anything else is mapped at
# 4 KiB pages. A Hy3 rank's pool is 242 buffers of tens of MiB each, so one registration per buffer put every byte of
# HBM on the NICs at 4 KiB pages: the NIC page tables and the kernel memory behind them filled (DEREG_MR -22 in dmesg,
# and a HiCache load-back's driver batch copy failing with -12 under load). One span per /dev/neuron mapping, 2 MiB
# aligned and at least 256 MiB, takes 2 MiB pages; every buffer lies inside its span, so every transfer address is
# registered.
_HUGE = 2 << 20
_HUGE_MIN = 256 << 20


def _neuron_vmas() -> list:
    out = []
    with open("/proc/self/maps") as f:
        for line in f:
            if "/dev/neuron" in line:
                a, b = (int(x, 16) for x in line.split()[0].split("-"))
                out.append((a, b))
    return sorted(out)


def coalesce_neuron_regions(regions: list) -> list:
    """(ptr, len) regions with the Neuron HBM ones replaced by one 2 MiB-aligned span per /dev/neuron mapping (host
    regions unchanged)."""
    vmas = _neuron_vmas()
    spans: dict = {}
    out = []
    for ptr, length in regions:
        vma = next((v for v in vmas if v[0] <= ptr and ptr + length <= v[1]), None)
        if vma is None:
            out.append((ptr, length))
            continue
        lo, hi = spans.get(vma, (ptr, ptr + length))
        spans[vma] = (min(lo, ptr), max(hi, ptr + length))
    for (va, vb), (lo, hi) in sorted(spans.items()):
        lo, hi = max(va, lo // _HUGE * _HUGE), min(vb, -(-hi // _HUGE) * _HUGE)
        if hi - lo < _HUGE_MIN:
            hi = min(vb, lo + _HUGE_MIN)
            lo = max(va, hi - _HUGE_MIN)
        out.append((lo, hi - lo))
    return out


def registerable_regions(original_fn, self, *args, **kwargs):
    """AROUND MooncakeKVManager._registerable_regions: the Neuron HBM regions as one span per /dev/neuron mapping, for
    both the registration and the deregistration (coalesce_neuron_regions)."""
    regions = original_fn(self, *args, **kwargs)
    coalesced = coalesce_neuron_regions(regions)
    if not getattr(self, "_neuron_coalesce_logged", False):
        self._neuron_coalesce_logged = True
        logger.info("[neuron] Mooncake: %d regions registered as %d (%.1f GiB of Neuron HBM in %d span(s))",
                    len(regions), len(coalesced),
                    sum(n for p, n in coalesced if (p, n) not in regions) / (1 << 30),
                    sum(1 for r in coalesced if r not in regions))
    return coalesced


def refuse_other_dcp(original_fn, self, dst_dcp_size, dst_dcp_rank, *args, **kwargs):
    """AROUND CommonKVManager.requires_dcp_relayout on a Mooncake server: a decode of this prefill's DCP size (a
    page-for-page transfer), or a DCP decode of an MHA pool from a prefill without DCP (whole pages, send_kvcache_dcp;
    publish_peer refuses a decode they cannot reach) is served; the other relayouts are NIXL's
    (sglang_patches/dcp_page_transfer)."""
    if int(dst_dcp_size) != int(self.dcp_size) and (int(self.dcp_size) != 1 or _mla(self)):
        raise RuntimeError(f"Mooncake moves the KV between peers of one DCP size, or from an MHA prefill without DCP "
                           f"to a DCP decode (prefill --dcp-size {self.dcp_size}, decode --dcp-size {dst_dcp_size}); "
                           "use --disaggregation-transfer-backend nixl for this pairing")
    return original_fn(self, dst_dcp_size, dst_dcp_rank, *args, **kwargs)


# The DCP page transfer
def _mla(mgr) -> bool:
    return bool(mgr.is_mla_backend or mgr.is_hybrid_mla_backend)


def decode_registration(original_fn, self, *args, **kwargs):
    """AROUND MooncakeKVManager.build_receiver_registration_message: the decode's DCP frame, trailing upstream's."""
    from sglang_neuron.sglang_patches import dcp_page_transfer

    msg = list(original_fn(self, *args, **kwargs))
    if int(getattr(self, "dcp_size", 1)) > 1:
        msg.append(dcp_page_transfer.DCP_INTERLEAVE_FRAME + dcp_page_transfer.decode_frame(self).encode())
    return msg


def register_info_from_zmq(original_fn, cls, msg, *args, **kwargs):
    """AROUND KVArgsRegisterInfo.from_zmq: the decode's DCP frame (a run of 1 without one)."""
    from sglang_neuron.sglang_patches import dcp_page_transfer

    return dcp_page_transfer.from_zmq(original_fn, cls, msg, *args, **kwargs)


def page_peer_problem(mgr, info):
    """Why this prefill cannot send the DCP decode ``info`` whole pages, or None. The decode's DCP run must be this
    prefill's page, both sides of one attention TP with the same page bytes in every KV entry, and of state only a
    hybrid SWA pool's window, to a decode that keeps a window pool (as dcp_page_transfer.check_page_peer over NIXL)."""
    from sglang.srt.disaggregation.base.conn import StateType

    if _mla(mgr):
        return "a DCP decode of an MLA pool takes upstream's token plan, which the Neuron MLA pool does not match"
    if int(mgr.dcp_size) > 1:
        return f"this prefill runs --dcp-size {mgr.dcp_size}: a DCP prefill's stripe transfer is NIXL's"
    page = int(mgr.kv_args.page_size)
    run = int(getattr(info, "dst_dcp_interleave", 1) or 1)
    if run != page:
        return (f"the decode's DCP run is {run} tokens, not this prefill's {page}-token page (a decode without the "
                "Neuron DCP pool)")
    if int(info.dst_attn_tp_size) != int(mgr.attn_tp_size):
        return (f"prefill attention TP {mgr.attn_tp_size}, decode {info.dst_attn_tp_size}: the head-major page "
                "slices are NIXL's")
    states = list(getattr(mgr.kv_args, "state_types", None) or [])
    if any(state != StateType.SWA for state in states):
        return f"the DCP page transfer sends no state but a hybrid SWA pool's window ({states})"
    if states and not list(info.dst_state_data_ptrs or []):
        return ("the decode registered no window pool: a DCP decode takes the window state only on the hybrid SWA "
                "pool, which keeps it whole on every rank (decode_context_parallel.full_layers_only)")
    src = [int(n) for n in mgr.kv_args.kv_item_lens]
    dst = [int(n) for n in (info.dst_kv_item_lens or [info.dst_kv_item_len] * len(src))]
    if src != dst:
        return f"page bytes differ: prefill {sorted(set(src))}, decode {sorted(set(dst))}"
    return None


def publish_peer(original_fn, self, mooncake_session_id, decode_kv_args, *args, **kwargs):
    """AROUND MooncakeKVManager._publish_peer_registration: a DCP decode this prefill cannot send whole pages to is
    rejected (page_peer_problem); its rooms fail with the reason."""
    mismatch = original_fn(self, mooncake_session_id, decode_kv_args, *args, **kwargs)
    if mismatch is not None or int(self.dcp_size) != 1 or int(decode_kv_args.dst_dcp_size) <= 1:
        return mismatch
    problem = page_peer_problem(self, decode_kv_args)
    if problem is None:
        return None
    problem = f"PD DCP page transfer to decode session {mooncake_session_id}: {problem}"
    with self.session_lock:
        self.state_layout_rejections[mooncake_session_id] = problem
    return problem


def send_kvcache_dcp(original_fn, self, mooncake_session_id, prefill_kv_indices, dst_kv_ptrs, dst_kv_indices, *args,
                     dst_dcp_size, dst_dcp_rank, src_page_offset, decode_prefix_len, executor, dst_layer_ids,
                     dst_kv_item_lens=None, dst_attn_tp_size=None, **kwargs):
    """AROUND MooncakeKVManager.send_kvcache_dcp: an MHA pool sends the chunk's request pages whole, page k to DCP rank
    k % D at its virtual page's entry of the decode's page list (dcp_page_transfer.build_dcp_page_transfer_plan), as
    the NIXL page transfer does; a rank that owes this peer nothing of the chunk sends nothing. A nonzero return fails
    the room."""
    if _mla(self):
        return original_fn(self, mooncake_session_id, prefill_kv_indices, dst_kv_ptrs, dst_kv_indices, *args,
                           dst_dcp_size=dst_dcp_size, dst_dcp_rank=dst_dcp_rank, src_page_offset=src_page_offset,
                           decode_prefix_len=decode_prefix_len, executor=executor, dst_layer_ids=dst_layer_ids,
                           dst_kv_item_lens=dst_kv_item_lens, dst_attn_tp_size=dst_attn_tp_size, **kwargs)
    import numpy as np

    from sglang_neuron.sglang_patches import dcp_page_transfer

    try:
        src, dst = dcp_page_transfer.build_dcp_page_transfer_plan(
            prefill_kv_indices, dst_kv_indices, dcp_size=int(dst_dcp_size), dcp_rank=int(dst_dcp_rank),
            src_page_offset=int(src_page_offset or 0), decode_prefix_len=int(decode_prefix_len or 0),
            physical_page_size=int(self.kv_args.page_size))
    except ValueError as exc:
        logger.error("[neuron] Mooncake DCP page transfer (session %s): %s", mooncake_session_id, exc)
        return 1
    if src.size == 0:
        return 0
    return self.send_kvcache(mooncake_session_id, src.astype(np.int32), dst_kv_ptrs, dst.astype(np.int32), executor,
                             dst_layer_ids=dst_layer_ids,
                             dst_kv_item_len=int(dst_kv_item_lens[0]) if dst_kv_item_lens else None,
                             dst_attn_tp_size=dst_attn_tp_size)


# EFA's fi_mr_reg intermittently fails a small host buffer (a 2 KiB MetadataBuffers tensor) with ENOMEM while every rank
# registers on every NIC at once; SGLang's batch_register logs that at debug level and serves on, and that rank then
# fails every state transfer ("Decode transfer failed"). Register region by region, retry a failed one, and refuse to
# serve with a region unregistered.
_REGISTER_ATTEMPTS = 6


def register_buffers(original_fn, self, *args, **kwargs):
    """AROUND MooncakeKVManager.register_buffer_to_engine, replacing it: each region registered alone, retried on
    failure; a region that stays unregistered is an error, not a rank that fails its transfers."""
    import random
    import time

    regions = self._registerable_regions()
    retried = 0
    for ptr, length in regions:
        for attempt in range(_REGISTER_ATTEMPTS):
            try:
                self.engine.register(ptr, length)
                break
            except RuntimeError:
                if attempt == _REGISTER_ATTEMPTS - 1:
                    raise RuntimeError(f"Mooncake could not register {length} bytes at {ptr:#x} in "
                                       f"{_REGISTER_ATTEMPTS} attempts (EFA fi_mr_reg; see the transfer engine log)")
                retried += 1
                try:
                    self.engine.deregister(ptr)
                except RuntimeError:
                    pass
                time.sleep(0.05 + random.random() * 0.2 * (attempt + 1))
    if retried:
        logger.warning("[neuron] Mooncake: %d of %d region registrations retried", retried, len(regions))


def register_hooks(registry, around) -> None:
    from sglang_neuron.sglang_patches import source_guard

    source_guard.check_targets(_TARGETS_MD5, __name__)
    registry.register(f"{_CONN}.{_SEND_SLICE}", refuse_head_slice, around)
    registry.register(f"{_CONN}.MooncakeKVManager._registerable_regions", registerable_regions, around)
    registry.register(f"{_CONN}.MooncakeKVManager.register_buffer_to_engine", register_buffers, around)
    registry.register("sglang.srt.disaggregation.common.conn.CommonKVManager.requires_dcp_relayout", refuse_other_dcp,
                      around)
    source_guard.check_targets(_DCP_TARGETS_MD5, __name__)
    registry.register(f"{_CONN}.MooncakeKVManager.build_receiver_registration_message", decode_registration, around)
    registry.register(f"{_CONN}.KVArgsRegisterInfo.from_zmq", register_info_from_zmq, around)
    registry.register(f"{_CONN}.MooncakeKVManager._publish_peer_registration", publish_peer, around)
    registry.register(f"{_CONN}.MooncakeKVManager.send_kvcache_dcp", send_kvcache_dcp, around)
