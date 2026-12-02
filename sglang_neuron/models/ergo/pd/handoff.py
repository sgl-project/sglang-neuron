# SPDX-License-Identifier: Apache-2.0
"""Ergo's PD KV handoff over NIXL: a 128-rank prefill node writes each request's prompt KV into a 128-rank decode
node's model-owned caches, rank geometry identical on both (pd/placement says what moves where).

The Ergo KV is not in SGLang's buffers on either node but in the model's own caches (serve/pools: the global stores,
paged by SGLang's page id, and the local rings of each request row, slot = request row - 1 on each node). Both pools
register those caches as their PD regions, in one entry order (``placement.entry_layer_ids``), and publish the
``ERGO_KV_LAYOUT`` with their geometry and rank; the hooks below place every byte themselves, the GLM-5.2 handoff's
arrangement (models/glm52/pd/handoff).

Decode side (``DECODE_HOOKS``):

* ``DecodePreallocQueue._transfer_page_indices``: a request's destination is ``placement.destination_pages`` of its
  slot and its SGLang pages past the decode's own prefix (the slot, each page id, the last page marked), the same list
  on every decode rank. With the decode's radix cache (``--disaggregation-decode-enable-radix-cache``, the chunk-keyed
  tree) the prefix is the whole pages the decode already holds from an earlier request (``decode_prefix_len``, which
  upstream sends the prefill so that it sends only the pages past it); the decode's tree never matches the page of the
  prompt's last token (``decode_tail_tokens``), so every request takes at least its last page, which carries the
  ring.
* ``CommonKVManager._resolve_rank_mapping``: decode rank (d, j) registers with the 16 prefill ranks (d', j) of its
  head (``placement.prefill_sources``): (d, j) sends its store rows, and the ring of a request comes from the prefill
  device that held it, which is any device. Each prefill rank therefore serves the 16 decode ranks of its head
  (``required_dst_info_num``), and the decode rank waits for all 16 (``required_prefill_response_num``).
* ``NixlKVManager.build_receiver_registration_message``: the decode rank's rank and geometry, in a trailing frame
  (``placement.ErgoFrame``) that upstream's parser does not read.

Prefill side (``PREFILL_HOOKS``):

* ``KVArgsRegisterInfo.from_zmq`` reads the frame onto the peer.
* ``NixlKVManager._add_remote_peer`` (outermost): a peer that is not an Ergo decode rank this prefill rank can serve is
  refused before anything registers it (``check_peer``; sglang_patches/nixl_peer_refusal keeps the bootstrap thread
  serving).
* ``NixlKVManager.send_kvcache``: one WRITE of ``placement.send_runs`` to the peer, built from both sides' registered
  entry addresses (NIXL's unprepared path, upstream's ``_send_kvcache_generic`` without the prepared lists, which hold
  one item count for every entry, and the stores and rings differ): the store rows of this send's pages to the same
  rank, the ring with the last page from the ring's prefill rank to the ring's decode rank; to every other peer of the
  room, nothing (None, which the transfer worker skips). The pages (store rows) go page to page (SGLang's prefill
  pages to the decode's published ones, radix-cache pages of a prefill prefix hit included, pages the decode already
  holds left out); the prefill
  slot, for the ring of the send of the prompt's last page, comes from the prefill runtime's note of the room's
  request (``placement.PREFILL_PAGE_SLOTS``, ``ring_slot``; the note of that send's last page when the request has
  none).

Both sides: ``disaggregation.utils.get_pd_kv_layout`` names an Ergo pool's layout as an ``ErgoKvLayout``, the string
``ERGO_KV_LAYOUT`` carrying the pool's ``ErgoPdLayout`` to its KV manager, so SGLang's own layout check stops an Ergo
node at its first contact with a peer of another model.

The first token is upstream's: the prefill's last chunk returns it as the forward's output, the prefill puts it in the
room's metadata row (aux), sent to every destination with the last chunk, and the decode's first step reads it from
there. Completion, the status messages, quarantine and settle-then-ack are upstream's and the plugin's.

The hooks are registered by sglang_patches/kernel_kv_handoff, which pins their targets."""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from sglang_neuron.models.ergo.pd import checksum, early_send
from sglang_neuron.models.ergo.pd import placement as P
from sglang_neuron.models.ergo.serve.layout import DEVICES, WORLD, rank_coords, request_pages
from sglang_neuron.sglang_patches.pp_decode_stage_transfer import UPSTREAM_REGISTRATION_FRAMES

logger = logging.getLogger(__name__)


def published(mgr) -> Optional[P.ErgoPdLayout]:
    """The Ergo layout a KV manager took with its ``kv_layout``, None for a manager whose pool published none."""
    layout = getattr(mgr, "kv_layout", None)
    return layout.pd_layout if isinstance(layout, P.ErgoKvLayout) else None


def required(mgr, context: str) -> P.ErgoPdLayout:
    layout = published(mgr)
    if layout is None:
        raise RuntimeError(f"{context}: this Ergo server's KV pool published no Ergo layout (serve/pools binds the "
                           "caches and publishes it), so its KV has no place in the model's caches")
    return layout


# Both sides
def get_pd_kv_layout(original_fn, token_to_kv_pool, *args, **kwargs):
    """AROUND disaggregation.utils.get_pd_kv_layout: an Ergo pool names ``ERGO_KV_LAYOUT``, carrying its layout."""
    layout = getattr(token_to_kv_pool, P.LAYOUT_ATTR, None)
    if layout is not None:
        return P.ErgoKvLayout(layout)
    return original_fn(token_to_kv_pool, *args, **kwargs)


# The decode
def build_receiver_registration_message(original_fn, self, *args, **kwargs):
    """AROUND NixlKVManager.build_receiver_registration_message: the decode rank's frame trails upstream's frames."""
    layout = required(self, "the Ergo decode's registration with a prefill")
    frame = P.ErgoFrame(version=P.FRAME_VERSION, rank=layout.rank, nslot=layout.geo.nslot,
                        context=layout.geo.context)
    return list(original_fn(self, *args, **kwargs)) + [frame.to_bytes()]


def resolve_rank_mapping(original_fn, self, info, *args, **kwargs):
    """AROUND CommonKVManager._resolve_rank_mapping: decode rank (d, j) targets the 16 prefill ranks of head j."""
    layout = required(self, "the Ergo decode's first contact with a prefill")
    problems = []
    if info.attn_tp_size != WORLD or info.pp_size != 1 or info.attn_cp_size != 1:
        problems.append(f"the prefill runs attention TP {info.attn_tp_size}, PP {info.pp_size}, CP "
                        f"{info.attn_cp_size}; the Ergo handoff pairs two {WORLD}-rank TP servers of one geometry")
    if self.attn_tp_size != WORLD or self.pp_size != 1 or self.attn_cp_size != 1:
        problems.append(f"this decode runs attention TP {self.attn_tp_size}, PP {self.pp_size}, CP "
                        f"{self.attn_cp_size}")
    if self.is_mla_backend:
        problems.append("an MLA-kind decode pool (the Ergo pool is its MHA-kind accounting pool)")
    if problems:
        raise RuntimeError("the Ergo decode cannot take its KV from this prefill: " + "; ".join(problems))
    _, j = rank_coords(layout.rank)
    info.target_tp_rank = j  # it keys the receiver's bootstrap cache: the ranks of one head share their targets
    info.target_tp_ranks = P.prefill_sources(layout.rank)
    info.target_cp_ranks = [self.attn_cp_rank]
    info.target_pp_ranks = [0]
    info.required_dst_info_num = DEVICES
    info.required_prefill_response_num = DEVICES
    return None


def transfer_page_indices(original_fn, self, decode_req, kv_indices, page_size, *args, **kwargs):
    """AROUND DecodePreallocQueue._transfer_page_indices: an Ergo request's destination is its slot and its SGLang
    pages past the decode's prefix hit (``placement.destination_pages``), alike on every decode rank."""
    layout = published(self.kv_manager)
    if layout is None:
        # the fake backend's manager, which moves no KV and takes no layout; a NIXL manager without one was refused at
        # its first contact (resolve_rank_mapping)
        return original_fn(self, decode_req, kv_indices, page_size, *args, **kwargs)
    from sglang.srt.disaggregation.utils import pre_alloc_fill_len

    req = decode_req.req
    tokens = len(kv_indices)
    prefix = pre_alloc_fill_len(req) - tokens
    if prefix % P.PAGE or tokens <= 0:
        raise RuntimeError(f"request {req.rid}: the Ergo decode holds a prefix of {prefix} of its "
                           f"{pre_alloc_fill_len(req)} positions and takes {tokens}; its prefix is whole "
                           f"{P.PAGE}-token pages and it takes at least the prompt's last page (the chunk-keyed tree, "
                           "mem_cache.chunk_keyed_tree.set_decode_tail_tokens)")
    if int(page_size) != P.PAGE:
        raise RuntimeError(f"a {page_size}-token page: the Ergo decode publishes {P.PAGE}-token pages")
    slot = int(req.kv.req_pool_idx) - 1
    pages = request_pages(np.asarray(kv_indices).reshape(-1), tokens)
    if layout.rank == 0:
        # a greedy decode's rounding follows its slot (the ring's device) and batch row
        logger.info("[ergo] request %s takes decode slot %d (%d pages)", req.rid, slot, len(pages))
    if checksum.directory():
        checksum.note_destination(req.rid, slot, pages)
    return np.asarray(P.destination_pages(layout.geo, slot, pages), dtype=np.int32)


def commit_transfer_to_req(original_fn, self, decode_req, *args, **kwargs):
    """AROUND DecodeTransferQueue._commit_transfer_to_req (``SGLANG_NEURON_ERGO_PD_CHECKSUM`` only): the request's
    transfer is done and no step has run on it; checksum what landed (pd/checksum)."""
    req = decode_req.req
    rank = checksum.bound_rank()
    if rank is not None:
        checksum.decode_committed(req.rid, req.bootstrap_room, rank)
    return original_fn(self, decode_req, *args, **kwargs)


# The prefill
def from_zmq(original_fn, cls, msg, *args, **kwargs):
    """AROUND KVArgsRegisterInfo.from_zmq: an Ergo decode rank's frame, None from any other decode."""
    info = original_fn(cls, msg, *args, **kwargs)
    frames = [bytes(f) for f in msg[UPSTREAM_REGISTRATION_FRAMES:] if bytes(f).startswith(P.FRAME_TAG)]
    info.dst_ergo_frame = frames[-1][len(P.FRAME_TAG):] if frames else None
    info.ergo_decode = None
    return info


def peer_problems(layout: P.ErgoPdLayout, engine_rank: int, kv_item_lens, kv_layer_ids, state_types, peer,
                  frame: Optional[P.ErgoFrame]) -> list:
    """Every reason prefill rank ``layout.rank`` cannot send to decode ``peer`` (a KVArgsRegisterInfo) of frame
    ``frame`` (pure: the CPU tests call it)."""
    if frame is None:
        return ["its registration has no Ergo frame, so it is not an Ergo decode (pair the Ergo decode)"]
    problems = []
    _, j = rank_coords(layout.rank)
    if frame.rank != int(peer.decode_tp_rank):
        problems.append(f"its frame says rank {frame.rank}, its NIXL rank is {peer.decode_tp_rank}")
    elif rank_coords(frame.rank)[1] != j:
        problems.append(f"it is rank {frame.rank} of head {rank_coords(frame.rank)[1]}; this prefill rank sends head "
                        f"{j}'s KV only")
    if int(peer.decode_tp_size) != WORLD:
        problems.append(f"its server runs {peer.decode_tp_size} TP ranks, not the Ergo geometry's {WORLD}")
    if int(engine_rank) != layout.rank:
        problems.append(f"this prefill rank's NIXL rank is {engine_rank} and its model rank {layout.rank}")
    ids = P.entry_layer_ids()
    for side, items, layer_ids in (("this prefill", kv_item_lens, kv_layer_ids),
                                   ("its", peer.dst_kv_item_lens, peer.dst_kv_layer_ids)):
        if [int(i) for i in items] != [P.BLOCK_BYTES] * P.ENTRIES or (layer_ids and list(layer_ids) != ids):
            problems.append(f"{side} registration is {len(items)} entries of layers {list(layer_ids)[:4]}.., not the "
                            f"Ergo caches' {P.ENTRIES} entries of {P.BLOCK_BYTES}-byte blocks")
    if state_types or peer.dst_state_data_ptrs:
        problems.append("state components: the Ergo KV is the model's caches alone")
    try:
        frame.geo
    except ValueError as error:
        problems.append(f"its caches: {error}")
    return problems


def check_peer(mgr, layout: P.ErgoPdLayout, peer) -> P.ErgoFrame:
    """The frame of an Ergo decode rank this prefill rank can send to, or a raise naming every reason it cannot."""
    frame, problems = None, []
    if peer.dst_ergo_frame is not None:
        try:
            frame = P.ErgoFrame.parse(peer.dst_ergo_frame)
        except ValueError as error:
            problems.append(str(error))
    if not problems:
        kv_args = mgr.kv_args
        problems = peer_problems(layout, kv_args.engine_rank, kv_args.kv_item_lens,
                                 list(getattr(kv_args, "kv_layer_ids", None) or []),
                                 list(getattr(kv_args, "state_types", None) or []), peer, frame)
    if problems:
        raise RuntimeError(f"PD KV handoff to Ergo decode peer {peer.agent_name}: " + "; ".join(problems))
    return frame


def add_remote_peer(original_fn, self, decode_kv_args, *args, **kwargs):
    """AROUND NixlKVManager._add_remote_peer, outermost: an Ergo prefill rank registers only an Ergo decode rank it can
    send to."""
    layout = required(self, f"PD KV handoff to Ergo decode peer {decode_kv_args.agent_name}")
    decode_kv_args.ergo_decode = check_peer(self, layout, decode_kv_args)
    return original_fn(self, decode_kv_args, *args, **kwargs)


def ring_slot(room, last_page) -> int:
    """The prefill slot of the ring a send of the prompt's last page carries: its request's slot (the room's request,
    as the runtime noted it), else its last page's note (``placement.PrefillPageSlots``: a deduplicated last page is
    noted under another request's slot)."""
    rid = early_send.rid_of(room) if room is not None else None
    slot = P.PREFILL_PAGE_SLOTS.slot_of_request(rid) if rid is not None else None
    return P.PREFILL_PAGE_SLOTS.slot_of_page(last_page) if slot is None else slot


def send_kvcache(original_fn, self, peer_name, prefill_kv_indices, dst_kv_ptrs, dst_kv_indices, *args, **kwargs):
    """AROUND NixlKVManager.send_kvcache: this rank's share of a send to one peer (``placement.send_runs``) as one
    WRITE, or None when the peer takes nothing of it."""
    peer = self.decode_kv_args_table.get(peer_name)
    frame = getattr(peer, "ergo_decode", None)
    if frame is None:
        raise RuntimeError(f"PD KV handoff to decode peer {peer_name}: this Ergo prefill registered no Ergo decode "
                           "rank of that name")
    layout = required(self, f"PD KV handoff to Ergo decode peer {peer_name}")
    pages = np.asarray(prefill_kv_indices).reshape(-1)
    destination = np.asarray(dst_kv_indices).reshape(-1)
    # the ring's slot, on the send of the prompt's last page only: its last page is the request's own last chunk's
    # (its other pages may be radix-cache pages another request computed)
    last = len(pages) > 0 and P.needs_slot(destination)
    room = early_send.room_of(self, peer_name, destination) if len(destination) else None
    slot = ring_slot(room, pages[-1]) if last else None
    if room is not None and last:
        early_send.mark(room, "send")
    if last and room is not None and early_send.active(room):
        # the prompt's last page and ring went (in part) while the forward ran (pd/early_send): the earlier pages of
        # this send, then what the early posts left of the last page and ring
        head_pages, head_dst, tail_pages, tail_dst = early_send.split_last_page(pages, destination)
        runs = P.send_runs(layout.rank, None, layout.geo, frame.rank, frame.geo, head_pages, head_dst) \
            if len(head_pages) else []
        runs += early_send.final_runs(self, room, peer_name, P.send_runs(layout.rank, slot, layout.geo, frame.rank,
                                                                         frame.geo, tail_pages, tail_dst))
    else:
        runs = P.send_runs(layout.rank, slot, layout.geo, frame.rank, frame.geo, pages, destination)
    if not runs:
        return None
    if room is not None and checksum.directory():
        checksum.note_sent(room, frame.rank, runs)
    handle = write_runs(self, peer, runs)
    if room is not None and last:
        early_send.mark(room, "posted", last=True)
    return handle


def pop_bootstrapped(original_fn, self, *args, **kwargs):
    """AROUND PrefillBootstrapQueue.pop_bootstrapped: note each popped request's room for the per-segment send
    (pd/early_send)."""
    reqs = original_fn(self, *args, **kwargs)
    if reqs:
        early_send.note_bootstrapped(self.kv_manager, reqs)
    return reqs


def conclude_transfer(original_fn, self, *args, bootstrap_room, status, **kwargs):
    """AROUND CommonKVManager.conclude_transfer on the prefill: a room that concluded logs its send timeline (rank 0)
    and forgets its early posts, and with ``SGLANG_NEURON_ERGO_PD_CHECKSUM`` a Success checksums what this rank sent
    (pd/checksum). The checksum reads the source bytes before upstream's conclusion publishes the Success: once the
    scheduler sees it, it releases the request's pages (prefill.process_disagg_prefill_inflight_queue), and a read after
    that could see the next owner's bytes (404 items of a cross-node prefill's last page, rewritten by the
    other request's lookahead while the read ran; the decode had the right bytes)."""
    from sglang.srt.disaggregation.base.conn import KVPoll

    layout = published(self)
    items = None
    if status == KVPoll.Success and layout is not None:
        items = checksum.prefill_source(bootstrap_room)
    concluded = original_fn(self, *args, bootstrap_room=bootstrap_room, status=status, **kwargs)
    if concluded is not None:
        if layout is not None and layout.rank in early_send.TIMING_RANKS:
            early_send.mark(bootstrap_room, "concluded")
            line = early_send.timing_line(bootstrap_room)
            if line:
                logger.info("[ergo] send timeline room %s rank %d: %s", bootstrap_room, layout.rank, line)
        if items is not None:
            checksum.prefill_concluded(bootstrap_room, layout.rank, items)
        else:
            checksum.prefill_dropped(bootstrap_room)
        early_send.dropped(bootstrap_room)
    return concluded


def _device_id(mem_kind: str, gpu_id: int) -> int:
    return 0 if mem_kind == "DRAM" else int(gpu_id)


def write_runs(mgr, peer, runs) -> object:
    """One NIXL WRITE of ``runs`` (placement.Run) from this rank's registered entries to the peer's, posted
    (upstream's unprepared send, ``_send_kvcache_generic``)."""
    src_kind = getattr(mgr, "src_mem_kind", None) or "VRAM"
    dst_kind = getattr(peer, "dst_homogeneous_mem_kind", None) or "VRAM"
    src_ptrs, dst_ptrs = mgr.kv_args.kv_data_ptrs, peer.dst_kv_ptrs
    src_dev, dst_dev = _device_id(src_kind, mgr.kv_args.gpu_id), _device_id(dst_kind, peer.gpu_id)
    src = np.array([(int(src_ptrs[r.entry]) + r.src, r.nbytes, src_dev) for r in runs], dtype=np.uint64)
    dst = np.array([(int(dst_ptrs[r.entry]) + r.dst, r.nbytes, dst_dev) for r in runs], dtype=np.uint64)
    handle = mgr.agent.initialize_xfer("WRITE", mgr.agent.get_xfer_descs(src, src_kind),
                                       mgr.agent.get_xfer_descs(dst, dst_kind), peer.agent_name)
    if not handle:
        raise Exception("KVSender failed to create the Ergo transfer")
    mgr._post_xfer(handle, "KVSender failed to post the Ergo transfer")
    return handle


def optional_decode_hooks() -> dict:
    """The decode's hooks on kernel_kv_handoff.OPTIONAL_DECODE_TARGETS this launch takes: the checksum's commit
    point, with ``SGLANG_NEURON_ERGO_PD_CHECKSUM`` only."""
    return {"DecodeTransferQueue._commit_transfer_to_req": commit_transfer_to_req} if checksum.directory() else {}


def optional_prefill_hooks() -> dict:
    """The prefill's hooks on kernel_kv_handoff.OPTIONAL_PREFILL_TARGETS this launch takes: the per-segment send's
    rooms and both features' end of a room."""
    hooks = {"CommonKVManager.conclude_transfer": conclude_transfer}
    if early_send.enabled():
        hooks["PrefillBootstrapQueue.pop_bootstrapped"] = pop_bootstrapped
    return hooks


#: The decode side's AROUND hooks by target (sglang_patches.kernel_kv_handoff registers them).
DECODE_HOOKS = {
    "get_pd_kv_layout": get_pd_kv_layout,
    "NixlKVManager.build_receiver_registration_message": build_receiver_registration_message,
    "CommonKVManager._resolve_rank_mapping": resolve_rank_mapping,
    "DecodePreallocQueue._transfer_page_indices": transfer_page_indices,
}
#: The prefill side's, after every other hook on its peer registration and send.
PREFILL_HOOKS = {
    "get_pd_kv_layout": get_pd_kv_layout,
    "KVArgsRegisterInfo.from_zmq": from_zmq,
    "NixlKVManager._add_remote_peer": add_remote_peer,
    "NixlKVManager.send_kvcache": send_kvcache,
}
