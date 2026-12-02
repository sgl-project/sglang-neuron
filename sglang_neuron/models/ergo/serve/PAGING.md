# Ergo: paged KV in the kernels

The Ergo kernels read and write SGLang's KV pages directly: SGLang's page id addresses the same block on every rank, so
a radix hit shares pages by reference, a P/D handoff moves pages by identity, and HiCache backs whole pages up to the
host. This note describes the layout and how each kernel and host component uses it.

## Page = one 16384-token chunk

SGLang's page is 16384 tokens (`launch.kv_page_size`). Page k of a request (positions `[16384 k, 16384 (k + 1))`) is,
on every rank (d, j), exactly one 1024-row block: positions `16384 k + 1024 d + (0..1023)` of KV head j. So SGLang page
id P is block P of every rank's stores, with no per-device allocator and no waste.

Per rank r = 8 d + j (device d, KV head j), bf16:

| Cache | Shape | Indexed by |
|---|---|---|
| global stores `kst` / `vst` | `[16, NPAGE, 1024, 128]` | SGLang page id; position p sits on device `(p // 1024) % 16`, row `p % 1024` of page `ptab[p // 16384]` |
| tails `tails` (prefill roles) | `[48, NPAGE, 2, 512, 128]` | SGLang page id: device d's entry of page P holds the K / V of the last 512 positions of its block of that chunk |
| local rings `kr` / `vr` | `[48, RPD, 1024, 128]` | request row: slot g's ring is on device g % 16, ring slot g // 16, index `p % 1024` |

- NPAGE = the allocator's pages + 1. Page 0 is SGLang's reserved padding page: the write sink (non-owner devices and
  padding rows of a decode step write there) and the pad entry of every page table. It is never read unmasked and
  never handed out.
- A request's page table is `ptab[k] = req_to_token[row, 16384 k] // 16384`, static width (MAXC = the context's
  chunks, or the largest prior tier if wider), padded with page 0.
- Pages of 1024 tokens were rejected: page k's block would sit on device k % 16 only, so either every rank holds every
  page id (16x memory) or the allocator becomes device-classed. The prefill only starts on the 16384 grid anyway; the
  cost of 16384 is allocation granularity, which the pool's NSLOT x context sizing already pays. Sub-page reuse comes
  from partial-page entries and the resume program instead ([the Ergo recipe](../../../../docs/model-recipes/ergo.md)).

## Local layers: per-request rings and page-attached tails

Paging every local layer's K / V would cost 24 MiB a page a rank, 3x the global stores, for a window of 511, and a
window spans two 1024-blocks on two devices, which would break the request-parallel decode attention (ring on device
g % 16, no collective). So:

- **Decode rings stay per request row.** They are never cached: the prompt's last prefill chunk always runs (a radix
  match stops at least one token short), and the ring export rebuilds the whole ring from that chunk's block and halo.
- **The prefill tails are attached to the pages.** The only thing a chunk inherits from the one before, beyond the
  global pages, is the halo: device 0 reads device 15's last 512 local K / V of the previous chunk. Chunk c writes
  every device's tail into the entry of page `ptab[c]` and reads the previous chunk's from `ptab[c - 1]`. A page thus
  carries its own checkpoint, and a radix hit resumes from a shared page with no state pool or copy. Every device's
  entry is written, so a page also holds a checkpoint at every 1024-token boundary, which the resume program uses to
  start inside a page.
- A PD decode holds no tails pool: its step never reads it and the handoff does not send it.

## Kernels

New run-time inputs are the page tables (`ptab`: prefill `[MAXC, 1]`, decode `[R x MAXC, 1]`) and a static `NS`
(context rows a device = MAXC x 1024). `rinfo` keeps (d, j, c, g, L, L0, o, src): g stays the request row for the ring.

- **Prefill** (`kernels/layer.py`, `serve=True`): the chunk's store rows go to block `(layer) NPAGE + ptab[c]` of the
  `[16 NPAGE, 1024, 128]` view, the page read with one dynamic DMA. The prior chunks are staged as one run of 1024 rows
  a chunk at their pages; entries past the current chunk read page 0 and are skipped by the run-time chunk loop. The
  ring export is by request row.
- **Decode** (`decode/attn.py`): a new token's store row is `kdst = ptab[i, p // 16384] 1024 + p % 1024` on the owner
  device, `p % 1024` of page 0 elsewhere and for padding rows (computed on the host). The short path (NS <= 2048 rows a
  device) reads one 1024-row page per DMA into slices of one SBUF tile; the long path loops over page-table entries,
  reading each page id with a dynamic read and the K / V blocks at that id.
- **Rules followed** (all hardware constraints): pools are reshaped inside the NKI trace and returned as given (else
  the compiler copies the pool); the dynamic index is in blocks, never bytes, so no offset passes 4 GiB or loses fp32
  exactness; an `after` data edge orders a write after the pool's reads; masked rows must be finite (page 0 only ever
  receives real K / V rows and starts zeroed).

## Host side

- `serve/layout.py`: `CacheGeometry` in pages, `store_row`, the page tables (`prefill_page_table`,
  `decode_page_tables`) and the decode step metadata from them.
- `serve/pools.py`: the model caches and SGLang's accounting pool of the same page ids, the allocator check, the NIXL
  regions.
- `serve/runtime.py`: the page tables from each request's `req_to_token` row, uploaded with the other step inputs.
- `serve/hicache.py`: the host pool over a page's 80 regions (`kst`, `vst`, `tails` per layer).
- `pd/placement.py`: store pages by SGLang page id, the ring across devices.

## Radix, HiCache, P/D

- **Radix**: `--radix-cache-backend neuron-chunk` (tree page = allocator page = 16384). A hit gives `cached = 16384 k`
  and the request's row starts with the shared pages. Inserts stop at the prompt's last whole page
  (`chunk_keyed_tree.insert_cap`), so no page a decode wrote is ever shared; shared pages are read-only (a request
  writes only pages past its hit, or its own copy-on-write page).
- **HiCache**: whole pages, stores and tails, one 256 KiB DMA a layer region and page (`mem_cache/host_pool`).
- **P/D**: store pages go by identity, prefill page P_p to decode page P_d on the same rank, one 256 KiB item a layer
  and page. The ring goes across ranks (it is keyed by the request row on each side). The tails never go.
