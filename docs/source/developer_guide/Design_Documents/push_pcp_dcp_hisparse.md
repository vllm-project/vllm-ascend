# Prefill PCP and DCP Push to Decode HiSparse

This document describes the implementation that lets a Prefill instance use
Prefill Context Parallelism (PCP), Decode Context Parallelism (DCP), and
AscendStore layerwise KV offload while pushing each ready layer to a Decode
instance running HiSparse.

The document follows the layerwise Push path selected by `MooncakeConnectorV2`
with `use_layerwise: true` and the MemFabric transport. Pull has a separately
defined implementation and configuration.

The baseline is the HiSparse refactor in PR #26137. Main KV and Indexer
writes already share the same page traversal in that version.

中文版见[Prefill PCP 和 DCP Push 到 Decode HiSparse 的设计](push_pcp_dcp_hisparse_zh.md)。

For deployment instructions, see
[Layerwise Push with PCP, DCP and Prefill KV offload](../../user_guide/feature_guide/hisparse.md#layerwise-push-with-pcp-dcp-and-prefill-kv-offload).
For the context parallel layouts, see
[Combining PCP and DCP](../../user_guide/feature_guide/context_parallel.md#combining-pcp-and-dcp).

## Goals and boundaries

The implementation must preserve the following behavior:

- Prefill restores and computes KV through the reusable buffers managed by
  AscendStore, then pushes each ready layer to Decode.
- Prefill PCP and DCP may both partition the KV. Each P/D worker pair transfers
  only the pages it owns.
- Decode stores main KV in the HiSparse Host Source and keeps the Indexer KV
  in its NPU cache.
- Partial first and last pages contain only the valid request tokens. DCP
  shards that do not own a boundary page must transfer their full interior
  pages.
- A reusable Prefill buffer stays alive until the remote writes using it have
  completed.
- Every cacheable attention DCP shard has an independent AscendStore cache
  entry and a consistent writer owner.

The supported combined layouts are `DCP = PCP` and `DCP = PCP × TP` on
Prefill. Prefill and Decode use equal TP sizes. Decode uses a single PP stage
and PCP/DCP sizes of one. Prefill runs eagerly. The KV block size, KV dtypes,
and Indexer dtype must match across the endpoints. HiSparse Push requires the
Prefill interleave to match the KV block size. HiSparse and
`additional_config.sparse_kv_offload_config.enabled` cannot be enabled together.

## Data path

The scheduler and workers establish the Push request and the Decode address
metadata before layer writes begin. Decode must start first so its HiSparse
Host Source and Indexer regions are registered and available to Prefill.

```mermaid
sequenceDiagram
    participant DS as Decode scheduler and worker
    participant PS as Prefill scheduler and worker
    participant AS as AscendStore layerwise pool
    participant MF as MemFabric Push
    participant HS as HiSparse Host Source and Indexer

    DS->>PS: Publish request and destination metadata
    PS->>AS: Restore prefix into reusable layer buffers
    PS->>AS: Compute and update a layer
    AS->>MF: Mark the layer ready
    MF->>MF: Select P and DCP-owned pages
    MF->>HS: Write main KV and Indexer KV
    MF-->>AS: Release buffer after writes complete
    MF-->>DS: Report request completion after required writes
```

On Prefill, `MooncakeConnectorV2` builds a Push request for each destination
worker and tracks progress for each layer. The base Push worker maps the
logical block range through the Prefill and Decode DCP layouts. The
HiSparse-specific worker converts the mapped blocks into byte ranges for the
Decode Host Source and Indexer regions.

Main MLA KV can be packed in one source region or split across multiple source
components. The Host Source is token-major, so each component is written to the
corresponding row and byte offset. Indexer keys and optional scale data are
written to the Decode Indexer cache. These address builders consume the same
mapped page list and therefore use the same partial-page ownership rules.

For a layerwise buffer shared with AscendStore, the Push worker records a
device event when the layer is ready and submits its writes. The combined
connector wires `wait_for_layer_reuse` into the buffer lifecycle. That hook
waits for outstanding writes before AscendStore places new data in the same
buffer. Request completion is reported after the destination's required layer
writes complete.

## Behavior before this change

### Push already had DCP block mapping

The generic Mooncake Push worker already knew how to map a global kernel-block
interval through the local and remote DCP sizes, ranks, and interleave values.
It filtered out blocks that the current P/D worker pair did not own and kept
global token progress so all destinations could complete the same request.
Empty DCP stripes also advanced progress and retained completion accounting.

The HiSparse Push worker had a stricter metadata guard. It rejected any
Prefill worker with `DCP > 1`, even when the generic block mapper could select
that worker's pages and Decode had the required single HiSparse destination.
This prevented the combined mode from starting.

### DCP filtering changes which pages need clipping

The HiSparse address builders receive compact arrays of mapped local and
remote block IDs, plus the global `start_token` and `end_token`. Before this
change, `_append_push_pages` applied both global offsets to every mapping.
Removing the Prefill DCP guard alone would therefore clip interior pages.

For example, take four tokens per page and the global request range `[1, 21)`.
With two DCP ranks and one-page interleave, rank 0 owns pages 0, 2, and 4.
Rank 1 owns pages 1, 3, and 5. The global head belongs to rank 0, while the
global tail belongs to rank 1. Page 1 on rank 1 and page 4 on rank 0 must
both be written in full. The valid row ranges on each rank are shown below.

| DCP rank | Global pages | First mapped page | Last mapped page |
| --- | --- | --- | --- |
| 0 | 0, 2, 4 | Page 0, `[1, 4)` | Page 4, `[0, 4)` |
| 1 | 1, 3, 5 | Page 1, `[0, 4)` | Page 5, `[0, 1)` |

### Stacked PCP and DCP could share AscendStore objects

MemCache assigned separate DCP keys only to a narrower TP=1 PCP/DCP layout.
For stacked PCP and DCP with TP greater than one, several context shards could
refer to the same GVA object. DCP shards commit independently, so a commit
could publish a key before every shard had saved its data. A later cache hit
could then observe an incomplete object or data written by a different shard.

The layerwise GVA save-leader selection also relied on finding a TP peer whose
rank matched the DCP rank. When a DCP shard had no matching peer among the TP
ranks, the fallback selected every TP replica as a writer. For example, with
`DCP = PCP` and more DCP shards than TP ranks, several TP replicas of a shard
could all write the same object.

The GVA allocation and layer offsets assumed standalone DCP shards shared one
object. Applying that offset to a DCP-specific object would place each shard's
payload away from the start of its own allocation.

## Design

### Prevalidate write plans at handshake and clip boundary blocks per DCP stripe

The generic Mooncake Push worker (`push_worker.py`) stays untouched: it
transfers whole blocks and does not need HiSparse-specific row-clipping fields
on `LayerTransferRequest`.

Instead, `_MemFabricPushWorker._get_remote_metadata` validates every HiSparse
Host Source and Indexer layer once per Decode instance during metadata
handshake and caches immutable write plans (`_PageWritePlan` and
`_ComponentMajorMLAWritePlan`) keyed by `(remote_rank, layer_name)` under the
remote metadata snapshot. Each plan captures the static geometry, target
regions, and an optional `_PushDcpStripe(dcp_size, dcp_rank, interleave_tokens)`
when `local_dcp_size > 1` (while Decode is enforced to have `DCP = 1`).

On the transfer hot path, `_build_attention_transfer_arrays` performs an O(1)
plan lookup and avoids repeating layout validation or region construction. For
each nonempty request with a `_PushDcpStripe`, `page_row_bounds(req, B)` checks
whether the current rank owns the first and last global stripes via integer
division:

- `owns_first = (start_token // interleave_tokens) % dcp_size == dcp_rank`
- `owns_last = ((end_token - 1) // interleave_tokens) % dcp_size == dcp_rank`

| Row bound | Rank owns the corresponding global boundary stripe | Otherwise |
| --- | --- | --- |
| Start of first mapped page | `start_token % B` | `0` |
| Exclusive stop of last mapped page | `(end_token - 1) % B + 1` | `B` |

`_append_push_pages` skips empty mappings and applies both bounds to the
same page for a one-page mapping. For longer mappings it handles the partial
first page, full pages, and partial last page. Token-fused MLA and Indexer
writes share `_PageWritePlan` and coalesce adjacent full pages. Component-major
MLA uses `_ComponentMajorMLAWritePlan` with the same row bounds to copy NoPE
and RoPE into each Decode Host Source row.

Because `local_interleave` is validated at handshake to be a positive multiple
of the kernel block size `B`, `(token // interleave_tokens) % dcp_size` is
algebraically identical to `((token // B) // (interleave_tokens // B)) % dcp_size`
in `map_push_blocks`. Keeping row-clipping ownership inside `hisparse_pd.py`
avoids leaking HiSparse details into generic Mooncake Push while moving static
geometry checks off the per-layer hot path.

### Allow Prefill DCP while preserving Decode constraints

The HiSparse Push metadata guard no longer rejects local Prefill DCP. It
continues to require Decode DCP, PP, and PCP sizes to be one, and it continues
to validate the transferred layer names. The generic Push mapper remains
responsible for selecting the Prefill DCP shard paired with each Decode
destination.

The restriction is specific to the Decode HiSparse layout. Decode owns a
single Host Source page sequence, while Prefill distributes each global page
across its DCP workers. The sender maps those pages into the single Decode
sequence before writing.

### Isolate each stacked DCP shard in AscendStore

When both PCP and DCP exceed one, the MemCache key builder now gives each DCP
shard its own key for cacheable KV groups. A context-layout namespace
distinguishes these objects from entries written with the earlier shared-key
layout. This avoids reusing entries whose shard contents may have overlapped.
Sharded recurrent-state groups retain their existing PCP shard keys.

Each stacked PCP/DCP GVA allocation now contains one shard payload beginning
at offset zero. The existing aligned shard-major allocation remains for
standalone DCP, where multiple DCP shards share one GVA object. That layout
still reserves one aligned region per DCP shard.

The save-leader rule now applies to both GVA and block-key layerwise backends.
When `DCP = PCP`, TP replicas of each DCP shard elect one writer using the
existing `put_step` grouping. When `DCP = PCP × TP`, each physical rank owns a
distinct shard and writes it. The rule prevents duplicate writes while
allowing every distinct shard to be saved.

Because the namespace changes the MemCache keys, the cache must be warmed
again after upgrading a combined PCP/DCP deployment with TP greater than one.

### Keep the reusable-buffer completion fence

The Push worker submits shared-layer writes at the layer save hook and tracks
their futures. `wait_for_layer_reuse` joins the writes associated with that
physical buffer before it can be overwritten. Empty DCP mappings retain their
event and completion future as well, so every destination follows the same
request-progress lifecycle.

This fence is required because the Prefill source address belongs to a reusable
buffer. A correct block mapping alone would not protect the source bytes from
being replaced while MemFabric is still reading them.

## Why this design

The changes repair each layer of the data path where the original assumptions
stopped holding:

- Removing the Prefill DCP guard enables the topology, while the generic
  mapper decides which pages each sender owns.
- Prevalidating HiSparse write plans at handshake moves static MLA, Indexer,
  and DCP interleave checks off the transfer hot path and fails fast on
  incompatible peers.
- Computing boundary-stripe ownership inside `hisparse_pd.py` keeps global
  progress intact and copies only valid rows without adding HiSparse fields to
  generic Mooncake `LayerTransferRequest`.
- Applying the same page helper to main KV and Indexer planes keeps the two
  Decode data structures aligned to the same request range.
- Giving every stacked DCP shard its own cache key prevents one shard's commit
  from publishing a partially written shared object.
- Matching the GVA allocation offset and save-leader rule to the key layout
  avoids out-of-bounds placement and duplicate writers.
- Keeping the existing write completion fence protects the reusable Prefill
  source buffer through the full remote read.

Changing only the metadata guard would allow the request to start while still
using incorrect partial-page boundaries. Fixing only the Host Source path
would leave Indexer keys or scales subject to the same clipping error. Fixing
only writer election would leave independently committed DCP shards sharing a
cache object. The design therefore carries ownership from logical mapping
through both byte writes and persistent cache layout.

## Validation

The unit tests exercise the mapping and byte writes with synthetic memory
regions. The HiSparse Push tests cover combined PCP, TP, and DCP layouts,
replicated Indexer KV, packed and split main KV, partial prefix and replay
ranges, empty stripes, buffer reuse after writes finish, handshake write-plan
caching and fail-fast validation, and DCP boundary-stripe row clipping.
AscendStore tests check separate stacked DCP objects and one save leader per
shard.

For the `[1, 21)` example, `test_push_offloaded_dcp_to_hisparse` checks the
destination bytes, including untouched rows, and the total number of bytes
written. The byte count catches duplicate writes that leave the final data
unchanged. These CPU tests simulate the transport. An end-to-end NPU run
is still needed to verify the hardware path.

## Related implementation and tests

- `vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py` validates the
  HiSparse endpoint, prebuilds cached write plans at handshake, computes DCP
  boundary-stripe row bounds, and builds Host Source and Indexer writes.
- `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/memcache_backend.py`
  builds the MemCache keys for stacked DCP shards.
- `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py`
  allocates the GVA payload for each key.
- `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py`
  builds layer offsets and elects the save leader.
- `tests/ut/distributed/kv_transfer/kv_p2p/test_hisparse_pd.py`
  checks HiSparse Push data contents, handshake plan caching, fail-fast layout
  checks, and DCP boundary-stripe row bounds.
- `tests/ut/distributed/ascend_store/test_memcache_pcp_dcp_cpu.py` and
  `tests/ut/distributed/ascend_store/test_layerwise_dcp_sharding.py` check
  stacked DCP key separation and writer selection.
