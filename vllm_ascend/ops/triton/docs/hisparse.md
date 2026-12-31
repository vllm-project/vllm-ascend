# HiSparse transfer, layout and invalidation operations

## Description

- **Function**: Move packed KV rows between mapped Host memory, Resident/Hot
  device caches and Attention staging; invalidate stale Hot-cache tags. Residency
  selection and LRU planning belong to the separate AscendC resolver.
- **Formula**: A paged row `r` starts at
  `base + (r // block_size) * block_stride + (r % block_size) * row_bytes`.
  Refill copies a planned Host row to its Hot destination. Invalidation replaces
  a matching cached Host-row tag with `-1`, without clearing the KV payload.
- **Algorithm flow**: The common HiSparse runtime supplies the page tables and
  plans. `HiSparseNPUOps` validates them and launches the kernels below on the
  current stream. Completion dependencies remain owned by the runtime/connector.
- **Supported modes**: 950PR&950DT Products with the qualified CANN 9.2 stack.
  A2/A3 use batched written-slot invalidation for all write counts. A3 also supports
  batched recycled-block invalidation. Refill, layout and written-slot
  invalidation have eager and ACLGraph test cases. Recycled-block invalidation
  runs outside capture and uses an initialization-time sentinel warmup.

Source: `vllm_ascend/ops/triton/hisparse.py`. Launch wrappers are in
`vllm_ascend/hisparse/cache_ops.py` and
`vllm_ascend/hisparse/recycled_invalidate.py`. For URMA, `prefetch_followers`
in `vllm_ascend/hisparse/urma/prefetch.py` calls `build_urma_descriptors` and,
for an exact row budget, `build_urma_c8_residual` in `hisparse.py`.

## Parameters

All pointer parameters are device tensors unless explicitly marked as a mapped
Host address. Dimensions and strides are nonnegative integer attributes, with
positive block sizes and row widths. Byte strides and element strides are
distinguished below; the Python wrappers supply the launch geometry.

### `scatter_min_representatives`

The Ascend prefill adapter uses this wrapper for Core's representative-page
selection. It updates `representatives` in place and returns the same tensor,
matching `scatter_reduce_(0, index, source, reduce="amin", include_self=True)`.
Duplicate IDs take the exact signed minimum, including the existing output;
unreferenced destinations retain their values. A 256-element tile performs
atomic minimums on NPU with the default `acq_rel` memory semantics, avoiding
the int64 CPU fallback. The wrapper introduces no Host tensor reads,
allocation or synchronization.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `representatives` | Input/Output | Existing values participate in the minimum | INT64 | Contiguous `[capacity]` |
| `index` | Input | Destination IDs in `[0, capacity)` | INT64 | Contiguous `[rows]` |
| `source` | Input | Values to reduce, including the full signed INT64 range | INT64 | Contiguous `[rows]` |

All three vectors must reside on the same NPU; output storage must not overlap
either input. The caller guarantees device placement, valid IDs and
stream/lifetime ordering. Metadata checks enforce rank, dtype, contiguity and
matching input lengths.
Empty input launches nothing; nonempty input requires nonempty output.
`rows <= INT32_MAX - 256` bounds row-offset arithmetic. Other reductions and
`include_self=False` are unsupported.

`num_rows` is runtime with `do_not_specialize`; pointer alignment specialization
is also disabled. The fixed `BLOCK_SIZE=256` is the only constexpr, while dtype
and backend options remain part of Triton's actual cache key. Startup registration
and runtime share one `AscendTritonJitKernel` instance, registered by the selected
`AscendHiSparseMetadataBuilder` inside the runner's active initialization window.
Warmup compiles metadata without executing atomics. Runtime uses explicitly bound
arguments to avoid repeated Python signature binding. The launcher retains no
request tensors or outputs.

### `build_urma_descriptors`

On Ascend 950, HiSparse FULL decode uses one launch to prepare the three
follower packets. The operator computes addresses and can also produce a
shared C8 follower plan. The caller retains
the registered buffers and submits the copies on the URMA stream.

| Parameter | Direction | Description | Type and layout |
| --- | --- | --- | --- |
| `source`, `destination` | Input | Host and Hot row indices | Contiguous INT32 [rows, topk] |
| `counts` | Input | Number of entries per row | Contiguous INT32 [rows] |
| `bank` | Output, in place | Three packets with a 64-byte aligned packet stride | Contiguous UINT8 [3, stride_bytes] |
| `bindings` | Input | Three tuples of arena, Host base, Hot base and shared zero-row address | Runtime byte addresses |
| `layouts` | Input | Host rows, Hot rows, row bytes, page rows and page stride in bytes per follower | Three integer tuples |
| `block`, `lanes` | Optional | Tile width (default 128) and programs per row (chosen from rows and topk by default) | Launch parameters |
| `request_split` | Optional | Request IDs, valid length, original plan, persistent follower plan, row budget | Contiguous INT32 [rows], [1], [rows, 2056], [rows, 2056] and a nonnegative signed 32-bit integer |
| `row_split` | Optional, in place | Owner table and budget, mutually exclusive with `request_split` | Contiguous INT32 [at least hot_rows] and a nonnegative signed 32-bit integer |
| `request_trace` | Optional, in place | Zero-initialized diagnostic ring, private to a serialized producer and group | Contiguous INT32 [1025, 4] |

The caller provides same-device tensors, 1 to 1024 rows and a positive topk
with fewer than 2^31 slots. Counts are clamped to [0, topk]. Each row starts
after the sum of preceding clamped counts. Negative indices or out-of-range
destinations produce zero-length entries. An out-of-range nonnegative source
with a valid destination reads from the zero row.

Host and Hot row limits are runtime scalars. Their values can vary within
the same integer type without specializing on each capacity. Two static
flags let F2 and F3 independently reuse F1's operands when their respective
Host and Hot limits match F1's. A different limit keeps that follower's
own bounds. Width, page size and byte stride remain
per-follower constants. Graph replay uses the limits captured for that graph.

For N = rows × topk, a packet contains N source and N target INT64 byte
addresses, N INT32 lengths and one INT32 used count per batch of up to
`MAX_BATCH = 65,536` entries. Column offsets, active byte span and 64-byte
aligned packet stride are defined once in `vllm_ascend/hisparse/urma/layout.py`
and shared by bank allocation, Triton descriptor generation and frame unpacking.
Column offsets use actual N even in a larger bank, while the physical packet
stride comes from the allocated bank. The wrapper returns `None`. Ignore hole
addresses and unused packet tails.

When `lanes` is omitted, the wrapper derives a small-batch scheduling target
from half the device vector cores (`target = max(1, get_vectorcore_num() // 2)`),
chooses `lanes = min(max(1, (target + rows // 2) // rows), ceil_div(topk, block), 64)`,
and launches `grid = rows * lanes` programs. This heuristic spreads column tiles
across multiple programs for small `rows` without starving concurrent
main-stream AIV kernels, while ensuring at least one program per row for larger
batches. Rounding to nearest avoids halving parallelism on lower-core SKUs
(e.g., 56 AIV at `rows = 16` still launches 32 programs), and capping `lanes` by
`ceil_div(topk, block)` avoids empty tiles and limits repeated per-program
`counts` prefix scans.

#### Optional whole-request split

Both A5 overlap resolvers pack unique misses densely within each contiguous
request. For query j in that request the count is
`clamp(request_misses - j * 2048, 0, 2048)`. Only a full query row that
still fits may need a look ahead using request IDs. A zero-count query may
still have duplicate reads. Keep every query in a request on the same side.
The first query of the crossing request publishes the retained prefix length
for all three packets. If all requests fit, the last valid query publishes
the total. Program zero publishes zero for an empty batch.

Initialize the separate follower plan once to all hits (-1 references and
eight zero bitmap words per row). Lane zero copies each C8 row in full.
For prefetched or padded rows it resets the entire row only if either of
the two active bitmap words indicates a previous Host read. The plan stays
valid between replays. The producer signals descriptor readiness after
the kernel and waits for the last follower before reusing the bank and plan.

Optional pointers select compile-time variants. Request IDs,
valid length and counts can change at replay. The runtime budget is captured
by value and requires graph recapture to change. Optional diagnostics save
the invocation count in element [0, 0] and the latest 1024 records of
total misses, prefetched rows, valid queries and graph rows. Disable
diagnostics for timing.

### `build_urma_c8_residual`

An exact budget can cut through a request. For a compact row with count
`c` and prefix length `p`, the descriptor builder selects
`min(c, max(0, limit - p))` entries. For each distinct Hot destination
it writes the selected Host ID or -1 for a C8 refill to `owner`. Other
entries retain their previous values. The residual kernel runs after the
builder on the same stream so it can observe all programs' writes.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `original` | Input | Leader references followed by eight bitmap words | INT32 | [rows, 2056] |
| `mapped` | Input | Attention row IDs including page gaps | INT32 | [rows, 2048] |
| `owner` | Input | Builder output indexed by dense Hot row | INT32 | [at least hot_rows] |
| `residual` | Output, in place | Follower plan returned as a view of its first `rows` rows | INT32 | [at least rows, 2056] |
| `hot_rows` | Attribute | Number of addressable dense Hot rows | int | Scalar |
| `stride`, `page` | Attribute | Page stride and payload length in rows | int | Scalars |

For mapped index `m`, the dense destination is
`(m // stride) * page + m % stride`. A reference of -1 indicates a Hot hit,
`h >= 0` writes Host row h to Hot, and `-2 - h` reads it again without writing.
Switch every matching reference to -1 when its destination is prefetched.
Keep the remaining Host references unchanged. Each program writes 1024
references and one bitmap word with a bit per 32 positions containing a
Host read. The first program of each row clears the six reserved words.

### `gather_rows_kernel`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `host_address` | Input | Device-accessible base address of registered Host KV | Mapped pointer to UINT8 | Contiguous `[host_rows, row_bytes]` byte view |
| `hot` | Output | Destination device KV storage | UINT8 | `[blocks, block_size, row_bytes]`, dense within each block |
| `source`, `destination` | Input | Source Host and destination device row IDs | INT32 | Contiguous `[queries, plan_width]` |
| `counts` | Input | Compact plan length per query; used when `PARALLEL_COLUMNS > 0` | INT32 | `[queries]` |
| `mask_ptr` | Input | Select plan entries in the noncompact path | BOOL, UINT8 or INT32 | Same shape as `source` |
| `attention` | Output | Optional mapped Attention row IDs | INT32 | Same shape as `source` |
| `state` | Input | Optional request-state IDs; negative means padded query | INT32 | `[queries]` |
| `HOST_ROWS`, `HOT_ROWS`, `TOP_K` | Attribute | Host row capacity, device row capacity and plan width | Integer | Compile-time scalars |
| `prefill_hot_rows`, `prefill_plan_width` | Input | Prefill staging capacity in rows and plan row stride in elements | Integer or `None` | Runtime scalars when supplied |
| `ROW_BYTES`, `HOT_BLOCK`, `HOT_STRIDE_BYTES` | Attribute | Bytes per row, rows per device block and block stride in bytes including padding | Integer | Scalar |
| `ATTENTION_BLOCK`, `HAS_ATTENTION`, `HAS_STATE` | Attribute | Attention block stride in rows and optional-output/state flags | Integer / boolean | Scalar |
| `BLOCK`, `PARALLEL_COLUMNS` | Attribute | Byte tile and compact-plan parallelism; zero selects mask mode | Integer | Scalar |

Prefill staging supplies both sizes at runtime to reuse the same kernel across
staging sizes. Compact and other masked launches keep the `None` defaults and
use `HOT_ROWS` and `TOP_K`.

### `invalidate_kernel` and `invalidate_written_slots_batched`

On A2/A3, `hisparse_invalidate_written_slots` uses `invalidate_written_slots_batched`
for both decode and prefill. Crossing 64 writes does not change the kernel.
One program owns each group and Hot tag tile and processes writes in order.
Contiguous stores preserve unmatched tags and avoid cross-program locking.
The kernel checks INT64 slot IDs before narrowing them to INT32.

On 950PR&950DT Products, the wrapper chooses between `invalidate_kernel` and
`invalidate_written_slots_sorted` based on the estimated scan work and the
temporary memory needed for sorting.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `tables` | Input | Pointers to each group's Hot tag table | INT64 | `[groups]` |
| `states` | Input | Request-to-state mapping | INT32 | `[requests]` |
| `requests`, `written` | Input | Request ID and updated Host row ID per token | INT32; INT32 or INT64 | `[tokens]` |
| Tables addressed by `tables` | Input/Output | Invalidate entries matching an updated row in its state | INT32 | Contiguous `[states, hot_capacity]` |
| `REQUESTS`, `STATE_ROWS`, `REGION`, `BLOCK` | Attribute | Request count, state count, Hot capacity and scan tile | Integer | Scalar |
| `ROWS` (batched only) | Attribute | Runtime write count; does not specialize the kernel | Integer | Scalar |

### `pack_written_slot_keys` and `invalidate_written_slots_sorted`

The sorted route on 950PR&950DT Products packs `(state << 31) | host_row` keys, sorts them and
binary-searches those keys while scanning each Hot table. Invalid writes use
the maximum INT64 sentinel. Sorting is performed by the Python wrapper.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `states`, `requests`, `written` | Input | Request mapping and updated rows, as above | INT32; `written` INT32 or INT64 | Contiguous 1D |
| `keys` in `pack_written_slot_keys` | Output | Packed keys before sorting | INT64 | `[ROWS]` |
| `keys` in `invalidate_written_slots_sorted` | Input | Sorted packed keys | INT64 | `[ROWS]` |
| `tables` | Input | Device pointers to Hot tag tables | INT64 | `[groups]` |
| Tables addressed by `tables` | Input/Output | Matching entries are replaced with `-1` | INT32 | Contiguous `[states, HOT]` |
| `ROWS` | Attribute | Number of write keys | Integer | Scalar |
| `REQUESTS`, `STATES` | Attribute | Packing-path request and state bounds | Integer | Scalar |
| `TILE`, `HOT`, `STEPS` | Attribute | Scan tile, Hot capacity and binary-search iteration count | Integer | Scalar |

### `pack_attention_rows_kernel`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `cache` | Input | Packed `[latent, RoPE]` KV rows | BF16 in the qualified SFA path | Paged, dense rows |
| `indices` | Input | Selected physical KV row IDs | INT32 | `[queries, K]`, dense columns |
| `latent`, `rope` | Output | Selected components, with invalid selections zero-filled | Same as `cache` | Dense `[queries, K, component_width]` |
| `K`, `CACHE_ROWS`, `CACHE_BLOCK` | Attribute | Selection width, cache capacity and page rows | Integer | Scalar |
| `CACHE_STRIDE`, `WIDTH`, `LATENT` | Attribute | Physical page stride in elements, packed width and latent width | Integer | Scalar |
| `INDEX_STRIDE`, `BLOCK` | Attribute | Query stride in indices and row tile | Integer | Scalar |

### `scatter_packed_kv_kernel`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `latent`, `rope` | Input | Components to concatenate into the destination row | Matching payload dtype; BF16 or UINT8 views for C8 | Dense trailing dimensions |
| `cache` | Output | Current layer's packed KV cache | Same as inputs | Paged, dense rows |
| `slots` | Input | Destination physical row IDs; negative/out-of-range IDs skip writes | INT32 or INT64 | `[tokens]` |
| `valid_rows` | Input | Optional live-token prefix length | INT32 or INT64 | One device element |
| `CACHE_ROWS`, `CACHE_BLOCK`, `CACHE_STRIDE` | Attribute | Capacity, rows per page and page stride in elements | Integer | Scalar |
| `WIDTH`, `LATENT` | Attribute | Packed and first-component widths | Integer | Scalar |
| `LATENT_STRIDE`, `ROPE_STRIDE` | Attribute | Input row strides in elements | Integer | Scalar |
| `HAS_VALID`, `BLOCK` | Attribute | Whether to apply the valid prefix and row tile | Boolean / integer | Scalar |

### `gather_resident_rows_kernel`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `source`, `destination` | Input / Output | Resident cache and independent staging, copied without conversion | UINT8 aliases | Paged, dense byte rows |
| `row_ids` | Input | Source row for each staging row | INT32 or INT64 | `[ROWS]` |
| `ROWS`, `SOURCE_ROWS` | Attribute | Output row count and source capacity | Integer | Scalar |
| `SOURCE_BLOCK`, `DEST_BLOCK` | Attribute | Source and destination rows per page | Integer | Scalar |
| `SOURCE_STRIDE`, `DEST_STRIDE` | Attribute | Physical page strides in bytes | Integer | Scalar |
| `ROW_BYTES`, `BLOCK_ROWS`, `BLOCK_BYTES` | Attribute | Payload bytes and launch tiles | Integer | Scalar |

### `_invalidate_recycled_range`, `_invalidate_recycled_groups` and `_invalidate_recycled_flags`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `tables` | Input | Pointers to nonoverlapping live group tag tables | INT64 | `[groups]` |
| `state_indices` | Input | Live scheduler state indices; negative sentinel masks warmup | INT64 | Contiguous 1D |
| Tables addressed by `tables` | Input/Output | Tags whose `tag // PAGE_ROWS` is recycled become `-1` | INT32 | Contiguous `[STATES, HOT]` |
| `STATES`, `HOT`, `PAGE_ROWS` | Attribute | State count, Hot capacity and Host block rows | Integer | Scalar |
| `TILE` | Attribute | Number of tags per program | Integer | Scalar |
| `first`, `last` | Input | Inclusive Host block bounds for a consecutive range | INT32 | Scalars |
| `blocks` | Input | Recycled Host block IDs for a sparse batch | INT32 | Fixed-length tuple of runtime scalars |
| `flags` | Input | Membership of each subpage in the current window | UINT8 | Contiguous 4096 entries |
| `base` | Input | First subpage in the current window | INT32 | Scalar |
| `SHIFT` | Attribute | Number of low slot bits to remove to obtain a subpage ID | Integer | Scalar |

### `sync_cached_tokens`

Reconstructs the logical `cached_tokens` shadow table in place from updated
`device_global_indices` (`dgi`) tags after a legacy fallback resolution step on
Ascend 950. Invoked by `FastResidencyResolver.sync_after_fallback` in
`vllm_ascend/hisparse/fast_residency.py` so subsequent unified multi-core steps
retain Hot hits without invalidating the cache.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `dgi` | Input | Live Hot-cache Host-row tags updated by the legacy resolver | INT32 | Contiguous `[num_states, hot_size]` |
| `cached_tokens` | Input/Output, in place | Reconstructed logical token IDs (`-1` for empty/unmapped tags) | INT32 | Contiguous `[num_states, hot_size]` |
| `request_state_indices` | Input | Active request-to-state mapping | INT32 | Contiguous 1D `[>= requests]` |
| `source_block_table` | Input | Per-request logical-page to Host-block table | INT32 | 2D `[>= requests, src_cols]`, dense columns |
| `block_size` | Input | Positive rows per Host page (runtime scalar) | INT32 | Scalar |

Empty request, page, state or Hot dimensions return immediately without
launching. Tags below `block_size` (page 0 / negative sentinels) are treated as
empty and written as `-1`. When duplicate valid entries appear in
`request_state_indices`, only the last matching request updates that state row
within a launch; existing `cached_tokens` entries whose page still matches `dgi`
are kept without scanning `source_block_table`. All six dynamic scalar
parameters (including `block_size`) use `do_not_specialize` and all four tensor
pointers use `do_not_specialize_on_alignment`, leaving only the fixed internal
tile constants (`REQ_TILE=256`, `SLOT_TILE=128`, `PAGE_TILE=32`) as
`tl.constexpr` so runtime calls compile a single static variant.

## Constraints

- The optional URMA split targets Ascend 950 FULL decode with the standard
  C8 plan, three followers, `enable_hisparse_urma_prefetch` on HiSparseConnector
  and a MemFabric PD consumer. Gather plans, incompatible layer layouts or
  insufficient owner capacity retain full URMA on an eligible group.
  Other devices retain their existing dispatch.
- Split buffers are contiguous on the same device, with 1 to 1024 query rows,
  topk 2048 and disjoint outputs. Each signed Host reference must identify a
  current compact destination. Each destination has one writer. The exact-row
  path requires `0 < page <= stride` and dense IDs in `[0, hot_rows)`.
  The plan may overlap the first copy in time. Each follower waits for its
  packet and the shared plan. Release the bank only after the final attention.
- Both URMA wrappers use direct JIT with no custom compiler options, autotuning
  or warmup registration. The builder specializes on row and tile geometry,
  packet offsets and capacities, shared bounds flags, layout and optional
  pointers. The residual kernel specializes on page geometry and fixed plan
  dimensions. Its row count changes only the grid. Host addresses, row bounds
  and the budget are runtime scalars. Argument types and tensor alignment
  can still select different variants. Record startup, graph capture and
  serving compilation counts separately when measuring performance.

- Inputs must satisfy the Python wrappers' device, shape, dtype, stride and
  lifetime checks. Mapped Host storage must remain registered through all
  dependent work. Device row IDs and stored Hot tags must fit INT32.
- Refill preserves payload bytes. Compact counts are clamped to `[0, top_k]`;
  entries beyond the current count are not read. Negative source/destination
  IDs skip a copy. A nonnegative Host ID beyond capacity writes a zero row.
  Padded request states skip copies and produce `-1` Attention indices.
- Written-slot invalidation changes tags only. The sorted route treats writes
  outside INT32 range as nonmatching sentinels.
- Packed KV scatter requires unique valid destinations within one launch. Padding and
  rows beyond the optional valid prefix must leave other storage unchanged.
- Resident gather follows Core's negative-ID-to-row-zero convention; it is not
  a skip convention. IDs above the source capacity leave staging unchanged.
  Source and destination must have matching row byte widths and separate storage.
- Recycled invalidation supports the bound tables and stream on A3 and 950PR&950DT Products. Its
  initialization launch uses state `-1`, so no payload/tag memory is modified.
  Unsupported geometry, changed owners/stream, capture or disabled warmup retain
  the upstream worker path. The worker sorts and deduplicates recycled IDs.
  A single block or a consecutive run needs one scan using inclusive bounds.
  For more than 64 distinct IDs in exactly two consecutive runs, the worker
  finds the gap by binary search and launches one scan per run. This leaves
  tags in the gap intact and saves at least one launch.
  For other sparse inputs, a window of 4096 subpages uses one scan if it
  contains at least 256 recycled blocks, or at least 65 blocks with eight or
  more active states. A subpage is the largest power of two dividing the
  page size. A 128-row page uses one flag and a 1792-row page uses seven.
  Each such scan uploads 4 KiB from fresh pinned memory and reuses the device
  buffer on the bound stream. Tags outside the window stay intact.
  Smaller batches pass 32 IDs, repeating the last ID to fill unused entries.
  Warmup checks whether the compiled launcher takes a tuple or requires
  separate scalar arguments. Runtime calls reuse that choice.
  Power-of-two pages use a bit mask and other page sizes
  use inclusive integer slot bounds. Both stay exact at the largest supported slot.
  All three kernels are prewarmed with a negative state sentinel. The worker
  compiles the tuple signature once. Changing IDs or the number of active states
  changes runtime arguments or the launch grid.
  Each program covers up to 2048 tags for one group and active state.
- Cached-token fallback sync mutates `cached_tokens` in place and is validated
  against an exact integer CPU reference (`rtol=0`, `atol=0`). It is invoked
  only when Ascend 950 unified residency planning falls back to the legacy
  resolver, so startup warmup is not required.
- These operations do not change quantization or Attention arithmetic. Pure
  copies and tag updates are tested exactly (`rtol=0`, `atol=0`), including
  neighboring bytes, page gaps and invalid rows.

## Origin and Differences

- **Origin**: Ascend implementations of the merged Core HiSparse cache-operation
  interfaces and its Resident staging / written-slot / recycled-block semantics.
- **Differences**: Host refill uses ACL-registered mapped addresses rather than
  CUDA pointers. Explicit source/destination page strides preserve shared HMA
  layouts. Resident gathering and packed writes use byte-compatible views.
  Ascend batches recycled-tag invalidation across groups and retains the original
  worker method when its qualified path is unavailable. No Triton residency
  resolver is provided; that operation is implemented in AscendC.
  The URMA split consumes the AscendC resolver's compact output and reuses
  fused C8 attention. The leader keeps its original plan and KV bindings.

## Test Cases

The URMA tests compare all active packet fields, signed references, bitmap
words, ownership changes and trace records exactly against CPU references.
Replay varies request membership, padding and duplicate reads. The native
resolver case uses eight requests with four queries each, 2048 positions
and 656-byte KV rows. The C8 case checks writeback and subsequent hits.
Synthetic addresses exercise descriptor generation without submitting DMA.
The PR integration test replays a graph across the 65,536-entry boundary.

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_hisparse.py -k urma
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/test_hisparse_resolve_residency.py -k a5_unified_urma_c8_split
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/test_fused_sparse_attention_overlap.py -k packed_c8_request_split
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/hisparse/ -k urma
pytest -sv tests/e2e/pull_request/one_card/test_hisparse_integration.py -k urma_triton_descriptors
```

The operator suite covers compact and masked refill, page gaps, padding, changing
Graph inputs, batched, direct and sorted written-slot invalidation, packed KV write/read,
Resident BF16-576 and C8-656 rows, recycled-block bucket boundaries, and
successive flag windows with different membership at the same offsets.
Native resolver/DMA and direct-mirror integration cases remain separately in
`tests/e2e/pull_request/one_card/test_hisparse_integration.py`; they are not Triton-only
operator tests.

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_hisparse.py -k sync_cached_tokens
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_hisparse.py
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_hisparse_invalidate_written_slots.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/distributed/kv_transfer/test_hisparse_foundation_cpu.py -k invalidation_dispatch
pytest -sv tests/ut/model_executor/warmup/test_hisparse_recycled_invalidate.py
pytest -sv tests/ut/model_executor/warmup/test_hisparse_representatives.py
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_hisparse_representatives.py
```

Warmup unit tests use CPU contract doubles for eligibility, the no-write sentinel,
bucket padding and fallback checks. They do not establish NPU correctness or
hardware compilation coverage. Representative-minimum tests separately cover
exact INT64 results, duplicate IDs, masked tails, offset views and changed-input
graph replay, plus CPU warmup and launch-binding contracts.
Execution status belongs in the PR description;
adding a case is not a claim that it has passed on hardware.

## Example

After Core has bound the runtime, its operator object consumes the resolver's
compact miss plan. The caller retains the mapping, buffers and stream ordering:

```python
runtime.cache_ops.hisparse_gather_compact(
    runtime.host_cache,
    runtime.hot.cache,
    miss_host_rows,
    miss_device_rows,
    miss_counts,
)
```

With the follower bindings, layouts and bank prepared by the runtime:

```python
from vllm_ascend.ops.triton.hisparse import build_urma_descriptors

build_urma_descriptors(source, destination, counts, bank, bindings, layouts)
```

### Splitting follower refills between URMA and C8

The private controls in `vllm_ascend/hisparse/urma/prefetch.py` are read at
profiling time. Restart workers and recapture graphs for each setting.
With URMA enabled, eligible MemFabric Decode groups default to S with
K = 2048 per follower. This budget counts unique missing rows across requests
on one rank. It is independent of the per-query TopK.

| Mode | `_C8_SPLIT_LIMIT` | `_C8_SPLIT_BY_REQUEST` | URMA work per follower |
| --- | --- | --- | --- |
| U | `None` | `False` | Full prefetch without split storage |
| P | `2097152` | `True` | Complete request prefix covering the maximum graph capacity |
| R | K | `True` | Longest complete request prefix fitting K |
| S | K | `False` | First min(total misses, K) compact rows |

With 1000, 1200 and 1500 unique misses in three requests and K = 2048,
R prefetches 1000 rows and S prefetches 2048. Each follower refills the
remaining 2700 or 1652 rows in C8. The runtime skips batches beyond K and keeps
one empty batch at K = 0. Enable `_C8_REQUEST_TRACE` only for a separate
diagnostic run of R or P. Normal shutdown logs the last 1024 samples per group.

```python
from vllm_ascend.ops.triton.hisparse import build_urma_c8_residual, build_urma_descriptors

args = source, destination, counts, bank, bindings, layouts
if by_request:
    split = request_ids, valid_rows, original, residual, limit
    build_urma_descriptors(*args, request_split=split)
else:
    build_urma_descriptors(*args, row_split=(owner, limit))
    build_urma_c8_residual(original, mapped, owner, residual, hot_rows, stride, page)
```
