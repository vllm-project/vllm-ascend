# PoolKeyIndexer for GLM-5.3-Flash on Ascend 950

## Description

[PoolKeyIndexer](../pool_key_indexer/pool_key_indexer.py) checks the
[cache layout](../pool_key_indexer/pool_cache_layout.py) and coordinates
[pooled key and tail updates](../pool_key_indexer/pool_cache_update.py).
For token selection, it [scores the visible pools](../pool_key_indexer/pool_score.py)
and [expands the top pools into token indices](../pool_key_indexer/pool_topk_select.py).

The GLM KPool backend selects TileLang on Ascend 950 for an FP8 E4M3FN compressed indexer cache, 32 query heads and head dimension 128. Workers without the Ascend TileLang extension, other cache formats, batch-invariant execution and unsupported indexer geometries use the existing CANN path.

Equivalent layers share a `PoolKeyKernel` instance on each worker device. It inherits `AscendTileLangJitKernel` and stores the explicitly compiled `tvm_ffi` executors in the wrapper's compiled cache. Every lookup checks the worker device. A key identifies the stage and its code generation parameters.

| Stage | Specialization inputs |
| --- | --- |
| Pool store | Page size, K, scale and tail strides, tail capacity, fused write width, speculative writes and reduction order |
| Tail and factors | Tail stride, capacity and speculative writes |
| Standalone factors | Fixed query geometry |
| Scoring | Page size, pool width, selected pools, query buffer height, K and scale strides, history partitions, scheduling and metadata flags |
| Selection | Pool width, token top-k, page size, partitions, histogram mode and output pitch |

Graph preparation uses the existing KPool metadata builder. The bound cache layout, output pitch and actual target or draft descriptor determine the required keys. They become available after the model-wide registry window. Preparing the descriptor also covers a shorter final chunk that needs a different selector. Token counts, request counts, positions and history lengths remain dynamic. Merged autoregressive draft graphs keep the full page table even when recording in graph mode `NONE`.

The worker registers the bound store and tail layouts with the shared JIT registry. The metadata builder prepares only descriptor-dependent score and selection keys before capture. With JIT warmup disabled, graph workers stay on the native path. Forced eager execution can compile on demand. Speculative rollback and TileLang share one packed key and gate projection per layer. The backend resolves scoring and both selectors before either the native or TileLang update writes state. A missing key during ACL Graph capture raises before compilation or cache writes.

With BF16 projection weights and a four-token pool, one projection computes both K and gate. The pool kernel combines normalized keys using gate and position weights, quantizes each completed pool and writes it into the existing paged cache. When the update needs a separate kernel for rollback rows and query head factors, the wrapper resolves both kernels before writing to the cache. Stream ordering lets the pool kernel read the previous chunk's tail before the rollback ring wraps. Draft steps that reuse TopK still update both caches. Weight offloading retains the original projection path.

Eager and PIECEWISE PCP prefill keep the raw-hidden AllGather and native pool update on every rank. PIECEWISE runs `mla_forward` between graph segments, so the indexer reads the current rank's query positions, request boundaries and CPU length bounds on every step. Reusing the same graph bucket or sharing top-k indices across layers still updates the compressed cache and rollback tail. FULL graphs do not use the shortcuts below.

On a dedicated KV producer with PCP, a cached prompt with one token left can run as decode. The planner estimates one query per request for these tails when choosing the history split and work prefix. This lets padded graph descriptors and warmup batches use the same schedule as live tails. The kernel still processes every query group using its actual row count, positions and request boundaries. Mixed batches containing PCP prefill stay on CANN.

An eligible PCP rank can skip query and head-weight projections and scoring when the CPU upper bound on completed pools is strictly below the number of pools to select. The packer reads one shared sequence of consecutive token IDs, applies each row's causal limit and tail, and fills padding rows with `-1`. At equality, CANN can already return pools in score order, so the rank still runs selection.

For longer histories, CANN scores the local queries. If every local segment contains at least one pool's worth of queries and the CPU offsets cover the unpadded batch exactly, the rank passes its inputs directly to CANN. Short segments, uncertain boundaries and padded batches retain the adapter that appends a dummy request to prevent a zero-work launch. Neither shortcut changes what other ranks send.

## Parameters

`pool_key_indexer` accepts BF16 or FP16 queries of shape `[T, 32, 128]`, head weights `[T, 32]`, paged FP8 keys `[P, S, 1, 128]` and FP32 per-pool scales `[P, S]`. Key and scale pages may have independent physical strides. Supported page sizes are 16, 32, 64 and 128. The int32 block table maps logical pages to physical pages for each request. The int64 cumulative query ends describe packed request rows. Absolute int64 positions determine how many completed pools and tail tokens each row can see. Query and cache tensors must reside on the same device.

The model backend converts FP8 block tables to the page size used by the bound cache before choosing a scorer. If a 128-pool page spans four consecutive 32-pool subpages, IDs `20, 21, 22, 23` map to physical page `5`. The conversion preserves `-1` padding and leaves the write slots unchanged. Matching page sizes reuse the original table. Both TileLang and CANN selection consume the same physical page IDs.

Eager execution can supply the scheduler's CPU upper bound on visible pools. The indexer reads the corresponding prefix of the logical page table and sizes its score workspace for that prefix. All ranks keep their existing physical page addresses and causal token positions. Graph replay keeps the full reserved table and reads the current positions on the device.

## Constraints

The indexer budgets 256 MiB for the FP32 score tensor per chunk. Each row holds the page count times the page size, rounded up to a multiple of 128 pools. Full graphs reuse the same score buffer for successive chunks even when a wide reserved table would put the entire batch over budget. With 8,228 pages of 32 pools and six rows per request, 43 requests use two chunks of 192 and 66 rows. The first chunk needs about 193 MiB. When the workspace cannot hold a full wave of score groups, the planner aligns chunks to whole groups and full waves of selection cores. With the same page table, 64 requests of four rows each use chunks of 192 and 64 rows. If neither wave fits, the planner balances whole groups between launches. Both chunks read live request boundaries and positions during replay.

In eager execution, rows wider than 33,280 pools still use CANN when all rows together would exceed the budget. The dispatcher also retains CANN if the buffer cannot hold a query group. The budget excludes other temporaries and memory retained by the graph allocator across captures.

## Origin and Differences

The native path uses CANN for pooled updates and selection. TileLang keeps the same page and tail ownership.

The Cube can hold up to eight query rows. With 32 heads and 128 pools per tile, the two FP32 result buffers then occupy 256 KiB in L0C. The planner rounds the mean query length up to a row stride and packs as many complete strides as fit in an even number of rows. For example, two three-row requests fit in six rows and two four-row requests fit in eight. If no even packing fits, the planner uses the full buffer. Among group sizes that use more than half the buffer, the planner prefers fewer padded rows and breaks ties in favor of the wider group. For example, 17 single-row requests occupy groups of 6, 6 and 5 rows. The metadata builder, warmup and runtime use the same plan. Each replay checks the live request boundaries before sharing a page table or dividing work evenly.

When cores share history without a work prefix, the kernel reserves space for eight rows and takes the logical group width at launch. Six-row and eight-row groups can reuse the same compiled kernel. The width still determines request fragments, chunk boundaries and the work assigned to each core. The prefix path keeps its group width fixed for the request search.

For batches that average at most eight rows per request, 32 Cube cores can share the history of a request. The metadata kernel checks query lengths and history tile counts once per step. Equal query lengths that divide the group size and have the same tile count allow an even split. A standalone call without metadata checks the request boundaries and, for longer histories, the tile counts before using this split. A single group always shares its history across the cores.

For a prefetched chunk with at least half a wave of query groups, the metadata buffer can supply a cumulative work estimate. Each request contributes its number of query pairs times its estimated number of KV tiles, with a minimum of one tile per pair. An empty request contributes zero. The buffer holds a flag, a prefix origin and one int64 entry per request. Each core locates its first and last request by binary search, clips the rows to the current chunk and rounds shared work boundaries down to whole tiles. For example, requests with three and five rows use two and three pairs respectively, even when the second request crosses a group boundary. The last owner covers the remaining live tiles.

A request wider than the query buffer sets a negative origin. In that case, or without a usable prefix, the kernel can divide the work by scanning the request fragments within each group. Longer prefill batches use fixed splits. Every path uses live positions for causal visibility. Graph replay refreshes the metadata on the device.

Within a group, each request uses its live query count rounded up to an even number so the two vector subblocks can split the result. The query stays in L0A across KV tiles. The subblocks reduce rectified FP32 products across heads using the head weights and per-token descales. A standalone indexer call prepares those factors in one kernel when the pool update has not supplied them.

The score kernel can load each K tile and its scales two iterations before the matrix multiply. Four buffer slots keep the scales available through the following vector reduction. Two output buffers let the kernel write the previous tile's scores while it reduces the current tile. These buffers use on-chip memory and leave the score workspace size unchanged.

With a metadata hint, history splits choose the pipeline from the reserved table width before eager trimming. A short warmup batch can then reuse the graph kernel. A score buffer that fits in the selection needs no work prefix.

When the planned capacity and partition count guarantee at most one tile per inner loop, the kernel uses two input buffers and automatic scheduling. Fixed prefill splits reuse the longer pipeline when the entire score capacity fits in the selection. The kernel still checks live positions and scores any truncated history that needs ranking.

With a wide reserved table, a decode core checks its actual tile count before loading the query. It skips empty ranges. The prefix-enabled kernel pipelines all nonempty ranges and unrolls the page loads within each tile. Other decode kernels can run a single tile directly when TileLang supports manual multi-buffering, sharing two L0C slots with the pipeline for longer ranges. TileLang builds without `T.Stage` use automatic scheduling.

Selection sorts FP32 scores together with their pool IDs using public TileLang SIMD operations. With four-token pools and token top-k 2,048, each sorted run holds 512 pools. The planner chooses a streaming scan below 4,096 pools (eight runs) and a histogram at or above that threshold. With a metadata hint, it uses the reserved table width for this choice and the actual score buffer size for splitting a row across workers.

On the whole-row histogram path, a vector core reads up to 33,280 visible scores at a time into its unified buffer. A cumulative histogram locates the bucket containing the tile's 512th largest score. The kernel keeps that bucket and all higher scores, then merges candidates into the running top 512 using FP32 comparisons and row-relative pool IDs. A final tile with fewer than 512 scores contributes all eligible candidates. A row with 32,768 visible pools takes one tile even when the reserved page table spans a million tokens.

Once the row has at least twice as many processed scores as the current tile contains, the kernel first counts scores strictly above the running cutoff. If at most 512 qualify, it merges them directly. Otherwise it processes the full tile with the histogram. This keeps late high scores eligible even when the candidate buffer fills.

For a histogram tile with up to 8,192 scores, the kernel can refine the cutoff before sorting the candidates. If the boundary bucket is nonzero and has at most 64 entries, it sorts those scores in one register to find the FP32 cutoff. Larger tiles skip this extra scan.

Each run is sorted in one `T.Task()`. Its vector operations issue in source order on the same pipe, so the compiler schedules the sort as a unit. The histogram path uses a single call to `sort_run` inside the batch loop to avoid expanding the sorting network in two branches.

The first sorted run initializes the retained scores and pool IDs. Later runs merge into that result, including runs from subsequent histogram tiles. On the whole-row histogram path, TileLang expands the possible distances between paired vectors at compile time. Each merge level uses only the distances that fit its width. For example, a 256-entry merge compares vectors two positions apart and then one position apart. Split rows and streaming scans compute the distances at each level.

For a partial run, the selector sorts only the 64-lane vectors that contain candidates and stops merging once the sorted prefix covers them all. It pads unused scores with negative infinity so subsequent merges can still use fixed-width inputs.

A row that fits in one 33,280-pool histogram tile stays on one core. For larger rows, the selector budgets the extra scan beyond that tile against the cost of writing and reading each worker's 512 score and ID pairs. It uses the largest power of two that fits this budget and a single wave of 64 vector cores. Each worker needs a full first run even for the shortest split row, so the short histogram tile limits the split to eight workers. Below four workers, a whole-row histogram avoids the overhead of a second kernel launch and serial merge.

The plan uses the score buffer shape. During replay, the merge kernel handles rows with up to 4,096 visible pools directly, so each worker scanning a longer row has at least one full run. Longer split rows use a streaming scan on each core. The first sorted run estimates a cutoff. After merging qualifying scores, each core checks the last retained score and revisits the omitted range when needed. The merge kernel combines these partial results. All paths read current positions and request boundaries during graph replay.

Pool sizes from 1 to 128 and token top-k values from 1 to 8,192 are accepted when top-k is divisible by the pool size and selects at most 2,048 pools. Histories that fit within top-k can use all completed pools directly. The output expands each selected pool to consecutive token IDs, appends the causal tail and fills unused columns and padded rows with `-1`. Duplicate scores at the cutoff can select different tied pools. The result shape is `[T, 1, topk + pool_size - 1]`. A supplied int32 output buffer receives the packed result, including padding.

The selector writes directly to a contiguous buffer when its width matches the logical width rounded up to either 8 or 128 columns. For the model's four-token pools and token top-k of 2,048, it writes all 2,176 columns and returns a view of the first 2,051. Other layouts use a temporary buffer.

## Test Cases

The unit tests cover dispatch, cache layouts and graph preparation for target and draft rows. The single-card test compares selected scores with an independent FP32 ranking after input quantization, checks pool expansion and tails, and checks that writes stay inside the padded output buffer.

```bash
pytest -q tests/ut/ops/tilelang/test_pool_key_indexer.py tests/ut/models/test_glm5next_kpool_model_backend.py
pytest -q tests/e2e/nightly/single_node/ops/tilelang/test_tilelang_pool_key_indexer.py
```

## Example

With four tokens per pool and 2,048 requested token indices, the scorer
selects 512 pools. Graph preparation warms only the configured token top-k
of 2,048 for both target and draft. The 8,192 limit applies to operator capacity.
A draft step reusing the selected indices updates the pooled cache and
rollback rows without launching selection. A BF16 indexer cache keeps
the native path. The [single-card tests](../../../../tests/e2e/nightly/single_node/ops/tilelang/test_tilelang_pool_key_indexer.py)
cover live tail updates and changing request lengths across replay.
