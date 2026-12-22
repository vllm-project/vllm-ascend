# MiniMax-M3 QK norm, RoPE and KV cache insertion

## Description

On an A5 native FP8 transfer producer, an unpadded Union prefill with at
least 4,096 scheduled tokens can pass `mxfp4_scales=(query_scales, key_scales)`.
The row count is the total across requests in the current scheduler step.
For example, 128K prompts can share a step with 16,384 or 32,768 rows.
Both use the same 32-row tiles, including a masked last tile when needed.
This requires one local index head of width 128, one KV head, 64 rotary
dimensions, and contiguous managed index pages. The kernel processes 32
tokens per index tile, rounds the rotated values through BF16 and quantizes
each group of 32 lanes with the native MXFP4 scale algorithm 0. It returns
packed E2M1 index queries as uint8 [T, 64] and writes the packed index keys
in place to uint8 [pages, 128, 64]. Query and key E8M0 scales use uint8
[T, 1, 4] and [pages, 128, 2, 2]. Invalid key slots are skipped. Other
batches keep their existing index paths. The FP8 differential tests compare
both outputs and all cache bytes against native quantization and scatter.

- **Function**: `minimax_qknorm_rope_cache` applies four Gemma RMSNorms and partial NeoX RoPE, writes the paged caches and returns Q and index Q. The compact prefill path described below batches the main K/V writes across tokens. When `index_scale` is provided, the kernel quantizes index K to INT8 and writes the per-token FP32 dequantization scale in the same launch.

  The optional `index_key_out` mode writes normalized/rotated BF16 index keys
  to `[T,128]` instead of the index cache. Its caller quantizes those keys and
  inserts packed FP4 bytes and E8M0 scales. Main K/V follow the cache path described below. This mode requires BF16 normalization weights. Both modes compute
  `1+weight` in FP32, preserving the ordinary fused prepare's Q/K values before
  the caller quantizes index Q/K. Materializing index keys does not introduce
  additional rounding in main Q/K or index Q/K.
  `index_query_out` optionally supplies the contiguous query region next to
  `index_key_out`, allowing both to be quantized in one native call without
  concatenating or quantizing the query a second time.
- **Location**: `vllm_ascend/ops/triton/msa/minimax_qknorm_rope_cache.py` — `_minimax_qknorm_rope_cache_kernel`, wrapper `minimax_qknorm_rope_cache`.
- **Compact A8C4 caches**: `compact_a8c4=True` suppresses
  the dense FP8 K/V writes. `a8c4_cache` supplies packed data and scale views
  in the same accounted D80 physical page. Both prefill and decode then
  use the same FP4 storage. Ordinary FP8 fallback layers keep the dense writes.
  For single-head compact batches containing prefill and at least 2048
  active tokens, stage incoming K/V rows in BF16 (4 MiB for 8192 tokens).
  A second kernel packs 64 rows per program and scatters to the physical
  page offsets. It uses the same scales, ties-to-even rules and negative
  slot handling as the fused writer. Pure decode keeps the one-kernel path.
- **Algorithm flow**:
  1. The grid uses `min(num_tokens, vector_core_count)` programs. Each program handles tokens cyclically and vectorizes Q/K and index Q/K along contiguous head rows. The four normalization weights and Gemma scales are prepared before the token loop and reused across its iterations.
  2. Cos/sin is loaded from the RoPE cache by `positions`. The RoPE lookup requires no separate gather.
  3. INT8 index mode (`index_scale` given): the post-RoPE FP32 index K is rounded through BF16 and back — matching the separate A8C8 path, which quantizes the post-Rope BF16 tensor — then the per-token abs-max scale is computed (`max|x| * (1/127)`, zero-amplitude tokens get 1.0), values are rounded to nearest-even (hand-written because Triton's float-to-int cast truncates), clipped to `[-127, 127]`, and the int8 row plus its scale are stored in the same launch.
  4. INT8 main-cache mode (`k_scale`/`v_scale` given): main K is quantized per (token, head) and V is divided by the static per-channel `v_scale` table in-register, per the GBSA quantType=7 write contract.
  5. The model calls this through the opaque op `minimax_m3_fused_sparse_forward`, then runs the indexer and sparse attention. The original cache-insertion path is not called again.
- **Supported modes**: BF16 NPU input, main and index head dimension 128, at most 262144 tokens including graph padding. Packed `[Q | K | V | index Q | index K]` projections and separate QKV/index projections are both supported. The main K/V caches may additionally be INT8 (GBSA quantType=7 KV cache with the `k_scale` ledger and static `v_scale` table), and the index cache may independently be INT8 with its C8 cache-spec FP32 scale companion; in the original kernel, `INDEX_INT8`/`KV_INT8` are `tl.constexpr`s and the launch always passes tensors, using the caches themselves as dummy pointers when no ledger is given. Other shapes keep the existing prepare path.

## A3 tiled prepare

The wrapper derives the Q widths, rotary width, strides and index offset
from the local projections. Both paths require one local KV head, equal
main and index page lengths, contiguous BF16 rotary data and a contiguous
index cache. Each rotary half must span whole 32-byte BF16 vectors.
Each FP32 query tile is limited to 32 KiB to leave space for reductions,
the key head and RoPE. Unsupported layouts and mixed steps use the original
kernel.

### Decode

For pure decode, `tile_decode=True` selects `_minimax_decode_tile` for
complete four-row tiles. A single launch processes both projections, reuses
the same positions and supports replicated index queries with Indexer CP.
Each projection uses its own stride. Separate projections have zero index
offset. The kernel computes all padded queries but masks slot loads beyond
the actual token count. It checks the two slot maps independently, so a
tile with no local index keys can still write the main cache.

The single-card `test_a3_tiled_prepare` cases cover four index Q heads,
invalid slots, graph padding, partial-tile fallback and shared C8 pages.

### Prefill

For pure prefill, `tile_prefill=True` allows packed BF16 rows with one local
index Q head. The four-row Q tile and the 16-row C8 or 32-row BF16 cache
tile handle different projection widths. For example, at TP4 MiniMax M3.1
Flash has 16 Q heads and one head each for K, V, index Q and index K.
Each head has 128 elements and NeoX RoPE rotates the first 64. In this
layout a 128-token C8 page occupies 33,280 bytes including its FP32 key
scales. Index K and its scales are separate contiguous arrays.

The BF16 caches are contiguous. Each tile checks the main and index slot
maps independently. If all slots are consecutive and stay in the same
contiguous region, one tile writes all rows. Otherwise, each valid slot
receives a contiguous head. Negative slots leave the cache and scales
untouched. Cache writes are in place. The packed projection stays unchanged.

The extra launch costs more than it saves for short eager batches. On A3
the wrapper requires at least 1,536 C8 rows or 4,096 BF16 rows, aligned
to 16 or 32 rows respectively. These are host-side dispatch thresholds.
They introduce no JIT variants or configuration options. Short batches,
mixed batches, separate projections, padding,
partial tiles, other head layouts and unsupported strides keep the original
kernel. The tiled kernels extend the original implementation in this file.
Their specialization keys include the tile dimensions, data types, pointer
alignment, cache strides, optional scale buffers and normalization epsilon.
Decode also specializes on local head counts, strides and rotary width.
Its `tokens` and `actual` bounds use `do_not_specialize`. Changing only the
number of complete tiles reuses the same specialization. No additional
warmup registration is required.

The `test_a3_tiled_prepare` cases in the INT8 nightly file below compare
both returned tensors, all cache and scale buffers and the input projection
exactly with the original kernel. They verify dispatch one aligned tile
below, at and above each threshold and fallback on a partial tile.
Coverage includes consecutive positions and index slots, page crossings,
negative main and index slots, and shared physical C8 pages.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type |
| --- | --- | --- | --- |
| `packed` | Input | Main QKV projection, or packed QKV plus index when `index_packed` is omitted | bfloat16 |
| `index_packed` | Input | Separate index Q/K projection. Used by W8A8 QKV with BF16 index weights | bfloat16 |
| `cos_sin_cache` | Input | NeoX RoPE table, indexed by `positions` | floating |
| `positions` | Input | Token positions, rank 1 | integer |
| `q_weight`, `k_weight`, `index_q_weight`, `index_k_weight` | Input | Gemma RMSNorm weights. All four epsilons must match | floating |
| `key_cache`, `value_cache` | Output | Main cache `[num_blocks, block_size, heads, head_dim]` | bfloat16, float8_e4m3fn, or int8 (with `k_scale`/`v_scale`) |
| `index_cache` | Output | Index cache `[num_blocks, block_size, head_dim]` | bfloat16, float8_e4m3fn, or int8 (with `index_scale`) |
| `index_scale` | Output | Per-token FP32 dequantization ledger, contiguous with `num_blocks * block_size` elements. Required if and only if `index_cache` is int8. Untouched slots keep their pre-existing value (production initializes the ledger to 1.0 so never-written pages dequantize finitely) | float32 |
| `k_scale`, `v_scale` | Output | INT8 main-cache companions: the per-(token, head) FP32 K-scale ledger in GBSA `[page, head, token]` order (`[num_blocks, kv_heads, block_size]`) and the static per-channel `[kv_heads, head_dim]` V table. Required if and only if the main caches are int8; unused launches receive `key_cache` as a dummy pointer so the kernel signature stays stable | float32 |
| `slot_mapping`, `index_slot_mapping` | Input | Independent main and index slots. Negative slots are not written | integer |
| `a8c4_cache` | Output buffers | Optional views in the order packed K, packed V, K scales, V scales | uint8 data, bfloat16 scales |
| `compact_a8c4` | Attribute | Write main K/V exclusively into the supplied compact views | bool |
| `query_dtype` | Attribute | Optional explicit main Q dtype. With `query_fp8=True`, the explicit dtype must also be FP8 E4M3 | optional torch dtype |
| `tile_decode` | Attribute | Allow A3 pure decode tiling with independent slot masks | bool, defaults to false |
| `tile_prefill` | Attribute | Allow A3 pure prefill tiling when the row count and layout are eligible | bool, defaults to false |
| `query_fp8` | Attribute | Saturate and store the main query as FP8; defaults to false | bool |
| query, index query | Output | Main query follows `query_fp8`; index query follows its cache: FP8 caches carry an FP8 index query, INT8 caches keep the query in BF16 (it is quantized per token at score entry) | bfloat16 or float8_e4m3fn / index cache dtype, BF16 under int8 |

## Constraints

- `NUM_SLOTS` and `NUM_TOKENS` are runtime scalars with `do_not_specialize`, so varying the actual token count or loop bound does not create a specialization for each value.
- `num_blocks` is the runtime cache capacity. It is not hardcoded and is not a kernel compile parameter. Main and index block sizes may differ.
- Cache writes use the actual tensor strides, including block padding.
- Slots outside `num_actual_tokens`, and negative slots, do not update a cache. The caller must keep valid slots in range and must not write the same destination twice in one call.
- Normalization accumulates in FP32 and rounds back to BF16 before RoPE. Main K is rounded to the model dtype before the cache store. FP8 E4M3 caches are clamped to ±448 before the store.
- FP8 main-query output preserves the former post-RoPE BF16 rounding, then clamps to ±448 before the E4M3 store. Union prefill uses FP8 Q on all FP8-backed layers, including compact A8C4 and the eight FP8 fallback layers. For decode-only batches, compact A8C4 and native FP8 layers use FP8 Q while the eight FP8 fallback layers keep BF16 Q. Other prefill backends retain BF16 queries. Index-query dtype and all cache writes are independent of this option.
- The GBSA wrapper reuses an already-FP8 query without another clamp or cast. This is independent of the compiler `fuse_qknorm_rope` pass.
- INT8 index mode quantizes the post-RoPE index K after an FP32→BF16→FP32 round trip, so its input to quantization is bit-identical to the BF16 cache path. Rounding is round-to-nearest-even: quotients go through `tl.div_rn` (IEEE-correctly-rounded division) and `tl.extra.cann.libdevice.nearbyint` (half-to-even), then clip to `[-127, 127]`; a zero-amplitude token yields a scale of exactly 1.0. The `(int8 value, scale)` pair is self-consistent, which is the contract the scoring op requires.
- INT8 main caches (`KV_INT8`) follow the GBSA quantType=7 write contract: K is symmetrically quantized per (token, head) with `max|x|/127` scales (zero rows get 1.0), round-to-nearest-even, clipped to `[-127, 127]`; V is divided by the per-channel `v_scale` table with the same rounding. The K-scale entry lands at the `[page, head, token]` address of the slot, matching the eager `npu_scatter_nd_update_sk` fallback bit for bit; the eager `npu_dynamic_quant` truncates ties where the kernel rounds them, and each side stays self-consistent with the scale it writes.
- In the original kernel, `INDEX_INT8` and `KV_INT8` are `tl.constexpr`s, so BF16-only launches compile to the exact pre-INT8 product (verified bit-identical outputs). The kernel argument list always receives tensors for the ledger slots (`index_cache`/`key_cache` as dummies when unused), so the optional scales do not flip the kernel signature between `None` and tensor and create no extra specialization beyond the two-state constexprs and the int8 pointer dtypes.
- A forward without attention metadata only zeroes the attention output and does not touch the cache.
- No new environment variable. MoE, FlashComm, and speculative-decoding policy are unchanged.

## Origin and Differences

- **Origin**: Ascend PR #15772 and vLLM `fusedMiniMaxQNormRopeKVInsertKernel`. This implementation is independent of #15772 and targets current Ascend main.
- **Differences**: The operator lives in `ops/triton/msa` with the other MiniMax-M3 Triton kernels. Separate index projections are accepted without a concat or copy. Projection GEMMs stay on the original model path.

## Test Cases

```bash
pytest -q tests/ut/models/minimax_m3
pytest -q tests/e2e/pull_request/one_card/test_minimax_qknorm_rope_cache.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_minimax_qknorm_rope_cache_int8.py
```

Unit tests cover the fusion guard, fallback, dummy and fake forwards, separate index projections, and cache-insertion order. NPU tests cover 1 to 8192 tokens, several head layouts, partial and full RoPE, shuffled and negative slots, untouched cache regions, non-contiguous inputs, empty inputs, and graph replay after `positions` or slots change. A3 large-prefill validation additionally samples output/cache correctness and latency at 32768, 65536, 131072, and 262144 tokens. Dynamic-cache cases use 3, 64, 5392, and 8192 blocks. Two FP8 cases are skipped when A5 is not available.

The INT8 tests compare the C8 layouts against a two-step reference: a BF16-mode call of the same kernel provides the post-RoPE index/K rows (the quantization input the separate C8 path also uses), and a CPU `amax * (1/127)` + round-to-nearest-even chain provides the expected `(scale, int8)` pair (the main-cache V entries divide out the static per-channel table first). Scales and untouched-slot behavior (int8 stays 0, ledgers stay at their 1.0 initialization) are compared exactly; int8 entries are compared exactly except for a near-tie tolerance — a `|Δq| ≤ 1` difference is accepted only when the fp64 quotient is within `2^-16` of a `.5` boundary, because the on-device FP32 division is not IEEE-correctly-rounded and can flip the rounding direction of an exact tie (observed once in 64,896 elements; the pair stays self-consistent with the scale it was produced from, which is the scoring-op contract).

## Compilation and performance regression tests

The request-size test uses a fresh real JIT function in a single process. After
one warmup it independently varies launch token count, `NUM_SLOTS` (including
0, 1, and aligned/unaligned values), and cache capacity. It asserts that the
JIT dispatch cache still contains one variant and that the compilation entry
point was called only once. Cache writes also verify the changing runtime bound.
This checks actual specialization reuse rather than compilation time or disk
cache file counts.

The layout test warms nine layouts: dense, padded main/index projection rows,
strided positions, padded RoPE rows, independently padded K/V/index cache
blocks, and packed projection input. Each new layout creates one variant;
revisiting every layout with different request sizes creates none. Layout strides
remain compile-time parameters intentionally. Kernel reuse does not imply that
ACLGraph capture buckets or captured scalar arguments change automatically.

```bash
pytest -sv tests/e2e/pull_request/one_card/test_minimax_qknorm_rope_cache.py \
  -k 'compiled_variant or layout_variants'
pytest -sv tests/e2e/nightly/single_node/ops/test_minimax_qknorm_rope_cache_performance.py \
  -o junit_family=legacy --junitxml=/tmp/minimax-qk-performance.xml
```

The nightly test compares runtime `NUM_SLOTS` with a generated constexpr
reference that uses exactly the same kernel body. It checks bit-exact outputs
and cache writes, then alternates timing order across five samples. Measurements
use 20 captured calls and 10 replays with NPU Events, excluding compilation.
The 8/16-head cases cover 1, 4, 8, 16, 32, 64, 128, 192, 256 and 512 tokens with
5392 cache blocks. JSON records and JUnit properties include both timings and
the percentage change; no hardware-independent microsecond threshold is imposed.
Performance coverage lives in e2e rather than a separate `benchmarks/` script.

FP8-query tests compare the fused output byte-for-byte with the original BF16
query followed by native clamp and cast. They also check unchanged index query,
cache writes, saturation, empty/padded inputs, and graph replay with changed
positions. Special-value cases preserve NaN locations, saturate positive and
negative infinity to +/-448, and compare all non-NaN FP8 bits, including signed
zero. The `QUERY_FP8` constexpr and query pointer dtype introduce two
intentional output variants; request counts remain runtime bounds.

## Union prefill integration

Union prefill can consume the producer's FP8 main query directly. This moves
its clamp/cast into the existing producer store; it does not change the rounding
or quantization scheme. An unfused producer can still supply BF16 Q and use the
existing conversion in the attention wrapper.

For the CANN fused TopK producer, sparse indices are already contiguous int32,
with an ascending valid prefix and -1 padding. When CANN returns device counts,
the prefill adapter passes them directly to Union without CPU count preparation
or a host-to-device count copy. For indices-only CANN output, batch metadata
retains CPU sequence lengths and persistent device buffers. The first Union
layer lazily prepares each row's count as
`min(topk, ceil((context_length + query_offset + 1) / 128))`, copies it to the
device buffer once per batch, and reuses it across layers. When pinned memory is
available, each batch owns a distinct pinned host allocation retained by its
metadata until the asynchronous copy can finish. Different TopK widths have
separate device buffers. There is no additional device-to-host read or per-layer
count reduction. For the indices-only fallback, host count construction and its
once-per-batch host-to-device copy must be included when benchmarking the complete
path. Graph warmup must prepare fallback counts before capture; refresh them from
the new batch metadata before replaying a graph that uses those buffers.

Only the enabled CANN prefill producer with a supported fused TopK width and
matching single-selector output shape uses the CPU-count fallback. Packages
without fused TopK, unaligned TopK widths, Triton producers, and other selector shapes retain the
existing count/normalization fallback. The fast path does not sort or count
indices between IndexScore and UnionSparseGen. UnionSparseGen remains necessary
to build the union and its exact per-query causal mask before GBSA.

The Union tests check the real CANN count/sorting contract, unchanged Union
indices/counts/masks, attention output, and warmed graph replay on supported
NPUs. BF16 coverage runs on A3 and A5; FP8 coverage and the FP8-query producer
tests require A5. CPU mocks alone do not establish that contract or a speedup.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_minimax_union_prefill.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_minimax_qknorm_rope_cache_fp8.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_minimax_union_mixed_fp8.py
```

The same FP8-query tests are exposed to A5 PR CI through
`tests/e2e/pull_request/one_card/test_minimax_qknorm_rope_cache_fp8_a5.py`.
