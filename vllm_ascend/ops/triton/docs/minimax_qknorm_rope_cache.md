# MiniMax-M3 QK normalization, RoPE and cache insertion

## Description

- **Function**. `minimax_qknorm_rope_cache` prepares main and index queries
  and inserts main K/V and index K into paged caches. V bypasses normalization
  and rotation. The operator is specific to MiniMax-M3 sparse attention.
- **Production caller**. `MiniMaxM3SparseAttention._run_fused_sparse_attention`
  calls the [Python wrapper](../msa/minimax_qknorm_rope_cache.py) after the
  projections and before index scoring. The caller waits for transferred
  caches before writing and orders the writes before the transfer window.
- **Formula**. For each head of Q, K, index Q and index K, compute
  `z = BF16(x * rsqrt(sum(x * x) / D + eps) * (1 + weight))` in FP32
  before the indicated cast. Split the first R lanes of z into equal
  halves a and b. For the cosine and sine vectors c and s at the row's
  position, the rotated prefix is `[a*c - b*s, b*c + a*s]`. Copy the
  remaining lanes unchanged. Round the A5 main Q and K through BF16 before
  FP8 saturation or compact K encoding.
- **Supported modes**. The MiniMax-M3 caller accepts BF16 NPU projections,
  D = 128, matching main and index dimensions, equal norm epsilons, NeoX
  rotation and at most 262144 rows including padding. The cyclic path
  supports BF16 and INT8 cache configurations on supported devices,
  including A3. FP8 with an MXFP4 indexer requires the Ascend 950 family
  (A5). The indexer checks `DeviceAdaptorFamily.FP8_OPTIMIZED` at construction.
  A2 support for the A5 path is N/A.

### Algorithm flow

1. Read either one packed projection or two views with separate row strides.
   Normalize and rotate each query and key. Write Q for all projection rows,
   including padding. The scorer consumes only the actual index query rows.
2. Resolve main and index slots independently. A negative slot skips only
   its own cache write. Never read either map beyond the active prefix.
3. Write dense K/V or the supplied compact views. A8C4 stores two E2M1
   values per byte and one BF16 scale per 16 lanes. The scale is
   `BF16(max(abs(x)) / 6)`, or one for a zero group. Divide in FP32 and
   round to nearest even. A 128-lane head uses 64 data bytes and 16 scale
   bytes. Data and scales occupy separate regions of the same physical page.
4. With MXFP4 scales, encode the BF16-rounded index Q/K in groups of 32
   lanes using scale algorithm 0. Write E2M1 pairs and E8M0 scale bytes
   directly. Each row has H local or replicated index queries and **one**
   index key, independent of the main KV head count. For incompatible index
   layouts the model materializes BF16 index Q/K and calls the native packing
   and insertion adapter instead.
5. The model passes the result to the indexer and sparse attention. The
   existing `vllm::minimax_m3_fused_sparse_forward` custom op accepts
   `(qkv, positions, attn_output, layer_name, index_qk=None) -> None`.
   It declares `attn_output` mutable. The fake implementation returns
   `None`. Layer-owned cache mutations happen through the forward context
   inside the opaque call. See the [registration](../../../models/minimax_m3/msa_m3.py)
   and [model dispatch](../../../models/minimax_m3/minimax_m3.py).

### A3 BF16 and INT8 tiling

On A3, the model enables `tile_decode` for pure decode and `tile_prefill`
for pure prefill. Eligible batches process multiple rows per program in
the cyclic kernel. Q uses up to four rows per tile. The grid has
`min(T // Q_ROWS, vector_core_count)` programs, with `Q_ROWS = 1` on the
scalar path. The main and index caches use independent slot masks. Mixed
batches, partial tiles and unsupported layouts keep scalar execution.

### A5 MXFP4 tiling

The model selects in-kernel index packing for FP8-backed main caches,
matching actual main and index lengths, R = 64 and contiguous managed MXFP4
pages with H in {1, 2, 4}. The tiled kernel requires 128-token main pages
and 8 or 16 Q heads per local KV head. Decode uses FP8 Q. It accepts
compact A8C4 views or dense FP8 main K/V with contiguous token, head and
lane dimensions. Other supported layouts use the cyclic kernel.

Decode assigns Q tiles per KV group and index tiles once per row range.
Multi-head KV programs process all local KV heads of a row together.
The initial KV tile targets eight vectors. The scheduler checks the
available vector cores and widens Q from four to eight rows, then KV
to four rows, when that saves a wave within the first two waves.
Larger grids retain smaller tiles to keep the work balanced.

A single KV group can split off compact V writes or pair Q and index
work. With one index head, paired programs can use four-row compact KV
tiles when they fit in a wave. Six-row Q and index tiles with eight-row
KV tiles can also avoid a second wave.

Each token-major KV tile checks the live slots on device. Consecutive valid
rows can use a bulk write per plane. A C4 tile may not cross a page's
scale region. A gap between dense pages also breaks physical continuity.
These cases, partial tiles and scattered slots use masked row stores.
Replaying a graph rechecks adjacency and the two independent slot maps.
For compact head-major views, head `h` at slot `s` uses row
`128 * h + s % 128` within page `s // 128`. Masked stores use separate
page strides for packed bytes and BF16 scales. With one KV head the two
orders coincide.

Dense FP8 prefill with one KV head and one index Q head uses a fixed grid.
Q tiles hold eight rows. Index and KV tiles grow from 32 to 64 rows when
one 32-row tile per core no longer covers the input. The two cache loops
distribute their remaining tiles from opposite ends of the grid. With
wide tiles, each core gets a contiguous range of Q tiles. The core
processing a partial KV tile gets less Q work to offset masked accesses.
The kernel checks consecutive positions on each KV tile before loading
RoPE rows in bulk. Changed positions on replay use the same check.
Prefill with two or four local KV heads uses the flat grid with 8 query,
8 index and 4 KV rows per tile. BF16 queries keep their full range.
Only FP8 output uses the saturation step. Other supported prefill layouts
use the cyclic kernel.

### Storage and compilation

The tiled call uses one launch and no temporary global workspace. Main Q
uses `T * Q * D` bytes in FP8. Packed index Q and its caller-provided
scales use `T * H * (64 + 4)` bytes. These output buffers remain live
through their consumers. The model owns the cache pages. For single-head
compact batches containing prefill with at least 2048 active tokens, the
existing cyclic path stages two BF16 rows of width D per active token,
then packs in tiles of 64 rows. At 8192 active tokens this costs 4 MiB.

Both entry kernels keep `NUM_TOKENS` and `NUM_SLOTS` as runtime scalars
with `do_not_specialize`. A grid change alone does not compile a variant.
The wrapper selects tiles and launch options for warmup and execution.
There is no separate warmup registration or upstream kernel override.
Warm each layout and schedule used by a graph bucket before capture.
A replay can change tensor contents, but captured scalar bounds are fixed.

| Tiled compile inputs | Reason |
| --- | --- |
| `IQ_HEADS`, `GROUPS`, `Q_PER_KV` | Determine projection offsets, vector widths and head ownership |
| `INPUT_STRIDE`, `INDEX_INPUT_STRIDE`, `INDEX_OFFSET`, `POSITION_STRIDE`, `COS_SIN_STRIDE` | Select packed or split addressing and RoPE loads |
| `PK_BLOCK`, `PV_BLOCK`, `SK_BLOCK`, `SV_BLOCK`, `COMPACT_A8C4`, `HEAD_MAJOR` | Locate each data and scale plane including page gaps and head order |
| `EPS`, `INDEX_I32`, `KV_I32` | Fix normalization and select safe address widths from allocation sizes and page strides |
| `Q_TILE`, `INDEX_TILE`, `KV_TILE`, `PREFILL`, `SPLIT_V`, `PAIR_QI` | Determine local tensor sizes, loops and program roles |
| Pointer dtypes, alignment classes and scalar types | Affect the Triton signature even when runtime lengths do not specialize |
| `enable_fp_fusion=False`, `multibuffer=False`, `hfusion_enable_multiple_consumer_fusion=True` | Preserve rounding and the tested buffer and fusion schedule |

The cyclic kernel also specializes on head and rotary widths, block sizes,
per-plane strides, materialization, cache and query formats, staging and
the presence of the MXFP4 scale pair. It disables FP fusion. On A3,
`ROWS` selects the tile height and multi-row launches disable multibuffering.
The optional prefill packing launch uses fixed tile and page strides. Changing capacity
without changing address width or layout does not require a new tiled
schedule. Changing backend, target or compiler options can invalidate a
cached binary.

## Parameters

T denotes projection rows, A active rows, Q main query heads, G main KV
heads, H index Q heads, D head width, R rotary width, B tokens per main
page and P pages. The index cache has its own page count and page size.
All tensors belong to the same device. Optional entries state their mode.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `packed` | Input | Q, K, V and optionally index Q/K | BF16 | [T, (Q + 2G)D] plus (H + 1)D columns if combined |
| `index_packed` | Input | Optional separate index Q/K | BF16 | [T, (H + 1)D] |
| `cos_sin_cache` | Input | Cosine followed by sine | Floating | [positions, R] |
| `positions` | Input | Valid RoPE table indices | int32 or int64 | [T], row stride supported |
| `q_weight`, `k_weight`, `index_q_weight`, `index_k_weight` | Input | Gemma norm weights, BF16 for MXFP4 | Floating | Four contiguous [D] vectors |
| `key_cache`, `value_cache` | Input/output | Main pages updated in place | BF16, FP8 E4M3 or INT8 | [P, B, G, D], or [P, 128, G, 80] compact byte containers |
| `index_cache` | Input/output | Index K pages, omitted with `index_key_out` | BF16, FP8 E4M3, INT8 or uint8 | [pages, tokens, D], or [pages, 128, 64] MXFP4 |
| `slot_mapping`, `index_slot_mapping` | Input | Independent physical slot IDs | int32 or int64 | Two contiguous vectors of length at least A |
| `num_actual_tokens` | Attribute | A, between zero and T inclusive | int | Scalar |
| `num_q_heads`, `num_kv_heads`, `num_index_heads` | Attribute | Q, G and H on this rank | int | Scalars |
| `eps` | Attribute | Shared positive norm epsilon | float | Scalar |
| `query_fp8`, `query_dtype` | Attribute | Optional FP8 store and explicit output dtype | bool, optional torch dtype | Scalars |
| `index_scale` | Input/output | Required for INT8 index K | FP32 | Contiguous, one scale per physical index slot |
| `k_scale` | Input/output | Dynamic INT8 K scales | FP32 | [P, G, B] |
| `v_scale` | Input | Static INT8 V scales | FP32 | Contiguous [G, D] |
| `index_key_out`, `index_query_out` | Output | Optional materialized keys and query buffer for native packing | BF16 | Contiguous [T, D] and [T, HD] |
| `a8c4_cache` | Output | Optional packed K, V, K scales and V scales | uint8, BF16 | Two [P, 128, G, 64] and two [P, 128, G, 8] views. Tiled writes also accept [P, G, 128, 64] and [P, G, 128, 8]. |
| `compact_a8c4`, `has_prefill` | Attribute | Compact-only K/V writes and presence of prefill | bool | Scalars |
| `tile_decode` | Attribute | Allow A3 pure decode tiling with independent slot masks | bool | Scalar, defaults to false |
| `tile_prefill` | Attribute | Allow A3 pure prefill tiling when the row count and layout are eligible | bool | Scalar, defaults to false |
| `mxfp4_scales` | Input/output | Optional pair of query and key scale buffers | uint8 E8M0 bytes | Contiguous [T, H, 4] and [pages, 128, 2, 2] |
| Returned main query | Output | Consumer-selected main Q | BF16 or FP8 E4M3 | [T, QD] |
| Returned index query | Output | BF16 for INT8 cache, packed bytes for MXFP4 | BF16, FP8 E4M3 or uint8 | [T, HD] or [T, H × 64] |

## Constraints

- The wrapper accepts D in {64, 128, 256} and positive even R up to D.
  MXFP4 requires D = 128 and R = 64. Projection and RoPE rows must have
  unit inner stride. Main K/V shapes and dtypes must match. Cache page
  strides may include gaps. The caller supplies in-range positions for
  every projection row and distinct, in-range nonnegative slots per map.
  On A3, tiled BF16 writes allow interleaved K/V pages. For multi-page
  caches, K and V must share strides `(S, D, D, 1)` with `S >= page_size * D`,
  so rows stay contiguous within each page. `D` is the head dimension.
- The first A entries of each map control cache writes. Query bounds use T.
  Masked slot loads return -1. Masked position loads return table row zero.
  An empty projection returns empty queries before any device launch.
- `query_fp8=True` requires FP8-backed main caches and a matching explicit
  dtype if supplied. Decode and Union prefill request FP8 Q on FP8-backed
  layers. Other prefill consumers keep BF16 Q. GBSA can reuse FP8 Q.
- Materialized index keys require `index_cache=None` and BF16 weights.
  An optional `index_query_out` requires `index_key_out`. Neither output
  buffer can be combined with direct MXFP4 packing.
- INT8 index K and main K use symmetric per-token scales of
  `max(abs(x)) / 127` per head, or one for a zero row. Index K first
  rounds through BF16. Main V uses a positive static per-channel scale.
  Quotients use FP32 division and nearest-even rounding before clipping
  to [-127, 127]. Both main scales must be supplied together for INT8.
- A forward without attention metadata zeroes the attention output and
  leaves the cache unchanged. No configuration switch is required.

## Origin and Differences

- **Origin**. The existing Ascend MiniMax-M3 operator follows the fused
  preparation pattern of vLLM's `fusedMiniMaxQNormRopeKVInsertKernel`.
  The model calls a local wrapper. It does not replace an upstream Triton
  symbol or add a public operator.
- **Differences**. The A5 implementation partitions projection work across
  vector cores in one tiled launch. It handles separate projections without
  concatenation, shares one index key across local KV heads and checks page
  continuity at runtime. The cyclic kernel retains the broader layout and
  precision support.

## Test Cases

The A5 tests use the cyclic BF16 materialization path plus native MXFP4
quantization and insertion as a differential reference. Compare packed
queries, scales, index keys and entire main and index caches byte for byte,
including untouched regions. A separate graph case uses an analytical
reference with identity rotation and inputs of both signs. It changes both
maps between replays, including a tile crossing slots 127 and 128, physically
short maps, negative destinations and padded query rows. The replay checks
both orders of the head and token axes against physical storage.

For floating outputs the [operator accuracy criteria](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md#reference-accuracy-criteria)
require at least 99% within the combined relative and absolute tolerances
and a bounded maximum absolute error. BF16 uses rtol and atol of 2^-6 and
a maximum error of 1. Packed data, index outputs, unchanged regions and the
A5 differential comparisons above require exact bytes.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/models/minimax_m3/test_fused_sparse_prepare.py \
    tests/ut/ops/triton/msa/test_minimax_qknorm_rope_cache.py
pytest -q tests/e2e/pull_request/one_card/test_minimax_qknorm_rope_cache.py
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_minimax_qknorm_rope_cache_int8.py
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_minimax_qknorm_rope_cache_fp8.py
```

The INT8 tests compare the C8 layouts against a two-step reference: a BF16-mode call of the same kernel provides the post-RoPE index/K rows (the quantization input the separate C8 path also uses), and a CPU `amax * (1/127)` + round-to-nearest-even chain provides the expected `(scale, int8)` pair (the main-cache V entries divide out the static per-channel table first). Scales and untouched-slot behavior (int8 stays 0, ledgers stay at their 1.0 initialization) are compared exactly; int8 entries are compared exactly except for a near-tie tolerance — a `|Δq| ≤ 1` difference is accepted only when the fp64 quotient is within `2^-16` of a `.5` boundary, because the on-device FP32 division is not IEEE-correctly-rounded and can flip the rounding direction of an exact tie (observed once in 64,896 elements; the pair stays self-consistent with the scale it was produced from, which is the scoring-op contract).

### Compilation and performance regression tests

The cyclic request-size test uses a fresh real JIT function in a single process. After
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
pytest -sv tests/e2e/pull_request/ops/test_minimax_qknorm_rope_cache_performance.py \
  -o junit_family=legacy --junitxml=/tmp/minimax-qk-performance.xml
```

The performance test compares runtime `NUM_SLOTS` with a generated constexpr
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

### Union prefill integration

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
pytest -q tests/e2e/pull_request/ops/singlecard_ops/triton/test_minimax_union_prefill.py
pytest -q tests/e2e/pull_request/ops/singlecard_ops/triton/test_minimax_qknorm_rope_cache_fp8.py
```

## Example

This single-rank A5 Decode example uses eight requests with eight rows
each, packed QKV and index projections, and dense FP8 main caches.
The first eight slots of each page belong to one request. Production
callers provide the model weights, RoPE table and scheduler slot maps.

```python
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache import minimax_qknorm_rope_cache

t, q_heads, kv_heads, index_heads = 64, 64, 4, 4
width = (q_heads + 2 * kv_heads + index_heads + 1) * 128
packed = torch.randn(t, width, device="npu", dtype=torch.bfloat16)
weights = [packed.new_zeros(128) for _ in range(4)]
positions = torch.arange(t, device="npu") % 8
angles = torch.randn(8, 32, device="npu")
rope = torch.cat((angles.cos(), angles.sin()), -1).bfloat16()
slots = torch.arange(t, device="npu") // 8 * 128 + positions
k, v = [torch.zeros(8, 128, kv_heads, 128, device="npu", dtype=torch.uint8).view(torch.float8_e4m3fn)
        for _ in range(2)]
index = torch.zeros(8, 128, 64, device="npu", dtype=torch.uint8)
qs = index.new_empty((t, index_heads, 4))
ks = index.new_zeros((8, 128, 2, 2))
q, iq = minimax_qknorm_rope_cache(
    packed, rope, positions, *weights, k, v, index, slots, slots,
    t, q_heads, kv_heads, index_heads, 1e-6, query_fp8=True, mxfp4_scales=(qs, ks),
)
assert q.shape == (64, 8192) and iq.shape == (64, 256)
```
