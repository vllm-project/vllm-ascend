# MiniMax-M3 QK norm, RoPE and KV cache insertion

## Description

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
- **Location**: [Python wrapper and kernels](../msa/minimax_qknorm_rope_cache.py). [MiniMaxM3SparseAttention](../../../models/minimax_m3/minimax_m3.py) calls the wrapper after projection and before index scoring.
- **Formula**: For Q, K, index Q and index K, compute `z = BF16(x * rsqrt(mean(x * x) + eps) * (1 + weight))` in FP32 before the cast. Rotate the first R lanes as NeoX halves `[a*cos - b*sin, b*cos + a*sin]`. V bypasses both operations.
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
  1. The cyclic kernel uses `min(num_tokens // Q_ROWS, vector_core_count)` programs, with `Q_ROWS=1` on the scalar path. Each program handles tokens cyclically and vectorizes Q/K and index Q/K along contiguous head rows. The four normalization weights and Gemma scales are prepared before the token loop and reused across its iterations.
  2. Cos/sin is loaded from the RoPE cache by `positions`. The RoPE lookup requires no separate gather.
  3. INT8 index mode (`index_scale` given): the post-RoPE FP32 index K is rounded through BF16 and back — matching the separate A8C8 path, which quantizes the post-Rope BF16 tensor — then the per-token abs-max scale is computed (`max|x| * (1/127)`, zero-amplitude tokens get 1.0), values are rounded to nearest-even (hand-written because Triton's float-to-int cast truncates), clipped to `[-127, 127]`, and the int8 row plus its scale are stored in the same launch.
  4. INT8 main-cache mode (`k_scale`/`v_scale` given): main K is quantized per (token, head) and V is divided by the static per-channel `v_scale` table in-register, per the GBSA quantType=7 write contract.
  5. The model calls this through the opaque op `minimax_m3_fused_sparse_forward`, then runs the indexer and sparse attention. The original cache-insertion path is not called again.
- **Supported modes**: BF16 NPU input, main and index head dimension 128, at most 262144 tokens including graph padding. Packed `[Q | K | V | index Q | index K]` projections and separate QKV/index projections are both supported. The main K/V caches may additionally be INT8 (GBSA quantType=7 KV cache with the `k_scale` ledger and static `v_scale` table), and the index cache may independently be INT8 with its C8 cache-spec FP32 scale companion. Other shapes keep the existing prepare path.

### A5 MXFP4 tiling

The [indexer](../../../models/minimax_m3/msa_m3.py) requires an Ascend 950
device for MXFP4. Fused packing requires 128-wide heads, 64 rotary lanes,
FP8-backed main caches, matching active row counts and contiguous MXFP4
index pages. The model supplies `mxfp4_scales` when these conditions hold.
Each token has one index key and 1, 2 or 4 local or replicated index queries.
The kernel packs BF16-rounded index Q/K in groups of 32 lanes using scale
algorithm 0. The indexer receives only the active prefix of Q and its scales,
including on padded prefill. Other index layouts use native packing.

The tiled kernel requires 128-token main pages and 8 or 16 Q heads per KV
head. It accepts compact A8C4 views or dense FP8 pages with contiguous
token, head and lane dimensions. Other supported layouts use the cyclic kernel.

- Dense prefill with one KV head, one index head and FP8 Q assigns eight Q
  rows per tile. KV and index tiles grow from 32 to 64 rows above 32 rows
  per vector core. The two loops distribute their tails from opposite ends.
- Prefill with two or four KV heads uses 8 Q, 8 index and 4 KV rows per tile.
  Non-Union prefill keeps BF16 Q. Only FP8 output uses saturation.
- Decode uses FP8 Q. The wrapper selects tile sizes from the row count,
  head counts and vector core count. A single KV group can pair Q with
  index work or schedule compact V writes separately.

Each token-major KV tile checks the live slots on device. Consecutive valid
rows can use a bulk write per plane. A C4 tile may not cross a page's
scale region. A gap between dense pages also breaks physical continuity.
These cases, partial tiles and scattered slots use masked row stores.
Replaying a graph rechecks adjacency and the two independent slot maps.
For compact head-major views, head `h` at slot `s` uses row
`128 * h + s % 128` within page `s // 128`. Masked stores use separate
page strides for packed bytes and BF16 scales. With one KV head the two
orders coincide.

The tiled kernel uses a single launch without temporary global workspace.
FP8 Q and packed index Q with scales occupy `T * Q * D` and `T * H * 68`
bytes respectively. Warm each layout and schedule before graph capture.
A replay can change positions and slots but retains captured scalar bounds.

| Tiled compile inputs | Reason |
| --- | --- |
| `IQ_HEADS`, `GROUPS`, `Q_PER_KV` | Determine projection offsets, vector widths and head ownership |
| `INPUT_STRIDE`, `INDEX_INPUT_STRIDE`, `INDEX_OFFSET`, `POSITION_STRIDE`, `COS_SIN_STRIDE` | Select packed or split addressing and RoPE loads |
| `PK_BLOCK`, `PV_BLOCK`, `SK_BLOCK`, `SV_BLOCK`, `COMPACT_A8C4`, `HEAD_MAJOR` | Locate each data and scale plane including page gaps and head order |
| `EPS`, `INDEX_I32`, `KV_I32` | Fix normalization and select safe address widths from allocation sizes and page strides |
| `Q_TILE`, `INDEX_TILE`, `KV_TILE`, `PREFILL`, `SPLIT_V`, `PAIR_QI` | Determine local tensor sizes, loops and program roles |
| Pointer dtypes, alignment classes and scalar types | Affect the Triton signature even when runtime lengths do not specialize |
| `enable_fp_fusion=False`, `multibuffer=False`, `hfusion_enable_multiple_consumer_fusion=True` | Preserve rounding and the tested buffer and fusion schedule |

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

- `NUM_SLOTS` and `NUM_TOKENS` are runtime scalars with `do_not_specialize`, so varying the actual token count or loop bound does not create a specialization for each value.
- Cache capacity can change the tiled kernel's address width. Main and index block sizes may differ on the cyclic path.
- Cache writes use the actual tensor strides, including block padding.
  On A3, tiled BF16 writes allow interleaved K/V pages. For multi-page
  caches, K and V must share strides `(S, D, D, 1)` with `S >= page_size * D`,
  so rows stay contiguous within each page. `D` is the head dimension.
- Slots outside `num_actual_tokens`, and negative slots, do not update a cache. The caller must keep valid slots in range and must not write the same destination twice in one call.
- Normalization accumulates in FP32 and rounds back to BF16 before RoPE. Main K is rounded to the model dtype before the cache store. FP8 E4M3 caches are clamped to ±448 before the store.
- `query_fp8=True` requires FP8 main caches. Decode and Union prefill request FP8 Q on FP8-backed layers. Other prefill consumers keep BF16 Q.
- The GBSA wrapper reuses an already-FP8 query without another clamp or cast. This is independent of the compiler `fuse_qknorm_rope` pass.
- INT8 index mode quantizes the post-RoPE index K after an FP32→BF16→FP32 round trip, so its input to quantization is bit-identical to the BF16 cache path. Rounding is round-to-nearest-even: quotients go through `tl.div_rn` (IEEE-correctly-rounded division) and `tl.extra.cann.libdevice.nearbyint` (half-to-even), then clip to `[-127, 127]`; a zero-amplitude token yields a scale of exactly 1.0. The `(int8 value, scale)` pair is self-consistent, which is the contract the scoring op requires.
- INT8 main caches (`KV_INT8`) follow the GBSA quantType=7 write contract: K is symmetrically quantized per (token, head) with `max|x|/127` scales (zero rows get 1.0), round-to-nearest-even, clipped to `[-127, 127]`; V is divided by the per-channel `v_scale` table with the same rounding. The K-scale entry lands at the `[page, head, token]` address of the slot, matching the eager `npu_scatter_nd_update_sk` fallback bit for bit; the eager `npu_dynamic_quant` truncates ties where the kernel rounds them, and each side stays self-consistent with the scale it writes.
- A forward without attention metadata only zeroes the attention output and does not touch the cache.
- No new environment variable. MoE, FlashComm, and speculative-decoding policy are unchanged.

## Origin and Differences

- **Origin**: Ascend PR #15772 and vLLM `fusedMiniMaxQNormRopeKVInsertKernel`. This implementation is independent of #15772 and targets current Ascend main.
- **Differences**: The operator lives in `ops/triton/msa` with the other MiniMax-M3 Triton kernels. Separate index projections are accepted without a concat or copy. Projection GEMMs stay on the original model path.
- **A5**: The tiled kernel partitions Q, index and KV work across vector cores. It shares one index key across KV groups and leaves the existing A3 BF16/INT8 tiling in the cyclic kernel.

## Test Cases

The CPU test checks that tiled prefill and decode select the page order of
the compact views and return the expected query shapes and dtypes. It mocks
the kernel launch. The A5 prefill test compares the single-head path with
cyclic BF16 materialization followed by native MXFP4 quantization and insertion.
For multi-head device validation, compare both page orders byte for byte,
including scales and untouched slots. Change both slot maps between replays
and include slots 127 and 128, negative destinations and padded query rows.

For floating outputs the [operator accuracy criteria](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md#reference-accuracy-criteria)
require at least 99% within the combined relative and absolute tolerances
and a bounded maximum absolute error. BF16 uses rtol and atol of 2^-6 and
a maximum error of 1. Packed data, index outputs, unchanged regions and the
A5 differential comparisons above require exact bytes.

```bash
pytest -q tests/ut/models/minimax_m3
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/ops/triton/msa/test_minimax_qknorm_rope_cache.py
pytest -q tests/e2e/pull_request/one_card/test_minimax_qknorm_rope_cache.py
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_minimax_qknorm_rope_cache_int8.py
```

Unit tests cover the fusion guard, fallback, dummy and fake forwards, separate index projections, and cache-insertion order. NPU tests cover 1 to 8192 tokens, several head layouts, partial and full RoPE, shuffled and negative slots, untouched cache regions, non-contiguous inputs, empty inputs, and graph replay after `positions` or slots change. A3 large-prefill validation additionally samples output/cache correctness and latency at 32768, 65536, 131072, and 262144 tokens. Dynamic-cache cases use 3, 64, 5392, and 8192 blocks. Two FP8 cases are skipped when A5 is not available.

The INT8 tests compare the C8 layouts against a two-step reference: a BF16-mode call of the same kernel provides the post-RoPE index/K rows (the quantization input the separate C8 path also uses), and a CPU `amax * (1/127)` + round-to-nearest-even chain provides the expected `(scale, int8)` pair (the main-cache V entries divide out the static per-channel table first). Scales and untouched-slot behavior (int8 stays 0, ledgers stay at their 1.0 initialization) are compared exactly; int8 entries are compared exactly except for a near-tie tolerance — a `|Δq| ≤ 1` difference is accepted only when the fp64 quotient is within `2^-16` of a `.5` boundary, because the on-device FP32 division is not IEEE-correctly-rounded and can flip the rounding direction of an exact tie (observed once in 64,896 elements; the pair stays self-consistent with the scale it was produced from, which is the scoring-op contract).

## Compilation and performance regression tests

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
