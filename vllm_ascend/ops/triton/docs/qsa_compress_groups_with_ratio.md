# QSA compressed-key preparation

## Description

- **Implementation**: `qsa_compress_groups_with_ratio` wraps
  `_compress_qsa_groups_kernel` in `vllm_ascend/ops/triton/qwen4_exp/qsa.py`.
- **Caller**: Qwen QSA Indexer `_update_and_compress`.
- **Algorithm**: launches a 1D persistent grid capped at the physical AIV core
  count (`min(rows, get_vectorcore_num())`), assigning each core a contiguous
  span of rows (keeping all cores balanced when `compress_ratio` divides core
  count) and hoisting invariant norm weights and MRoPE masks once per core.
  Non-group rows with invalid output slots skip pooling, history-ring loads,
  normalization, and rotary lookup early. Active rows pool a completed group
  via a single unified `tl.static_range(COMPRESS_RATIO)` per-slot FP32
  accumulation loop over current chunk keys and historical ring slots, sharing
  one compiled variant across contiguous and strided `qk.split(...)` views.
  Ordinary mode returns pooled keys and the first token's positions. Supplying
  `compressed_cache` additionally computes
  `normalized = pooled * rsqrt(mean(pooled**2) + eps) * (1 + weight)` (using
  2D `[1, BLOCK_D]` `axis=1` reduction to match `triton_qsa_rmsnorm_mrope` and
  segmented QSA caches on Atlas A5), applies partial MRoPE via scalar INT64
  position loads, contiguous 1D rotary-table loads, and
  `extract_slice`/`insert_slice` (zero `tl.gather` or indirect rotary-table
  gathers), and writes directly to BF16 or INT8 C8 (`FUSE_C8_STORE=True`)
  compressed slots. BF16 intermediate rounding matches the decomposed path.
- **Devices**: requires NPU and Triton (Atlas A2/A3/A5). Runtime row/request/block
  counts, cache capacities, and outer strides are listed in `do_not_specialize`
  while inner unit strides stay specialized for contiguous 1D vector DMA,
  yielding zero serving recompilations across varying batch sizes.

## Parameters

| Parameter | Role | Shape / meaning |
| --- | --- | --- |
| `raw_keys` | Input | `[rows, 1, head_dim]` current keys |
| `raw_positions` | Input | int64 `[rows, 1, 3]` positions |
| `compressor_state_cache` | Input | `[blocks, ring_size, 1, head_dim]` historical keys |
| `compressor_state_block_table` | Input | 2D per-request ring block IDs |
| `token_to_req`, `query_start_loc` | Input | Row owners and cumulative request boundaries |
| `logical_positions`, `compressed_slots` | Input | One position and output slot per row |
| `compress_ratio` | Attribute | Positive pooling ratio, no larger than the state ring |
| `rope_cache` | Optional input | int64 `[blocks, ring_size, 1, 3]`; absent means logical positions |
| `norm_weight`, `rotary_cache` | Optional inputs | BF16 `[128]` and `[cache_rows, 64]`; required in fused mode |
| `compressed_cache` | Optional input/output | BF16 `[pages, page_size, 1, 128]` or INT8 C8 `[pages, page_size, 1, 132]`, written in place |
| `norm_eps` | Attribute | RMS epsilon, default `1e-6` |
| Return | Output | Ordinary: `(pooled, first_positions)`; fused: `None` |

## Constraints

- Fused mode requires BF16, head dimension 128, rotary dimension 64,
  and interleaved MRoPE sections `[11, 11, 10]`.
- Both modes use the same ratio-parameterized pooling loop. The model uses
  `can_fuse_qsa_compress_norm_store` for the tensor contract and its existing
  Norm/RoPE predicate for rotary semantics; other valid layouts retain the
  decomposed normalization/store path.
- Norm weights are contiguous; the rotary table is nonempty with contiguous
  width. Weights, rotary table and output cache share the raw-key dtype/device.
  Cache strides are passed explicitly; metadata follows the model's device-local
  request/slot contract.
- Empty rows launch no kernel. Rotary positions are clamped to cache bounds;
  invalid output slots are masked. Active output slots must be unique and output
  storage must not alias the raw inputs or rings.
- The kernel only reads raw K/position rings. The caller must update them after
  compression completes on an ordered stream or equivalent dependency, including
  graph replay, so one row cannot overwrite history needed by another.

## Specialization and Compilation Analysis

### White-Box Parameter Specialization Table

| Parameter | Kind | Compile-Time Cardinality | Rationale |
| --- | --- | --- | --- |
| `num_rows`, `num_source_rows`, `num_compressor_state_blocks`, `num_requests`, `rotary_cache_rows`, `compressed_num_slots` | Runtime (`do_not_specialize`) | 1 (dynamic) | Eliminates serving recompilations across varying token counts, source-map capacities, request counts, and KV cache capacities |
| `stride_raw_row`, `stride_raw_positions_row`, `stride_raw_positions_dim`, `stride_compressor_state_block`, `stride_compressor_state_token`, `stride_rope_block`, `stride_rope_token`, `stride_compressor_state_table_req`, `stride_compressed_slots`, `stride_pooled_row`, `stride_positions_row`, `rotary_cache_stride`, `compressed_stride_block`, `compressed_stride_token`, `compressed_scale_stride_block`, `compressed_scale_stride_token` | Runtime (`do_not_specialize`) | 1 (dynamic) | Supports dynamic outer layouts, strided slot mappings, transposed `[3, T]` positions, INT8 C8 scale strides, and KV page capacities without recompiling |
| `stride_raw_dim`, `stride_compressor_state_dim`, `stride_pooled_dim`, `stride_positions_dim`, `COMPRESSED_STRIDE_DIM` | Specialized inner unit strides | 1 (unit) | Preserves contiguous 1D vector DMA along `HEAD_DIM` |
| `COMPRESSOR_STATE_SIZE`, `COMPRESS_RATIO`, `HEAD_DIM`, `BLOCK_D`, `LOAD_ROPE_POSITIONS`, `USE_SOURCE_ROW_MAP`, `FUSE_NORM_STORE`, `FUSE_C8_STORE`, `C8_QMAX`, `C8_SMIN`, `NORM_EPS` | `tl.constexpr` | Fixed per model/mode | Enables static loop unrolling (`tl.static_range`) and dead-code elimination of unfused/unmapped/non-C8 paths without layout-dependent variants |

### Black-Box Compilation Count Verification

| Scenario (`HEAD_DIM=128, COMPRESS_RATIO=4, FUSE_NORM_STORE=True`) | Dynamic `num_rows` Sweep | Startup Compiles | Serving Recompiles |
| --- | --- | --- | --- |
| Fused compression + Norm/MRoPE + store (contiguous & strided `raw_keys`) | `3, 12, 21, 96, 384` | 1 | 0 |

## Origin and Differences

Extends the existing QSA pooling kernel with fused Norm/MRoPE/cache stores,
avoiding pooled intermediates and separate normalization/store launches.
Raw-ring updates and downstream Indexer scoring/TopK remain outside the kernel.

## Test Cases

`test_qsa_compress_groups_with_ratio.py` compares against pooling followed by the existing
Norm/MRoPE and cache store with exact BF16 equality. Cases cover chunk sizes
1/4/7, strided rings, optional positions, invalid slots, empty rows, graph replay
and repeated ring updates. Foriv reported 9 passes on A3 at commit `5c0b6728`;
this is prior operator evidence, not a current-head or model-accuracy result.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_compress_groups_with_ratio.py
```
