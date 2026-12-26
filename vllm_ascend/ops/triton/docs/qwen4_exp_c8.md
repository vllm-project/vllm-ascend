# Qwen4 Exp A2/A3 INT8 C8 query preparation and cache writes

## Description

On Ascend A2 and A3, Qwen3.8-Flash-Next (`Qwen4Exp`) ModelSlim INT8 C8
checkpoints store main QSA attention K/V in 128-token NHD or HND INT8 kernel pages
with dynamic FP32 K scales (`[P, H, 128, 1]`) and calibrated per-channel FP32 V
scales (`[H, D]`), while `QuantLightningIndexerV2` (`quant_mode=2`) stores
compressed 128-channel INT8 keys and FP16 scales in `[P, 32, 1, 132]` pages.
The single-operator modules [qsa_c8_prepare.py](../qwen4_exp/qsa_c8_prepare.py),
[quantize_qsa_query.py](../qwen4_exp/quantize_qsa_query.py),
[prepare_qli_query.py](../qwen4_exp/prepare_qli_query.py),
[prepare_qli_metadata_inputs.py](../qwen4_exp/prepare_qli_metadata_inputs.py),
[store_qsa_c8_kv_rows.py](../qwen4_exp/store_qsa_c8_kv_rows.py), and
[store_qsa_c8_rows.py](../qwen4_exp/store_qsa_c8_rows.py) fuse pre-indexer/C8 preparation (see [qsa_c8_prepare.md](qsa_c8_prepare.md)), quantize GBSA and indexer queries,
prepare TND metadata inputs when needed, and fuse paged INT8 cache writes.

## Parameters

### quantize_qsa_query(query)

| Parameter | Direction | Shape and dtype | Meaning |
| --- | --- | --- | --- |
| `query` | Input | BF16 `[N, H, D]` | Main QSA query (`D` in `{128, 256}`) |
| `codes` | Output | INT8 `[N, H, D]` | Symmetric per-token/head quantized query |
| `scales` | Output | FP32 `[N, H]` | `max(abs(x)) / 127` clamped to `eps` |

### prepare_qli_query(query) and prepare_qli_metadata_inputs(...)

| Parameter | Direction | Shape and dtype | Meaning |
| --- | --- | --- | --- |
| `query` | Input | BF16 `[N, H_q, 128]` | Indexer query (`0 < H_q <= 64`) |
| `padded_codes` | Output | INT8 `[N, H_pad, 128]` | Quantized query padded to `{4, 8, 16, 32, 64}` |
| `padded_scales`, `weights` | Output | FP16 `[N, H_pad]` each | Per-head FP16 scales (`1.0` on pad) and `1 / sqrt(128)` weights (`0.0` on pad) |

`prepare_qli_metadata_inputs(block_table, token_to_req, query_positions, sequence_lengths, compress_ratio)`
materializes `cu_query`, `visible_groups` and row-major `row_table` for the
per-token TND QLI fallback.

### store_qsa_c8_kv_rows(...) and store_qsa_c8_rows(...)

| Parameter | Direction | Shape and dtype | Meaning |
| --- | --- | --- | --- |
| `key_cache`, `value_cache` | In-place output | INT8 `[P, 128, H, D]` or `[P, H, 128, D]` | Strided 128-token NHD or HND K/V views |
| `key_scales` | In-place output | FP32 `[P, H, 128, 1]` (or `[P, H, 128]`) | Head-major dynamic K scales |
| `slots` | Input | Integer `[S]` (contiguous or strided) | Physical token slots; slots outside `[0, 128 * P)` are skipped |
| `keys`, `values` | Input | BF16 `[N, H, D]` each | Normalized/rotated K and projected V |
| `v_scale` | Input | FP32 `[H, D]` | Static per-channel V scale |

### Symmetric rounding for dynamic Q and K

The Qwen4Exp GBSA and Lightning Indexer wrappers prepare queries in
`models/qwen4_exp/gbsa.py` and `models/qwen4_exp/lightning_indexer.py`.
The model's `qsa.py` writes main K and compressed indexer K. Compression
can write the indexer page directly or use the standalone store below.

For finite BF16 inputs promoted to FP32, a device division on A3 can move
the quotient across a half-integer by one FP32 step. The shared
`round_c8_symmetric` helper locates a nearby half-step using the row
reciprocal multiplied by `(127 - 0.25) / 127`. This limits the outer
half-steps to +/-126.5 so their products stay finite at BF16 maximum.
Clearing the low eight significand bits splits the positive FP32 scale
into two parts. The helper subtracts both products before rescaling the
residual with the original reciprocal and rounding to nearest even.
Callers clamp to [-127, 127] and cast to INT8.

`store_qsa_c8_rows(compressed_cache, slots, rows)` writes strided
`[P, 32, 1, 132]` indexer pages when not already fused into
`qsa_compress_groups_with_ratio`.

The main query, indexer query, and both fused and standalone indexer key
writes use the same symmetric rounding helper. Indexer codes use the FP32
scale before it is packed as FP16. Static value quantization is unchanged.

## JIT specialization and compilation counts

The table estimates variants for fixed dtypes, alignment, backend and
compiler options. It does not report measured cache misses. Changing the
helper source can invalidate cached callers. Its constants are local to
the expression and introduce no launch arguments or separate warmup keys.

Dynamic batch counts, pool capacities, and outer tensor strides in the new C8
kernels are annotated with `do_not_specialize=(...)`, avoiding Triton's `== 1`
and `% 16 == 0` value-specialization variants across batch sizes while keeping
unit inner-dimension strides specialized for contiguous vector DMA and keeping
`tl.constexpr` axes tied to static model geometry:

| Kernel | `tl.constexpr` specialization axes | Expected variants for the indicated geometry |
| --- | --- | --- |
| `_qsa_c8_prepare_kernel` (`qsa_c8_prepare.py`) | Main/Indexer head dimensions, rotary geometry, `SEPARATE_INDEXER_INPUT`, `WRITE_BF16_QKV`, `FUSE_MAIN_C8_QUERY`, `FUSE_MAIN_C8_KV_STORE`, `FUSE_QLI_QUERY` | `<= 2` per TP geometry (`1` for Union prefill, `1` for non-Union INT8 GBSA / decode) |
| `_quantize_c8_query` | `DIM`, `BLOCK_ROWS`, `QUANT_MAX`, `SCALE_MIN` | `0` when fused into `qsa_c8_prepare` or `prepare_qsa_gbsa_inputs`, `1` (`DIM=256, BLOCK_ROWS=16`) otherwise |
| `_quantize_qli_query_blocked` | `HEADS`, `PADDED_HEADS`, `DIM`, `BLOCK_ROWS`, `HEAD_WEIGHT`, `QUANT_MAX`, `SCALE_MIN` | `1` per TP geometry (e.g. `HEADS=4, PADDED_HEADS=4, DIM=128, BLOCK_ROWS=32`) |
| `_store_c8_kv_rows` | `PAGE`, `HEADS`, `DIM`, `BLOCK`, `EVEN_DIM`, `QUANT_MAX`, `SCALE_MIN` | `1` (`PAGE=128, HEADS=1, DIM=256`) |
| `_store_c8_rows` | `PAGE`, `DIM`, `BLOCK`, `EVEN_DIM`, `QUANT_MAX`, `SCALE_MIN` | `0` when fused into `_compress_qsa_groups_kernel`, `1` (`PAGE=32, DIM=128`) otherwise |
| `_compress_qsa_groups_kernel` (`qsa.py`, `FUSE_C8_STORE=True`) | `COMPRESSOR_STATE_SIZE`, `COMPRESS_RATIO`, `HEAD_DIM`, `BLOCK_D`, `LOAD_ROPE_POSITIONS`, `FUSE_NORM_STORE`, `FUSE_C8_STORE`, rotary/cache geometry | `<= 9` combined variants (`num_rows` and `num_requests` each independently specialize on `{1, %16, generic}`, i.e. up to `3 x 3` per pool geometry, plus BF16 variant if draft MTP layer is skipped) |
| `_restore_int8_pages` (`union_cache.py`) | `HEADS`, `HND`, `DIM`, `COL_BLOCK`, `EVEN_DIM`, `PAGE_SIZE`, `ROWS`, `USE_RESTORE_INDICES` | `<= 2` (`USE_RESTORE_INDICES` in `{False, True}` on prefill producer; `0` on decode) |
| `_scatter_current` (`union_cache.py`) | `HEADS`, `HND`, `PAGE_SIZE`, `DIM`, `COL_BLOCK`, `EVEN_DIM` | `1` on prefill producer (`0` on decode) |
| `_prepare_qli_metadata_inputs_kernel` | `TABLE_BLOCK`, `COMPRESS_RATIO` | `0` on A2/A3 when the request-batched path is selected (`mask_mode=3`); `1` only when the per-token TND fallback runs (e.g. PCP context or empty/out-of-range row sets), `TABLE_BLOCK = next_pow2(max_pages)` |

## Constraints

- Supported on Ascend A2 and A3 (`910B` / `910C`) with Triton Ascend.
- Runtime INT8 C8 execution requires CANN >= 9.3.0 with a `cann_ops_transformer`
  operator package supporting GBSA `quant_mode=7` (`INT8_QK_DYNAMIC_V_STATIC`)
  and `quant_lightning_indexer` / `quant_lightning_indexer_metadata`
  `quant_mode=2` (`num_heads_q` in `[1, 64]`).
- All query, KV, and fused/unfused indexer quantization kernels use `tl.div_rn`
  and `nearbyint` in FP32 so halfway values match PyTorch round-to-nearest-even.
- Valid destination slots within one cache-store launch must be distinct;
  negative or out-of-range graph-padding slots leave cache memory untouched.
- Graph capture and replay are supported for fixed tensor shapes and strides.

## Origin and differences

Developed for vLLM-Ascend Qwen4Exp A2/A3 INT8 C8 execution alongside
[qsa.md](qsa.md) and [union_cache.md](union_cache.md). Unlike the legacy
32-head-minimum padding, `prepare_qli_query` tiles `H_pad` to `{4, 8, 16, 32, 64}`
so TP-sharded 4-head and 8-head indexers avoid redundant Cube/Vector work.

## Test cases

For each dynamic row, compare INT8 codes exactly against CPU FP32
`round(x / scale).clamp(-127, 127)` with ties to even. Use the encoding
scale before packing. The query tests obtain the FP32 scale
from the main query wrapper for the same input. Recomputing the scale on
CPU can shift a tie by one ULP and tests a different operation.
The query cases cover 16 x 256 main heads and 4 x 128 indexer heads,
signed half-steps, zero rows, the scale floor and finite BF16 extremes.
The cache tests cover both main layouts and compare complete fused and
standalone indexer pages byte for byte.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_c8.py
```
