# quantize_indexer_query

## Description

- **Function**: Quantizes DeepSeek V4.1 DSA Indexer queries `[num_tokens, num_heads, 128]` into symmetric per-head `INT8` values (`[-127, 127]`) and `FP16` per-head scales consumed by `npu_quant_lightning_indexer_v3` (QLI). Provides both the standalone query quantization entry point (`quantize_indexer_query`) and the fused entry point (`launch_fused_indexer_quant_and_weights`), which combines query `INT8` quantization with raw weight scaling and `FP16` cast (`4 -> 1` kernel launch) on eligible non-PCP Atlas A2/A3 paths.
- **Formula**:
    - Flatten leading dimensions into `num_rows = num_tokens * num_heads` rows of width `HEAD_DIM = 128`.
    - Per-row `FP16`-rounded scale with subnormal floor `MIN_SCALE = 2^-24`:
      `scale_r = max(float32(float16(div_rn(max_c |query_{r,c}|, 127.0))), 2^-24)`.
    - Symmetric round-to-even `INT8` query quantization:
      `quantized_{r,c} = int8(clamp(nearbyint(div_rn(float32(query_{r,c}), scale_r)), -127.0, 127.0))`, storing `float16(scale_r)` to `scale`.
    - Fused raw-weight scaling (`launch_fused_indexer_quant_and_weights` only):
      `out_weights_r = float16(float32(raw_weights_r) * weights_scale)`.
- **Algorithm flow** (processed row by row, independently):
  1. Derive tile count from the single kernel tile constant `BLOCK_ROWS = 16`: `num_blocks = cdiv(num_rows, BLOCK_ROWS)`, `grid = min(num_blocks, get_vectorcore_num())`, and `blocks_per_core = cdiv(num_blocks, grid)` so each vector core writes aligned 32-byte groups of `FP16` scales/weights without cache-line sharing across cores.
  2. Promote block and row/column coordinates (`tl.program_id(0)`, `tl.arange(0, BLOCK_ROWS)`, `tl.arange(0, HEAD_DIM)`) to `tl.int64` prior to multiplication so large prefill/flattened row counts cannot overflow 32-bit offsets.
  3. For each masked `BLOCK_ROWS x 128` tile, load `query` in `FP32`, compute the `FP16`-rounded row scale with `MIN_SCALE` protection for all-zero heads, round-to-even via `tl.extra.cann.libdevice.nearbyint`, store `INT8` `quantized` and `FP16` `scale`, and (in the fused entry point) load `raw_weights`, multiply by `weights_scale` in `FP32`, and store `FP16` `out_weights`.
- **Supported modes**: Atlas A2 and Atlas A3 (`packed_cache_ops is None`) in both NPU eager execution and ACLGraph (`NPUGraph`) capture/replay. 950PR&950DT packed-cache paths (`packed_cache_ops is not None`) use dedicated A5 packed-cache quantization/prologue operators and are N/A for the fused entry point; PCP (`prefill_context_parallel_size > 1`) retains the unfused `quantize_indexer_query` path and skips fused warmup registration at startup.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `query` | Input | RoPE-applied Indexer query tensor `[num_tokens, num_heads, 128]` (made contiguous if strided) | bf16 / fp16 / fp32 | ND |
| `raw_weights` | Input (`launch_fused_indexer_quant_and_weights` only) | Unscaled Indexer head weights `[num_tokens, num_heads]` produced by `weights_proj` (made contiguous if strided) | bf16 / fp16 / fp32 | ND |
| `weights_scale` | Input (attribute, fused only) | Scalar multiplier `head_dim^-0.5 * n_heads^-0.5` applied in `FP32` before `FP16` store | float (fp32 scalar) | scalar |
| `quantized` | Output | Symmetric `INT8` quantized query `[num_tokens, num_heads, 128]` | int8 | ND, contiguous |
| `scale` | Output | Per-head quantization scale `[num_tokens, num_heads]` | fp16 | ND, contiguous |
| `out_weights` | Output (`launch_fused_indexer_quant_and_weights` only) | Scaled Indexer head weights `[num_tokens, num_heads]` consumed by QLI | fp16 | ND, contiguous |

The underlying JIT owners `QuantizeIndexerQueryKernel` and `FusedQuantizeIndexerQueryAndWeightsKernel` specialize only on input dtypes and `HEAD_DIM = 128` (`BLOCK_ROWS = 16`, `QUANT_MAX = 127.0`, `MIN_SCALE = 2^-24`), marking `num_rows`, `blocks_per_core`, and `weights_scale` in `do_not_specialize` for dynamic token counts and declarative `AscendTritonJitKernel` startup warmup.

## Constraints

- `query.ndim` must be `3` and `query.shape[-1]` must equal `128` (`INDEX_HEAD_DIM`).
- For `launch_fused_indexer_quant_and_weights`, `raw_weights.numel()` must equal `num_rows = query.shape[0] * query.shape[1]`.
- Empty token batches (`num_rows == 0`) return empty contiguous output tensors of the contract dtypes without launching a device program.
- Non-contiguous `query` and `raw_weights` views are supported via `.contiguous()` normalization in the launch wrappers.
- During ACLGraph capture/replay, output tensor allocations returned at capture time remain address-stable across replays with varying input magnitudes (including all-zero rows).

## Origin and Differences

- **Origin**: Developed from scratch in `vllm_ascend/ops/triton/quantize_indexer_query.py` for the DeepSeek V4.1 DSA Indexer (`vllm_ascend/models/deepseek_v41/indexer.py` and `vllm_ascend/attention/dsa_v41.py`).
- **Differences**:
    - NPU adaptation for performance: `launch_fused_indexer_quant_and_weights` fuses `raw_weights.float() * weights_scale -> float16` into the `INT8` query quantization pass (`4 -> 1` kernel launch), tiles rows by `BLOCK_ROWS = 16` (`32`-byte aligned `FP16` stores per core) across available vector cores, and uses `tl.int64` indexing before multiplication;
    - Modified for `vllm-ascend` stream-role and warmup integration: integrates with `AscendTritonJitKernel` startup warmup (skipping fused registration when `prefill_context_parallel_size > 1` or `packed_cache_ops is not None`) and supports role-based stream placement (`aux_stream` overlap on `is_kv_source=True` layers vs direct `main_stream` execution on `is_kv_source=False` layers).

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_quantize_indexer_query.py
pytest -sv tests/ut/ops/test_quantize_indexer_query.py
```

The single-card NPU suite verifies bit-exact (`rtol=0`, `atol=0`) parity of `quantize_indexer_query` and `launch_fused_indexer_quant_and_weights` against both the CPU FP32/FP16 reference oracle and the unfused NPU `quantize_indexer_query` + `(raw_weights.float() * weights_scale).to(torch.float16)` path across DeepSeek V4.1 inference shapes (`tokens` `0..4096`, `heads` `32/64`), non-tile-aligned tail blocks with all-zero heads (`(3, 7, 128)` = 21 rows), half-way rounding ties, subnormal/overflow scales, non-contiguous views, and `NPUGraph` capture/replay.
