# Static W8A8 projection input quantization

The optional Triton kernel converts the input to static W8A8 linear projections
matching the `.o_proj` suffix (`enable_oproj_triton_quant`) or the
`.indexer.wq_b` suffix (`enable_indexer_q_triton_quant`) to contiguous INT8.
Set either option in `--additional-config`. Both default to `False`. Already
quantized activations, non-matching suffixes (such as `out_proj` or `wo_b`),
and non-static schemes keep their existing paths.

The operator takes the activation `x`, the stored reciprocal scale `reciprocal`,
and `offset`. It implements the rounding, non-finite conversion, and saturation
of `torch_npu.npu_quantize(x, reciprocal, offset, torch.qint8, -1, False)`.
Scale and offset remain runtime tensor arguments, including during ACLGraph
replay. Both direct linear execution and overlap preparation call the same
custom op (`torch.ops.vllm.ascend_triton_projection_quantize`), while the GEMM
and output reduction use the existing W8A8 implementation.

## Inputs, tiling, and JIT warmup

- **Fast-path admission**: contiguous 2D `[M, K]` activations with dtype in
  `{bfloat16, float16, float32}` and non-internal NPU storage format
  (`not is_internal_npu_format(x)`). Empty inputs (`x.numel() == 0`) return an
  empty contiguous INT8 tensor directly. Inputs outside the fast path fall back
  to `torch_npu.npu_quantize(x, reciprocal, offset, torch.qint8, -1, False)`
  with the caller's original parameter tensors unchanged.
- **Scalar parameter broadcast**: because static W8A8 activation quantization is
  per-tensor, the kernel loads element `0` from `reciprocal` and `offset` once
  per program and broadcasts it across the 2D `[M, K]` tile (compatible with
  both `repeat(K)` parameter vectors and 1-element scalar tensors).
- **Resource-aware 2D tiling**: vector core count and Unified Buffer capacity
  are read via `vllm_ascend.ops.triton.triton_utils` (`get_vectorcore_num`,
  `get_ub_size_bytes`). Small-row batches (`M < vector_cores`) avoid splitting
  UB-sized rows across excess cores. Column splits use whole `BLOCK_COLS`
  tiles, so column offsets from each row start are multiples of 32 bytes.
  Row partitions cover disjoint ranges (for narrow widths not divisible by 32,
  adjacent INT8 rows written by different cores may share a 32-byte address
  line, which requires verification on target hardware).
- **Dynamic shapes, pointer alignment, and startup warmup**: `num_rows`,
  `num_cols`, `row_factor`, `column_factor`, and `column_cores` are runtime
  scalars marked `do_not_specialize`, and `x_ptr`, `reciprocal_ptr`, and
  `offset_ptr` are marked `do_not_specialize_on_alignment`, keeping the
  compile-key space `O(1)` across dynamic prefill token counts and contiguous
  offset views. `StaticQuantizeKernel` inherits `AscendTritonJitKernel` and
  registers reachable `(x_dtype, param_dtype, block_rows, block_cols,
  full_columns)` keys during `process_weights_after_loading` (including both
  local and full input widths when PCP weight sharding is active).

## Verification

Compare INT8 outputs bit-for-bit against `torch_npu.npu_quantize` across
decode/prefill shapes, fractional parameters, RNE ties, saturation, non-finite
values, fallback paths, startup warmup coverage without runtime recompilation,
and ACLGraph replay after in-place parameter updates:

```sh
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_static_projection_quantize.py
pytest -q tests/ut/ops/test_static_quantize_tiling.py
pytest -q tests/ut/quantization/methods/w8a8/test_w8a8_static.py
```
