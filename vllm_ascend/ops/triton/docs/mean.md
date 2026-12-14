# mean

## Description

- **Location**: `vllm_ascend/ops/triton/batch_invariant/mean.py` — `mean_kernel`, 1:1 wrapper `mean_dim`, convenience wrapper `mean_batch_invariant`
- **Function**: Batch-invariant mean along a single dimension: reduces the input viewed as `(M, N, K)` over the middle (reduced) dimension `N` with a running scalar accumulator. Part of the batch-invariant Triton family adapted from vllm for NPU.
- **Formula** (per output element, computed independently):
    - `out[m, k] = (1 / N) · Σ_n x[m, n, k]` where the input is reshaped to `(M, N, K)` with `N` the reduced dimension (`M`/`K` are the products of the dims before/after it).
- **Algorithm flow** (one program per output element):
  1. Grid `(M * K,)`; program `pid` decodes `(m_idx, k_idx) = (pid // K, pid % K)` with a bounds check.
  2. Load `BLOCK_SIZE = 1024` elements at a time with a tail mask (`other=0.0`). Convert each chunk to fp32 before `tl.sum` and accumulate the partial sums in fp32.
  3. Divide by `N` and store the single output element.
- **Supported modes**: Atlas A2 and Atlas A3. Intended for the batch-invariant reduction path.

## Parameters

> [!NOTE]
> Only `input_` and `dim` are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `input_` | Input | Tensor of arbitrary rank; the dim before/after `dim` are folded into `M`/`K` | fp16 / bf16 / fp32 (signed integers are promoted to fp32 when `dtype=None`) | ND |
| `dim` | Input | Single dimension to reduce; negative values normalized by the wrapper | int32 | scalar |
| `keepdim` | Input | Whether the reduced dim is kept as size 1 (default `False`) | bool | scalar |
| `dtype` | Input | Output dtype. The default (`None`) preserves the floating-point input dtype. Accumulation uses fp32. | torch.dtype or None | attribute |
| `output` | Output | Mean over `dim`, shape `input.shape` with `dim` removed (or size 1 if `keepdim`) | requested or inferred dtype | ND |

## Constraints

- `mean_batch_invariant` accepts `dtype=None` (default, preserve floating input dtype) or `torch.float32` and forwards it to `mean_dim` for a single dimension.
- For multiple dimensions or an empty dimension list (all dimensions), `mean_batch_invariant` divides the fp32 sum by the element count before casting the mean to the output dtype.
- `BLOCK_SIZE = 1024` is fixed; arbitrary `N` handled by masking.
- Only for inference on NPU.

## Origin and Differences

- **Origin**: Adapted from vllm's `model_executor/layers/batch_invariant.py` (`mean_kernel` / `mean_dim`, registered upstream as the `aten::mean.dim` batch-invariant implementation); the kernel body and `(M, N, K)` view are carried over essentially unchanged (#5517).
- **Differences**:
    - The kernel explicitly promotes each chunk to fp32 to avoid overflowing a low-precision partial sum.
    - The NPU facade does not register this implementation for `aten::mean.dim`. It uses the AscendC `npu_reduce_sum_batch_invariant` op for sum reductions.

## Test Cases

The test guards the 1:1 wrapper against `torch.mean` on fp32 CPU, across fp16/bf16/fp32, dimensions exercising multi-block reduction tails, negative `dim`, and `keepdim` (`(3, 1031, 17)` dim 1, `(5, 7, 2051)` dim -1 keepdim, `(2051, 3)` dim 0 keepdim), with unified tolerances (`rtol=2e-3, atol=2e-2` for fp16; `2e-2, 5e-2` for bf16; `1e-4, 1e-4` for fp32). The sibling `test_mean_batch_invariant_multiple_dims` covers the convenience wrapper's multi-dim fallback.

`test_mean_batch_invariant_single_dim_dtype` checks that `mean_dim` and `mean_batch_invariant` both preserve the fp32 result of averaging 2048 and 2050 when `dtype` is omitted.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_batch_invariant_ops.py -k test_mean
```
