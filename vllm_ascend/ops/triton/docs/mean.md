# mean

## Description

- **Location**: `vllm_ascend/ops/triton/batch_invariant/mean.py` — `mean_kernel`, `_mean_last_dim_kernel`, single-axis wrapper `mean_dim`, dispatch wrapper `mean_batch_invariant`
- **Function**: Batch-invariant mean along a single dimension: reduces the input viewed as `(M, N, K)` over the middle (reduced) dimension `N` with a running scalar accumulator. Part of the batch-invariant Triton family adapted from vllm for NPU.
- **Formula** (per output element, computed independently):
    - `out[m, k] = (1 / N) · Σ_n x[m, n, k]` where the input is reshaped to `(M, N, K)` with `N` the reduced dimension (`M`/`K` are the products of the dims before/after it).
- **Algorithm flow** (one program per output element):
  1. Grid `(M * K,)`; program `pid` decodes `(m_idx, k_idx) = (pid // K, pid % K)` with a bounds check.
  2. Load `BLOCK_SIZE = 1024` elements at a time with a tail mask (`other=0.0`). Convert each chunk to fp32 before `tl.sum` and accumulate the partial sums in fp32.
  3. Divide by `N` and store the single output element.
- **Supported modes**: Atlas A2 and Atlas A3. With Triton available, batch-invariant mode registers `mean_batch_invariant` for `aten::mean.dim` on NPU.

### Contiguous last-axis reductions

For contiguous inputs with fewer than 2³¹ elements, the last-axis kernel reads one row per program and writes directly into the final output. Both kernels use the same fp32 reduction in `_mean_row`. The grid determines how many rows to process and never changes the summation order within a row.

The first call compiles the kernel for the current NPU and input/output dtype pair. The cached kernel takes the row width as a runtime int32 and makes no pointer alignment assumptions. It receives fresh tensors and uses the current stream on every launch. Other layouts use the strided kernel.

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

- For nonempty fp16, bf16 and fp32 tensors, `mean_batch_invariant` preserves the input dtype by default and supports explicit fp16, bf16 and fp32 outputs.
- A missing or empty dimension list reduces all axes. Multiple axes are reduced in descending order with `mean_dim`, keeping intermediate results in fp32. Only the final reduction writes the requested output dtype.
- Scalars, empty inputs and types outside the Triton path use the separate native `aten::mean.out` overload to avoid recursive dispatch.
- `BLOCK_SIZE = 1024` is fixed; arbitrary `N` handled by masking.
- Only for inference on NPU.

## Origin and Differences

- **Origin**: Adapted from vllm's `model_executor/layers/batch_invariant.py` (`mean_kernel` / `mean_dim`, registered upstream as the `aten::mean.dim` batch-invariant implementation); the kernel body and `(M, N, K)` view are carried over essentially unchanged (#5517).
- **Differences**:
    - The NPU implementation promotes loaded tiles in the kernel instead of creating a full fp32 input copy.

## Test Cases

The test guards the single-axis wrapper against `torch.mean` on fp32 CPU, across fp16/bf16/fp32, dimensions exercising multi-block reduction tails, negative `dim`, and `keepdim` (`(3, 1031, 17)` dim 1, `(5, 7, 2051)` dim -1 keepdim, `(2051, 3)` dim 0 keepdim), with unified tolerances (`rtol=2e-3, atol=2e-2` for fp16; `2e-2, 5e-2` for bf16; `1e-4, 1e-4` for fp32). The sibling `test_mean_batch_invariant_multiple_dims` covers the dispatch wrapper's multi-axis reduction.

`test_mean_batch_invariant_single_dim_dtype` checks that `mean_dim` and `mean_batch_invariant` both preserve the fp32 result of averaging 2048 and 2050 when `dtype` is omitted.

`test_mean_batch_invariant_dispatch` enables batch-invariant mode in a fresh process, checks that `torch.mean` reaches the registered implementation, and verifies that eight fp16 values of 10000 produce a mean of 10000. Batch-size tests compare the same sample alone and in a larger batch, including unaligned contiguous views and widths spanning multiple blocks. A strided view checks the general path.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_batch_invariant_ops.py -k test_mean
```
