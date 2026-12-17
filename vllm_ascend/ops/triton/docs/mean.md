# mean

## Description

With Triton available, batch-invariant mode registers `mean_batch_invariant` from
`vllm_ascend/ops/triton/batch_invariant/mean.py` for `aten::mean.dim` on NPU.
The adapter calls `vllm.model_executor.determinism.batch_invariant.mean_batch_invariant`.
Upstream converts the input to FP32 and reduces one axis at a time in descending
order using its own `mean_dim` and `mean_kernel`. This keeps each intermediate
mean in FP32, even when the sum would overflow FP16.

## Parameters

| Parameter | Description |
| --- | --- |
| `input_` | Input tensor. The upstream path handles nonempty, nonscalar FP16, BF16 and FP32 tensors. |
| `dim` | Reduction axes. Negative axes are supported. `None` and an empty list reduce all axes. |
| `keepdim` | Keep reduced axes with size one. Defaults to `False`. |
| `dtype` | Output dtype. Defaults to the input dtype for floating-point inputs. |

## Constraints

- The adapter rejects out-of-range and duplicate axes before upstream normalizes them.
- For an explicit FP16 or BF16 output, the adapter requests FP32 from upstream and casts the final result once.
- Scalars, empty tensors and other input or output types use native `aten::mean.out` to avoid recursive dispatch.
  This also avoids launching a zero-sized grid for empty outputs.

## Test Cases

The A2 and A3 tests cover single-axis and multi-axis accuracy, FP16 overflow,
public `torch.mean` dispatch, batch invariance and NPU compatibility cases.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_batch_invariant_ops.py -k test_mean
```
