# pad_rows

Copy retained rows and zero-fill appended rows.

[Implementation](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/pad_rows.py#L19) · [Caller](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/kimi_k3/kimi_k3.py)

## Description

`pad_rows(x, num_pad_rows)` pads or crops trailing rows of a matrix.
It returns a fresh contiguous `[T + num_pad_rows, H]` tensor
with the input dtype. One kernel copies retained rows bit for bit and
zero-fills appended rows, processing up to 4096 elements per program.

## Parameters

| Parameter | Meaning |
| --- | --- |
| `x` | NPU matrix with shape `[T, H]`. |
| `num_pad_rows` | Rows to append or crop. Must be at least `-T`. |

## Constraints

- Requires Triton and two-dimensional NPU inputs without gradients.
- Supports FP16, BF16, FP32, INT8, INT32, INT64 and BOOL matrices.
- Noncontiguous and NZ inputs are converted to contiguous ND. NZ negative views are unsupported.
- Empty outputs return without a kernel launch.

## Origin and differences

Replaces `F.pad(x, (0, 0, 0, num_pad_rows))` before reduce-scatter in
`AscendSharedExperts`, combining valid-row copying and zero filling.

## Test cases

Tests cover bit-exact copying, graph replay, layouts, dtypes and empty outputs.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_pad_rows.py
```
