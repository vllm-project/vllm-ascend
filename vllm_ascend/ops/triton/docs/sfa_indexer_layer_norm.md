# SFA indexer key LayerNorm

## Description

`strided_indexer_layer_norm(x, norm)` normalizes the key slice in
`AscendSFAIndexerBackend._project_k` before rotary embedding. Each Triton
program reads two rows at their original stride and computes
`(x - mean) / sqrt(variance + eps) * weight + bias` in FP32. Each row has
its own mean and population variance over 128 channels.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Key view | BF16 | ND `[T, 128]`, column stride 1, row stride at least 128 |
| `norm` | Attribute | vLLM `LayerNorm`, epsilon `1e-6` | FP32 weight and bias | Contiguous ND `[128]` on the input device |
| Return | Output | Fast-path key on the input device | BF16 | Contiguous ND `[T, 128]` |

## Constraints

The A3 fast path supports 1–32 rows on the ordinary SFA indexer with an
unquantized indexer cache and PCP and DCP sizes of one. It runs during target
decode graph capture with `FULL_DECODE_ONLY` or `FULL_AND_PIECEWISE`.
Other configurations, unsupported tensors, custom module dispatch, forward
hooks, gradients and NPU autocast use `norm(x)`.

## Origin and Differences

The general `layer_norm_fwd_npu` also supports strided input. This specialization
uses a two-row tile and writes only the normalized key. Row count and row stride
are runtime arguments. The kernel leaves the input and parameters unchanged.

## Test Cases

The A3 test compares BF16 output bitwise with the original LayerNorm, including
odd row counts, nonzero offsets and graph replay after changing inputs and bias.
The unit tests cover dispatch, hardware selection and the projection tail.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_sfa_indexer_layer_norm.py
pytest -q tests/ut/attention/test_indexer.py tests/ut/device/test_hardware_profile.py
```
