# DFlash2 two-tap grouped convolution

## Description

`DFlashGroupedConv._convolve` applies the input or output side of the draft layer's learned convolution. For channel `c` in row `r`, the coefficient of tap `t` is `base[t, c] + delta[r, t, c // group_size]`. The first tap scales the current row. The second scales the previous row only when `r % width != 0`. At the start of each request the kernel skips the previous load, so a nonfinite value in a preceding request cannot enter the result.

Each program handles 1024 channels in a row. It loads a coefficient adjustment once per group, broadcasts it over that group and accumulates products in FP32. It writes a new BF16 output and leaves the inputs unchanged.

## Parameters

| Parameter | Role | Type | Layout or meaning |
| --- | --- | --- | --- |
| `x` | Input | BF16 | Hidden states of shape `[rows, channels]` |
| `delta` | Input | BF16 | Projected coefficients of shape `[rows, 2, channels // group_size]` for one side |
| `base` | Input | BF16 | Base weights of shape `[2, channels]` for the selected side |
| `width` | Attribute | int | Positive number of query rows per request, from the active speculator |
| `group_size` | Attribute | int | Positive channels per group, dividing the hidden size |
| Result | Output | BF16 | Same shape as `x` |

## Constraints

The optimized path handles BF16 two-tap DFlash2 layers using a uniform causal window with the A3 MLA sink. The broadcast kernel requires complete channel tiles, groups that divide a tile, contiguous hidden states and base weights, and contiguous groups within each coefficient row. The row stride can include the other side of the projection. Other layouts use vLLM's grouped convolution with contiguous tensors. Other attention backends, tap counts, input types and CPU execution retain the existing tensor implementation. The number of requests and speculative width are independent of tensor parallelism.

## Origin and Differences

The reference is `dflash2_grouped_conv` in vLLM's `qwen3_dflash2.py`. The Ascend kernel adapts the two-tap implementation from #25784. It shares each coefficient across channels in a group and derives the group size and request width from the layer. A registered operator keeps the same dispatch during graph capture and eager execution.

## Test Cases

Existing checks cover convolution boundaries and nonfinite values across requests. They run on CPU. For NPU validation, compare both projected sides against vLLM's grouped convolution with the loaded draft weights and check row zero of each request independently.

```bash
pytest -sv tests/ut/spec_decode/test_dflash_anchor_first.py tests/ut/models/test_qwen3_dflash2.py
```

## Example

For a loaded DFlash2 layer with two taps and BF16 hidden states on NPU, the module selects the request width from its configuration.

```python
conv = layer.attention_conv
projected, output_coefficients = conv.prepare(hidden_states)
result = conv.finish(projected, output_coefficients)
```
