# dflash2_grouped_conv

## Description

- **Function** Applies one side of the causal, input-dependent grouped convolution in a Qwen DFlash2 draft layer. The input tensors are read-only.
- **Formula** For token row `r` and channel `c`, let `g = c // group_size` and `p = r % block_size`. The result is the sum of `(base[t, c] + delta[r, t, g]) * x[r - t, c]` over taps `0 <= t <= min(p, taps - 1)`. Both taps use the current row's coefficients.
- **Algorithm flow** Each program handles 1,024 adjacent channels of a single row. For each tap, load 64 contiguous coefficients, reshape the base weights to 64 groups of 16 channels, broadcast the coefficients across each group, and accumulate in FP32. Skip the previous-token load at the start of each request. Store the result in BF16.
- **Supported modes** Eager execution and ACL graph replay, verified on Ascend A3.

## Parameters

All parameters are required. Let `N` be the number of token rows, `H` the hidden size, `T` the tap count and `G = H // group_size`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Token activations in request order | BF16 | ND, [N, H] |
| `delta` | Input | Projected coefficients for the selected side | BF16 | ND, [N, T, G] |
| `base` | Input | Channel weights for the selected side | BF16 | ND, [T, H] |
| `block_size` | Attribute | Token rows per request, including the anchor | int | Scalar |
| `group_size` | Attribute | Channels sharing a coefficient | int | Scalar |
| Return value | Output | Convolved activations | BF16 | ND, [N, H] |

## Constraints

- The standard Qwen DFlash2 decoder selects this operator on Ascend A2 and A3. MLA layers, other speculators and other devices keep their existing implementation.
- Inputs reside on the same NPU. The optimized path requires BF16, two taps, a group size of 16 and a hidden size divisible by 1,024.
- Supported `block_size` values are 4, 8, 16 and 32. These correspond to 3, 7, 15 and 31 proposed tokens plus one anchor in standard Qwen DFlash2. The checkpoint must also support the chosen proposal length. Other valid configurations use the upstream DFlash2 operator.
- Each request starts on a block boundary. Empty input returns an empty result without launching a kernel.
- Selecting `projection[:, side]` preserves the original row stride and any storage offset. Only inputs with non-unit innermost stride need a contiguous copy.
- The number of requests affects the launch grid only. The request width, channel tile and tiles per row are compile-time constants. Changing the request width selects a separate Triton specialization. The operator has a fake implementation for graph capture.
- A previously compiled `dflash_head` can still reference the upstream operator. When upgrading in place, use a fresh `VLLM_CACHE_ROOT` and check that the profiler reports `_ascend_dflash2_grouped_conv_kernel`.

## Origin and Differences

- **Origin** The vLLM `vllm.model_executor.models.qwen3_dflash2.dflash2_grouped_conv` operator and the [two-tap implementation for MLA](https://github.com/vllm-project/vllm-ascend/pull/26297) on the v0.34.0 release branch.
- **Differences** The Ascend kernel reads a contiguous group of coefficients once per tile and tap. Broadcasting inside the tile avoids repeated scalar loads for each channel. The kernel accepts separate row and tap strides and handles all batch sizes with the same tile geometry.

## Test Cases

Run the single-card accuracy tests from the repository root. They use an independent per-request FP32 reference and cover the 5,120-channel draft layers, both projection sides, request boundaries, empty input, strided views and fallback configurations.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dflash2_grouped_conv.py
```
