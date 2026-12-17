# dflash2_grouped_conv

## Description

- **Function** Applies one side of the causal, input-dependent grouped convolution in a Qwen DFlash2 draft layer. The input tensors are read-only.
- **Formula** For token row `r` and channel `c`, let `g = c // group_size` and `p = r % block_size`. The result is the sum of `(base[t, c] + delta[r, t, g]) * x[r - t, c]` over taps `0 <= t <= min(p, taps - 1)`. Both taps use the current row's coefficients.
- **Algorithm flow** Each program processes one request and a tile of 1,024 channels. It loads both base vectors once and keeps the previous activation within the program. For each row it reads contiguous group coefficients, broadcasts them across each group and accumulates in FP32. The first row uses only tap zero. A partial final request skips rows beyond the input.
- **Supported modes** Eager execution and ACL graph replay, verified on Ascend A3.

## Parameters

All parameters are required. Let `N` be the number of token rows, `H` the hidden size, `T` the tap count and `G = H // group_size`.

| Parameter | Input/Output/Attribute | Description | Fast path data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Token activations in request order | BF16 or FP16 | ND, [N, H] |
| `delta` | Input | Projected coefficients for the selected side | Same as x | ND, [N, T, G] |
| `base` | Input | Channel weights for the selected side | Same as x | ND, [T, H] |
| `block_size` | Attribute | Token rows per request | int | Scalar |
| `group_size` | Attribute | Channels sharing a coefficient | int | Scalar |
| Return value | Output | Convolved activations | Same as x | ND, [N, H] |

## Constraints

The Ascend `DFlashGroupedConv` layer calls `vllm::ascend_dflash2_grouped_conv` for both projection sides. The same tensor rules apply to every caller of this layer, including MLA. The operator registers a PrivateUse1 implementation and a fake implementation for tracing.

Inputs must reside on the same NPU and match the shapes above. Block size, group size and tap count must be positive and the group size must divide the hidden size. Invalid inputs raise an error. Empty inputs return an empty result without launching a kernel.

| Input property | Behavior |
| --- | --- |
| Matching BF16 or FP16, two taps, `H % 1024 == 0`, `1024 % group_size == 0` | Use the tiled Ascend kernel |
| Contiguous tensors or strided rows and taps with unit inner stride, including both `projection[:, side]` views | Preserve strides and storage offsets without copying |
| Non-unit innermost stride | Make only the affected inputs contiguous before selecting either kernel |
| Partial final request | Process its valid rows without reading the previous request |
| Other valid configurations, including H=1536 or three taps | Call the upstream vLLM grouped convolution |

In standard Qwen DFlash2, block sizes 4, 8, 16 and 32 correspond to 3, 7, 15 and 31 proposed tokens plus one anchor. The checkpoint must support the chosen proposal length.

The grid has `ceil(N / block_size) * (H / 1024)` programs. Tile count and group size are compile-time parameters. The row count, block size and input strides are runtime parameters. Each program stops at the earlier of the request boundary and the end of the input. A two-iteration unroll reduces loop overhead without generating a separate kernel for each request width or partial block.

A previously compiled `dflash_head` can still reference the upstream operator. When upgrading in place, use a fresh `VLLM_CACHE_ROOT` and check that the profiler reports `_ascend_dflash2_grouped_conv_kernel`.

## Origin and Differences

- **Origin** The reference operator is `vllm.model_executor.models.qwen3_dflash2.dflash2_grouped_conv`. The Qwen kernel uses the same two-tap coefficient broadcast introduced in [#25784](https://github.com/vllm-project/vllm-ascend/pull/25784) and adapted for MLA in [#26297](https://github.com/vllm-project/vllm-ascend/pull/26297).
- **Differences** The MLA kernel in #26297 processes one row per channel tile. The Qwen kernel processes all rows of a request in each tile. It combines [request-local reuse](https://github.com/vllm-project/vllm-ascend/pull/26961) with [channel tiling](https://github.com/vllm-project/vllm-ascend/pull/26978). Each tile reads its group coefficients contiguously, avoiding repeated per-channel indexing. A 5,120-channel layer uses five tiles per request.

## Test Cases

Run the single-card tests from the repository root. They compare both projection sides against an independent FP32 reference and check dispatch, strided inputs, partial requests, graph replay and request boundaries.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dflash2_grouped_conv.py
```
