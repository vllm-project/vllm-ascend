# gdn_packed_conv

## Description

- **Function**: Performs the four-tap GDN decode and MTP verification causal 1D convolution (`causal_conv1d_update_qkv`) and writes separate contiguous `Q`, `K`, and `V` tensors directly in `[1, tokens, heads, head_dim]` layout, avoiding intermediate concatenated outputs and three downstream `Slice` copies per layer.
- **Formula**: For request token `t` and channel `c`:
  `y[t, c] = silu(bias[c] + sum_{k=0..3} weight[k, c] * x_window[t, k, c])` (or identity when `activation=None`).
- **Algorithm flow** (processed per `(request, 256-channel tile)` program):
  1. Each program handles one request and one 256-channel tile belonging strictly to `Q`, `K`, or `V`.
  2. Reads three history taps from `conv_state` (at the accepted cursor when `num_accepted_tokens` is provided) and up to four token rows from `x` using runtime `x_token_stride` so strided projection views (such as `QKV` slices of a `QKVZ` projection) require no `.contiguous()` copy.
  3. Updates `conv_state` in place after an intra-program barrier and writes the activated `Q`, `K`, or `V` tile directly to its target output tensor.
- **Supported modes**: Atlas A3 (`HardwareCapability.GDN_PACKED_DECODE_CONV`); other devices retain the existing `causal_conv1d_update` / `causal_conv1d_update_varlen` update path.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Token-major QKV input `[tokens, qkv_dim]` | BF16 | 2D ND with `stride(-1) == 1` (row gap supported) |
| `conv_state` | Input/Output | Per-slot convolution history `[slots, state_len, qkv_dim]` (`state_len >= max_query_len + 2`) | BF16 | Non-overlapping channel-last ND |
| `weight` | Input | Depthwise 4-tap convolution weights `[4, qkv_dim]` | BF16 | Contiguous 2D |
| `bias` | Input | Optional channel bias `[qkv_dim]` or `None` | BF16 | Contiguous 1D |
| `activation` | Attribute | `"silu"` / `"swish"` or `None` | `str \| None` | Scalar |
| `conv_state_indices` | Input | Slot index per request `[num_reqs]` | INT32 / INT64 | Contiguous 1D |
| `query_start_loc` | Input | Cumulative token offsets `[num_reqs + 1]` | INT32 | Contiguous 1D |
| `num_accepted_tokens` | Input | Optional accepted-token count per request `[num_reqs]` | INT32 / INT64 | Contiguous 1D |
| `key_dim`, `value_dim`, `head_k_dim`, `head_v_dim` | Attribute | GDN head geometry (`key_dim`, `value_dim` multiples of `256` and divisible by `head_k_dim`, `head_v_dim`) | `int` | Scalar |
| Return value | Output | `(q, k, v)` in `[1, tokens, heads, head_dim]` | BF16 | Contiguous 4D |

## Constraints

- `x`, `conv_state`, and `weight` must be BF16 on NPU with `x.stride(-1) == 1`, non-overlapping `conv_state` strides, and 256-aligned `key_dim` / `value_dim`.
- Supports multi-token decode and MTP verification batches (`total_tokens >= 2`, up to 4 query tokens per request). Single-token (`total_tokens == 1`) and adaptive variable-length verification fall back to `causal_conv1d_update` / `causal_conv1d_update_varlen`.
- `x_token_stride` is passed as a runtime integer scalar (`do_not_specialize=["x_token_stride"]`) to avoid Triton JIT recompilation across different `QKVZ` row strides.

## Origin and Differences

- **Origin**: Adapted from `vllm_ascend/ops/triton/mamba/causal_conv1d.py` for Qwen3.8-Next GDN decode on Ascend.
- **Differences**:
    - Accepts row-strided `QKV` views directly without materializing a contiguous copy.
    - Writes separate contiguous `Q`, `K`, and `V` tensors directly instead of returning a packed `QKV` buffer followed by three `Slice` copies.

## Test Cases

```bash
TRITON_INTERPRET=1 pytest -sv tests/ut/ops/test_gdn_packed_conv.py
```
