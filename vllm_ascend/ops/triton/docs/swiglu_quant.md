# swiglu_quant

## Description

- **Location**: [`activation/swiglu_quant.py`](../activation/swiglu_quant.py), wrapper `swiglu_quant` and kernels `_swiglu_quant_1pass_kernel` (`HALF_COLS <= 8192`) / `_swiglu_quant_2pass_kernel` (`HALF_COLS > 8192`).
- **Function**: Computes SwiGLU from concatenated gate/up activations, optionally followed by per-token symmetric INT8 quantization. The W8A8 Dynamic MoE non-fused, non-MC2 path calls this implementation when Triton is available.
- **Formula** for input `x` with shape `[S, 2N]`, per token `i`:
    - `gate = x[i, :N].to(fp32)`, `up = x[i, N:].to(fp32)`.
    - `y = gate * sigmoid(gate) * up`.
    - With `need_quant=True`: `scale[i] = max(abs(y)) / 127`; `inv_scale = 1 / scale[i]` if `scale[i] > 0` else `0`; `out[i] = saturating_int8(cast_to_input_dtype(y * inv_scale))`.
    - With `need_quant=False`: `out[i] = cast_to_input_dtype(y)`.
- **Algorithm flow**:
    1. Read the number of valid token rows from the 1D expert group metadata honoring `group_list.stride(0)` (last cumulative count for `group_list_type=0`, or sum of counts for `group_list_type=1`) and clamp to `S` on device.
    2. Distribute balanced contiguous row ranges (`base_rows + (pid < rem_rows)`) across `tl.num_programs(0)` launched vector cores (`min(num_vectorcore, S)`), keeping a single compiled kernel variant for all `S`.
    3. Load `gate` (`x1`) and `up` (`x2`) directly in FP32 without `extract_slice` (1-pass UB-resident for `HALF_COLS <= 8192`, 2-pass `COL_BLOCK_SIZE=2048` tiling for `HALF_COLS > 8192` to prevent UB overflow).
    4. Compute SwiGLU. If quantization is enabled, reduce the row maximum, store its FP32 scale, guard zero-scale rows (`inv_scale = tl.where(scale > 0.0, 1.0 / scale, 0.0)`), and quantize via `out * inv_scale` (in one pass for `HALF_COLS <= 8192` or a second tiled pass for `HALF_COLS > 8192`). Otherwise, store the activation in the input dtype.
- **Supported modes**: Ascend NPU inference (eager and ACL/NPUGraph replay). Verified on Atlas A2 (Ascend 910B4, CANN 9.2.1, Triton Ascend 3.6.0). A3 and A5 validation is covered by NPU CI.

## Parameters

`x`, `group_list`, and `group_list_type` are required. `need_quant` is optional and defaults to `True`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Concatenated gate/up activations, shape `[S, 2N]` (copied contiguous if non-contiguous) | FP16 / BF16 | ND |
| `group_list` | Input | Per-expert cumulative token counts or individual counts, non-empty 1D `[num_experts]` (contiguous or strided) | INT32 / INT64 | ND |
| `group_list_type` | Attribute | `0` for cumulative counts; `1` for individual counts | Python int | Scalar |
| `need_quant` | Attribute | Enable per-token INT8 quantization; default `True` | Python bool | Scalar |
| `out` | Output | Shape `[S, N]`; INT8 when quantization is enabled, otherwise the input dtype | INT8 / FP16 / BF16 | ND |
| `scale` | Output | Shape `[S]`; per-token quantization scale. Its values are only defined when `need_quant=True` | FP32 | ND |

## Constraints

- All input tensors must be on the same NPU. Non-contiguous `x` is materialized via `x.contiguous()` before launch.
- `x` must be two-dimensional with an even last dimension (`2N`). The validated floating-point input types are FP16 and BF16.
- `group_list` must be one-dimensional and non-empty; strided 1D views (such as `group_list[::2]`) are supported directly via `group_list.stride(0)`. Individual expert counts must be non-negative; cumulative counts must be non-negative and non-decreasing. Zero-token experts and `S == 0` / `total_rows <= 0` are handled safely without launching invalid work.
- Valid row count is clamped on device to `S` (`tl.minimum(total_rows, num_rows)`) to prevent out-of-bounds memory access if expert metadata exceeds `x.shape[0]`.
- All-zero activation rows are explicitly guarded (`inv_scale = tl.where(scale > 0.0, 1.0 / scale, 0.0)`) so quantization writes exact `0` outputs and `0.0` scale without relying on `0.0 / 0.0` NaN saturation.
- When `need_quant=False`, the returned `scale` tensor is allocated but not written and must not be used.
- `group_list_stride` and `num_rows` are listed in `do_not_specialize`, and `tl.num_programs(0)` replaces a constexpr core count, so dynamic token counts `S` do not trigger per-batch recompilation.

### Triton Ascend 3.6.0 compatibility

Triton Ascend 3.6.0 does not support BF16 input to `tl.sigmoid`: sigmoid evaluates `1 / (1 + exp(-x))`, and its exponential step rejects BF16 input. Both `x1` and `x2` are promoted to FP32 at load before evaluating:

```python
out = x1 * tl.sigmoid(x1) * x2
```

Final output dtypes are unchanged: quantized output is INT8 with FP32 scales, and non-quantized output has the input dtype.

## Origin and Differences

- **Origin**: The vLLM-Ascend Triton implementation was introduced in [PR #5161](https://github.com/vllm-project/vllm-ascend/pull/5161).
- **Differences**:
    - Uses direct FP32 `gate`/`up` loads with balanced `tl.num_programs(0)` row distribution, single-pass UB-resident quantization for `HALF_COLS <= 8192`, and a 2-pass `COL_BLOCK_SIZE=2048` fallback for `HALF_COLS > 8192`.
    - Accepts contiguous or strided 1D expert token metadata in either cumulative-count or individual-count form.
    - Explicitly guards zero-scale rows and casts normalized activations through the input dtype before saturating INT8 conversion.

## Test Cases

[`test_swiglu_quant.py`](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_swiglu_quant.py) covers:

- Quantized and non-quantized correctness across FP16 and BF16 in both cumsum and count modes, including MoE-routed shapes, non-16-aligned widths, and W8A8 AllGather caller contracts.
- Wide intermediate widths (`HALF_COLS = 12288 > 8192`) exercising the 2-pass UB-safe fallback for both `need_quant=True` and `need_quant=False`.
- All-zero rows (`scale == 0` guard), strided 1D `group_list[::2]` views (both cumsum and count modes), empty inputs (`S == 0`), and invalid metadata validation.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_swiglu_quant.py
```
