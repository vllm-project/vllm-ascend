# swiglu_quant

## Description

- **Location**: [`activation/swiglu_quant.py`](../activation/swiglu_quant.py), wrapper `swiglu_quant` and kernels `_swiglu_quant_single_pass_kernel` (`N <= 2048`) and `_swiglu_quant_tiled_kernel` (`N > 2048`).
- **Function**: Computes (optionally clipped) SwiGLU from concatenated gate/up activations, optionally followed by per-token symmetric INT8 quantization. For standard SiLU, W8A8 dynamic MoE uses this Triton path when available. A positive limit with nondefault alpha or beta uses the device's clipped activation instead. With clipping disabled, the SiLU path keeps the standard gate formula regardless of those parameters.
- **Formula** for input `x` with shape `[S, 2N]`, per token `i`:
    - `gate = x[i, :N].to(fp32)`, `up = x[i, N:].to(fp32)`.
    - When `swiglu_limit > 0`: `gate = min(gate, swiglu_limit)`, `up = clamp(up, -swiglu_limit, swiglu_limit)`.
    - `y = gate * sigmoid(gate) * up`.
    - With `need_quant=True`: `scale[i] = max(abs(y)) / 127`; `safe_inv = 1 / scale[i]` if `scale[i] > 0` else `0`; `out[i] = saturating_int8(cast_to_input_dtype(y * safe_inv))`.
    - With `need_quant=False`: `out[i] = cast_to_input_dtype(y)`.
- **Algorithm flow**:
    1. Reject odd input widths before splitting the gate and up halves. Return early on empty inputs (`S == 0` or `N == 0`), and normalize non-contiguous `x` to row-major contiguous layout.
    2. Read the number of valid token rows from the expert group metadata: the last cumulative count for `group_list_type=0`, or the sum of counts for `group_list_type=1`. Return early if `total_rows <= 0`.
    3. Distribute rows in a grid-stride loop across vector cores (`range(pid, total_rows, NUM_CORES)`).
    4. Dispatch by hidden width `N`:
        - **Single-pass (`N <= 2048`)**: load `gate` and `up` in one masked power-of-two tile (`BLOCK_C = next_power_of_2(N)`), apply optional `swiglu_limit` clamping, compute SwiGLU in FP32, reduce `abs_max`, and quantize/store in a single HBM pass.
        - **Tiled (`N > 2048`)**: iterate over `BLOCK_C = 2048` column tiles in two passes when `need_quant=True` (pass 1 accumulates per-row `abs_max`, pass 2 quantizes and stores) or one pass when `need_quant=False`.
- **Supported modes**: Ascend NPU inference. Eager-mode tests pass on Atlas A2/A3/A5.

## Parameters

`x`, `group_list`, and `group_list_type` are required. `need_quant` defaults to `True` and `swiglu_limit` defaults to `0.0`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Concatenated gate/up activations, shape `[S, 2N]` (made contiguous if needed) | FP16 / BF16 | ND |
| `group_list` | Input | Per-expert cumulative token counts or individual counts, shape `[num_experts]` | INT32 / INT64 | ND |
| `group_list_type` | Attribute | `0` for cumulative counts; `1` for individual counts | Python int | Scalar |
| `need_quant` | Attribute | Enable per-token INT8 quantization; default `True` | Python bool | Scalar |
| `swiglu_limit` | Attribute | Optional SwiGLU clamp bound (`gate <= limit`, `abs(up) <= limit`). Nonpositive values disable clipping. Defaults to `0.0`. | Python float | Scalar |
| `out` | Output | Shape `[S, N]`; INT8 when quantization is enabled, otherwise the input dtype | INT8 / FP16 / BF16 | ND |
| `scale` | Output | Shape `[S]`; per-token quantization scale. Its values are only defined when `need_quant=True` | FP32 | ND |

## Constraints

- All input tensors must be on the same NPU. Non-contiguous `x` inputs are copied to contiguous layout by the wrapper before launching the kernel.
- `x` must be two-dimensional with an even last dimension. The validated floating-point input types are FP16 and BF16; INT8 is the quantized output type, not a validated input type for this operator.
- `group_list` must be one-dimensional and non-empty. Individual expert counts must be non-negative; cumulative counts must be non-negative and non-decreasing. Zero-token experts and `total_rows == 0` are allowed.
- For all allocated output rows to be valid, the last cumulative count or the sum of individual counts must equal `S`. The wrapper validates the metadata dtype and `group_list_type`, but does not validate these count values or initialize unused output rows.
- All-zero activation rows are explicitly guarded (`safe_inv = tl.where(scale > 0.0, 1.0 / scale, 0.0)`), producing `scale = 0.0` and `out = 0` (matching `torch_npu.npu_dynamic_quant`) so downstream `npu_grouped_matmul` remains finite without `0 / 0` NaN/Inf.
- When `need_quant=False`, the returned `scale` tensor is allocated but not written and must not be used.

### Triton Ascend 3.6.0 compatibility

Triton Ascend 3.6.0 does not support BF16 input to `tl.sigmoid`: sigmoid evaluates `1 / (1 + exp(-x))`, and its exponential step rejects BF16 input. Passing the BF16 gate directly to sigmoid therefore fails during compilation.

Both kernels load `gate` (`x1`) and `up` (`x2`) into FP32 before optional clamping and sigmoid:

```python
x1 = tl.load(x_ptr + row_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)
x2 = tl.load(x_ptr + row_base + HALF_COLS + c_offs, mask=c_mask, other=0.0).to(tl.float32)
out = x1 * tl.sigmoid(x1) * x2
```

Final output dtypes are unchanged: quantized output is INT8 with FP32 scales, and non-quantized output has the input dtype.

## Origin and Differences

- **Origin**: The vLLM-Ascend Triton implementation was introduced in [PR #5161](https://github.com/vllm-project/vllm-ascend/pull/5161). An upstream vLLM source operator used as its base: N/A.
- **Differences**:
    - Dispatches between a single-pass kernel (`N <= 2048`) and a tiled kernel (`N > 2048`) across Ascend vector cores without `extract_slice`.
    - Accepts expert token metadata in either cumulative-count or individual-count form.
    - Supports optional `swiglu_limit` clamping (`gate <= limit`, `|up| <= limit`) fused with per-token symmetric INT8 quantization and zero-scale protection for all-zero rows.
    - Computes activation and quantization scaling in FP32 to avoid BF16 `tl.sigmoid` compilation failures on Triton Ascend.

## Test Cases

[`test_swiglu_quant.py`](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_swiglu_quant.py) covers:

- Quantized correctness (`swiglu_limit=0.0`): FP16 `[1, 4096]` and BF16 `[65, 14336]`, each with both group-list modes (including empty experts).
- MoE-derived correctness: four BF16 inputs `[2, 256]`, `[384, 4096]`, `[198, 4096]`, and `[2, 2048]`, using INT64 expert counts in count mode.
- Clipped SwiGLU correctness (`swiglu_limit > 0`): single-pass FP16 `[16, 4096]` (`limit=10.0`), single-pass non-power-of-two BF16 `[32, 3072]` (`limit=10.0`, cumsum), tiled BF16 `[17, 14336]` (`limit=7.0`, `N=7168 > 2048`), plus non-quantized BF16 single-pass `[9, 3072]` and tiled `[9, 6144]` (`limit=7.0`).
- Zero-row guard and downstream GMM2 finiteness: single-pass (`N=1536`) and tiled (`N=3072`) BF16 inputs with an all-zero row (`swiglu_limit=10.0`), verifying `out[0] == 0`, `scale[0] == 0.0`, and finite zero output from `torch_npu.npu_grouped_matmul`.
- Caller contracts: four BF16 W8A8 AllGather combinations verifying that `apply_moe_mlp` invokes `swiglu_quant` once with contiguous BF16 activations, INT64 count-mode metadata, and `swiglu_limit=0.0`.
- Non-quantized correctness (`swiglu_limit=0.0`): FP16 and BF16 `[9, 4096]`, including a zero-token expert.
- Invalid inputs: odd gate/up width, unsupported `group_list_type`, and unsupported group-list dtype.

The numerical reference computes (optionally clipped) SwiGLU in FP32. Quantized output is checked with `rtol=0, atol=1`; scale tolerances are `(rtol=5e-3, atol=1e-5)` for FP16 and `(rtol=2e-2, atol=1e-4)` for BF16. Non-quantized output uses `rtol=atol=5e-3` for FP16 and `rtol=atol=2e-2` for BF16.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_swiglu_quant.py
```
