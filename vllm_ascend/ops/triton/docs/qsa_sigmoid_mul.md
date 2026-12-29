# qsa_sigmoid_mul_/ qsa_sigmoid_mul_out / qsa_masked_sigmoid_mul_out

## Description

- **Function**: Apply the Qwen4Exp QSA attention output gate in place (`qsa_sigmoid_mul_`), directly from a separate attention result buffer into `output` (`qsa_sigmoid_mul_out`), or with per-row visibility masking (`qsa_masked_sigmoid_mul_out`), clearing rows outside the caller-specified live prefix. This is a model-layer operator.
- **Formula**, for row `r` and column `c`:

  ```text
  src_val      = output[r, c]  (in-place)  or  src[r, c]  (separate source)
  row_active   = (r < num_actual_tokens) and (bool(visible_mask[r]) if HAS_VISIBLE else True)
  output[r, c] = src_val * sigmoid(gate[r, c])  if row_active
                 0                              otherwise
  ```

- **Algorithm flow**:
  1. **Persistent flat prefill mode (`FLAT = True`)**: Enabled when `visible_mask is None`, `rows >= 128`, and `src`, `gate`, and `output` are contiguous 2D views. Launches `min(cdiv(rows * width, 4096), num_vector_cores)` persistent AIV programs (`BLOCK_SIZE = 4096`, `num_warps = 1`), iterating over contiguous `4096`-element tiles, promoting active elements to FP32 for `vals * sigmoid(gates)`, and writing zero to inactive tail elements without reading invalid source values.
  2. **Generalized row-tile mode (`FLAT = False`)**: Used when `rows < 128` (decode / MTP), inputs are strided or non-view-flattenable 3D slices (`NDIM_3 = True`), `width > 8192` (`MULTI_COL = True`), or `HAS_VISIBLE = True`. Launches `cdiv(rows, BLOCK_ROWS)` programs (`num_warps = 8`), supporting dense 2D inner dims (`UNIT_INNER = True`), general 2D inner strides, in-place 3D `[rows, heads, head_dim]` slice strides `(s_r, s_h, s_d)`, and multi-tile wide rows (`width > 8192`) directly in Triton without any PyTorch fallback.
- **Supported modes**: FP16, BF16, and FP32 NPU tensors, eager execution and NPU graph capture/replay.
- **Production callers**:
    - Non-C8 QSA hotpath (`BF16`, `MXFP4`): `AscendQwen4ExpQSAAttention.forward` in `vllm_ascend/models/qwen4_exp/qsa.py` calls `torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_` in place with physical `rows`.
    - C8 fused-gate hotpath (`INT8_C8`, `MXFP8_C8` via `_can_fuse_c8_output_gate`): `AscendQwen4ExpQSAAttention.forward` skips the standalone post-attention gate launch and passes `gate_out` into `AscendQSAImpl._dispatch_qsa`, which invokes `qsa_sigmoid_mul_out` directly on separate Union GBSA prefill result buffers and `qsa_masked_sigmoid_mul_out` inside `qsa_gbsa_attention` on C8 decode/GBSA outputs.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `src` | Input (`*_out` only) | Separate attention result covering at least `live_rows` | FP16/BF16/FP32 Tensor | `[src_rows, width]` or 3D `[src_rows, heads, head_dim]` |
| `output` | Input/Output (`_`) or Output (`*_out`) | Destination buffer overwritten with gated live rows and zeroed tail rows | FP16/BF16/FP32 Tensor | `[rows, width]` or 3D `[rows, heads, head_dim]` (including non-viewable slices) |
| `gate` | Input | Gate logits; never modified | Same dtype/device as `output` | Matching `[rows, width]` or 3D row width |
| `visible_mask` | Input (`masked` only) | Per-row visibility flags (`numel() >= live_rows`) | Bool / integer Tensor | 1D or broadcastable singleton trailing dims (`[live_rows, 1, 1]`) |
| `num_actual_tokens` | Attribute | Length of the live row prefix (`clamped to [0, rows]` in `*_out`) | Python int | Scalar |

## Constraints

- `output` and `gate` reside on the same NPU device and have matching dtype, row count, and row width (`output.shape == gate.shape` for 2D wrappers). `src` in `qsa_sigmoid_mul_out` and `qsa_masked_sigmoid_mul_out` must satisfy `src.shape[0] >= live_rows` with matching row width, and `visible_mask` in `qsa_masked_sigmoid_mul_out` must satisfy `visible_mask.numel() >= live_rows`; violating any of these raises `ValueError`.
- The public custom-op boundary `qsa_sigmoid_mul_` strictly enforces 2D contiguous last dimension (`stride(1) == 1`) and `width <= 8192` with `ValueError`, while `qsa_sigmoid_mul_out` and `qsa_masked_sigmoid_mul_out` natively handle strided inner dims, `width > 8192` column tiling, and non-view-flattenable 3D slices (such as `base[:, :, :3]` from `[rows, heads, 4]`) inside `_qsa_sigmoid_mul_kernel`.
- Runtime row counts and strides are marked `do_not_specialize` on `_qsa_sigmoid_mul_kernel` to avoid Triton JIT recompilation across dynamic batch sizes and strided views.
- This operator does not replace an upstream Triton kernel. Override-table registration and upstream signature/count tests are **N/A**.

## Origin and Differences

- **Origin**: Evolves the QSA output-gate kernel first introduced in PR #24537 (`output * torch.sigmoid(gate)`).
- **Differences**: Supports direct separate-source output writes (`qsa_sigmoid_mul_out`) to eliminate intermediate `TensorMove` copies on Union GBSA prefill, fuses per-row visibility masking (`qsa_masked_sigmoid_mul_out`) to eliminate `torch.where` (`ZerosLike` + `SelectV2`) on INT8 C8 GBSA, generalizes 3D strided views and wide rows natively in Triton, and uses persistent `4096`-element 1-warp flat tiles on prefill.

## Test Cases

The reference evaluates `src.float() * sigmoid(gate.float())` for active visible rows, casts to the output dtype, and sets masked-out or tail rows to zero. At least 99% of elements must satisfy `abs(actual - reference) <= atol + rtol * abs(reference)`; all elements must meet the maximum absolute error limit (`0.1` FP16, `1.0` BF16, `0.01` FP32).

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_sigmoid_mul.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/ops/triton/qwen4_exp/test_gate.py
```
