# qsa_sigmoid_mul_ / qsa_sigmoid_mul_out / qsa_masked_sigmoid_mul_out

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
  1. **Persistent flat prefill mode (`FLAT = True`)**: Enabled when `visible_mask is None`, `rows >= 128`, and `src`, `gate`, and `output` are contiguous. Launches `min(cdiv(rows * width, 4096), num_vector_cores)` persistent AIV programs (`BLOCK_SIZE = 4096`, `num_warps = 1`), iterating over contiguous `4096`-element tiles, promoting active elements to FP32 for `vals * sigmoid(gates)`, and writing zero to inactive tail elements without reading invalid source values.
  2. **2D row-tile mode (`FLAT = False`)**: Used when `rows < 128` (decode / MTP), inputs have row padding, or `HAS_VISIBLE = True`. Launches `cdiv(rows, BLOCK_ROWS)` programs (`BLOCK_SIZE = next_power_of_2(width)`, `BLOCK_ROWS = min(8, max(1, 8192 // BLOCK_SIZE))` when `visible_mask is None and rows >= 128` else `1`, `num_warps = 8`). When `HAS_VISIBLE = True`, loads `visible_mask[r]` only for `r < num_actual_tokens` and zeros masked-out or padded rows in a single store.
- **Supported modes**: FP16, BF16 and FP32 NPU tensors, eager execution and NPU graph capture/replay (`qsa_sigmoid_mul_out` and `qsa_masked_sigmoid_mul_out` also provide a PyTorch fallback for non-NPU, `width > 8192`, or non-unit inner strides).
- **Production callers**:
  - Non-C8 QSA hotpath (`BF16`, `MXFP4`): `AscendQwen4ExpQSAAttention.forward` in `vllm_ascend/models/qwen4_exp/qsa.py` calls `torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_` in place with physical `rows`.
  - C8 fused-gate hotpath (`INT8_C8`, `MXFP8_C8` via `_can_fuse_c8_output_gate`): `AscendQwen4ExpQSAAttention.forward` skips the standalone post-attention gate launch and passes `gate_out` into `AscendQSAImpl._dispatch_qsa`, which invokes `qsa_sigmoid_mul_out` directly on separate Union GBSA prefill result buffers and `qsa_masked_sigmoid_mul_out` inside `qsa_gbsa_attention` on C8 decode/GBSA outputs.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `src` | Input (`*_out` only) | Separate attention result covering at least `live_rows` | FP16/BF16/FP32 Tensor | `[src_rows, width]` (or 3D flattened to `width`), inner stride 1 on NPU |
| `output` | Input/Output (`_`) or Output (`*_out`) | Destination buffer overwritten with gated live rows and zeroed tail rows | FP16/BF16/FP32 Tensor | `[rows, width]` (or view-flattenable 3D `output.view(rows, width)` on NPU Triton path), inner stride 1 on NPU |
| `gate` | Input | Gate logits; never modified | Same dtype/device as `output` | Matching `[rows, width]` (or matching 3D row width), inner stride 1 on NPU |
| `visible_mask` | Input (`masked` only) | Per-row visibility flags (`numel() >= live_rows`) | Bool / integer Tensor | 1D or broadcastable singleton trailing dims (`[live_rows, 1, 1]`) |
| `num_actual_tokens` | Attribute | Length of the live row prefix (`clamped to [0, rows]` in `*_out`) | Python int | Scalar |

There is no return value or device synchronization in the wrappers. The registered custom op `torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_` declares `output` mutable; its fake implementation returns `None` without running device code.

## Constraints

- `output` and `gate` reside on the same device and have matching dtype, row count, and row width (`output.shape == gate.shape` for 2D wrappers). `src` in `qsa_sigmoid_mul_out` and `qsa_masked_sigmoid_mul_out` must satisfy `src.shape[0] >= live_rows` with matching row width, and `visible_mask` in `qsa_masked_sigmoid_mul_out` must satisfy `visible_mask.numel() >= live_rows`; violating any of these raises `ValueError`.
- On the Triton NPU path, inner stride is `1`, `width <= 8192` (the widest target configuration, TP1, uses `width = 6144`), and in `qsa_masked_sigmoid_mul_out` `output` must be view-flattenable to `[rows, width]` via `output.view(rows, width)` (dense trailing head dimensions within each row, as allocated by `AscendQwen4ExpQSAAttention.forward`). `qsa_sigmoid_mul_` enforces 2D inner-stride and width strictly with `ValueError`, whereas `qsa_sigmoid_mul_out` and `qsa_masked_sigmoid_mul_out` fall back to PyTorch in-place writes into `output` when `device != "npu"`, `width > 8192`, inner stride `!= 1`, or `output` is a non-view-flattenable 3D slice (such as `base[:, :, :3]` from `[rows, heads, 4]`), ensuring the caller's destination buffer is always updated without silent temporary copies.
- Runtime row counts and row/mask strides (`src_row_stride`, `output_row_stride`, `gate_row_stride`, `visible_stride`, `rows`, `num_actual_tokens`) are marked `do_not_specialize` on `_qsa_sigmoid_mul_kernel` to avoid Triton JIT recompilation across dynamic batch sizes and strided views.
- Live inputs are finite. No input-value assumption is made for invalid or masked-out rows; even NaNs in those rows produce exact zero output. `gate` is never modified.
- Below 128 physical rows (or when `visible_mask` is active), one row per program (`BLOCK_ROWS = 1`, `BLOCK_SIZE = next_power_of_2(width)`, `num_warps = 8`) preserves decode parallelism. At 128 or more rows without `visible_mask`, contiguous inputs use persistent `4096`-element flat blocks (`num_warps = 1`) capped at `num_vector_cores`, while strided inputs group up to 8 rows per program within an `8192`-element tile budget (`num_warps = 8`).
- This operator does not replace an upstream Triton kernel. Override-table registration and upstream signature/count tests are **N/A**.

## Origin and Differences

- **Origin**: Evolves the QSA output-gate kernel first introduced in PR #24537 (`output * torch.sigmoid(gate)`).
- **Differences**: Supports direct separate-source output writes (`qsa_sigmoid_mul_out`) to eliminate intermediate `TensorMove` copies on Union GBSA prefill, fuses per-row visibility masking (`qsa_masked_sigmoid_mul_out`) to eliminate `torch.where` (`ZerosLike` + `SelectV2`) on INT8 C8 GBSA, and uses persistent `4096`-element 1-warp flat tiles on prefill.
- **Compatibility**: Selected through `_can_fuse_c8_output_gate` and QSA hotpath capability checks; unsupported configurations retain the established QSA path.

## Test Cases

The reference evaluates `src.float() * sigmoid(gate.float())` for active visible rows, casts to the output dtype, and sets masked-out or tail rows to zero. At least 99% of elements must satisfy `abs(actual - reference) <= atol + rtol * abs(reference)`; all elements must meet the maximum absolute error limit:

| Output dtype | rtol | atol | Maximum absolute error |
| --- | --- | --- | --- |
| FP16 | `2^-9` | `2^-9` | 0.1 |
| BF16 | `2^-6` | `2^-6` | 1 |
| FP32 | `2^-10` | `2^-16` | 0.01 |

Padding zeros, masked-out rows, unmodified gate, and row-padding storage are compared exactly, and undersized `src` or `visible_mask` inputs are tested to raise `ValueError`.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_sigmoid_mul.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/ops/triton/qwen4_exp/test_gate.py
```
