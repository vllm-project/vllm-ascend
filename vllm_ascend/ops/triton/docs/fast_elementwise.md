# Shared Triton SwiGLU and residual RMSNorm

## Description

`AscendSiluAndMul.forward_oot` sends eligible activations to `npu_fast_swiglu`. It splits the last dimension into gate and up projections and computes `silu(gate) * up` in FP32 before storing BF16. Each vector core processes tiles of independent rows. The tiling uses 6144 columns for `H=12288` and up to 4096 columns at other widths.

`AscendRMSNorm.forward_oot` sends eligible residual inputs to `npu_fast_add_rms_norm`. Each core computes `s = float(x) + float(residual)` per row, stores `s` as the BF16 residual output, and writes `s * rsqrt(mean(s²) + eps) * weight` as BF16. Both outputs have separate storage from the inputs.

## Parameters

| Parameter | Role | Shape and dtype |
| --- | --- | --- |
| `x` | Input | Dense BF16 `[T, 2H]` for SwiGLU, `[T, H]` for RMSNorm |
| `residual` | RMSNorm input | Dense BF16 `[T, H]` |
| `weight` | RMSNorm input | BF16 `[H]` |
| `eps` | RMSNorm attribute | Positive floating-point epsilon |
| `out` | Output | BF16 `[T, H]` on the input device |
| `out_res` | RMSNorm output | BF16 `[T, H]` on the input device |

## Constraints

- The shared dispatch works independently of the speculative decoding method. The single-card reference tests target Atlas A2 and A3.
- SwiGLU dispatch requires contiguous 2D BF16 NPU input with `2048 <= H <= 32768`. The remainder of the layer's inputs use the existing native dispatch.
- The residual RMSNorm fast path requires matching contiguous BF16 inputs, a BF16 weight, no bias, batch invariance disabled, and a power-of-two `H <= 8192`.
- The wrappers use the normal Triton launcher during graph capture. Eager launches can reuse a compiled launcher keyed by device, width, core count and pointer alignment. RMSNorm also keys on epsilon, and SwiGLU on tile width. Row count is a runtime value.

## Origin and Differences

These are Triton alternatives to the shared Ascend activation and residual RMSNorm paths. SwiGLU tiles the hidden dimension and computes the fused product in one kernel. Residual RMSNorm returns the sum and normalized row together from one pass.

## Test Cases

The routed single-card test compares `H=12288` and nearby SwiGLU widths against a CPU FP32 formula and the native NPU operator. It compares weighted RMSNorm and its residual output against a CPU FP32 reference. The test uses the contribution guide's BF16 tolerances and checks the inputs are preserved.

The graph benchmark validates the replayed outputs and reports median device time per call for the routed and native SwiGLU operators on identical inputs. It alternates their timing order for 1, 17, and 128 rows at each width.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fast_elementwise.py
```
