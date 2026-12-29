# 3D strided gated RMSNorm (GDN output norm)

## Description

- **Function** — Normalize a 3D `(T, H, D)` activation along the last axis,
  with optional gating `z` and optional preallocated output. A fast kernel
  treats one `(BLOCK_H, D)` slice of a single token as a contiguous DMA burst;
  a general fallback kernel supports arbitrary strides, non-power-of-two `D`,
  and `T > 65535`.
- **Formula** — For each `(t, h)` row, with optional pre-gate
  `x = x * act(z)` when `norm_before_gate=False`, compute RMSNorm statistics
  in FP32, multiply by `weight`, then apply the optional post-gate
  `y = y * act(z)`.
- **Algorithm flow** — Assign `program_id(0)` to a token and `program_id(1)` to
  an `H` tile. The fast kernel loads a contiguous `BLOCK_H * D` tile, computes
  per-row statistics in FP32, applies the gate and weight, and stores one
  contiguous tile. The fallback kernel masks both `T` and `D`, supports
  arbitrary `stride(0)`/`stride(1)`, and is launched when the fast-path
  preconditions do not hold.
- **Supported modes** — Enabled for `qwen3_5_text` dense backbones on A5
  (validated on Ascend 950DT). Other models and devices retain their existing
  paths. The 310P adapter has its own forward.
  The launcher derives `BLOCK_H` from a
  private 3D-norm UB budget: A5 uses 248 KiB usable UB from the Triton
  architecture table, while other profiles fall back to
  `get_ub_size_bytes()` (192 KiB default).

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Activation to normalize | BF16, FP16 or FP32 | `(T, H, D)`, last-axis stride 1 |
| `weight` | Input | Per-hidden-dimension scale | Same as `x` or FP32 | `(D,)`, last-axis stride 1 |
| `z` | Input | Optional gate tensor | Same dtype as `x` or `None` | `(T, H, D)`, last-axis stride 1 |
| `eps` | Attribute | Numerical epsilon | Python float | Scalar |
| `out` | Output | Optional preallocated output | Same shape/dtype as `x` or `None` | `(T, H, D)`, last-axis stride 1 |
| `norm_before_gate` | Attribute | Apply gate before or after normalization | Python bool | Scalar |
| `activation` | Attribute | Gate activation: `"swish"`, `"silu"`, or `"sigmoid"` | Python str | Scalar |

## Constraints

- `x`, `weight`, `z` and `out` must have last-axis stride 1 and be on the same
  NPU device.
- `weight` is required and must have shape `(D,)`.
- `out`, when provided, must have the same shape and dtype as `x`.
- `z`, when provided, must have the exact same shape and dtype as `x`.
- `H` must be divisible by the selected `BLOCK_H` on the fast path; `D` must be
  a power of two and `T <= 65535` for the un-masked contiguous-DMA kernel.
- Unsupported layouts fall back to the masked strided kernel; unsupported
  grid sizes or padded rows larger than the UB budget use native PyTorch operations.
  Zero-width features and invalid arguments raise `ValueError` in the public wrapper.
- The `tl.arange(0, BLOCK_H * D)` fast tile is used with the model GDN shape
  `H=48, D=128`; the accuracy test covers this shape and the masked fallback.
- Specialization and memory: the dense kernel specializes on feature width,
  head tile, optional gate, activation and gate order; the masked kernel uses
  runtime token, head and feature counts, a padded feature tile and three token
  buckets (1, up to 8, larger), capped by UB. Strides and epsilon are runtime
  parameters. The dense tile estimate uses 32 bytes per element and a cap of
  8192 elements; the masked path also reserves 6 KiB. A padded row that cannot
  fit uses native operations.

## Origin and Differences

- **Origin** — The 2D `layer_norm_fwd_npu` wrapper in the same module is
  adapted from flash-linear-attention; the 3D fast/fallback kernels are added
  for vLLM Ascend GDN output normalization. This is a temporary Ascend-local
  path until upstream vLLM/FLA provides an equivalent 3D strided implementation.
- **Differences** — The 3D wrapper eliminates the 2D reshape and per-token
  strided row handling for the fast case, uses UB-budget-derived `BLOCK_H`, and
  exposes `torch.ops.vllm.triton_layer_norm_gated_3d` for calls without
  `out`. The GDN core passes `out` directly inside its enclosing custom op,
  which declares mutation of `core_attn_out`. The kernel writes the active
  prefix in place and leaves the padded tail unchanged.

## Test Cases

The single-card accuracy test covers the Qwen3.8 GDN inference shape
`(T, H=48, D=128)` in BF16, fast-path pre-gate with contiguous gate, a
wide-stride `z` fallback case, sigmoid activation, preallocated `out`, and
non-power-of-two `D` fallback. It also checks native execution for `D=16384`
and `H=65536`, plus ACLGraph replay with a strided gate and unchanged inactive
output rows. The reference performs the same operation in FP32 and casts back
to BF16; outputs are compared with the BF16 bound (`rtol=atol=2^-6`) for every
element, with maximum absolute error at most 1.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_layernorm_gated.py -k "3d or strided_gate"
```
