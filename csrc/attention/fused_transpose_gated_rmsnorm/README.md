# Fused transposed gated RMSNorm

## Operation

The Ascend A3 and A5 operator normalizes each KDA head using FP32 RMS reduction,
multiplies it by the normalization weight and the activated gate, and packs
the result in rank-major order for the output projection. Padded token rows
are written as exact BF16 zeros.

The operator reads the token-major KDA output and the rank-major received
gate directly. It combines the layout conversion, gated RMSNorm and packing
of the output-TP send buffer. A caller with these layouts can use the
allocation overload or provide a rank-local output with `.out`.

## Torch interface

```python
packed = torch.ops._C_ascend.fused_transpose_gated_rmsnorm(
    x, received_gate, weight, num_actual_tokens, eps, is_silu
)
packed = torch.ops._C_ascend.fused_transpose_gated_rmsnorm.out(
    x, received_gate, weight, num_actual_tokens, eps, is_silu, out
)
```

| Parameter | Shape or type | Meaning |
| --- | --- | --- |
| `x` | BF16 token-major buffer | Contains at least `T * P * H * 128` elements |
| `received_gate` | BF16 `[P, C, H, 128]` | Rank-major gate with `1 <= H <= 12` |
| `weight` | BF16 or FP32 `[128]` | RMSNorm weights shared by all heads |
| `num_actual_tokens` | Integer `T` | Number of valid rows, from zero to capacity `C` |
| `eps`, `is_silu` | Float, bool | RMSNorm epsilon and gate activation selector |
| `packed` | Contiguous BF16 `[P, C, H, 128]` | Rank-major output |

Inputs and output must be on the same NPU. The allocation overload returns a
contiguous tensor. The `.out` overload requires a contiguous output matching the
gate shape and a single rank-local shard. Its input can alias the exact output
prefix. The gate and weight may not alias the output.

## Build and dispatch

The Ascend A3 (`ascend910_93`) and A5 (`ascend950`) ACLNN packages include the host tiling and device kernel for
general layouts. Tiling partitions token chunks across ranks using the
current AIV budget and the platform capacity. The AIV budget is part of the
internal ACLNN tiling signature.

On A5, contiguous sigmoid Decode with eight ranks, 48 valid tokens and 12
local heads uses a specialized ACLNN tiling key per weight dtype when the
runtime partition assigns six tokens to each of 64 blocks. The BF16 key for
the default epsilon avoids reading the tiling data. All keys reuse the
register-based RMSNorm and gate calculation. Other shapes and budgets
use the general ACLNN tiling. The TP8/DCP8 path
uses the single-rank `.out` overload with the same source and output buffers.
A row-strided rank-local gate is passed through a storage view.

A3 uses Arch 22 UB vector instructions for FP32 RMS reduction, weight
multiplication and sigmoid/SiLU gating, with one final cast to BF16. It reuses
the rank/token tiling and DMA path, including TP16 with six heads per shard.
The A3 kernel uses general tiling for the BS12 shape. The rank-local
selector supports one through twelve heads on both devices.

## Validation

The [single-card test](../../../tests/e2e/nightly/single_node/ops/singlecard_ops/test_fused_transpose_gated_rmsnorm.py)
covers BF16 BS12, FP32 weights, SiLU, nonuniform inputs, zero-padded tokens,
Meta layout, and ACL Graph replay of TP16 packing and rank-local output aliasing.
The A3 extension requires an A3 CANN build and device accuracy and performance
validation; CPU selector tests do not execute the device arithmetic.

## A3 validation coverage

The A3-only `TestFusedTransposeGatedRmsnormA3` single-card cases call the
registered ACLNN operator directly. They cover BF16 inputs, BF16/FP32 weights,
sigmoid/SiLU, heads 1/6/12, TP1/3/8/16, capacities 47/48/49, empty inputs,
padding, Meta layout and ACL Graph replay. The `.out` cases verify separate
and aliased input/output buffers, strided gates and the modified input view.
An independent PyTorch FP32 calculation is cast to BF16 and compared with
`rtol=8e-3, atol=2e-3`; padding and unchanged inputs are checked exactly.
Loading or registration failures fail these cases on A3.

A3 (`ascend910_93`) uses the existing general tiling keys 0–3 and ACLNN
two-stage adapter. No changes to the shared interface or A5 implementation
are needed for this coverage. Run these cases on one A3 NPU:

```bash
pytest -v tests/e2e/nightly/single_node/ops/singlecard_ops/test_fused_transpose_gated_rmsnorm.py::TestFusedTransposeGatedRmsnormA3
```
