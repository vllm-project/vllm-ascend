# Fused transposed gated RMSNorm

## Operation

The Ascend 950 operator normalizes each KDA head using FP32 RMS reduction,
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

The Ascend 950 ACLNN package includes the host tiling and device kernel for
general layouts. Tiling partitions token chunks across ranks using the
current AIV budget and the platform capacity. The AIV budget is part of the
internal ACLNN tiling signature.

The contiguous BF16 sigmoid decode case with eight ranks, 48 valid tokens,
12 local heads and an eight-by-eight partition launches the original BS12
device image. The exact 64-block requirement belongs to this image. General
layouts and smaller AIV budgets use the ACLNN kernel. The TP8/DCP8 path
uses the single-rank `.out` overload with the same source and output buffers.
A row-strided rank-local gate is passed through a storage view.

## Validation

The [single-card test](../../../tests/e2e/nightly/single_node/ops/singlecard_ops/test_fused_transpose_gated_rmsnorm.py)
covers BF16 BS12, FP32 weights, SiLU, zero-padded tokens, Meta layout, and
ACL Graph replay of rank-local output aliasing.
