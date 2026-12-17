# Huginn RMSNorm

## Description

- **Function** – Fuse the pointwise operations around Huginn's FP32 root-mean-square normalization, with an optional BF16 residual addition.
- **Formula** – Round `residual + x` to BF16 when the residual is present. Compute the FP32 squares, their row mean, and `rsqrt(mean + eps)`. Round the normalized value to BF16 before multiplying by the learned weight.
- **Algorithm** – One vector kernel writes the squares in contiguous tiles that can span rows. Torch `mean` performs the existing FP32 row reduction. A second vector kernel adds epsilon and computes the reciprocal square root in an aligned group of eight FP32 means, then selects the current row's scale and applies the two BF16 rounding steps.
- **Supported modes** – Ascend 910B3 batch-invariant Huginn LoopMax in eager execution and ACLGraph replay. The model dispatches other configurations to its existing operators.

## Parameters

| Parameter | Role | Shape | Dtype | Layout |
|---|---|---|---|---|
| `x` | Input | `[rows, 5280]` | BF16 | Contiguous ND |
| `weight` | Input | `[5280]` | BF16 | Contiguous ND |
| `residual` | Optional input | `[rows, 5280]` | BF16 | Contiguous ND |
| `eps` | Input | Scalar | Float | N/A |
| Output | Output | `[rows, 5280]` | BF16 | Contiguous ND |

## Constraints

The model selects the fused path for 1 through 1,024 rows. Input tensors share a device. The operation uses the current stream and leaves its inputs intact. Row count is a runtime argument. Presence of a residual selects one of two compilation variants, which the runner encounters during its initial model warm-up.

## Origin and differences

The reference is `RavenRMSNorm.forward` in the Huginn adapter. Both implementations use the same FP32 mean reduction and round at the same BF16 boundaries. The fused reciprocal square root uses vector arithmetic to match the reference. The fused version avoids materializing the epsilon addition, inverse RMS, cast, and weighted-normalization intermediates. Proposal dispatch continues to prefer the existing C220 implementation when enabled.

## Test cases

The operator tests compare raw BF16 bits against the Torch reference with and without residual addition, including cancellation, signed zeros, ties in BF16 rounding, and input values spanning a wide exponent range. The ACLGraph test updates inputs before replay.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_huginn_rms_norm.py
```
