# Gated multiplication

## Description

- **Function** — Fuse MiniCPM FATReLU or Molmo right-hand SiLU with multiplication during ACL graph capture.
- **Formula** — Split the last dimension into equal halves L and R. With threshold t, compute `where(L <= t, 0, L) * R`. With `None`, compute `L * silu(R)`.
- **Algorithm flow** — Each program processes up to 1,024 output columns in one row. It loads corresponding tiles from both halves and masks the tail. FATReLU rounds the scalar threshold to the input dtype before comparison. SiLU uses FP32 arithmetic and rounds the activation to the input dtype before multiplication.
- **Supported modes** — Triton-enabled ACL graph capture on standard Ascend devices. Tested on Atlas A2 (910B3). Compatibility devices keep upstream dispatch.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| x | Input | Contiguous tensor of shape `[..., 2D]` | FP16 or BF16 | ND |
| threshold | Attribute | Left FATReLU threshold or `None` for right SiLU | float or None | Scalar |
| return | Output | New tensor of shape `[..., D]` | Same as x | ND |

## Constraints

Each half must be aligned to 32 bytes (D divisible by 16). Offsets use signed 32-bit indexing.
The model layer falls back to native vLLM for empty, noncontiguous, unsupported or oversized inputs,
gradient tracking, eager execution, Dynamo tracing and environments without Triton.
Graph replay uses the threshold recorded at capture. Inputs are read-only.

## Origin and Differences

- **Origin** — The two upstream activation classes in vLLM provide the reference behavior.
- **Differences** — A shared Triton implementation avoids materializing either intermediate activation.
  The mode and tile size are compile-time constants. The number of rows only changes the grid.
  Width and threshold are runtime arguments subject to Triton's standard argument specialization.

## Test Cases

Run from the repository root on a Triton-enabled NPU host.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_gated_mul.py
pytest -q tests/ut/ops/test_activation.py -k gated_mul
```
