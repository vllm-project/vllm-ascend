# Huginn QKV RoPE

## Description

- **Function** – Split the Huginn-0125 QKV projection, add the learned Q and K bias, and apply interleaved rotary embeddings. Copy V to contiguous storage for the existing cache writer.
- **Formula** – Round `qkv + bias` to BF16. For each even/odd pair `(a, b)`, compute `(a*cos - b*sin, a*sin + b*cos)` in FP32 with contraction disabled, then round to BF16.
- **Algorithm** – Each program handles independent row and head tiles, writing contiguous Q, K, and V outputs. The projection, cache writer, mask, and attention operator use the same interfaces.
- **Supported modes** – Ascend 910B3 batch-invariant Huginn LoopMax in eager execution and ACLGraph replay. The model dispatches other configurations to its standard operators.

## Parameters

| Parameter | Role | Shape | Dtype | Layout |
|---|---|---|---|---|
| `qkv` | Input | `[rows, 15840]` | BF16 | Contiguous ND |
| `qk_bias` | Input | `[2, 55, 96]` | BF16 | Contiguous ND |
| `cos`, `sin` | Input | `[rows, 1, 48]` each | FP32 | Contiguous ND |
| Q, K, V | Outputs | `[rows, 5280]` each | BF16 | Contiguous ND |

## Constraints

The model dispatches to the kernel for 1 through 3,072 rows. Launches with at least 512 rows use up to 40 vector cores. The kernel uses the current stream and leaves all inputs intact. Row count is a runtime scalar, and the head shape and tile size are fixed for the model. The runner's initial model executions and ACLGraph warm-up compile the launch before capture.

## Origin and differences

The reference is `RavenAttention.forward` and `RavenAttention.rotate` in the Huginn adapter. The fused operation combines their pointwise operations and V copy in one device launch. It keeps the reference's intermediate BF16 rounding and the individual FP32 multiply and add or subtract operations.

## Test cases

The operator tests compare the raw BF16 bits of Q, K, and V with the Torch reference, including BF16 ties in the bias addition and signed zeros in V. They cover single-token decode, 16-row proposals, partial and full verification windows, and prefill. The ACLGraph test mutates the input buffers before replay and checks the refreshed output.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_huginn_qkv_rope.py
```
