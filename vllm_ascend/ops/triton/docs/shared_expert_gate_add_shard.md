# Shared expert gating and addition

## Description

The operator combines local routed and shared expert rows before a single TP
all-gather. Each program reads a gate logit, computes its sigmoid once and
processes one row in blocks of up to 2048 columns. For BF16 inputs, let
`B` denote rounding to BF16. The output for each element is
`B(routed + B(B(sigmoid(gate)) * shared))`.

The BF16 Triton path runs on Ascend NPUs with Triton support and was tested on Atlas A3.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| routed_shard | Input | Local routed output | BF16 | ND [N, H] |
| shared_shard | Input | Local shared output in the same token order | BF16 | ND [N, H] |
| gate_logits | Optional input | One logit per token | BF16 | ND [N] or [N, 1] |
| result | Output | Combined shard | BF16 | ND [N, H] |

## Constraints

Inputs must be on the same device. The graph-compatible kernel assumes finite
activations. The wrapper uses PyTorch for other dtypes, empty inputs, missing
gates and platforms without NPU Triton. Without a gate the result is a plain sum.
Inputs are read-only.

## Origin and Differences

This Ascend implementation fuses the shared expert output gate and the routed
addition. It preserves both intermediate rounding steps of the separate PyTorch
operations while avoiding full-size intermediate tensors.

## Test Cases

Run the exact BF16 comparison for Qwen4-35B TP4 draft, verification and prefill shards.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_shared_expert_gate_add.py
```

## Example

```python
from vllm_ascend.ops.triton.shared_expert_gate_add import shared_expert_gate_add_shard

combined = shared_expert_gate_add_shard(routed, shared, gate_logits)
```
