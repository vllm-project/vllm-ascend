# Shared expert gate and add

Computes `sigmoid(gate) * shared + routed` in one kernel. The sigmoid and
product are rounded to their original tensor dtype before the next operation,
preserving the eager intermediate rounding. FP contraction is disabled.

Inputs are same-device, same-dtype FP16/BF16/FP32 tensors. Shared and routed
have shape `[tokens, hidden]` with contiguous features; their token strides
may differ. Gate has shape `[tokens, 1]`, including strided views. Output is
a newly allocated contiguous tensor. Inputs are not mutated.

The intended caller is Qwen shared-expert finalization after all required
reductions and output transforms. Gate application must not move across a
reduction unless the token ownership and reduction semantics permit it.
The MoE runner integrates this path for sequence-parallel tokens with
replicated shared-expert weights, unit routed scaling, no routed output
transform or hidden padding, and no superkernel. The shared stream waits for
the routed tensor before reading it. Other layouts retain their existing
gate, communication and addition order. Model validation and NPU performance
validation are pending.

The grid partitions tokens and 1024-element feature tiles. The hidden size
and strides are runtime scalar arguments. Dtype and compiler scalar alignment
classes can create specializations. No warmup registration is added yet.

Correctness reference and test:
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_shared_expert_gate_add.py`.

Run on NPU with `pytest -q` and the test path above. No performance result
is claimed until matched single-operator and model profiling is collected.
