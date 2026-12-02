# GDN gated RMSNorm and PCP scatter

`gdn_layer_norm_scatter_npu` normalizes and gates GDN recurrent outputs while
writing the logical token rows directly into PCP scatter order. Qwen4Exp's
packed GDN attention path uses this output before the output projection and
combined TP × PCP reduce-scatter, removing a separate row-permutation launch.

## Interface

Inputs `x` and `z` have shape `[tokens, value_heads, head_dim]` and contiguous
feature dimensions. `z` may be a strided view of a packed projection. `weight`
is a contiguous vector of length `head_dim`; `eps` is the RMSNorm epsilon.

`indices` and `valid` are contiguous, equal-length vectors describing physical
destination rows. For each valid destination, its index must address an existing
token in both `x` and `z`. Invalid rows are zero-filled and their source values
are not read. Physical padding therefore does not change logical token values.

The supported gates are `swish`/`silu` and `sigmoid`. Normalization and gating
use FP32 intermediates before conversion to the input dtype. The result has
shape `[len(indices), value_heads, head_dim]` and the dtype/device of `x`.
An optional contiguous `out` buffer is written in place and returned. Inputs
are unchanged; empty outputs do not launch a kernel.

## Algorithm and specialization

Each program processes one physical destination token and all its value heads.
It reads the row permutation once, computes per-head RMSNorm, applies the gate,
and writes the destination directly. Head count, head dimension, power-of-two
tiles, and activation select JIT variants. Runtime strides, physical row count,
and epsilon are excluded from value specialization. This wrapper has no warmup
registration; eager execution compiles the variants it encounters.

The implementation uses the existing Ascend Triton path without a hardware-type
branch. A3/A5 accuracy and performance must be reported separately for the
workload being claimed; successful compilation alone is not accuracy evidence.

## Accuracy validation

The reference is independent Torch RMSNorm, gating, permutation, and zero-fill.
Tests cover packed gate strides, aligned and padded token counts, non-power-of-two
head/feature sizes, both activation families, empty outputs, and output aliasing:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_layernorm_gated.py -k gdn_norm_scatter
```

The tests use the dtype tolerances declared in that file and require padded
rows to be exactly zero. They require real NPU hardware; model accuracy and
comparative performance remain separate validation requirements.
