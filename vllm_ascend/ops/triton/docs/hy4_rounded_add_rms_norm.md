# rounded_add_rms_norm

## Description

- **Function**: Add a residual and RMS-normalize the explicitly rounded sum into separate outputs.
- **Formula**: updated = cast_hidden_dtype(hidden + residual); normalized = (updated *rsqrt(mean(updated²)+epsilon))*weight.
- **Algorithm flow**: The shared Step5 Add/RMSNorm kernel runs one program per row, with an explicit cast of the residual sum before the FP32 RMS reduction.
- **Supported modes**: Generic Triton entry points target Atlas A2/A3 and 950PR&950DT Products; model dispatch restrictions are described below. This move adds no hardware qualification.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `hidden, residual` | Input | Matching strided [T,H] | FP16/BF16/FP32 | ND |
| `norm` | Attribute | Contiguous [H] weight and variance_epsilon | matching dtype/float | N/A |
| `normalized, updated` | Output | Two fresh contiguous [T,H] tensors | hidden dtype | ND |

## Constraints

The public Triton entry requires matching shapes; model construction owns norm-width/dtype constraints. draft_add_rms_norm preserves its existing BF16 NPU/A5 dispatch and Torch fallback. Inputs remain read-only. Runtime and graph capture use the same wrapper and launch options.

## Origin and Differences

- **Origin**: HY4 Flash DFly adaptation from #24524, split into #25715.
- **Differences**: The HY4 wrapper delegates to `step5/fused_add_rms_norm.py::rounded_add_rms_norm`; its private Triton kernel is removed. The shared kernel adds a compile-time rounded-residual mode and input strides. HY4 retains the BF16 addition boundary and disabled FP fusion. Step5 keeps its existing FP32 residual, output cast, grid and compiler defaults. Continuous columns use the shared singleton-row reduction; strided columns retain a 1D reduction. Width and epsilon remain compile-time constants in the HY4 entry. On Ascend950DT, matched graph microbenchmarks at H4096/B1,8,16,32/Q6 improved contiguous operator latency by 7.5%–14.4% and strided latency by 3.3%–5.3%, with reference accuracy checks passing. This is operator-only evidence, not model throughput or accuracy qualification. There is no standalone warmup registration; runtime/dummy/capture share the wrapper.

## Test Cases

One BF16 B32/Q6 case with strided inputs, exact residual values, RMS reference tolerances and no input mutation. The canonical numerical test runs on an A5 NPU. CPU unit tests retain essential host behavior; they do not emulate the kernel. No full-model accuracy or performance result is inferred from these tests.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_rounded_add_rms_norm.py::test_add_rms_preserves_rounding_and_inputs
```
