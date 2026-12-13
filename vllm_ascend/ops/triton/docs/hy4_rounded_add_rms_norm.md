# rounded_add_rms_norm

## Description

- **Function**: Add a residual and RMS-normalize the explicitly rounded sum into separate outputs.
- **Formula**: updated = cast_hidden_dtype(hidden + residual); normalized = (updated *rsqrt(mean(updated²)+epsilon))*weight.
- **Algorithm flow**: One program per row, with an explicit cast of the residual sum before the FP32 RMS reduction.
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
- **Differences**: This reorganization moves the existing implementation into its own operator module. Arithmetic, rounding, tiling, specialization controls and launch options are unchanged. Moving source modules may invalidate old JIT artifacts once. There is no standalone warmup registration; runtime/dummy/capture share the wrapper.

## Test Cases

The shared table checks exact residual values, dtype-specific RMS tolerances, strided inputs and no input mutation. Numerical device tests are canonical nightly cases; CPU tests cover host allocation, dispatch/rejection and ownership rather than emulating device arithmetic. No full-model accuracy/performance result is inferred from these tests.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_rounded_add_rms_norm.py::test_add_rms_preserves_rounding_and_inputs
```
