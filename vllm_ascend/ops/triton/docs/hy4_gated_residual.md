# gated_residual

## Description

- **Function**: Apply the hidden-correction gate and add its rounded branch to the anchor.
- **Formula**: output = anchor + cast_branch_dtype(gate * branch); the product is rounded before the FP32 addition and final output cast.
- **Algorithm flow**: A 1024-element tile computes the multiply, product rounding and residual addition.
- **Supported modes**: Generic Triton entry points target Atlas A2/A3 and 950PR&950DT Products; model dispatch restrictions are described below. This move adds no hardware qualification.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `anchor, branch` | Input | Matching strided [T,H] tensors | FP16/BF16/FP32 | ND |
| `gate` | Input | [H] gate, strided columns supported | same dtype | ND |
| `output` | Output | Fresh contiguous [T,H] | anchor dtype | ND |

## Constraints

The model supplies matching feature/gate widths and dtypes. Inputs are read-only. Runtime and graph capture use the same wrapper and launch options.

## Origin and Differences

- **Origin**: HY4 Flash DFly adaptation from #24524, split into #25715.
- **Differences**: This reorganization moves the existing implementation into its own operator module. Arithmetic, rounding, tiling, specialization controls and launch options are unchanged. Moving source modules may invalidate old JIT artifacts once. There is no standalone warmup registration; runtime/dummy/capture share the wrapper.

## Test Cases

The shared norm-fusion table also compares this operation exactly against separately rounded CPU multiplication/addition. Numerical device tests are canonical nightly cases; CPU tests cover host allocation, dispatch/rejection and ownership rather than emulating device arithmetic. No full-model accuracy/performance result is inferred from these tests.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_gated_residual.py::test_gated_residual_preserves_rounding_and_inputs
```
