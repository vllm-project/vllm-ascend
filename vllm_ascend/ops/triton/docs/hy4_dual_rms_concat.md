# dual_rms_concat

## Description

- **Function**: RMS-normalize two inputs and concatenate their independently normalized rows.
- **Formula**: concat((a *rsqrt(mean(a²)+eps_a))*w_a, (b *rsqrt(mean(b²)+eps_b))*w_b). Reductions and affine products use FP32, then store in the input dtype.
- **Algorithm flow**: One program per row and side; no intermediate normalized tensors.
- **Supported modes**: Generic Triton entry points target Atlas A2/A3 and 950PR&950DT Products; model dispatch restrictions are described below. This move adds no hardware qualification.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `a, b` | Input | Matching [T,H] tensors, including strided rows/columns | FP16/BF16/FP32 | ND |
| `norm_a, norm_b` | Attribute | Contiguous [H] weights and variance_epsilon | same dtype/float | N/A |
| `output` | Output | Fresh contiguous [T,2H] | same as a | ND |

## Constraints

Matching input shapes; model construction supplies matching norm weights/dtypes. Inputs and weights are read-only. Runtime and graph capture use the same wrapper and launch options.

## Origin and Differences

- **Origin**: HY4 Flash DFly adaptation from #24524, split into #25715.
- **Differences**: This reorganization moves the existing implementation into its own operator module. Arithmetic, rounding, tiling, specialization controls and launch options are unchanged. Moving source modules may invalidate old JIT artifacts once. There is no standalone warmup registration; runtime/dummy/capture share the wrapper.

## Test Cases

H4096, Q6, B1/B32, BF16 contiguous/strided plus FP16 and FP32; independent CPU RMS reference and unchanged inputs. Numerical device tests are canonical nightly cases; CPU tests cover host allocation, dispatch/rejection and ownership rather than emulating device arithmetic. No full-model accuracy/performance result is inferred from these tests.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_dual_rms_concat.py::test_dual_rms_concat_preserves_rounding_and_inputs
```
