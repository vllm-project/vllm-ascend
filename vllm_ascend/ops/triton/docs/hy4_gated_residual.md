# gated_residual

## Description

- **Function**: Apply the hidden-correction gate and add its rounded branch to the anchor.
- **Formula**: output = anchor + cast_branch_dtype(gate * branch); the product is rounded before the FP32 addition and final output cast.
- **Algorithm flow**: A 1024-element tile computes the multiply, product rounding and residual addition.
- **Location and caller**: [gated_residual.py](../hy_v4_flash/gated_residual.py), called by `DFly` hidden correction in [dfly.py](../../../models/hy_v4_flash/dfly.py). Model-specific.
- **Supported modes**: A5 is the retained numerical-test target. A2/A3 validation is N/A; eager and graph execution use the same wrapper.

## Parameters

```python
gated_residual(anchor, branch, gate)
```

All three inputs are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `anchor, branch` | Input | Matching strided [T,H] tensors | FP16/BF16/FP32 | ND |
| `gate` | Input | [H] gate, strided columns supported | same dtype | ND |
| `output` | Output | Fresh contiguous [T,H] | anchor dtype | ND |

## Constraints

- `anchor` and `branch` must be matching `[T,H]` tensors; the wrapper rejects unequal shapes. `gate` is `[H]`. Model callers supply matching BF16 dtypes and the same NPU; other floating dtypes are not qualified by the retained BF16 test.
- Independent row/column strides are passed for anchor/branch and a channel stride is passed for gate. In-range strided views are supported. Output is freshly allocated contiguous storage in `anchor.dtype`; inputs are read-only.
- The multiplication is rounded to `branch.dtype` before the FP32 residual addition. Replacing it with a fully fused FP32 multiply-add changes the interface numerics.
- Capture and runtime call the same wrapper; input addresses/strides and matching T/H specialization must stay compatible with the captured graph.

### JIT specialization

The kernel specializes `NUM_ELEMENTS=T*H`, `HIDDEN_SIZE=H`, all five source strides and `BLOCK_SIZE=1024`; pointer dtypes/alignment also matter. Both row-count and stride changes can therefore compile variants even though the grid is derived from element count. `enable_fp_fusion=False` is intentional. No value-specialization suppression, standalone warmup registration or cold-compile measurement is added.

## Origin and Differences

- **Origin**: HY4 Flash DFly adaptation from #24524, split into #25715.
- **Differences**: This reorganization moves the existing implementation into its own operator module. Arithmetic, rounding, tiling, specialization controls and launch options are unchanged. Moving source modules may invalidate old JIT artifacts once. There is no standalone warmup registration; runtime/dummy/capture share the wrapper.

## Test Cases

One BF16 B32/Q6 case with strided inputs, compared exactly against separately rounded CPU multiplication/addition. The canonical numerical test runs on an A5 NPU. CPU unit tests retain essential host behavior; they do not emulate the kernel. No full-model accuracy or performance result is inferred from these tests.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_gated_residual.py::test_gated_residual_preserves_rounding_and_inputs
```
