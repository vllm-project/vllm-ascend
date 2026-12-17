# GeGLU

## Description

[geglu](../activation/geglu.py) computes the tanh approximation of GELU on
the first half of each row and multiplies it by the second half.
Each vector core processes complete tiles in a grid-stride loop. A tile
contains 3072 or 2688 values from each half and never crosses a row boundary.

## Parameters

- Input `x` has shape `[M, 2 * D]` and contains the gate followed by the up projection.
- The result is a contiguous BF16 tensor of shape `[M, D]` on the same device.

## Constraints

`AscendGeluAndMul` selects this kernel on Ascend 950 with Triton for
contiguous BF16 NPU matrices without gradients, `approximate="tanh"`,
`M >= 512`, positive `D` divisible by 3072 or 2688 and fewer than 2^31 input
elements. This keeps offsets in signed 32-bit range. Short eager batches
use the native implementation because dispatch overhead can outweigh
the device savings. Other unsupported inputs also use the native path.

For a 21504-wide projection, the 3072-element tile covers the full width.
The 2688-element tile covers local widths 10752, 5376 and 2688 at TP2,
TP4 and TP8 respectively. The 3072-element tile takes priority when both fit.

## Origin and Differences

The reference is vLLM's `GeluAndMul.forward_native`. For gate value x,
the kernel evaluates x / (1 + exp(-sqrt(8/pi) * x * (1 + 0.044715 * x²)))
in FP32. It rounds the activation to BF16 before multiplication, preserving
the intermediate rounding of the two PyTorch operations without writing
the activation to global memory. Rounding only the final product can
change greedy token selection.

### Why preserve the intermediate?

On Ascend 950DT, `npu_geglu(x, dim=-1, approximate=1, activate_left=True)`
returned a BF16 activation matching PyTorch, but its fused product sometimes
differed from multiplying that activation by the up projection. For example,
with seed 44 and `torch.randn(128, 43008, device="npu", dtype=torch.bfloat16)`,
757163 of 2752512 products differed. All passed the BF16 elementwise bound
`abs(error) <= (1 + abs(reference)) / 64`, with maximum absolute error 0.0625.
This is a rounding difference within tolerance. A greedy token can still
change when logit margins are small. This implementation targets exact
agreement with the two-step reference on the tested inputs.

## Test Cases

`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_geglu.py`
compares against PyTorch with zero tolerance for all finite BF16 gate
values with unit multipliers and for random products with multiple widths.
`tests/ut/ops/test_activation.py` covers fallback and dispatch boundaries.

## Example

```python
import torch
from vllm_ascend.ops.triton.activation.geglu import geglu

x = torch.randn(512, 43008, device="npu", dtype=torch.bfloat16)
y = geglu(x, 3072)
assert y.shape == (512, 21504)
```
