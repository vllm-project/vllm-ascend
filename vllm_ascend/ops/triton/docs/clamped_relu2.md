# fused_clamped_relu2

## Description

- **Function**: Apply a tanh clamp and squared ReLU without a gate multiply.
- **Formula**: For each element, compute `z = 16 * tanh(x / 16)` in FP32 and return `max(0, z)²` in BF16. Routed experts round `z` to BF16 before squaring.
- **Algorithm flow**: Process independent blocks of 8192 elements with a masked tail. High-precision tanh preserves the reference rounding.
- **Supported modes**: Ascend 950, eager and operator graph replay.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| x | Input | FFN projection | BF16 | Contiguous |
| routed | Attribute | Round the clamped value before ReLU | bool | N/A |
| return | Output | New tensor matching the input shape | BF16 | Contiguous |

## Constraints

The model dispatches contiguous BF16 NPU inputs with a clamp scale of 16 and
8192 to 2147483647 elements. Smaller projections use the reference path to avoid
launch overhead. Only the rounding mode and block size are compile-time constants.
The input is unchanged.

## Origin and Differences

- **Origin**: Mistral 5 dense, shared and routed FFN activations.
- **Differences**: A single Triton launch replaces separate elementwise operations and avoids intermediate FP32 tensors in HBM.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_clamped_relu2.py
```

## Example

```python
import torch
from vllm_ascend.ops.triton.activation.clamped_relu2 import fused_clamped_relu2

x = torch.randn(2048, 3072, device="npu", dtype=torch.bfloat16)
y = fused_clamped_relu2(x, routed=False)
```
