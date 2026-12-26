# Mistral 5 wide residual write

## Description

- **Function** — Apply a shared update to three residual streams and return the updated streams.
- **Formula** — For row t and stream i, compute BF16(BF16(stream[t,i] * retention[i]) + update[t] * write[i]).
- **Algorithm** — Each program loads one update row, reuses it across three streams and rounds the retained value before the multiply-add. A mask covers the tail of each row.
- **Supported modes** — Ascend 950 with Triton. The model keeps the upstream implementation for unsupported inputs and batch-invariant execution.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| streams | Input | Three residual streams | BF16 | Contiguous [T, 3D] |
| update | Input | Shared update | BF16 | Contiguous [T, D] |
| retention | Input | Retention factors | BF16 | [3] |
| write | Input | Write factors | BF16 | [3] |
| output | Output | New streams | BF16 | Contiguous [T, 3D] |

## Constraints

The model dispatches for T >= 64 and D equal to 3072 (Nano) or 5632 (Flash).
All tensors reside on the same NPU. Coefficients are computed from the current
layer parameters on every call. Inputs are read-only. Row count changes the launch
grid. Width and its power-of-two block size are compile-time constants.
Graph replay was tested at fixed shapes with changed inputs on Ascend 950DT.

## Origin and Differences

The reference is vLLM's Mistral 5 WideResidualConnection.write. The Triton kernel
combines the retention multiply and addcmul without materializing the full retained
tensor in device memory. It preserves the BF16 rounding point. Readout, RMSNorm
and tensor-parallel communication remain unchanged.

## Test Cases

Run the following from the repository root on Ascend 950DT. The tests compare
outputs exactly with the upstream write and check dispatch at the 64-row boundary.

~~~bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mistral_wide_residual_write.py
~~~

## Example

~~~python
import torch
import torch_npu
from vllm_ascend.ops.triton.mistral.wide_residual import wide_residual_write

streams = torch.randn(64, 9216, dtype=torch.bfloat16, device="npu")
update = torch.randn(64, 3072, dtype=torch.bfloat16, device="npu")
retention = streams.new_full((3,), 0.9)
write = streams.new_full((3,), 0.5)
output = wide_residual_write(streams, update, retention, write)
~~~
