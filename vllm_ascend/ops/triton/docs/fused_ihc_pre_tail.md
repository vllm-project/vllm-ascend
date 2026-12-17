# fused_ihc_pre_tail

## Description

- **Function**: Compute the HY4 Flash decode pre and post gates and reduce four hidden channels to one vector per token.
- **Formula**: For token `t`, channel `c` in `0..3` and gate group `g` in `{0, 1}`, let `j = 4*g + c`.
    - `p[t,g,c] = sigmoid((mixes[t,j] * inverse_rms[t,0]) * scales[g] + bias[j])`
    - `reduced[t,d] = BF16(sum_c((p[t,0,c] + epsilon) * FP32(hidden[t,c,d])))`
    - `post_gates[t,c] = magnitude * p[t,1,c] + epsilon`
- **Algorithm flow** (independent tokens):
    1. Compute both FP32 logit matrices in blocks of 128 token-channel pairs. Use the row and column strides of `mixes`.
    2. Apply native sigmoid separately to each matrix.
    3. Weight 1024 hidden elements per Triton program and write the scaled post gates in blocks of 128. Mask partial blocks.
    4. Sum the weighted channels in FP32 with the native reduction and cast the result once to BF16.
- **Supported modes**: Ascend 950DT eager execution and ACLGraph replay. Atlas A2, A3 and 950PR have not been validated.

## Parameters

All seven arguments are required. The outputs are returned in the order shown.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `hidden` | Input | Channel states `[T, 4, 3072]` | BF16 | ND |
| `mixes` | Input | Gate projections `[T, M]` | FP32 | ND |
| `inverse_rms` | Input | Inverse RMS per token `[T, 1]` | FP32 | ND |
| `scales` | Input | Pre and post multipliers `[2]` | FP32 | ND |
| `bias` | Input | Four pre and four post offsets `[8]` | FP32 | ND |
| `magnitude` | Attribute | Post gate multiplier | float | scalar |
| `epsilon` | Attribute | Offset added to both gates | float | scalar |
| `reduced` | Output | Reduced states `[T, 3072]` | BF16 | ND |
| `post_gates` | Output | Post gates `[T, 4]` | FP32 | ND |

## Constraints

- `T > 0`. The [model caller](../../../models/hy_v4_flash/ihc.py) selects fully precise decode batches without sequence parallel input.
- All tensors reside on one NPU. All inputs except `mixes` must be contiguous. `M >= 8`. Columns 0–3 contain pre projections and 4–7 contain post projections. Extra columns are ignored.
- Supply finite inputs, positive inverse RMS and the checkpoint's gate constants. HY4 uses `magnitude=2.0`. The wrapper does not clamp gate values.
- Both kernels disable floating-point contraction. Token count controls the grid without JIT specialization. Keep shapes, strides, input addresses and scalar attributes fixed for a captured graph. Update input contents before replay.

## Origin and Differences

- **Origin**: The eager gate computation in vLLM's `HYV4HCPreLayer`, adapted for Ascend in [the HY4 iHC implementation](../hy_v4_flash/ihc.py).
- **Differences**:
    - Two Triton kernels fuse the elementwise operations around native sigmoid and sum to preserve the eager reduction and rounding order.
    - The caller supplies the projection and inverse RMS. This operator returns the post gates for the subsequent residual update.

## Test Cases

The [NPU tests](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_native_ihc.py) compare both outputs with a CPU reference for `T = 1, 48, 96, 192` and check graph replay with changed inputs.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_native_ihc.py -k ihc
```

## Example

```python
import torch
import torch_npu

from vllm_ascend.ops.triton.hy_v4_flash.ihc import fused_ihc_pre_tail

hidden = torch.randn(48, 4, 3072, device="npu", dtype=torch.bfloat16)
mixes = torch.randn(48, 8, device="npu", dtype=torch.float32)
inverse_rms = (hidden.float().flatten(1).square().mean(1, keepdim=True) + 1e-6).rsqrt()
scales = torch.ones(2, device="npu", dtype=torch.float32)
bias = torch.zeros(8, device="npu", dtype=torch.float32)
reduced, post_gates = fused_ihc_pre_tail(hidden, mixes, inverse_rms, scales, bias, 2.0, 1e-5)
assert reduced.shape == (48, 3072)
assert post_gates.shape == (48, 4)
```
