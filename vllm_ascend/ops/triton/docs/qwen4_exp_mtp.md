# Qwen4Exp MTP step 0 row selection

## Description

On Ascend, the Qwen4Exp drafter runs attention on all rows to keep the KV cache
current. For a single indexed-attention layer, it can then select the last row
of each request before the MLP. One kernel gathers the residual, attention
output and optional injection weights.

## Parameters

| Wrapper | Inputs | Result |
| --- | --- | --- |
| `gather_mtp_step0_rows` | Hidden states [T, C*H], attention [T, H], optional injection [T, C], integer indices [R] | Corresponding rows in request order with leading dimension R and unchanged dtypes |

## Constraints

Each invocation reads tensors on a single device and writes new outputs. The
gather requires valid source indices in [0, T). A strided last dimension or
index vector uses PyTorch. The kernel specializes on feature widths, including
the optional injection width. The row count determines the launch grid.
The Qwen4 BF16 path uses H=2048 and C=4 on the tested A3 model.

## Origin and Differences

The row gather replaces three independent row selections. The PyTorch
implementation provides a CPU reference and handles strided indices.

## Test Cases

Run the A3 tests with `pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_mtp_step0.py`.
They check exact row selection for contiguous and strided indices.

## Example

```python
from vllm_ascend.ops.triton.qwen4_exp.hc import gather_mtp_step0_rows

hidden, attention, injection = gather_mtp_step0_rows(hidden, attention, injection, last_token_indices)
```
