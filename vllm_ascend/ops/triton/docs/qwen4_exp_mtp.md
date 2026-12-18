# Qwen4Exp MTP step 0 row selection

## Description

On Ascend, the Qwen4Exp drafter runs attention on all rows to keep the KV cache
current. For a single indexed-attention layer, it can then select the last row
of each request before the MLP. One kernel gathers the residual, attention
output and optional injection weights.

## Parameters

| Wrapper | Inputs | Result |
| --- | --- | --- |
| `gather_mtp_step0_rows` | Hidden states [T, C*H], attention [T, H], optional injection [T, C], int32 or int64 indices [R] | Corresponding rows in request order with leading dimension R and unchanged dtypes |

## Constraints

Each invocation reads tensors on a single device and writes new outputs. The
gather requires valid source indices in [0, T). Internal NPU layouts such as
FRACTAL_NZ can have contiguous logical strides. The wrapper converts these
inputs to ND before reading rows. A strided last dimension or
index vector uses PyTorch. The kernel specializes on feature widths, including
the optional injection width. The row count determines the launch grid.
The Qwen4 BF16 path uses H=2048 and C=4 on the tested A3 model.

## Origin and Differences

The row gather replaces three independent row selections. The PyTorch
implementation provides a CPU reference and handles strided indices.

## A3 Step 0 data movement

When the installed Triton Ascend package includes TLA, the A3 path can stage
one selected BF16 row per program in UB. It reads the source index once and
copies three contiguous slices of widths 8192, 2048 and 4. The injection
buffer reserves 32 bytes for DMA alignment but transfers only 8 bytes.
The specialization covers 1 to 4096 input rows and 1 to 64 output rows,
after internal layouts have been normalized. Other shapes, missing injection,
other devices and packages without TLA keep the existing dispatch.

## Test Cases

Run the A3 tests with `pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_mtp_step0.py`.
They check exact row selection for contiguous and strided indices, plus eager
execution and graph replay with each input in FRACTAL_NZ format.

## Example

```python
from vllm_ascend.ops.triton.qwen4_exp.hc import gather_mtp_step0_rows

hidden, attention, injection = gather_mtp_step0_rows(hidden, attention, injection, last_token_indices)
```
