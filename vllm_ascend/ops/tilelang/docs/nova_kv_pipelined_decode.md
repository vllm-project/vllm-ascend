# Pipelined NOVA-KV single-token decode

## Description

This specialization of [NovaKVDecodeKernel](nova_kv_decode.md) computes
one query token per request for GQA6 on Ascend 950. The caller projects
queries and restores outputs. Both index planes, including the new token,
remain compressed in device memory. Vector cores reconstruct 128-token
tiles in on-chip buffers while Cube computes QK and PV.

## Parameters

The [wrapper](nova_kv_decode.md#parameters) owns input validation and
graph scratch. All parameters use the same layout as the generic path
except for the following restrictions.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `books` | Input | K/V, head, group, component, low/high byte, byte pairs | FP16 storage | [2, heads, 64, 4, 2, 128] |
| `query` | Input | Contiguous projected queries | FP32 | [batch, heads, 6, 256] |
| `table` | Input | Contiguous physical page indices | INT32 | [batch, blocks] |
| `pipelined` | Attribute | Select this implementation | bool | True |

## Constraints

The wrapper reserves `ceil(max_tokens / split_tokens)` logical splits per
(request, KV head) pair. Each split needs 16 × (256 + 1) FP32 scratch
elements for partial results and log-sum-exp values. The kernel reads
live lengths on every replay and skips splits past the end of a request.
The merge only reads live splits. An empty request returns zero output
and negative infinity for log-sum-exp. The table must cover the maximum
context. Indexed pages must exist for all visible positions.

## Origin and Differences

The codebooks are permuted once during layer initialization. Each vector
core restores 128 channels in two stripes. It masks invalid RMS entries,
multiplies the codewords by the saved RMS in FP32 and rounds to FP16
before QK and PV. Cube consumes the two channel halves in order. Online
softmax uses the same 128-token boundaries as generic decode.

The scheduler rotates the split assignment for each batch and head pair.
The second kernel merges partials in logical split order in FP32. For up
to 128 splits it stages live partials in on-chip memory. Larger split
counts use the generic global-memory merge. MTP, short prefill and
batch-invariant execution continue to use the generic kernel.

## Test Cases

The one-card tests in `tests/e2e/pull_request/one_card/test_nova_kv_decode.py`
and `test_nova_kv.py` cover graph replay, nonzero starts, empty requests,
nonfinite padding, permuted page tables and writes to live slots. The
decode test compares both output and log-sum-exp with the generic
implementation at zero tolerance and checks a dense reference separately.

## Example

```python
from vllm_ascend.ops.tilelang.nova_kv_decode import NovaKVDecodeKernel

planes = books.pack_decode_planes()  # once before capture
work = NovaKVDecodeKernel(max_tokens, heads, 6, views, table, device, batch=batch, pipelined=True)
out, lse = work(query, mean, views, planes, table, starts, ends)
```
