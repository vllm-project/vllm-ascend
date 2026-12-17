# Pipelined NOVA-KV single-token decode

## Description

This specialization of [NovaKVDecodeKernel](nova_kv_decode.md) computes
one query token per request for GQA6 on Ascend 950. The caller projects
queries and restores outputs. Both index planes, including the new token,
remain compressed in device memory. Vector cores reconstruct 256-token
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

The wrapper allocates one partition per active core. Each (request, KV head)
pair receives floor(32 / (batch × heads)) partitions at the default core
count. The kernel reads actual lengths on device for every graph replay.
An empty partition emits zero and negative infinity. The code uses 128-token
page segments and masks the final partial tile. The table must cover the
maximum context. Indexed pages must exist for all visible positions.

## Origin and Differences

The codebooks are permuted once during layer initialization. Partitioning
and query packing are fused into the attention kernel. K RMS is folded
into the logits before the key-mean correction. V RMS scales only the
numerator. A second kernel merges split outputs in FP32. No change to
the trained centers or encoded indices is required. MTP, short prefill
and batch-invariant execution continue to use the generic kernel.

## Test Cases

The one-card tests in `tests/e2e/pull_request/one_card/test_nova_kv_decode.py`
and `test_nova_kv.py` cover graph replay, nonzero starts, empty requests,
nonfinite padding, permuted page tables and writes to live slots.

## Example

```python
from vllm_ascend.ops.tilelang.nova_kv_decode import NovaKVDecodeKernel

planes = books.pack_decode_planes()  # once before capture
work = NovaKVDecodeKernel(max_tokens, heads, 6, views, table, device, batch=batch, pipelined=True)
out, lse = work(query, mean, views, planes, table, starts, ends)
```
