# NOVA-KV compressed decode

## Description

`NovaKVDecodeKernel` runs split attention over paged NOVA-KV vectors on
Ascend 950. Each tile reconstructs normalized K/V groups from the selected
codebook rows and rescales them by their saved RMS. The kernel evaluates
`softmax(scale * Q Kᵀ) V` in the transformed basis and combines nonempty
splits using their log-sum-exp values. The attention backend maps the result
back to the model basis. No persistent dense history is allocated.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `query` | Input | Projected queries | FP32 | Grouped projection |
| `mean` | Input | Key mean contribution | FP32 | Per query row |
| `views` | Input | Two index planes and one scale plane | UINT8, BF16 | [pages, heads, 64 or 3, page size] |
| `books` | Input | Independent K/V center tables | FP16 | [2 × heads, 64, 256, 4] or packed [2, heads, 64, 4, 2, 128] |
| `pipelined` | Attribute | Use packed byte planes for single-token GQA6 | bool | Scalar |
| `table` | Input | Logical to physical pages | INT32 | [batch, blocks] |
| `starts`, `ends` | Input | Half-open visible ranges | INT32 | [batch] |
| `query_ends` | Input | Optional causal limits for MTP | INT32 | [batch, query tile] |
| Output, log-sum-exp | Output | Rotated values and normalization | FP32 | Per query row |

## Constraints

Use head size 256, page sizes divisible by 128 and the same page strides
during capture and replay. The graph owns fixed-size scratch buffers.
Update device sequence lengths and page tables before each replay. Empty
rows return zero output and negative infinity for log-sum-exp.

## Origin and Differences

The implementation reconstructs dual vector-quantized history on chip.
Both the current decode token and earlier tokens use compressed pages.
The [pipelined specialization](nova_kv_pipelined_decode.md) restores K and V
with the same FP32 RMS multiplication and FP16 rounding as the generic
kernel. Both use 128-token online softmax tiles and the same logical split
size for a given batch and context limit.

## Test Cases

`tests/e2e/pull_request/one_card/test_nova_kv_decode.py` compares dense
reconstruction against eager and captured execution for batches of one
and four with padded and unpadded pages.

## Example

```python
from vllm_ascend.ops.tilelang.nova_kv_decode import NovaKVDecodeKernel

work = NovaKVDecodeKernel(max_tokens, heads, groups, views, table, device, batch=batch)
out, lse = work(query, mean, views, books, table, starts, ends)
```
