# Qwen4 selected-token FIA

## Description

The Qwen4 QSA attention implementation calls `selected_fia` on a single 950DT
when the installed GBSA metadata operator rejects 256-wide heads. Each query
attends to the union of its selected four-token groups and saved residual tokens
within its causal sequence. The output is softmax(QKᵀ / √256) V over that set.
An empty set produces a zero row.

The wrapper expands valid groups, sorts the token IDs, and gathers BF16 K/V
using the request's page table. The Triton gather masks duplicates and invalid
requests, logical pages and physical pages before loading K/V. Dense fused
infer attention consumes the gathered rows and a Boolean mask.

## Parameters

| Parameter | Direction | Shape and dtype |
| --- | --- | --- |
| `query` | Input | BF16 query rows × query heads × 256 |
| `key`, `value` | Input | BF16 physical pages × 128 × KV heads × 256. Strided pages are supported. |
| `packed` | Input | INT32 rows × (selected group slots + 3 residual slots). Negative slots represent padding. |
| `table` | Input | INT32 requests × logical pages, mapping logical to physical page IDs |
| `requests`, `positions` | Input | Integer request index and logical token position for each query row |
| `lengths` | Input | Integer live token count for each request |
| `output` | Output | Preallocated BF16 tensor with the query shape, updated in place and returned |

## Constraints

The tested model uses 16 query heads, two KV heads, 512 selected group slots
and a compression ratio of four. Rows are processed in tiles of eight to keep
the two temporary BF16 K/V buffers near 32 MiB per tile. Each gather program
handles 16 tokens for one row and KV head. Strides, page geometry, table shape
and index width specialize the gather. Page contents, request IDs and lengths
remain device inputs during graph replay.

## Origin and Differences

This model-specific gather implements Qwen4's sparse selection using the
existing fused infer attention operator. The 4K single-request native profile
keeps its paged FIA path. With a larger configured context, bounded prefill
batches can also use one paged gather per request. The scheduler must provide
a complete packed query partition and a CPU KV-length upper bound of at most
4,096 for every request. Up to eight request spans share this path. Decode
graphs continue to consume live metadata on the device.
A successful 256-head-width GBSA probe selects the
existing GBSA implementation. Retire this compatibility path when all
supported 950DT operator builds support that width.

## Test Cases

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_selected_fia.py
```

The test compares replay against explicit FP32 attention over the selected CPU
rows. It exercises overlapping groups, a saved draft tail, two simultaneous
requests, invalid page IDs, strided cache pages, an empty selection, and the
last logical page of a 1,048,576-token table.
