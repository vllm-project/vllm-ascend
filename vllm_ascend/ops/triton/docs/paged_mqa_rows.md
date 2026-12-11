# Paged MQA row preparation

## Description

`build_mqa_rows` prepares the per-token inputs to DeepGEMM's paged MQA
scorer for the DeepSeek V4.1 C1 and C2 indexer in Prefill and Decode. The indexer
calls it in `prepare_mqa_sources` when preparing a shared graph plan, or in
the paged scorer when scoring without a prepared plan. [Indexer call sites](../../../models/deepseek_v41/indexer.py)

## Parameters

| Input | Meaning |
| --- | --- |
| `positions`, `slots` | Contiguous integer vectors for the `T` query rows. Positions are logical token positions. If supplied, SWA slots mark padding by sign. Eager Prefill passes `None` because live queries can lack a retained SWA slot. |
| `metadata` | `num_reqs = R`, cumulative query boundaries `query_start_loc[:R+1]`, used cache lengths `cache_seq_lens[:R]`, and an INT32 request page table with `P` columns. |
| `row_offset` | Starting row of this chunk in the complete batch. Defaults to zero. |
| `ratio`, `page_rows` | Tokens per compressed cache row (1 for C1, 2 for C2) and cache rows per page. |
| `topk`, `lengths` | TopK limit and an optional contiguous INT32 buffer with space for `T` lengths. The kernel writes `min(visible, topk)` to each row when supplied. |

The return order is `(visible, owners, table)`. The first two outputs are
INT32 vectors of length `T`. The row page table has shape `[T, P]`.

## Constraints

For a live row within request `r`, the visible bound
is `max(0, min((position + 1) // ratio, cache_seq_lens[r]))`. Padding rows
and negative slots get a zero bound. Every row with a zero bound gets a
distinct owner `R + row`, including a live C2 query with no visible pair yet.

A positive bound assigns owner `r`. The kernel copies the first
`min(P, ceil(cache_seq_lens[r] / page_rows))` page IDs from that request.
DeepGEMM reads the first row's page table for a group, so this prefix covers
the request's used cache even when the first query sees fewer rows. Only the
copied prefix is defined.

The caller supplies a nonempty batch and request list, a positive page
width, and same-device tensors. The request table has unit inner stride.
Query positions, slots and cache lengths can change across ACL Graph
replays. Token and request counts, page-table geometry, compression ratio,
page size, TopK, and the presence of `slots` and `lengths` are launch specializations.

## Origin and Differences

The Ascend indexer launches `_paged_mqa_rows_kernel` to build row metadata
on device before calling DeepGEMM. [Triton implementation](../paged_mqa_rows.py)

## Test Cases

The Ascend 950 single-card test compares visible lengths, owners, defined
page prefixes and optional TopK lengths with a host reference for both ratios.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_paged_mqa_rows.py::test_paged_mqa_rows_match_reference
```

## Example

For C2, a live query at position 9 with 160 used cache rows has a visible
bound of 5. With 128 rows per page, the kernel copies both used page IDs.
