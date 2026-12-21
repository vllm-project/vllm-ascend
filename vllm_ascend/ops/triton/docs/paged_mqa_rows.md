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
replays. Token count, request count and row offset are runtime scalars.
The request reduction uses a power-of-two block and masks inactive lanes.
Prefill groups 1–16 requests into a 16-lane reduction. Decode keeps the
small blocks. The query and page-table buffers are never padded to 16 requests.
Page-table geometry, compression ratio, page size, TopK, and the presence
of `slots` and `lengths` remain launch specializations.

## JIT warmup

With JIT warmup enabled, A5 V4.1 DeepSelect workers register the layout
of each index cache after block-table allocation. The worker compiles
each request block size up to the next power of two of `max_num_seqs`.
Each prefill block has three variants (C1 producer, C1 split consumer
and C2 paged prefill). Each decode block has two, one per ratio. At
`max_num_seqs=16`, this gives 3 prefill and 10 decode keys. Neither the
number of possible chunk lengths nor the maximum context length multiplies
this count for a fixed page-table layout. Warmup uses tensor descriptors
and does not allocate a full per-token page table or run inference.

This covers the standard aligned V4.1 inputs. A different dtype, pointer
alignment or page-table layout can require a different kernel. Triton
stores its binary cache separately from DeepGEMM and CANNBotDSL.

When `enable_jit_warmup=False` (the usual setting with `--enforce-eager`),
the worker skips registration and warmup. Triton compiles each variant
on first use if it is missing from the disk cache. For a prefill-only
worker with at most 16 requests and the layout above, this means at most
three prefill variants and no unused decode variants.

## Contiguous C2 Prefill

The eager C2 path calls `gather_c2_prefill(cache, positions, metadata, pitch, topk, lengths)`
once per index source before scoring chunks. Each 64- or 128-row page has a
64-byte packed FP4 key per row followed by a 4-byte E8M0 scale per row in
a separate plane. The UINT8 cache supports padding between pages. The cache
offset and page stride must be divisible by 32 bytes for the external
FlashMLA TileLang loader. The indexer uses paged MQA when alignment is
insufficient or the loader is unavailable. Each request has a
`pitch` rounded up to 512 rows from the maximum compressed sequence length.
The request table covers all used pages. Only the used cache prefix is valid.

The bounds kernel also builds INT32 load segments on device. Each record
contains the physical page ID, zero, the valid row count, and the destination
row in the padded buffer. Unused records have page ID -1 and zero rows.
The pinned DeepInfer [TileLang loader](../../../models/deepseek_v41/flashmla_kv/cache.py)
reads the two planes using `FP4_INDEX_KV_FORMAT` without dequantizing.
Only the scale pairs are transposed for DeepGEMM.

The wrapper returns `None` if the loader is unavailable. Otherwise it returns
`((keys, scales), starts, stops, visible)`. Keys are contiguous
INT8 storage of shape `[R * pitch, 64]`. Scales are INT16 pairs with column
stride `R * pitch`. The three INT32 vectors have length `T`. For request
`r`, the global range is `[r * pitch, r * pitch + visible)` with the C2
causal bound above. DeepGEMM writes scores relative to the start, so
DeepSelect returns request-local indices. Optional lengths are written
in place. The kernels specialize on page geometry, table stride, TopK and
length output presence. Request counts, tokens and pitch are runtime inputs.

## Origin and Differences

The Ascend indexer launches `_paged_mqa_rows_kernel` to build row metadata
on device before calling DeepGEMM. [Triton implementation](../paged_mqa_rows.py)

## Test Cases

The Ascend 950 single-card test compares visible lengths, owners, defined
page prefixes and optional TopK lengths with a host reference for both ratios.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_paged_mqa_rows.py
```

## Example

For C2, a live query at position 9 with 160 used cache rows has a visible
bound of 5. With 128 rows per page, the kernel copies both used page IDs.
