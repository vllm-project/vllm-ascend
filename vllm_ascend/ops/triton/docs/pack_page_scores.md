# pack_page_scores

## Description

- **Function** — Select local pages from MiniMax M3 C8 Indexer CP decode scores and pack the existing exchange buffer.
- **Formula** — A row sees `ceil(length / page_size)` local pages. Local page `i` maps to `i * world + rank`.
- **Algorithm flow** — Skip sorting if the tile fits in TopK. Otherwise select by descending score and break cutoff ties by smaller local ID. Apply the per-query limit and exclude forced initial pages after selection. The downstream merge restores forced pages and orders the result.
- **Supported modes** — Uniform decode with C8 or BF16 index keys and the Ascend Triton sort extension. Tested on A3. Other cache formats retain CANN TopK.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| scores | Input | Raw local scores, H heads, T queries and W columns | FP32 | H × T × W |
| lengths | Input | Local scored token lengths for B requests | INT32 | B |
| limits | Input | Exclusive local page bound for each query | INT32 | T |
| world, rank | Attribute | Number of shards and zero-based owner | int | Scalar |
| topk, init, page_size | Attribute | K candidates, forced prefix pages and tokens per page | int | Scalar |
| result | Output | Global IDs paired with the FP32 score bits | INT32 | (H × T) × K × 2 |

## Constraints

H and B are positive. T is a positive multiple of B. The wrapper checks extents, dtypes and device agreement before launch. Lengths are nonnegative and fit the local table. Each row has finite scores for valid pages.
The caller uses CANN TopK for tables narrower than K, tables wider than the sort budget, or unsupported K.
The aligned power-of-two widths tested are 8, 16 and 32. Each FP32 sort plane uses at most 16 KiB across 8 or 16 rows.
The wrapper reads its inputs and allocates a new result. Invalid pairs hold -1 and the bit pattern of negative infinity.
Candidate order is internal to the global merge. Graph replay uses device lengths and limits.
The table stride, tile, K, page size and shard count specialize the kernel. T, query length, rank and initial page count are runtime arguments.

## Origin and Differences

The original path consumed CANN TopK IDs and scores in `pack_local_candidates`.
This implementation reads raw scores and writes the same pairs without materializing separate candidate tensors.
The collective and global merge are unchanged.

## Test Cases

Compare IDs and FP32 bits exactly after ordering by ID against a stable PyTorch sort with the same masks.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_msa_m3_index_postprocess.py -k pack_page_scores
```
