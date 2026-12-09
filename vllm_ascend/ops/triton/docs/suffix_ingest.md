# Suffix corpus ingestion

## Description

`SuffixSpeculator.on_requests_finished` adds finished documents to the NPU corpus before their request slots can be reused. It retains the prompt tail and response, truncates the document to its last `corpus_len - 1` tokens as needed, and writes a `-1` separator. Documents are processed in sorted request ID order across ranks.

The emit kernel produces two dense record planes for the two-token and four-token hash families. The pipeline sorts FP32 table address keys, gathers the corresponding int64 payloads, and performs an exact segmented maximum across tile boundaries. Each payload packs the document sequence number and corpus position. The last step merges the maximum into the table and publishes the staged corpus head and document sequence on the same stream.

## Parameters

| Parameter | Role | Shape and dtype |
| --- | --- | --- |
| Request token IDs | Input | Int32 token rows and row stride |
| Finished documents | Input | Int32 `[F, 2]` request slot and retained prompt start |
| Total lengths | Input | Int32 `[max_num_reqs]` logical token counts |
| Corpus | In/out | Int32 ring of `corpus_len` tokens |
| Hash table | In/out | Int64 entries for two hash families |
| Head and sequence | In/out | Int64 scalars with separate staged outputs |
| Emit records and carry buffers | Scratch | Dense float32 keys, int64 values and prefixes, per-tile summaries and carries |

## Constraints

- The corpus is disabled at capacity zero. Capacity one retains zero payload tokens and writes one separator per document.
- A document's scratch plane is bounded by `min(max_model_len, corpus_len - 1)`, rounded up to the emit tile size, with at least one tile for separator and state updates. Allocation covers both record families for all configured request slots. The sort consumes only the active prefix for the current batch.
- Table addresses, including the padding sentinel, must fit exactly in FP32. The constructor limits table cells to `2**24`. Kernels clamp addresses for masked lanes before forming pointers.
- The carry scan specializes on the power-of-two block width. The active tile count is a runtime argument, so counts within the same width can reuse that specialization. The finished-document hook runs outside the captured model forward.

## Origin and Differences

The pipeline preserves corpus placement and the latest-document ordering of the original atomic implementation. Dense records and the sort and segmented-max chain replace indirect atomic updates. The reduction preserves the int64 payload ordering exactly.

## Test Cases

The CPU tests check construction and workspace size. The single-card tests compare corpus and table state with independent references, including empty and truncated payloads, repeated batches, padding, cross-tile carries and counter rollover.

```bash
pytest -sv tests/ut/worker/v2/test_suffix_speculator.py
pytest -sv tests/e2e/pull_request/one_card/spec_decode/test_suffix_speculator_ascend.py
```
