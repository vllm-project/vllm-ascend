# NOVA-KV page writes and query preparation

## Description

The Ascend 950 GQA backend uses these operations during prefill and before
[compressed decode](../../tilelang/docs/nova_kv_decode.md).

- `cache.py` writes vector indices and scales into padded pages and decodes bounded tiles.
- `encode.py` uses a common encoder for prefill, decode and verification.
  After the head transform, each four-channel vector divided by its head RMS
  selects the closest of 256 centers by squared Euclidean distance.
- `metadata.py` computes visible prefix lengths. For a verification width
  `W`, token `i` can see at most `max(0, seq_len - W + 1 + i)` tokens.
- `query.py` projects grouped queries into the key reconstruction basis
  and computes the contribution from the key mean. D256 batches of 128 or
  more tokens use a blocked FP32 dot product over 64 rows and 128 output
  columns. One tile owns the mean correction for each row.
- `prefill.py` combines two contiguous FIA outputs and their log-normalizers
  in FP32. It assigns zero weight to empty segments. Two empty inputs give
  a zero output and negative infinity for the log-normalizer.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `key`, `value` | Input | Current token vectors | BF16 | [tokens, heads, 256] |
| `books` | Input | Prepared transforms and independent codebooks | FP32 transforms, FP16 centers | Per KV head |
| `slots` | Input | Flattened physical offsets, negative for padding | INT32 or INT64 | [tokens] |
| `views` | Output | K/V planes and scales sharing page storage | UINT8, BF16 | [pages, heads, 64 or 3, page size] |
| `seq_lens` | Input | Visible request lengths | INT32 | [batch] |
| `starts`, `ends`, `row_ends` | Output | Half-open ranges and per-query upper bounds | INT32 | [batch] or [batch, tile] |
| `query` | Input | Grouped query projection input | BF16 or FP32 | [batch, heads, groups, 256] |

## Constraints

Page size is a multiple of 128. The shared vector primitive accepts D256 and D512.
The GQA path uses two independent D256 vectors. D512 is tested in isolation.
The root mean square is computed once per vector. Short inputs compare four
groups at a time. At 128 tokens and above, 64 rows share one set of 256 FP16
centers. Compare squared distances in FP32 and break ties by minimum index.
Retain the input norm in the distance calculation for consistent rounding.

Aligned history reads gather 16 groups from each 128-token page fragment
and write token-major (TND) vectors. The last fragment is masked. Nonaligned
starts use the general reader. FIA processes bounded tiles of up to 8,192
tokens. Transform the merged history output only once and correct its
log-normalizer for the key mean before merging with the causal current chunk.
Use contiguous slot metadata and prepare the codebooks before graph capture.
Graph replay updates lengths and slot values in place with fixed shapes.

## Origin and Differences

These operators implement the NOVA-KV v2 layout on Ascend. They skip
negative slots and preserve padding between pages.

## Test Cases

Run `tests/e2e/pull_request/one_card/test_nova_kv.py` for eager writes,
graph replay and causal verification. CPU tests in `tests/ut/ops/test_nova_kv.py`
cover tiled history, mean correction and segment merging. Device tests compare
D256/D512 indices, scales and reconstruction with a dense reference. They
also check partial pages with padding, grouped projections, empty rows and
the lifetime of asynchronous prefill writes.

## Example

```python
from vllm_ascend.ops.triton.nova_kv.metadata import compute_decode_bounds

# Provide one entry per request in each device tensor.
compute_decode_bounds(seq_lens, slots, starts, ends)
```
