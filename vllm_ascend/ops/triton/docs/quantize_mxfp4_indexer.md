# MXFP4 index cache writer

## Description

`write_mxfp4_indexer_cache` quantizes each 128-element index key into
64 packed E2M1 bytes and four E8M0 scale bytes. The DeepSeek V4.1 A5 packed
cache path can write the same bytes into a folded cache and format dense MQA
query scales and head weights in the same launch. [Packed cache caller](../../../models/deepseek_v41/mixed_quant_attention.py)

## Parameters

| Parameter | Meaning |
| --- | --- |
| `x`, `slots` | BF16 keys `[T, 128]` and INT32 or INT64 `[T, 2]` physical (page, row) coordinates. A negative coordinate masks that token's cache writes. |
| `data_cache`, `scale_cache` | UINT8 destinations `[P, B, 1, 64]` and `[P, B, 1, 4]`, where `P` counts pages and `B` counts rows per page. |
| `folded` | Optional UINT8 destination `[P, B/8, 1, 544]` on the cache device. Each group stores 512 key bytes followed by 32 scale bytes. |
| `dense_query` | Optional pair of contiguous UINT8 scales `[T, 32, 4]` or `[T, 32, 2, 2]` and contiguous FP32 head weights `[T, 32]`. The scale storage offset must be four-byte aligned for fused formatting. |

## Constraints

The kernel honors the page, row, and last-dimension byte strides of
`data_cache` and `scale_cache` (specializing unit last-dimension strides for
contiguous vector stores). A folded destination requires `B` divisible by
eight and unit last-dimension byte stride.

When `dense_query` meets the layout requirements, the writer returns packed
INT16 scales with shape `[T*32, 2]` and stride `(1, T*32)`, plus BF16
weights `[T, 32]`. The two columns pack scale bytes 0–1 and 2–3 in
little-endian order. Query formatting covers every row, including masked K
slots. An absent or unsupported query layout yields `None` and the cache
write still runs for valid slots.

## Origin and Differences

The existing Ascend MXFP4 writer produces the raw key and scale planes. Its
fused path reuses those quantized bytes for the optional folded destination
and formats the optional query outputs before applying the cache write mask.
[Triton implementation](../quantize_mxfp4_indexer.py)

## Test Cases

The Ascend 950 single-card test compares all three cache planes across ACL
Graph replays with a raw write followed by `fold_indexer_cache_rows`. It
also checks the packed scale words, strides and BF16 weights with an
independent reference, including masked K rows.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_quantize_mxfp4_indexer.py::test_folded_writer_matches_two_pass_graph_replay
```

## Example

Cache row 9 uses lane 1 of folded group 1. Within that group, its 64 key
bytes occupy offsets 64–127 and its four scale bytes occupy offsets 516–519.
