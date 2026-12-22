# QSA INT8 and MXFP8 C8 selected-row gather

## Description

The [resolved-row path](../../../models/qwen4_exp/hisparse_c8.py) gathers QSA HiSparse rows from a strided packed cache and writes native GBSA K, V, and dynamic K-scale pages. Atlas A2 and A3 use it for eager single-token INT8 C8 decode. Ascend 950 (A5) also supports MXFP8 C8 decode with graph capture and speculative tokens. The gather preserves code and scale bits and selected row order. Native resident pages bypass this gather, including [host-backed pages](qsa_residency.md).

For virtual row `r`, the packed source byte offset is `max(r, 0) // 128 * page_stride + max(r, 0) % 128 * 544`. The operator copies the first 256 bytes to K and the next 256 bytes to V. The scale starts at byte 512. INT8 uses four bytes for one FP32 scale. MXFP8 uses eight E8M0 bytes copied as one 64-bit word. Padding uses source row zero. GBSA masks it using the selected lengths.

## Parameters

### try_prepare_qsa_c8_decode_layout

For each query, retain complete groups of four valid physical rows and append valid residual rows in selection order. The wrapper writes `lengths` in place and returns the six layout tensors below. Unsupported inputs return `None` without writing `lengths`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `physical` | Input | Resolved physical IDs for 512 groups and three residual tokens | INT32 | `[queries, 2051]` with unit column stride |
| `lengths` | In-place output | Number of retained rows per query | INT32 | Contiguous `[queries]` |
| `source_pages`, `page_tokens`, `page_stride` | Attribute | Source page count, 128 tokens per page and page stride in rows | `int` | Scalars |
| `virtual` | Output | Compacted row IDs excluding inter-page gaps, padded with `-1` | INT32 | `[queries, 2051]` |
| `compact` | Output | Renumbered groups and residual positions | INT32 | `[queries, 515]` |
| `table` | Output | Private page IDs for each query | INT32 | `[queries, 17]` |
| `request_ids`, `positions` | Output | Query number and selected length minus one | INT32 | Each `[queries]` |
| `bounds` | Output | Query boundaries from zero through the query count | INT64 | `[queries + 1]` |

### try_gather_qsa_c8_pages

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `packed` | Input | Opaque packed cache with adjacent rows and optional inter-page gaps | BF16 carrier or UINT8 | `[source pages, 128, 272 words or 544 bytes]` |
| `row_ids` | Input | Compacted virtual row IDs with negative padding | INT32 | `[queries, selected width]` with unit column stride |
| `pages_per_query` | Attribute | Number of private GBSA pages allocated per query | `int` | Scalar |
| `head_dim` | Attribute | Number of channels in each K or V row | `int` | Scalar |
| `kv_format` | Attribute | INT8_C8 or MXFP8_C8 | `QSAKVCacheFormat` | Scalar |
| `keys`, `values` | Output | Native GBSA code pages | INT8 or E4M3FN | `[queries * pages_per_query, 128, 1, 256]` |
| `scales` | Output | Dynamic K scales | FP32 or E8M0 | `[pages, 1, 128]` or `[pages, 128, 1, 4, 2]` |

## Constraints

The specialization supports one local KV head and `head_dim=256`. Inputs for each call must share an NPU. The layout requires a positive query count, `0 < source_pages * 128 <= INT32_MAX` and `128 <= page_stride <= INT32_MAX`. The source base and strides require four-byte alignment for INT8 and eight-byte alignment for MXFP8. Nonnegative row IDs must address an existing virtual source row. The resolved layout filters row IDs outside the source or in inter-page gaps. The gather returns `None` for unsupported layouts and the caller falls back to staging. MXFP8 uses at most 128 queries per chunk. Capture and replay share the same static chunk boundaries. The gather specializes on the selected and padded widths.

## Origin and Differences

This fuses the existing `gather_resident_rows` and `_unpack_c8_pages` operations. It writes three separate native pages directly, removing the intermediate packed page allocation and unpack operations. The resolver, host copies, and native GBSA call stay unchanged.

## Test Cases

The device test compares all K, V, and K-scale bytes with the existing operations, including gaps between source pages, duplicate IDs, bit patterns for NaN and signed zero, and padding.

The decode layout kernel handles 512 four-row groups and three residual rows per query. It retains a group only when all four physical IDs are valid. For interior holes it compacts groups in selection order. It keeps valid residual rows in order and emits dense private page metadata with the selected lengths. The A5 replay test changes the input IDs after capture and compares all page bytes and layout metadata with the CPU reference.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_int8_c8_gather.py
```
