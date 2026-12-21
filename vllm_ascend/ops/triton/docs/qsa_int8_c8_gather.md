# QSA INT8 C8 selected-row gather

## Description

The operator gathers resolved QSA HiSparse rows from a strided packed cache and writes native mode 7 GBSA K, V, and dynamic K-scale pages. The production caller uses it for eager single-token INT8 C8 Decode on Atlas A2 and A3. It copies code and scale bits without quantizing them or changing the selected row order.

For virtual row `r`, the packed source address is `max(r, 0) // 128 * page_stride + max(r, 0) % 128 * 544`. The operator copies the first 256 bytes to K, the next 256 bytes to V, and the next four bytes to the FP32 K-scale page. It fills the private per-query page padding using source row zero, as the packed HiSparse gather does. GBSA uses the caller's selected lengths and ignores this padding.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `packed` | Input | Opaque packed cache with adjacent rows and optional inter-page gaps | BF16 carrier or UINT8 | `[source pages, 128, 272 words or 544 bytes]` |
| `row_ids` | Input | Compacted virtual row IDs with negative padding | INT32 | `[queries, selected width]` with unit column stride |
| `pages_per_query` | Attribute | Number of private GBSA pages allocated per query | `int` | Scalar |
| `head_dim` | Attribute | Number of channels in each K or V row | `int` | Scalar |
| `keys`, `values` | Output | Native GBSA code pages | INT8 | `[queries * pages_per_query, 128, 1, 256]` |
| `scales` | Output | Dynamic K scales with original FP32 bit patterns | FP32 | `[queries * pages_per_query, 1, 128]` |

## Constraints

The specialization supports one local KV head and `head_dim=256`. The source base and strides must allow an aligned four-byte view. Nonnegative row IDs address an existing virtual source row. The resolved layout already filters row IDs outside the source or in inter-page gaps. The wrapper returns `None` for unsupported input layouts. The production caller uses the existing staging path for graph capture, multi-token decode, MXFP8, and other layouts.

## Origin and Differences

This fuses the existing `gather_resident_rows` and `_unpack_c8_pages` operations. It writes three separate native pages directly, removing the intermediate packed page allocation and unpack operations. The resolver, host copies, and native GBSA call stay unchanged.

## Test Cases

The device test compares all K, V, and K-scale bytes with the existing operations, including gaps between source pages, duplicate IDs, bit patterns for NaN and signed zero, and padding.

The eager Decode layout kernel handles 512 four-row groups and three residual rows per query. It checks all four physical IDs against the strided source geometry before keeping a group. A valid group prefix maps directly. For interior holes the kernel counts valid groups in selection order, reads back the corresponding group for each output lane, and writes outputs in contiguous order. It retains valid residual rows in order and emits dense private page metadata with the selected lengths. The reference test covers invalid and duplicate IDs, empty queries, and both sides of the 32-query chunk boundaries.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_int8_c8_gather.py
```
