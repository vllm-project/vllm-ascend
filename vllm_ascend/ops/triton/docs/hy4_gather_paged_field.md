# HY4 Flash gather_paged_field

## Description

- **Function**: Copy byte/word-aligned fields, complete C8 payloads or contiguous logical page ranges.
- **Location and callers**: [implementation](../hy_v4_flash/gather_paged_field.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `slot(p) = table[p // page_size] * page_size + p % page_size; output = cache[slot, start:end]` for valid positions.
- **Algorithm flow**: Convert byte offsets to word offsets, resolve shared/per-request physical pages, and copy complete aligned words. Contiguous ranges load one page-table entry per program; indexed modes pass their real cache, table and position strides.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
gather_paged_field(cache, table, positions, page_size, start, end)
supports_paged_cache_copy(cache, table, block_size)
copy_paged_cache_lanes(cache, table, rows, first_byte, row_bytes)
gather_packed_c8_rows(cache, table, block_size, positions)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| cache | Input | Physical packed cache rows [physical_rows,row_bytes] | UINT8 | Word-aligned ND |
| table | Input | Shared [pages] or per-request [B,pages] physical table | INT32/INT64 | Entry-specific row/column strides |
| positions | Input | Logical row IDs; dense-field entry flattens contiguous positions | INT32/INT64 | ND |
| page_size, block_size, start, end, first_byte, row_bytes, rows | Attribute | Positive page size, aligned byte interval or contiguous-range count | Host int | N/A |
| return | Output | Copied field/rows with positions leading shape, or contiguous [rows,row_bytes] | UINT8 | Fresh ND |

## Constraints

Byte offsets and widths must be multiples of 4, and referenced physical pages/row fields must lie in allocated storage. gather_paged_field requires dense byte rows and contiguous position addressing; it accepts strided request table rows. `gather_packed_c8_rows` retains the cache, position and table strides. Its padding rules are described below. copy_paged_cache_lanes is selected by supports_paged_cache_copy for 64-row pages, 1000-byte rows and a contiguous single table on A5. Copies preserve raw bytes and do not dequantize or establish a causal mask. Inputs are read-only.

### Negative positions in `gather_packed_c8_rows`

Only nonnegative positions select meaningful C8 rows. Each valid row must match the paged cache byte for byte. A negative position marks padding. Callers must keep the original indices for attention masking and must not infer validity from the payload or consume padding as a candidate. Logical position 0 is valid.

The current kernel groups the flattened position list into 32-row tiles. When every in-bounds position in a tile is negative, the kernel skips the page table and cache loads and writes zero bytes. In a mixed tile, negative positions read logical row 0 from the corresponding request, so that row must be addressable. The bytes at a padded position can therefore change when another position in the tile changes. Neither fill value is part of the caller contract.

For sparse Decode with 32 heads and 2048 candidates, [Compact C8 Attention](../hy_v4_flash/c8_sparse_attention.py) preserves gaps as negative indices. A query with no valid candidates returns a zero context. The padding rule above applies only to `gather_packed_c8_rows`.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_gather_paged_field` | `table_column_stride`, `cache_row_stride`, `cache_column_stride`, `position_row_stride`, `position_column_stride`, `page_size`, `first`, `width`, `rows`, `cols`, `clamp_negative`, `flat_positions` | `triton.jit(do_not_specialize=['count'])` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. Cold compilation counts are not measured by these tests.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: Packed C8 gathering skips reads for fully padded tiles. Other wrappers retain their existing behavior.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The raw-byte checks pin the current implementation for empty and mixed tiles. Callers must rely on the selection mask even if the implementation changes its padding values.

The [A5 tests](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_gather_paged_field.py) check raw bytes for 32 and 64 positions per request across empty, mixed and empty replays. A separate graph test compares the BF16 attention context with eager attention on independently gathered rows, using logical row 0 for every negative position in the reference. It covers interior holes, fully padded queries and a return to valid inputs. Each replay requires finite outputs, at least 99% of elements within `abs(actual - reference) <= (1 + abs(reference)) / 64`, and maximum absolute error at most 1.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_gather_paged_field.py
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Operator/CPU checks do not establish an end-to-end score or a performance improvement. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
