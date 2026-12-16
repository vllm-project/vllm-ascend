# HY4 Flash indexpool_cache

## Description

- **Function**: Address transferable IndexPool sidecars and update local scoring pages without changing authoritative KV bytes.
- **Location and callers**: [implementation](../hy_v4_flash/indexpool_cache.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `Logical group g spans ratio tokens; pool_key_addresses maps each key lane into its block-table slot and sidecar lane. Local scoring pages reproduce these transferred pooled keys, with optional per-row FP8 scales.`
- **Algorithm flow**: Read/write complete pooled keys, restore token-key/position history, assemble partial groups and refresh the request-local scoring page cache. The wrappers share address math while retaining their different read/write masks.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
copy_pool_keys(cache, block_table, keys, first_group, block_size, ratio, *, write, end_group=None, c8_pages=None)
read_prefill_pool(cache, block_table, groups, block_size, ratio)
gather_pool_keys(cache, block_table, groups, live, block_size, ratio)
copy_prefill_pool_keys(cache, block_table, keys, first_group, block_size, ratio, *, write, end_group=None)
supports_c8_page_layout(block_size, ratio)
refresh_pages(cache, pages, table, block_size, sequence_length, *, scales=None, ratio=RATIO)
write_pages(keys, pages, table, first, end, block_size)
read_index_history(cache, table, block_size, first_token, count, key_offset, position_ndim)
assemble_index_pool_groups(cache, block_table, block_size, key_offset, keys, positions_ndim, segments)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| cache, block_table, table | Input/Output | Transferable packed KV bytes and logical-to-physical page mapping; cache is written only by write modes | UINT8 / integer table | ND |
| keys, pages, c8_pages, scales | Input/Output | Index keys, local BF16/FP8 scoring pages and optional FP32 scales | BF16/FP8/FP32 | Last key dimension 128 |
| group, lane, live, groups, segments | Input | Logical group/lane IDs, validity and assembly segments | Integer / BOOL / tuple | ND |
| positions, positions_ndim, position_ndim | Input/Attribute | Stored token positions or scalar/multiaxis position layout | Integer / host int | ND |
| first_group, first_token, first, end, end_group, count, sequence_length | Attribute/Input | Read/write bounds in group/token units as named | int / device scalar / None for optional bounds | N/A |
| block_size, ratio, key_offset | Attribute | Page geometry, compression ratio and byte/word sidecar location expected by entry | Host int | N/A |
| write | Attribute | True writes keys into cache; False reads into keys | bool | N/A |
| return / supplied destinations | Output | Copied keys/positions or updated scoring pages; address helper returns device addresses | Tensor / tuple / None | ND |

## Constraints

pool_key_addresses is a device helper, not a direct Python launch. Model geometry uses ratio 4 and key width 128; supports_c8_page_layout defines FP8 scoring-page eligibility. Respect read/write ranges and do not let draft scratch overwrite target history. Callers own pages/scales and must refresh them after table changes. In-place destinations and table-backed aliases must stay alive through graph replay.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `pool_key_addresses` | `ROW_WIDTH`, `BLOCK_SIZE`, `RATIO`, `LANES_PER_ROW` | `triton.jit` |
| `_copy_pool_keys` | `ROW_WIDTH`, `BLOCK_SIZE`, `RATIO`, `LANES_PER_ROW`, `WIDTH`, `GROUPS`, `WRITE`, `DEVICE_START`, `DEVICE_END`, `WRITE_C8` | `triton.jit(do_not_specialize=['first_group', 'num_groups'])` |
| `_refresh_pages` | `ROW_WIDTH`, `PAGE_SIZE`, `QUANTIZED`, `COPY_GROUPS`, `WIDTH`, `RATIO` | `triton.jit(do_not_specialize=['end_group'])` |
| `_write_pages` | `PAGE_SIZE`, `COPY_GROUPS`, `WIDTH`, `RATIO` | `triton.jit(do_not_specialize=['count'])` |
| `_read_index_history` | `PAGE_ROWS`, `ROW_WORDS`, `KEY_OFFSET`, `KEY_WORDS` | `triton.jit(do_not_specialize=['first_token'])` |
| `_assemble_index_pool_groups` | `PAGE_ROWS`, `KEY_ROW`, `POSITION_ROW`, `KEY_START`, `POSITION_START`, `AXES`, `WITH_HISTORY`, `TILE` | `triton.jit(do_not_specialize=['First', 'Past', 'Current', 'Rows', 'Destination', 'HistoryIndex'])` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. N/A for observed cold-compile counts: no new measurement was made for this documentation patch.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The interfaces and constraints above describe the existing implementation, not a replacement kernel. This patch changes documentation only. No arithmetic, dispatch guard, allocation, JIT key, launch option, dtype, mutation or output layout is changed.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

Standalone NPU coverage: N/A; this module has no separately named single-operator nightly test in this PR. The model-level CPU tests below exercise host dispatch/composition, not the Triton arithmetic. Hardware qualification for every exported entry therefore remains a gap; do not treat this document or a passing CPU test as a new operator-accuracy result.

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Model accuracy, throughput and ITL: N/A for this documentation change. Operator/CPU checks do not establish an end-to-end score or a performance improvement. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
