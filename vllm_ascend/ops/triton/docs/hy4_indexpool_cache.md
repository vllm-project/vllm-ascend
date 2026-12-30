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
seed_history(cache, pages, tables, lengths, flags, block_size, num_queries, ratio, *, scales=None)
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

On graph admission, seed_history restores complete groups before the query
window from the transferable BF16 cache. For C8 pages, it regenerates both
E4M3 codes and FP32 scales using the eager refresh conversion. Warm requests
skip the copy. The normal decode update owns groups completed in this step.

History refresh stripes disjoint 16-group tiles across up to 64 programs per
request. With ratio 4 and page sizes divisible by 64, each tile reads one page
ID and loads the key lanes as a strided 64-by-32 BF16 tile. Partial final tiles
may read the rest of an allocated page, but only complete historical groups
are written. Other page geometries retain the existing address helper.

## Constraints

pool_key_addresses is a device helper, not a direct Python launch. Model geometry uses ratio 4 and key width 128; supports_c8_page_layout defines FP8 scoring-page eligibility. Respect read/write ranges and do not let draft scratch overwrite target history. Callers own pages/scales and must refresh them after table changes. In-place destinations and table-backed aliases must stay alive through graph replay.

On Ascend 950, `copy_pool_keys` reads at least 1024 groups in 64-group tiles.
Smaller reads, writes and other devices retain 16-group tiles. This changes
only the copy launch grid and the `GROUPS` specialization: addressing, zero
padding, cache-write order and floating-point conversions remain unchanged.

Dedicated Prefill writes reuse the Triton writer for 64/128-token pages and
BF16/FP32 keys of width128. Strided keys are made contiguous before launch.
Nonzero storage offsets in shared KV pools are supported. The range gather
retains its fixed64-token read contract.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `pool_key_addresses` | `ROW_WIDTH`, `BLOCK_SIZE`, `RATIO`, `LANES_PER_ROW` | `triton.jit` |
| `_copy_pool_keys` | `ROW_WIDTH`, `BLOCK_SIZE`, `RATIO`, `LANES_PER_ROW`, `WIDTH`, `GROUPS`, `WRITE`, `DEVICE_START`, `DEVICE_END`, `WRITE_C8` | `triton.jit(do_not_specialize=['first_group', 'num_groups'])` |
| `_refresh_pages` | `ROW_WIDTH`, `PAGE_SIZE`, `QUANTIZED`, `COPY_GROUPS`, `WIDTH`, `RATIO` | `triton.jit(do_not_specialize=['end_group'])` |
| `_write_pages` | `PAGE_SIZE`, `COPY_GROUPS`, `WIDTH`, `RATIO` | `triton.jit(do_not_specialize=['count'])` |
| `_seed_history` | `STRIDE`, `ROW`, `BLOCK`, `Q`, `R`, `SPLITS`, `QUANTIZED` | `triton.jit` |
| `_read_index_history` | `PAGE_ROWS`, `ROW_WORDS`, `KEY_OFFSET`, `KEY_WORDS` | `triton.jit(do_not_specialize=['first_token'])` |
| `_assemble_index_pool_groups` | `PAGE_ROWS`, `KEY_ROW`, `POSITION_ROW`, `KEY_START`, `POSITION_START`, `AXES`, `WITH_HISTORY`, `TILE` | `triton.jit(do_not_specialize=['First', 'Past', 'Current', 'Rows', 'Destination', 'HistoryIndex'])` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. First-dispatch times, including compilation, are recorded separately in the validation probes. Full-model cold compilation and cache restoration have not been benchmarked for this candidate.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

The history-refresh split count depends on host-visible table capacity and
page geometry, not device lengths or refresh flags. Those device values can
change during replay without changing the launch shape. `SPLITS` is a new
compile-time specialization; warmup and capture must use the same wrapper and
capacity as runtime. The change adds no extra graph capture.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The read wrapper uses the Ascend 950 tiling described above. The numerical kernel body, public signature, write geometry, output dtype and mutation contract are retained. The 64-group read specialization requires compilation when not cached; no standalone warmup registration or model-selection policy is added. Prefill
  writes additionally accept validated128-token pages without changing the copy kernel.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The existing IndexPool nightly file now checks `copy_pool_keys` against CPU
addressing, including output sentinels, FP32/BF16 destinations, zero padding,
changed page tables and device lengths during graph replay:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_select_indexpool.py
```

The combined candidate passed all 22 cases on Ascend 950DT/CANN 9.3.0.P253,
torch/torch-npu 2.13 and Triton-Ascend 3.6. Copy fixtures use the model's
1000-byte packed cache rows. Separate old/new wrapper probes
also compared data and unchanged B1 BF16 CANN selected IDs exactly before
timing. These checks do not qualify every exported entry in this module.

Same-card graph measurements used nine alternating blocks and twenty replays
per sample. For 16 sequential reads of a 65536-group BF16 pool with 33300
visible groups, median copy time changed from 3222.867 to 2500.063 microseconds
(22.4% less). At 33300-group capacity, the corresponding time changed from
1728.766 to 1468.322 microseconds (15.1% less). These are copy-only synthetic
operator results using synthetic 1024-byte cache rows, not model ITL or a
claim across all shapes. A 128-group
candidate failed compilation due to UB overflow and is not used.

Prefill copy and paged-field regression, including64/128 pages, strided keys,
nonzero backing offsets and changed graph inputs:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_gather_paged_field.py
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Matched model accuracy, throughput and ITL remain pending for this candidate.
Operator checks do not establish an end-to-end score or ITL improvement.
Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
