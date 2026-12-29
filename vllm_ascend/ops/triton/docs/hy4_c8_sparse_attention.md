# HY4 Flash c8_sparse_attention

## Description

- **Function**: Prepare sparse/causal candidates, read packed C8 rows, compute QK logits and dispatch compact C8 attention.
- **Location and callers**: [implementation](../hy_v4_flash/c8_sparse_attention.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `slot(p) = block_table[p // block_size] * block_size + p % block_size. latent[j] = E4M3FN(code[j]) * scale[j // 128]; rotary values are BF16. Invalid sparse positions contribute no attention probability.`
- **Algorithm flow**: Prepare stable compaction or window metadata, translate logical IDs through each request table, dequantize or compute FP32 QK as selected by the wrapper, and feed CANN its indices, lengths and live masks.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
compact_c8_metadata(selected)
window_c8_selection(logical, window)
gather_c8_rows(cache, block_table, block_size, positions, *, output=None)
read_c8_banded(cache, block_table, block_size, rows)
gather_c8_rows_torch(cache, block_table, block_size, positions, *, padding_mask=None)
gather_prefill_c8_qk(query, cache, block_table, block_size, positions)
empty_packed_c8_rows(queries, candidates, device)
gather_compact_c8_packed_rows(cache, block_table, block_size, positions, *, output=None, queries_per_request=None)
gather_compact_c8_batch(cache, block_table, block_size, positions, queries_per_request, *, output)
supports_c8_qk_heads(heads: int)
gather_c8_qk(query, cache, block_table, block_size, positions)
attend_compact_c8(query, packed, selected, sink, scale, *, fuse_metadata=False, prepared_metadata=None)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| cache | Input | Packed physical C8 rows; sidecar bytes may follow the first 656 bytes | UINT8 | [physical_rows,row_bytes] |
| block_table | Input | Shared table or request-specific tables | INT32/INT64 | [pages] or [B,pages] |
| positions, selected, logical | Input | Logical candidate IDs or query positions; negative sparse candidates are invalid | INT32/INT64 | ND |
| query, sink, scale | Input/Attribute | Attention query [T,H,576], sink [H], QK scale | BF16/FP32 / float | ND |
| block_size, queries_per_request, window, fuse_metadata, prepared_metadata | Attribute/Input | Page geometry, request mapping and optional CANN metadata | Host int/bool / tuple | N/A / ND |
| output | Output/Input | Optional persistent PackedC8KV output, or FP32 gather destination, according to entry | BF16+BOOL / FP32 | Exact output shape/device required |
| return | Output | Packed values, metadata tuple, FP32 logits, or attention context according to public entry | Mixed | ND |
| packed | Input | PackedC8KV or packed C8 staging data consumed by compact attention | BF16+BOOL or packed byte tensor as selected | Native compact layout |
| padding_mask | Input | Optional explicit invalid-row mask for gather_c8_rows_torch; default derives from negative positions | BOOL / None | Same logical shape as positions |
| heads, queries | Attribute | Head count for supports_c8_qk_heads, or row count for empty_packed_c8_rows | Host int | N/A |

## Constraints

The public QK wrapper accepts 1–16 heads and rejects H17 before allocation or launch. It requires dense 576-channel queries and compatible packed cache/table/position layouts. The A5 reference tests include H16 with partial candidate tiles of 33 and 65 entries.

Compact rows support at most 8192 candidates. The direct read requires contiguous word-aligned byte cache rows and the wrapper-specific table/position strides; the batched wrapper preserves per-request mapping. Output buffers must have exact shape, dtype, device and contiguity. Negative sparse positions are zeroed; stable valid-order compaction is observable. read_c8_banded writes separate BF16 K/V fields. QK head eligibility is exposed by supports_c8_qk_heads; callers must not infer broader support. Captured output buffers may be reused only with the same allocation/layout.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_prepare_c8_candidates` | `WIDTH`, `ROW_STRIDE`, `COLUMN_STRIDE`, `QUERIES`, `WINDOW`, `COMPACT`, `BLOCK` | `triton.jit` |
| `_read_c8_rows` | `ROW_BYTES`, `PAGE_SIZE`, `LATENT`, `ROPE`, `SCALE_TILE`, `ROWS`, `TABLE_ROW_STRIDE`, `TABLE_COLUMN_STRIDE`, `POSITIONS_PER_REQUEST` | `triton.jit(do_not_specialize=['count'])` |
| `_read_c8_qk` | `ROW_BYTES`, `PAGE_SIZE`, `LATENT`, `ROPE`, `SCALE_TILE`, `HEADS`, `TOPK`, `HEAD_TILE`, `CANDIDATE_TILE` | `triton.jit` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. Cold-compile and cache-restoration counts must be qualified separately from the numerical tests; static constexpr declarations are not observed variant counts.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The interfaces and constraints above describe the existing implementation, not a replacement kernel. This patch changes documentation only. No arithmetic, dispatch guard, allocation, JIT key, launch option, dtype, mutation or output layout is changed.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The existing [NPU test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_c8_sparse_attention.py) exercises the corresponding public wrapper/composition. Integer IDs, masks and raw copies require exact comparisons; floating arithmetic uses that test's independent reference and explicit tolerance. This documentation patch does not add or claim a new hardware run.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_c8_sparse_attention.py
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Operator/CPU checks do not establish an end-to-end accuracy score or a model-performance improvement. Full-model qualification is tracked in [#26083](https://github.com/vllm-project/vllm-ascend/issues/26083), with exact execution revisions and pending gates. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
