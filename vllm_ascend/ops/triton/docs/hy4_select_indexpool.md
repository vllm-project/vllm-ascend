# HY4 Flash select_indexpool

## Description

- **Function**: Prepare native LightningIndexerV2 lengths, select recalled groups from BF16/FP8 pages and append the causal tail.
- **Location and callers**: [implementation](../hy_v4_flash/select_indexpool.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `Valid groups satisfy g < floor(visible/ratio); sparse history selects top budget groups, expands each to ratio tokens, and appends only current-group positions <= visible.`
- **Algorithm flow**: Prepare device length/visibility state, run the supported native IndexPool selector or partial-Prefill scorer, mask/sort group IDs and expand to logical token IDs. Device helper kernels implement the geometry/postprocessing around the CANN selector.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
prepare_paged_indexpool_selection(visible, max_groups, *, quantized, num_heads=16, head_dim=INDEX_DIM, ratio=RATIO, budget=BUDGET, fuse_postprocess=False)
select_pages(query, weights, pages, table, visible, max_groups, *, scales=None, selection_state=None, ratio=RATIO, budget=BUDGET, fuse_postprocess=False)
select_partial_prefill_pool(query, weights, keys, positions, ratio, budget)
paged_indexer_lengths(visible)
paged_indexer_candidates(groups, visible, max_groups)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| query, weights | Input | Paged queries [B,Q,H,128] and head weights [B,Q,H] | Floating / FP8 according to page mode | ND |
| pages, keys, scales | Input | BF16 or E4M3 key pages; optional FP32 quantization scales; partial-Prefill keys | BF16/FP8/FP32 | Native page layout |
| table, visible, positions, groups | Input | Per-request page tables, corrected query positions or selected group IDs | Integer | ND |
| max_groups, ratio, budget, num_heads, head_dim, quantized, fuse_postprocess | Attribute | Native selection geometry and postprocessing mode | int / bool | N/A |
| selection_state | Input | Optional prepared length/query/key geometry buffers | Tuple / None | Stable graph storage |
| return | Output | Prepared state, selected logical candidate IDs or length metadata according to entry | Tuple / integer tensors | ND |

## Constraints

Production fixed geometry is 16 heads, D=128, ratio=4 and budget=511. Native batch/query support is constrained by the wrapper and caller tiling; do not infer unrestricted B/Q support from the tensor dimensions. BF16 and quantized pages use distinct native paths and scale requirements. Partial groups are masked before top-k and expanded afterward. Unsupported native eligibility retains the existing caller path. Selection state must match the same geometry and device inputs used at replay.

### Padded query windows

The native selector aligns the query window to the right edge of the
available keys. For a captured window of `Q` slots, each live slot `i`
contributes `visible[i] + Q - 1 - i` to the right edge. Take the maximum
over live slots in each request, or zero if every slot is padding.
A negative position marks an inactive slot. The slot still counts towards
the captured width.

For example, the six slots `[4090, 4091, 4092, 4093, -1, -1]` give a
right edge of 4095. Both the contiguous and paged selectors use
`seqused_k = max(right_edge // 4, 512)` and
`cmp_residual_k = right_edge % 4` for the fixed geometry. Each query's
causal cutoff still uses its own `visible[i] // 4`. With this layout, the
[bounded cache reader](hy4_indexpool_cache.md#decode-scratch-buffer)
must initialize all key rows that the selector can access.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_expand_paged_c8_positions` | `TILE`, `BUDGET`, `RATIO` | `triton.jit(do_not_specialize=['rows'])` |
| `_fuse_partial_index_scores` | `TILE` | `triton.jit(do_not_specialize=['key_rows', 'key_tiles', 'query_rows'])` |
| `_mask_partial_topk_indices` | `TILE` | `triton.jit(do_not_specialize=['count', 'sentinel'])` |
| `_expand_partial_index_candidates` | `TILE` | `triton.jit(do_not_specialize=['rows'])` |
| `_paged_indexer_lengths` | `BATCH`, `QUERIES`, `ROW_STRIDE`, `COLUMN_STRIDE`, `RATIO`, `LOG2_RATIO`, `MIN_USED`, `BLOCK`, `QUERY_BLOCK` | `triton.jit` |
| `_mask_paged_indexer_groups` | `ROWS`, `QUERIES`, `VISIBLE_ROW_STRIDE`, `VISIBLE_COLUMN_STRIDE`, `BUDGET`, `LOG2_RATIO`, `SENTINEL`, `BLOCK` | `triton.jit` |
| `_expand_paged_indexer_groups` | `QUERIES`, `VISIBLE_ROW_STRIDE`, `VISIBLE_COLUMN_STRIDE`, `BUDGET`, `RATIO`, `LOG2_RATIO`, `SENTINEL`, `WIDTH`, `BLOCK` | `triton.jit` |
| `_prepare_indexpool_geometry` | `ROWS`, `STRIDE`, `BLOCK`, `LOG2_RATIO`, `RATIO`, `MIN_USED` | `triton.jit` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. The active positions and padding mask are device data. Changing the captured query width or strides can require a new specialization.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: Contiguous selection and the paged tensor fallback now use the same right-edge calculation as the paged Triton path, including when the final query slots are padded.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The [NPU tests](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_select_indexpool.py)
compare the contiguous geometry with the tensor reference for both INT32 and
INT64 positions, with 0, 1, 2, 5 or 6 padded slots in a six-slot window.
The buffer reuse test checks the resulting sparse token IDs against a
reference with strictly ordered key scores.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_select_indexpool.py
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

These operator checks cover selection geometry and token IDs. Model accuracy, throughput and ITL require separate evaluation. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
