# HY4 Flash select_indexpool

## Description

- **Function**: Prepare native LightningIndexerV2 lengths, select recalled groups from BF16/FP8 pages and append the causal tail.
- **Location and callers**: [implementation](../hy_v4_flash/select_indexpool.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `Valid groups satisfy g < floor(visible/ratio); sparse history selects top budget groups, expands each to ratio tokens, and appends only current-group positions <= visible.`
- **Algorithm flow**: Eligible C8 inputs use FlashInfer PKI. The paged LightningIndexer paths compute lengths and expand group IDs where needed. The caller handles partial Prefill outside native coverage through `sparse_candidates` in [build_indexpool_candidates.py](../hy_v4_flash/build_indexpool_candidates.py), rather than an entry in this module.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
prepare_paged_indexpool_selection(visible, max_groups, *, quantized, num_heads=16, head_dim=INDEX_DIM, ratio=RATIO, budget=BUDGET, fuse_postprocess=False, use_pki=False)
select_pages(query, weights, pages, table, visible, max_groups, *, scales=None, selection_state=None, ratio=RATIO, budget=BUDGET, fuse_postprocess=False, use_pki=False, pki_out=None)
paged_indexer_lengths(visible, *, token_counts=False)
paged_indexer_candidates(groups, visible, max_groups)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| query, weights | Input | Paged queries [B,Q,H,128] and head weights [B,Q,H]; quantized selection packs the queries internally | Floating; FP32 weights in the model path | ND |
| pages, scales | Input | BF16 or E4M3 key pages and optional FP32 page quantization scales | BF16/FP8 pages; FP32 scales | Native page layout |
| table, visible, groups | Input | Per-request page tables, logical query positions [B,Q] with negative padding, or selected group IDs | Integer | ND |
| max_groups, ratio, budget, num_heads, head_dim, quantized, fuse_postprocess | Attribute | Native selection geometry and postprocessing mode | int / bool | N/A |
| use_pki | Attribute | Select FlashInfer PKI and its metadata for a caller-qualified quantized page path; default False | bool | N/A |
| token_counts | Attribute | Use the PKI right-edge token-count convention when deriving group lengths and residuals; default False | bool | N/A |
| selection_state | Input | Optional (lengths, residual, metadata) tuple prepared for the same geometry and backend | Tuple / None | Stable graph storage |
| pki_out | Input/Output | Optional caller-owned PKI candidate buffer [B,Q,(budget+1)*ratio]; written and padding-masked in place when use_pki=True | INT32 / None | Contiguous ND |
| return | Output | Prepared state, selected logical candidate IDs or length metadata according to entry | Tuple / integer tensors | ND |

## Constraints

Production fixed geometry is 16 heads, D=128, ratio=4 and budget=511. Native batch/query support is constrained by the wrapper and caller tiling; do not infer unrestricted B/Q support from the tensor dimensions. BF16 and quantized pages use distinct native paths and scale requirements. Partial groups are masked before top-k and expanded afterward. The model caller checks FlashInfer availability and native eligibility; these wrappers do not catch execution errors. `use_pki=True` requires the supported quantized path with page scales. Selection state must match the same geometry, `use_pki` mode and device inputs used at replay. PKI emits token candidate IDs directly; LightningIndexer results use group-to-token postprocessing.

`paged_indexer_lengths` uses fixed `RATIO` and `BUDGET`. Both modes account for trailing padded query slots. With `token_counts=False`, it derives complete-group lengths from the aligned last position and clamps them to at least `BUDGET+1`. With `token_counts=True`, it first converts that position to a token count (at least the captured query width), then derives complete-group lengths and residuals without the budget floor. The returned lengths are group counts, not raw token counts.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_expand_paged_c8_positions` | `TILE`, `BUDGET`, `RATIO` | `triton.jit(do_not_specialize=['rows'])` |
| `_paged_indexer_lengths` | `BATCH`, `QUERIES`, `ROW_STRIDE`, `COLUMN_STRIDE`, `RATIO`, `LOG2_RATIO`, `TOKEN_COUNTS`, `MIN_USED`, `BLOCK`, `QUERY_BLOCK` | `triton.jit` |
| `_mask_paged_indexer_groups` | `QUERIES`, `VISIBLE_ROW_STRIDE`, `VISIBLE_COLUMN_STRIDE`, `BUDGET`, `LOG2_RATIO`, `SENTINEL`, `BLOCK` | `triton.jit` |
| `_expand_paged_indexer_groups` | `QUERIES`, `VISIBLE_ROW_STRIDE`, `VISIBLE_COLUMN_STRIDE`, `BUDGET`, `RATIO`, `LOG2_RATIO`, `SENTINEL`, `WIDTH`, `BLOCK` | `triton.jit` |
| `_prepare_indexpool_geometry` | `ROWS`, `STRIDE`, `BLOCK`, `LOG2_RATIO`, `RATIO`, `MIN_USED` | `triton.jit` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. N/A for observed cold-compile counts: no new cold-compilation measurement is reported here.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The partial-Prefill Triton scoring and candidate-expansion entries have been retired. Their caller uses the existing tensor scorer; the paged FlashInfer PKI and LightningIndexer interfaces listed above remain.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The existing [NPU test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_select_indexpool.py) exercises the corresponding public wrapper/composition. Integer IDs, masks and raw copies require exact comparisons. Floating arithmetic uses that test's independent reference and explicit tolerance. The A5 regression varies the batch size at a fixed query width and checks that the mask kernel returns the same compiled artifact hash across launches.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_select_indexpool.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_select_indexpool.py::test_paged_candidates_varying_batch
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Model accuracy, throughput and ITL: no new measurements are reported here. Operator/CPU checks do not establish an end-to-end score or a performance improvement. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
