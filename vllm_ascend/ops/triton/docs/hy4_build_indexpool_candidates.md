# HY4 Flash build_indexpool_candidates

## Description

- **Function**: Expand recalled IndexPool groups and append only the causally visible current-group tail.
- **Location and callers**: [implementation](../hy_v4_flash/build_indexpool_candidates.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `score(q,g) = sum_h weight(q,h) * max(dot(query(q,h), key(g)), 0). Recall complete groups g < floor(position/ratio), then append current-group tokens <= position.`
- **Algorithm flow**: Compute scores or consume sorted selected group IDs, expand groups into token positions, and mask unavailable history/tail lanes to -1. Short-context full recall and decode-tail construction use separate wrappers.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
sparse_candidates(query, weights, keys, positions, ratio, history_budget)
build_li_tail(positions)
mask_group_ids(groups, sentinel, dtype)
expand_sorted_group_ids(groups, sentinel, tail)
build_full_recall_rows(first, rows, budget, ratio, device, dtype)
expand_decode_candidates(groups, visible)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| query, weights, keys | Input | Index query [T,H,D], head weights [T,H], keys [G,D] or per-query [T,G,D] | Floating | ND |
| positions, visible, groups, tail | Input | Query positions, selected group IDs and per-query tail tokens | Integer | ND |
| ratio, history_budget, budget, sentinel, first, rows, dtype, device | Attribute | Compression ratio, recalled-group count, sentinel and allocation geometry | Host integer / dtype / device | N/A |
| return / output | Output | Expanded logical candidate IDs with -1 padding | Integer | [T,K] |

## Constraints

The native fixed-layout group expansion uses 511 recalled groups, ratio 4 and 2048 output candidates; sparse_candidates remains the general tensor reference. Input group IDs passed to fixed expansion are sorted and use its sentinel. Public wrappers allocate outputs; do not call the private JIT functions directly. Integer output order, not the position of padding alone, defines the contract.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_build_li_tail` | `TILE` | `triton.jit(do_not_specialize=['rows'])` |
| `_mask_group_ids` | `TILE` | `triton.jit(do_not_specialize=['count', 'sentinel'])` |
| `_expand_group_tile` | `ROW_TILE` | `triton.jit(do_not_specialize=['rows', 'sentinel'])` |
| `_expand_group_rows` | `TILE` | `triton.jit(do_not_specialize=['rows', 'sentinel'])` |
| `_build_full_recall_rows` | `BUDGET`, `RATIO`, `TILE` | `triton.jit(do_not_specialize=['first', 'rows'])` |
| `_expand_decode_candidates` | `TILE`, `RATIO`, `BUDGET`, `CANDIDATES` | `triton.jit(do_not_specialize=['rows'])` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. N/A for observed cold-compile counts: no new measurement was made for this documentation patch.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The interfaces and constraints above describe the existing implementation, not a replacement kernel. This patch changes documentation only. No arithmetic, dispatch guard, allocation, JIT key, launch option, dtype, mutation or output layout is changed.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The linked NPU test covers candidate expansion as part of native page selection. The general sparse_candidates reference is exercised directly by the model CPU test; individual JIT helper coverage is not implied.

The existing [NPU test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_select_indexpool.py) exercises the corresponding public wrapper/composition. Integer IDs, masks and raw copies require exact comparisons; floating arithmetic uses that test's independent reference and explicit tolerance. This documentation patch does not add or claim a new hardware run.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_select_indexpool.py
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Model accuracy, throughput and ITL: N/A for this documentation change. Operator/CPU checks do not establish an end-to-end score or a performance improvement. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
