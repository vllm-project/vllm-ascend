# HY4 Flash indexpool_scores

## Description

- **Function**: Write paged IndexPool scores and select causally valid recalled candidates.
- **Location and callers**: [implementation](../hy_v4_flash/indexpool_scores.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `score(q,g) = sum_h weight(q,h) * max(dot(query(q,h), pooled_key(g)), 0). Groups outside the complete causal prefix receive -inf.`
- **Algorithm flow**: Read sidecar key tiles through the page table, reuse each key tile across a six-query block, reduce weighted positive QK across heads into scores, then select/sort/expand recalled groups with the current tail.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
write_pool_scores(query, weights, cache, table, visible, page_size, max_groups, ratio, budget, scores)
select_pool_candidates(scores, visible, max_groups, ratio, budget)
select_batched_pool(query, weights, cache, tables, visible, page_size, max_groups)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| query, weights | Input | One request query [Q,H,128] and head weights [Q,H] | Floating; QK operands cast to BF16 | Contiguous ND for optimized layout |
| cache, table | Input | Transferable sidecar keys and one request page table | Byte storage reinterpreted BF16 / integer | ND |
| visible | Input | Per-query logical positions [Q] | Integer | ND |
| page_size, max_groups, ratio, budget | Attribute | Physical page size, score capacity, compression ratio and history budget | Host int | N/A |
| scores | Output/Input | Caller-owned score destination, subsequently read for selection | FP32 | [Q,max_groups], contiguous |
| return from select_pool_candidates | Output | Logical selected token candidates | Integer | ND |

## Batched decode

For 9–32 C8 requests, four persistent programs per request stride over
64-group tiles up to the device-side visibility bound. Graph replay uses
the same grid for all context lengths.
Queries and weights flatten the first two axes of [B,6,16,128] and [B,6,16].
Tables have unit inner stride. Each row uses its own visible position.
BF16 keys come from the transferable cache. FP32 scores occupy
`4 * B * 6 * max_groups` bytes. Each row merges up to 1536 live scores with
512 running candidates, retaining the highest 512 FP32 values. The 511th
value sets the selection threshold. Unwritten tiles are never scanned. A per-row Triton scan fills the remaining slots in logical order,
including ties across tile boundaries. Dense and padded rows use the shared
2048-token expansion. Exact B1 parity requires the A5 graph test in
[test_hy4_select_indexpool.py](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_select_indexpool.py).

## Constraints

The scorer kernel is designed around six queries. The group-major specialization additionally requires Q=6, H=16, D=128, ratio=4 and budget=511 with contiguous query/weights/visible/scores; other layouts retain its query-major dispatch, not arbitrary query-count support. The single-request scorer fills unused scores with -inf. The caller owns the score destination and must supply full capacity. Inputs other than scores are read-only. Graph variants use the same score buffers and visibility tensor.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_score_query_block` | `QUERY_START`, `QUERY_BLOCK`, `MAX_GROUPS`, `WIDTH`, `HEADS`, `RATIO`, `BUDGET`, `GROUP_TILE`, `GROUP_MAJOR` | `triton.jit` |
| `_score_paged_pool` | `MAX_GROUPS`, `WIDTH`, `HEADS`, `ROW_WIDTH`, `PAGE_SIZE`, `RATIO`, `BUDGET`, `GROUP_TILE`, `QUERIES`, `QUERY_TILE`, `GROUP_MAJOR` | `triton.jit` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. Cold-compile and cache-restoration counts must be qualified separately from the numerical tests; static constexpr declarations are not observed variant counts.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The batched path adds a request grid axis and deterministic threshold selection. FP32 reduction order may differ from native B1 LI.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The paged scoring wrapper requires exactly six queries, dense matching layouts and supported dtypes before launch. The A5 test compares Q6 scoring with an independent CPU reference for both group-major R4/B511 and query-major R8/B255, including causal masks; Q5 and strided query inputs are rejected.

[NPU test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_indexpool_scores.py):

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_indexpool_scores.py
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Operator/CPU checks do not establish an end-to-end accuracy score or a model-performance improvement. Full-model qualification is tracked in [#26083](https://github.com/vllm-project/vllm-ascend/issues/26083), with exact execution revisions and pending gates. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
