# compact_draft_c8_rows

## Description

- **Function**: Stable-pack selected byte C8 rows and build QSFA indices, lengths and live masks.
- **Formula**: Stable compaction by a prefix sum of valid candidate flags; an empty query uses length one and a false live mask.
- **Algorithm flow**: One compaction kernel builds a stable gather order, then index_select copies whole rows.
- **Location and caller**: [compact_draft_c8_rows.py](../hy_v4_flash/compact_draft_c8_rows.py), called by `draft_c8_attention` in [dfly_attention.py](../../../models/hy_v4_flash/dfly_attention.py). Model-specific, not a framework-wide override.
- **Supported modes**: The retained numerical test is A5-only. A2/A3 qualification is N/A; this document does not claim it. The production wrapper is used in eager/dummy/capture execution.

## Parameters

```python
compact_draft_c8_rows(rows, selected)
```

The two inputs are required; the return value is a four-tensor tuple.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `rows` | Input | [B,K,656] packed rows | uint8 | ND |
| `selected` | Input | [B,Q,K], negative candidates are invalid | integer | ND |
| `packed, indices, lengths, active` | Output | [B,K,656] rows; [B*Q,1,1,K] indices; [B*Q] lengths/live | uint8/int32/bool | ND |

## Constraints

- `rows` is `[B,K,656]` byte storage and `selected` is `[B,Q,K]` integer candidate IDs on the same NPU. The wrapper checks matching batch/candidate counts and `0 < Q <= K`; callers supply the byte layout and valid storage.
- The final query must contain the union of the history followed by the complete causal draft block. Earlier queries are prefixes of that same stable packed row. Arbitrary unrelated per-query candidate sets are unsupported.
- The wrapper makes selections contiguous before the kernel and flattens byte rows for `index_select`; all returned buffers own fresh storage. Neither input is mutated or aliased by a returned tensor.
- Empty/inactive queries have native length one and an explicit false live mask. The consumer must apply the live mask; length one alone is not evidence of a valid token.
- Graph replay uses the same wrapper. Persistent captured inputs must retain their addresses and matching B/Q/K geometry; changed candidate contents are read on replay.

### JIT specialization

`QUERIES_PER_REQUEST`, `NUM_CANDIDATES` and `BLOCK_SIZE=next_power_of_2(K)` are constexpr. Query/candidate-width changes require variants; B controls the launch grid, and ordinary pointer dtype/alignment specialization still applies. No `do_not_specialize` decorator is used. The following `index_select` remains a separate operation; this is not a single fused copy kernel. No additional warmup registry entry or cold-compile measurement is introduced here.

## Origin and Differences

- **Origin**: HY4 Flash DFly adaptation from #24524, split into #25715.
- **Differences**: Only the shared-history mode is retained: the unreachable per-query mode and its constexpr are removed. Shared-history arithmetic, rounding, tiling and launch geometry remain unchanged. Moving source modules may invalidate old JIT artifacts once. There is no standalone warmup registration; runtime/dummy/capture share the wrapper.

## Test Cases

One B32/Q6 case with 1024 history positions, empty requests and shared history; exact bytes, indices, lengths and masks. The canonical numerical test runs on an A5 NPU. CPU unit tests retain essential host behavior; they do not emulate the kernel. No full-model accuracy or performance result is inferred from these tests.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_compact_c8_rows.py::test_draft_c8_compaction_stable_order
```
