# compact_draft_c8_rows

## Description

- **Function**: Stable-pack selected byte C8 rows and build QSFA indices, lengths and live masks.
- **Formula**: Stable compaction by a prefix sum of valid candidate flags; an empty query uses length one and a false live mask.
- **Algorithm flow**: One compaction kernel builds a stable gather order, then index_select copies whole rows.
- **Supported modes**: Generic Triton entry points target Atlas A2/A3 and 950PR&950DT Products; model dispatch restrictions are described below. This move adds no hardware qualification.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `rows` | Input | [B,K,656] packed rows | uint8 | ND |
| `selected` | Input | [B,K] or [B,Q,K], negative candidates are invalid | integer | ND |
| `share_history` | Attribute | Share the final query history per request | bool | N/A |
| `packed, indices, lengths, active` | Output | Fresh rows; [B*Q,1,1,K] indices; [B*Q] lengths/live | uint8/int32/bool | ND |

## Constraints

Query width must fit in the candidate width. Shared history requires the caller’s causal history-then-query ordering. Runtime and graph capture use the same wrapper and launch options.

## Origin and Differences

- **Origin**: HY4 Flash DFly adaptation from #24524, split into #25715.
- **Differences**: This reorganization moves the existing implementation into its own operator module. Arithmetic, rounding, tiling, specialization controls and launch options are unchanged. Moving source modules may invalidate old JIT artifacts once. There is no standalone warmup registration; runtime/dummy/capture share the wrapper.

## Test Cases

B1/B8/B16/B32, Q6, 1024 history positions, empty requests and both sharing modes; exact bytes, indices, lengths and masks. Numerical device tests are canonical nightly cases; CPU tests cover host allocation, dispatch/rejection and ownership rather than emulating device arithmetic. No full-model accuracy/performance result is inferred from these tests.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_compact_c8_rows.py::test_draft_c8_compaction_stable_order
```
