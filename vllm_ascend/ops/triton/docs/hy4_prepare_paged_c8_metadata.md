# prepare_paged_c8_metadata

## Description

- **Function**: Build separate historical and scratch-page QSFA partitions without copying historical KV.
- **Formula**: Stable-partition selected history and causal local slots; history retains physical target page IDs, local tables point only at the request scratch page.
- **Algorithm flow**: One logical operator owns the metadata kernel, two inlined device helpers and its optional bounded 128-column page-table-copy kernel. They stay together because the second launch only completes this operator’s output.
- **Supported modes**: 950PR&950DT Products for the packed-C8 DFly path; native QSFA and the target mirror/writer are required. This move adds no hardware qualification.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `selected, positions` | Input | [B,Q,K] selections and [B,Q] positions | integer | ND |
| `block_table` | Input | [B,pages], possibly strided rows/columns | integer | ND |
| `block_size, scratch_first_page, index_alignment` | Attribute | Physical page geometry and QSFA index alignment | int | N/A |
| `indices, tables, lengths, live, slots` | Output | Fresh paired history/local metadata and local write slots | int32/bool/int64 | ND |

## Constraints

B>0, 0<Q<=block_size, K>Q, positive alignment and at least one page column. Candidate tails contain Q causal draft positions. Inputs are read-only. Runtime and graph capture use the same wrapper and launch options.

## Origin and Differences

- **Origin**: HY4 Flash DFly adaptation from #24524, split into #25715.
- **Differences**: This reorganization moves the existing implementation into its own operator module. Arithmetic, rounding, tiling, specialization controls and launch options are unchanged. Moving source modules may invalidate old JIT artifacts once. There is no standalone warmup registration; runtime/dummy/capture share the wrapper.

## Test Cases

Small and 2080-column strided tables, causal local rows and exact page/slot/length references. Packed-C8 integration requires the native A5 target mirror/writer. Numerical device tests are canonical nightly cases; CPU tests cover host allocation, dispatch/rejection and ownership rather than emulating device arithmetic. No full-model accuracy/performance result is inferred from these tests.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_prepare_paged_c8_metadata.py::test_paged_c8_metadata_matches_reference
```
