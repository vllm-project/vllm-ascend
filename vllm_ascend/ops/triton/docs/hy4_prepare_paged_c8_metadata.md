# prepare_paged_c8_metadata

## Description

- **Function**: Build separate historical and scratch-page QSFA partitions without copying historical KV.
- **Formula**: Stable-partition selected history and causal local slots; history retains physical target page IDs, local tables point only at the request scratch page.
- **Algorithm flow**: One kernel uses a query × page-column-tile grid. Every program copies at most 128 page columns; only column tile zero writes indices, lengths, live flags and scratch slots. Large tables retain parallel copying without a second kernel launch.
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
- **Differences**: Each query owns a history row and a local row. Splitting the grid by query exposes more parallel work for small batches, at the cost of repeating history compaction. Column tiles write disjoint page ranges. Only tile zero compacts indices and writes row metadata. Warmup and graph capture use the same wrapper.

## Test Cases

One B3/Q6 case with a 2080-column strided table; causal local rows and exact page/slot/length references. This case checks all five outputs across multiple parallel column tiles within one kernel launch. The canonical numerical test runs on an A5 NPU. CPU unit tests retain essential host behavior; they do not emulate the kernel. No full-model accuracy or performance result is inferred from these tests.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_prepare_paged_c8_metadata.py::test_paged_c8_metadata_matches_reference
```
