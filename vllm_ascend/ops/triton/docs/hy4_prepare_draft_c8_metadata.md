# prepare_draft_c8_metadata

## Description

- **Function**: Update draft Top-K/causal indices and page tables in persistent output buffers.
- **Formula**: Concatenate recalled positions before anchor-window, the local window and the causal prefix of the query block; inactive/padded index rows are -1 and padded tables are zero.
- **Algorithm flow**: A 256-column loop builds all sparse indices and copies each request’s page table; num_reqs does not specialize.
- **Supported modes**: Generic Triton entry points target Atlas A2/A3 and 950PR&950DT Products; model dispatch restrictions are described below. This move adds no hardware qualification.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `snapshot, current` | Input | [target_rows,K] and [requests,pages], strided supported | integer | ND |
| `table, indices` | Output | Owned [B,pages] int32 and [B,Q,K+window+Q] int64 buffers | int32/int64 | ND |
| `active, sources, anchors` | Input | Typed contiguous request controls [capacity] | bool/int64 | ND |
| `num_reqs, batch, window` | Attribute | Real/padded counts and local window | int | N/A |
| `prepared` | Output | False leaves output buffers unchanged | bool | N/A |

## Constraints

Buffer capacities, external device compatibility and output width are checked without reading device values. The attention metadata builder owns output buffers; upstream query preparation supplies typed control buffers. Production dispatch is NPU-only. Runtime and graph capture use the same wrapper and launch options.

## Origin and Differences

- **Origin**: HY4 Flash DFly adaptation from #24524, split into #25715.
- **Differences**: This reorganization moves the existing implementation into its own operator module. Arithmetic, rounding, tiling, specialization controls and launch options are unchanged. Moving source modules may invalidate old JIT artifacts once. There is no standalone warmup registration; runtime/dummy/capture share the wrapper.

## Test Cases

One padded B32 execution with 31 real requests, Q6/K1024/window128 and strided snapshots/tables. The test directly calls the public operator entry and requires a True result, so a tensor fallback cannot satisfy the kernel check. Exact CPU indices, page tables, inactive rows and padding are checked. The canonical numerical test runs on an A5 NPU. CPU unit tests retain the metadata builder's integration behavior; they do not emulate the kernel. No full-model accuracy or performance result is inferred from these tests.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_prepare_draft_c8_metadata.py::test_target_reuse_metadata_updates_and_clears_padding
```
