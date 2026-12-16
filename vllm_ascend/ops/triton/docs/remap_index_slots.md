# Remap Index K slots

## Description

`remap_index_slots(source, output, shards, rank)` writes owner-local token slots
into the caller's persistent output and returns it. Inputs are disjoint,
equal-length contiguous 1-D INT32/INT64 tensors on one NPU;
`shards > 0` and `0 <= rank < shards`. Source is read-only.

## Parameters

| Parameter | Direction | Meaning | Type | Layout |
| --- | --- | --- | --- | --- |
| source | Input | Unsharded slots | INT32 or INT64 | Contiguous vector |
| output | Output | Local slots or -1 | INT32 or INT64 | Contiguous vector |
| shards, rank | Attributes | TP size and zero-based owner | Integer | Scalars |

## Constraints

Use a dtype wide enough for every local slot. Eager and captured calls
use the same interface.

For nonnegative slot `s`, page `p = s // 128` belongs to rank `p % shards`.
The owner writes `(p // shards) * 128 + s % 128`; negative and nonowner slots
write `-1`. Larger scheduling spans contain consecutive local pages.
TP4 removes owner bits 7 and 8 from the slot while retaining the full INT64
page number. Other shard counts use the division formula above.

`AscendMiniMaxM3IndexerMetadataBuilder` validates page/TP geometry, reads the
Index K group's native slot mapping and slices its separate persistent INT64
output to the same length. Raw slots derive from allocated scheduling blocks
before sharding. This call chain guarantees the contract without duplicate
runtime checks. Empty inputs launch nothing; output addresses remain stable.

## Origin and Differences

TP4 bit extraction replaces division in the original MSA mapping.
The physical page size 128 matches the MSA Index K cache/scoring layout.
A conservative power-of-two tile of 256 bounds each program's live slot,
page and owner vectors; it is independent of page geometry, not a tuned optimum.
Only shard count, page size and tile are constexpr; rank and slot count are
runtime arguments. Warmup and graph capture use the same public wrapper.

`test_indexer_dcp_group_slots_on_graph_replay` in
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_msa_m3_index_postprocess.py`
checks TP2/TP4, shared/split tables, cross-page writes, padding and replay
addresses against an independent PyTorch oracle.

## Test Cases

Compare IDs, padding and unchanged inputs exactly against CPU enumeration of owned pages.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_remap_index_slots.py
```
