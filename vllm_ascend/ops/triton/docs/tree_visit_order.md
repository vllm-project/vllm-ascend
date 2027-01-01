# MegaTree GDN traversal

## Description

**Function.** `build_dual_tree_visit_order` schedules a parent-before-child
tree for the [GDN verifier](tree_recover_ssm.md). It fills two preallocated
tables shared by target layers.

**Formula.** A leaf has demand zero. For an internal node let `m` be
the largest child demand and `s` the second largest, using -1 for a
missing child. Its demand is `max(m, s + 1)`.

**Algorithm flow.** One program per row computes subtree sizes and demands
in reverse slot order. It visits the largest-demand child last, breaking
ties by slot. A forward pass derives each child's preorder offset from
its parent and the sizes of preceding siblings. The target consumes
records and paths in original slot numbering.

**Supported modes.** The MRV2 worker prepares the tables on the device
before graph replay. The path is shared across Ascend devices and was
tested on Ascend 910 and Ascend 950PR.

## Parameters

| Parameter | Direction | Description | Data type | Layout |
| --- | --- | --- | --- | --- |
| parent_slots | Input | Root is -1, other parents precede their child | int32 | R, S |
| query_start_loc | Input | Cumulative packed offsets | int32 or int64 | R+1 |
| visit_order | Output | Preorder index to original slot, -1 for padding | int32 | R, S |
| branch_index | Output | Original slot to storage choice | int32 | R, S |

## Constraints

All inputs and outputs reside on the same device. The slot dimension
has unit stride. Offsets are contiguous and each row has at most
`S <= 33` live slots. Demand four needs at least 31 nodes and demand
five needs at least 63. One saved parent stays local and three outer
forks fit in the shared snapshot pool. A branch code of -1 needs no
retention, -2 keeps the parent locally, and 0 through 2 select snapshots.

## Origin and Differences

This is a device-side scheduling pass for the existing MRV2 tree
columns. It changes the internal traversal only. The scheduler, sampler
and key/value cache keep their original slot order.

## Test Cases

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_tree_recoverssm_npu.py
```

## Example

```python
parents = torch.tensor([[-1, 0, 0, 1, 2]], dtype=torch.int32, device="npu")
offsets = torch.tensor([0, 5], dtype=torch.int32, device="npu")
order = torch.empty_like(parents)
branches = torch.empty_like(parents)
build_dual_tree_visit_order(parents, offsets, order, branches)
```
