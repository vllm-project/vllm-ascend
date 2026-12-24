# build_tree_visit_order

## Description

- **Function**: [`build_tree_visit_order`](../spec_decode/tree/recover_ssm.py) computes a preorder traversal of each parent table and optionally returns compact branch ranks through `branch_idx`.
- **Formula**: Visit a slot before its children in ascending child ID order. The rank of a branching slot is the number of earlier slots with at least two children. Non-branches and ranks at or above the cap receive `-1`.
- **Algorithm flow**: Derive first-child and next-sibling links for each row. Descend when possible, otherwise follow a sibling or climb. Append unreachable slots in increasing ID order once the root subtree is exhausted.
- **Supported modes**: Ascend NPU, eager traversal generation and RecoverSSM graph metadata preparation.

## Parameters

`R` rows each have `S` slots including the root. All slot numbers are local to a row.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `parent_slots` | Input | Parent of each slot, with `-1` for the root or a disconnected slot | INT32 or INT64 | `[R,S]` |
| `branch_idx` | Output | Optional caller-owned slot-to-snapshot ranks | INT32 | `[R,S]` |
| `branches_cap` | Attribute | Maximum number of ranks per row, default 8 | int | Nonnegative scalar |
| `order` | Output | Returned traversal, indexed by visit step | INT32 | `[R,S]` |

## Constraints

- Use `S >= 1`, valid parents smaller than their children and unit inner strides on one NPU. Each output row is a permutation of all `S` slots.
- Keep the cap within the snapshot capacity used by [verification](tree_recoverssm_verify.md). A row of disconnected slots produces the identity permutation.
- The wrapper allocates the order and scratch. The graph path must keep captured buffers stable and refresh the order when parents change.

## Origin and Differences

- **Origin**: Developed for tree RecoverSSM traversal.
- **Differences**: Following a chain first lets the verifier carry the current state directly. Branch ranks identify the limited set of snapshots available for sibling jumps.

## Test Cases

Compare fixed and seeded random forests with a CPU stack traversal. Check disconnected roots, all-padding rows and capped branch ranks against child counts.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_build_tree_visit_order.py
```

## Example

```python
import torch

from vllm_ascend.ops.triton.spec_decode.tree.recover_ssm import build_tree_visit_order

parents = torch.tensor([[-1, 0, 0, 1, 0, 2]], dtype=torch.int32, device="npu")
ranks = torch.empty_like(parents)
order = build_tree_visit_order(parents, branch_idx=ranks)
assert order.tolist() == [[0, 1, 3, 2, 5, 4]]
assert ranks.tolist() == [[0, -1, -1, -1, -1, -1]]
```
