# tree_recurrent

## Description

- **Function**: [`tree_recurrent`](../spec_decode/tree/gdn_tree_triton.py) runs the GDN delta-rule recurrence along each draft-tree branch and writes one state page per node.
- **Formula**: For node `t` with decay `g`, gate `beta` and vectors `q`, `k`, `v` (all FP32 after cast), per value head: `state = state * exp(g)`, `kS = sum(state * k, axis=K)`, `delta = (v - kS) * beta`, `state = state + delta ⊗ k`, `o = sum(state * q * sqrt(DK)^-1, axis=K)`. A node whose parent page differs from the previous node's write page reloads its parent's stored page first.
- **Algorithm flow**: One program owns a V-tile, value head and request. Load the root's initial page, then walk the request's nodes in packed order: reload on branch changes, apply the recurrence, and store the output row and the node's state page in place.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products; eager and ACL graph tree verification. BLOCK_V selects 32 for single-request 950 verification with `DK=DV=128` and 64 otherwise, so both tiles are reachable at runtime.

## Parameters

`T` packed tokens span `R` requests. `H` key heads and `NV` value heads relate by `GQA = NV / H`, with head dims `DK`, `DV`. `P` state pages hold `NV * DV * DK` elements each. `slots` is the page-table width.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `q` | Input | Query vectors per key head | BF16 | `[T,H,DK]` |
| `k` | Input | Key vectors per key head | BF16 | `[T,H,DK]` |
| `v` | Input | Value vectors per value head | BF16 | `[T,NV,DV]` |
| `g` | Input | Log decay per value head | FP32 | `[T,NV]` |
| `beta` | Input | Gate per value head | BF16 or FP32 | `[T,NV]` |
| `state` | Input/Output | Recurrent state pages, updated in place | BF16 or FP32 | `[P,NV,DV,DK]` |
| `offsets` | Input | Exclusive packed token offsets | INT32 | `[R+1]` |
| `pages` | Input | Per-node write pages, node `t` of each request writes `pages[t]` | INT32 | `[R,slots]` with unit column stride |
| `columns` | Input | Per-node parent columns; `pages[columns[t]]` names the parent page | INT32 | `[R,slots]`, contiguous |
| `out` | Output | Recurrence outputs | Same as `v` | `[T,NV,DV]` |

## Constraints

- Use contiguous `q`, `k`, `v`, `g`, `beta`, `columns` and a unit-stride page table on one NPU; the wrapper makes `q`/`k`/`v` contiguous. Nodes must follow their parents, and every parent column must address a live page.
- Node 0 of each request starts from `pages[columns[0]]`, the committed prefix state page, so the root column names the request's root node. The recurrence computes in FP32 regardless of the state storage dtype; stores round to the storage dtype.
- Keep captured page storage stable. `state.stride(0)` is the page stride; the wrapper validates the table shapes.

## Origin and Differences

- **Origin**: Adapts the FLA gated delta-rule recurrence to branching draft paths, called from the tree branch of `vllm_ascend/attention/gdn.py`.
- **Differences**: The parent page table drives reloads, so each branch resumes from its own ancestor's stored page instead of the linear previous-token state.

## Test Cases

Compare exact outputs with a CPU FP32 reference on dyadic inputs (identity decay keeps every product exact): a branching request that reloads a sibling's parent page, a chain request, and two packed requests sharing one call. A tolerance case exercises non-trivial decay.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_tree_recurrent.py
```

## Example

With width-4 states per head and nodes `0 -> 1 -> {2, 3}`, node 3 reloads node 1's page before updating, while node 2 continues node 1's in-register state. Each node's output row and state page are written once.
