# build_tree_from_sorted_child_scores

## Description

- **Function**: [`build_tree_from_sorted_child_scores`](../spec_decode/tree/mega_tree.py) constructs a tree from ranked transitions and writes the proposal buffers in place.
- **Formula**: The score of a child is `score(parent) + log_probability(child given parent)`. The root score is zero. The smallest parent ID wins a tie, then the earliest rank in that row.
- **Algorithm flow**: Keep one pending edge per parent. Select the highest score, advance that parent's cursor and open the new node's child row. Record the selected token and its parent.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products; best-first expansion in eager and captured draft execution.

## Parameters

`R` counts requests and `B` is the per-request draft budget. The operator fills the supplied `tokens` and `parents` buffers in place. `D=15` draft levels each have `C=64` candidates. `W` is the ranked width.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `candidate_token_ids` | Input | Candidate ID by depth and slot | INT32 or INT64 | `[R,D,C]` |
| `sorted_child_log_probs` | Input | Descending scores per parent slot | FP32 | `[R,D,C,W]` |
| `sorted_child_candidate_slots` | Input | Candidate slot paired with each score | INT32 or INT64 | `[R,D,C,W]` |
| `tokens` | Output | Selected token IDs, returned in place | INT32 | `[R,B]` |
| `parents` | Output | Parent node ID of each node, returned in place | INT32 | `[R,B+1]` |

## Constraints

- Use `1 <= B <= 128`. Node 0 is the root; its column in `parents` stays untouched. Draft node `i` occupies column `i-1` in `tokens` and column `i` in `parents`.
- Use contiguous ranked inputs on the same device, with candidate slots in `[0,64)`. The first transition uses parent slot zero. Any `1 <= W <= C` is accepted; `min(C, B)` is sufficient because a parent contributes at most one child per output slot.
- Only the `tokens` output accepts row padding. Keep `parents` dense and preserve captured allocations during replay.

## Origin and Differences

- **Origin**: Developed as the expansion half of the [DFlash2 tree builder](build_dflash2_tree.md).
- **Differences**: A single Triton program per request walks the budget in one kernel instead of a CPU heap over all edges.

## Test Cases

For every budget from 1 to 128, compare against a CPU best-first reference with the same tie rules over integer scores. All tokens and parents must match exactly.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_build_tree_from_sorted_child_scores.py
```

## Example

With one request and budget 8, the kernel performs 8 expansions. `tokens` receives the 8 selected candidate IDs and `parents` receives their node IDs, with node 0 remaining the root.
