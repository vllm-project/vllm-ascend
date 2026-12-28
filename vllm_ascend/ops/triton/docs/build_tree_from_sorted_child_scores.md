# build_tree_from_sorted_child_scores

## Description

- **Function**: [`build_tree_from_sorted_child_scores`](../spec_decode/tree/mega_tree.py) constructs a tree from ranked transitions and writes all layout fields in place.
- **Formula**: The score of a child is `score(parent) + log_probability(child given parent)`. The root score is zero. The smallest parent ID wins a tie, then the earliest rank in that row.
- **Algorithm flow**: Keep one pending edge per parent. Select the highest score, advance that parent’s cursor and open the new node’s child row. Inherit the parent’s visibility bits, set the self bit and prepend the node to the sibling list.
- **Supported modes**: Ascend NPU, best-first expansion in eager and captured draft execution.

## Parameters

`R` counts requests and `B` is the per-request draft budget. The operator fills and returns the supplied [TreeLayout](../../../worker/v2/spec_decode/tree/layout.py). `D=15` draft levels each have `C=16` candidates on GLM. Synthetic tests cover wider lattices. `W` is the ranked width.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `candidate_token_ids` | Input | Candidate ID by depth and slot | INT32 or INT64 | `[R,D,C]` |
| `sorted_child_log_probs` | Input | Descending scores per parent slot | FP32 | `[R,D,C,W]` |
| `sorted_child_candidate_slots` | Input | Candidate slot paired with each score | INT32 or INT64 | `[R,D,C,W]` |
| `layout` | Output | Caller-owned proposal buffers returned in place | `TreeLayout` | The following fields share the request axis |
| `layout.tokens`, `layout.depths`, `layout.parents` | Output | Selected IDs, depths and parent node IDs | INT32 | `[R,B]` each |
| `layout.num_nodes` | Output | Number of selected draft nodes | INT32 | `[R]` |
| `layout.visibility` | Output | Draft ancestor and self mask | BOOL | `[R,B,B]` |
| `layout.first_child`, `layout.next_sibling` | Output | Node links including the root, with `-1` for absent links | INT32 | `[R,B+1]` each |

## Constraints

- Use `1 <= B <= 128`. Node 0 is the root. Draft node `i` occupies column `i-1` in the draft-only tensors and column `i` in the link tables.
- Use contiguous ranked inputs on the same device, with candidate slots in `[0,C)`. The first transition uses parent slot zero. Use width 16 for GLM W16. The lower-level kernel also accepts wider synthetic inputs for testing.
- Only the token output accepts row padding. Keep the other layout tensors dense and preserve captured allocations during replay.

## Origin and Differences

- **Origin**: Developed for the best-first expansion stage of [DFlash2](build_dflash2_tree.md).
- **Differences**: The kernel merges sorted child rows on device and constructs links and visibility in the same pass.

## Test Cases

Compare the count and every layout tensor to a Python heap and explicit ancestor walk for every budget from 1 through 128.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_build_tree_from_sorted_child_scores.py
```

## Example

Suppose the best two root edges score `-0.4` and `-1.4`. The first child has a best outgoing edge of `-0.5`. The next selected score is `-0.9`, so a budget of two gives `parents=[0,1]`, `depths=[1,2]` and `visibility=[[1,0],[1,1]]`.
