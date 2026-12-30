# build_tree_from_sorted_child_scores

## Description

- [`build_tree_from_sorted_child_scores`](../spec_decode/tree/mega_tree.py) constructs a tree from ranked transitions and writes the selected tokens and parent IDs.
- The score of a child is `score(parent) + log_probability(child given parent)`. The root score is zero. The smallest parent ID wins a tie, then the earliest rank in that row.
- Keep one pending edge per parent. Select the highest score, advance that parent’s cursor and open the new node’s child row.
- Supports eager and captured draft execution on Ascend.

## Parameters

`R` counts requests, `B` is the per-request draft budget, `D` is the draft depth, `C` is the number of candidates per level and `W` is the ranked width.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `candidate_token_ids` | Input | Candidate ID by depth and slot | INT32 or INT64 | `[R,D,C]` |
| `sorted_child_log_probs` | Input | Descending scores per parent slot | FP32 | `[R,D,C,W]` |
| `sorted_child_candidate_slots` | Input | Candidate slot paired with each score | INT32 or INT64 | `[R,D,C,W]` |
| `tokens` | Output | Selected draft token IDs written in place | INT32 | `[R,B]` |
| `parents` | Output | Parent node IDs written in place starting at column 1 | INT32 | `[R,B+1]` |

## Constraints

- Use `1 <= B <= 128` and provide enough ranked transitions to fill the budget. Initialize parent column 0 for the root. Draft node `i` occupies token column `i-1` and parent column `i`.
- Use contiguous ranked inputs on the same device, with candidate slots in `[0,C)`. The first transition uses parent slot zero. For GLM W16, `D=15`, `C=16` and the DFlash2 scorer passes `W=15`.
- Reuse the captured output buffers for graph replay. The token output can have a padded leading stride. Keep the parent table dense.

## Origin and Differences

The [DFlash2](build_dflash2_tree.md) best-first expansion stage merges ranked child rows on the device.
During target input preparation, [AscendSpecTreeInputs.apply](../../../worker/v2/spec_decode/tree_utils/tree.py) uses the parent table to compute logical positions and the branch visibility required by GLM DSA.

## Test Cases

Compare the selected tokens and parents with a Python heap for every budget from 1 through 128.

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_build_tree_from_sorted_child_scores.py
```

## Example

Suppose the best two root edges score `-0.4` and `-1.4`. The first child has a best outgoing edge of `-0.5`. Its cumulative score of `-0.9` wins the second slot, giving the parent table `[-1,0,1]` when the caller initializes the root entry to `-1`.
