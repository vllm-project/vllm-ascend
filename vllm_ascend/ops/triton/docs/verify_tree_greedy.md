# verify_tree_greedy

## Description

- **Function**: [`verify_tree_greedy`](../spec_decode/tree/tree_commit.py) matches selected target IDs to eligible children and writes sampled tokens and accepted node IDs in place.
- **Formula**: An active row with `m` matching edges emits `m+1` target tokens. Its endpoint is the final matched node or zero. Inactive rows emit zero tokens.
- **Algorithm flow**: Start at root 0 and scan the sibling list for a matching child within the verified prefix. Stop at a mismatch, leaf or depth limit. Emit the final target ID and leave unused token and path entries at `-1`.
- **Supported modes**: Ascend NPU, after greedy or temperature-based target selection in Model Runner V2.

## Parameters

`R` is the request count, `B` the draft budget, `D` the path capacity and `L` the total target count.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `tokens` | Input | Draft token IDs with no root | INT32 or INT64 | `[R,B]` |
| `first_child`, `next_sibling` | Input | Linked node IDs with root column and `-1` terminators | INT32 | `[R,B+1]` each |
| `target_token_ids` | Input | Packed selected target IDs | INT32 or INT64 | `[L]` |
| `cu_num_logits` | Input | Exclusive logit offsets | INT32 | `[R+1]` |
| `num_verifiable_draft_nodes` | Input | Number of eligible drafts after scheduling | INT32 | `[R]` |
| `sampled_token_ids` | Output | Matched tokens and final replacement or bonus | INT32 or INT64 | `[R,D+1]` |
| `accepted_path_node_ids` | Output | Matched one-based child IDs, excluding the root | INT32 or INT64 | `[R,D]` |
| `num_sampled` | Output | Emitted token counts | INT32 | `[R]` |
| `last_accepted_node_id` | Output | Last match or zero | INT32 or INT64 | `[R]` |
| `active` | Input | Rows with a target to sample | BOOL or INT32 | `[R]` |

## Constraints

- Use contiguous vectors and unit inner strides on one NPU. For every active row provide one target per eligible node including the root.
- Bound eligible drafts by both the available query and logit rows and the stored node count. Children beyond this bound can still link to earlier siblings.
- The [sampler](../../../worker/v2/spec_decode/tree/rejection_sampler.py) owns the output buffers. Consume them before the next verification, including after graph replay.

## Origin and Differences

- **Origin**: Developed for MegaTree target verification.
- **Differences**: The kernel searches linked siblings and records a path through the tree for subsequent [compaction](fused_tree_commit.md).

## Test Cases

Compare the full sampled matrix, paths, counts and endpoints with host expectations for a complete match, a truncated child and an inactive row.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_verify_tree_greedy.py
```

## Example

If the root links to nodes 2 and 1 with IDs 20 and 10, a target of 10 skips node 2. Matching node 3 beneath node 1 and receiving a bonus of 40 yields path `[1,3]` and sampled IDs `[10,30,40]`.
