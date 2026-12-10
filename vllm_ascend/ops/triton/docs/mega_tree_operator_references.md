# MegaTree operator references

## Description

MegaTree uses Triton to select draft nodes, verify each node on its own ancestor path, and commit the accepted prefix. The single-card tests call the production entry points with NPU tensors and calculate their expected results independently on the CPU.

| Operation | Production entry point and algorithm | Reference |
| --- | --- | --- |
| Best-first tree construction | `build_tree_from_sorted_child_scores` expands the highest cumulative-score pending child and emits the tree in parent-before-child order. | A Python heap holds the available children, and a separate parent walk computes visibility. The test checks tokens, depths, parents, visibility, and sibling links exactly. |
| Branch-specific convolution | `build_gdn_tree_state_and_conv_indices` supplies the causal window indices for `tree_causal_conv1d_triton`. Each tap multiplies the corresponding activation by its per-channel weight. | PyTorch takes the last `width` values of committed history followed by a manually specified root-to-node path, then computes the weighted sum. The test compares outputs and raw activations written to the cache. |
| GDN verification | `npu_recurrent_gated_delta_rule_tree_triton` loads the initial state page for each node, applies gate decay and the gated delta update, and stores the new state and query projection. | A CPU PyTorch recurrence reads the logical parent's state directly and retains a separate state per node. The test compares outputs, written state pages, and an untouched page. |
| Accepted-path moves | `TreeCommitCoordinator.commit` dispatches the fused kernel to compact KV and full-graph query rows and to record the accepted state cursor and history. | A CPU reference maps each accepted node through the logical block table and copies from pre-commit snapshots. The test compares the complete KV and query buffers, positions, and accepted-path metadata. |

## Parameters

| Operation | Inputs and attributes | Outputs and mutations |
| --- | --- | --- |
| Construction | Candidate token IDs, sorted FP32 edge scores and corresponding candidate slots, plus a budget-sized `TreeLayout`. | Fills `TreeLayout` in place. Its token, parent, depth and link tables hold integer indices, and visibility is boolean. |
| Convolution | Activations `[tokens, channels]`, weights `[channels, width]`, a paged state, and integer window, prefix and page indices. | Returns the convolved activations and updates the running history and per-node cache columns in place. |
| Verification | BF16 q/k/v and beta, optional FP32 gate, dense state pages, and integer row counts and page indices. | Returns BF16 per-node activations and updates the selected state pages in place. |
| Commit | Accepted node IDs, request-slot mapping, pre-commit token counts, manager block tables, kernel block sizes, and mutable KV, query and history buffers. | Compacts accepted KV and graph-backed query rows in place and updates positions and accepted-path history. Manager block IDs are translated to kernel pages when the two block sizes differ. |

## Constraints

The tree budget excludes the root and ranges from 1 to 128 with draft depth 15. Construction tests the ranked expansion with 64 candidates per depth. The convolution and verification comparisons use complete single-request rows at the minimum budget, a small branched tree, budgets 16 and 32, and the maximum budget. The commit comparison uses budgets large enough to accept a noncontiguous two-node path and supplies graph-backed output buffers without capturing a graph.

Indices and copies are compared exactly. The numerical fixtures use small integer or dyadic values that also allow exact comparison. The tests require a single Ascend NPU with Triton enabled.

## Origin and differences

These operators implement MegaTree's target-side branch semantics. Construction follows cumulative draft scores. Convolution and the recurrent update use the GDN operations with tree ancestry instead of a linear token history. Commit compacts the accepted prefix and stores the recurrent-state cursor used on the next step.

## Test cases

Run from the repository root on a host with an Ascend NPU.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mega_tree_construction.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_tree_conv.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_gdn_tree_recurrence.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_tree_commit.py
```
