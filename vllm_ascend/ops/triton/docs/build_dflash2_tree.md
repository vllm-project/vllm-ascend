# build_dflash2_tree

## Description

- [`build_dflash2_tree`](../spec_decode/tree/mega_tree.py) scores DFlash2 transitions and writes draft tokens and a root-inclusive parent table.
- For parent ID `p`, candidate ID `c` and projection `h`, compute `bias = dot(BF16(pred[p] * h), succ[c])`. Add the BF16 bias to the unary logit in FP32 and apply log-softmax over candidates.
- Gather the sampled root or the previous level’s candidates. Pack groups of 16 operands for batched matrix multiplication. Keep the best `min(C, B)` candidates per parent and pass the ranked transitions to [best-first expansion](build_tree_from_sorted_child_scores.md).
- Supports BF16 [DFlash2 MegaTree](../../../../docs/source/user_guide/configuration/additional_config.md#experimental-megatree-decoding) draft inference on Ascend in eager execution and ACL graphs.

## Parameters

`R` counts requests, `B` is the per-request draft budget, `D` is the draft depth and `C` is the number of candidates per level. GLM uses `C=16` and `B` in 3, 7, 15, 31 or 63. A 15-level draft can fill 63 nodes by branching at several levels. The draft depth must fit the budget, and one level can only supply 16 nodes. Synthetic operator tests also exercise 64 candidates per level.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `candidate_ids` | Input | Token IDs indexing both codebooks | INT32 or INT64 | `[R,D,C]` |
| `unary_logits` | Input | Candidate logits before transition scoring | BF16 or FP32 | `[R,D,C]` |
| `projected_hidden` | Input | Rank-256 projection at each level | BF16 | `[R,D,256]` |
| `root_token_ids` | Input | Parent for the initial level | INT32 or INT64 | `[R]` |
| `predecessor_codebook`, `successor_codebook` | Input | Learned transition factors | BF16 | `[vocab,256]` each |
| `tokens` | Output | Selected draft token IDs written in place | INT32 | `[R,B]` |
| `parents` | Output | Parent node IDs written in place starting at column 1 | INT32 | `[R,B+1]` |

## Constraints

- Use `1 <= B <= 128`. Initialize parent column 0 for the root. Draft node `i` occupies token column `i-1` and parent column `i`.
- Use contiguous inputs on one NPU. Each parent ID must address the predecessor codebook and each candidate must address the successor codebook. The caller projects hidden states before this call.
- Reuse the captured output buffers for graph replay. The token output can have a padded leading stride. Keep the parent table dense.

## Origin and Differences

The [V2 tree speculator](../../../worker/v2/spec_decode/tree/speculator.py) and GLM use the same [DFlash2 head](../../../worker/v2/spec_decode/tree/head.py).
The Ascend implementation packs codebook rows for a BF16 matrix product and ranks transitions independently for every possible parent.

## Test Cases

Compare selected tokens and parents against a CPU codebook gather, dot product, log-softmax and heap search. Cover synthetic budgets 7 and 33 and the five GLM budgets with batch sizes from 1 to 8.

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_build_dflash2_tree.py
```

## Example

For two W16 requests the input contains `[2,15,16]` candidate IDs. The product yields `[2,15,16,16]` transition biases. The call fills `[2,15]` draft IDs and columns 1 through 15 of the `[2,16]` parent table.
