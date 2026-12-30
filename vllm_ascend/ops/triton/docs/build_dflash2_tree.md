# build_dflash2_tree

## Description

- **Function**: [`build_dflash2_tree`](../spec_decode/tree/mega_tree.py) scores DFlash2 candidate transitions from the projected hidden state and fills the proposal for each request.
- **Formula**: For parent ID `p`, candidate ID `c` and projection `h`, compute `bias = dot(BF16(pred[p] * h), succ[c])`. Add the BF16 bias to the unary logit in FP32 and apply log-softmax over candidates.
- **Algorithm flow**: Gather the sampled root or the previous level's candidates. Pack groups of 16 operands for batched matrix multiplication. Rank each row and pass the best scores to [best-first expansion](build_tree_from_sorted_child_scores.md).
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products; BF16 [DFlash2 MegaTree](../../../../docs/source/user_guide/feature_guide/speculative_decoding.md#dflash2-megatree) draft inference in eager execution and ACL graphs.

## Parameters

`R` counts requests and `B` is the per-request draft budget. The operator fills the supplied `tokens` and `parents` buffers in place. `D=15` and `C=64` denote levels and candidates per level.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `candidate_ids` | Input | Token IDs indexing both codebooks | INT32 or INT64 | `[R,D,C]` |
| `unary_logits` | Input | Candidate logits before transition scoring | BF16 or FP32 | `[R,D,C]` |
| `projected_hidden` | Input | Rank-256 projection at each level | BF16 | `[R,D,256]` |
| `root_token_ids` | Input | Parent for the initial level | INT32 or INT64 | `[R]` |
| `predecessor_codebook`, `successor_codebook` | Input | Learned transition factors | BF16 | `[vocab,256]` each |
| `tokens` | Output | Selected token IDs, returned in place | INT32 | `[R,B]` |
| `parents` | Output | Parent node ID of each node, returned in place | INT32 | `[R,B+1]` |

## Constraints

- Use `1 <= B <= 128`. Node 0 is the root; its column in `parents` stays untouched. Draft node `i` occupies column `i-1` in `tokens` and column `i` in `parents`.
- `candidates` must be a multiple of 16 (the scoring kernel packs 16 operand rows per program) and `rank` a power of two (`tl.arange(0, R)`).
- Use contiguous inputs on one NPU. Each parent ID must address the predecessor codebook and each candidate must address the successor codebook. The caller projects hidden states before this call.
- Reuse the captured buffers for graph replay. The `tokens` output can have a padded leading stride. All other arguments must be dense.

## Origin and Differences

- **Origin**: Developed for the DFlash2 candidate selector in the [V2 tree head](../../../worker/v2/spec_decode/tree/head.py).
- **Differences**: The Ascend implementation packs codebook rows for a BF16 matrix product and ranks transitions independently for every possible parent.

## Test Cases

For budgets 7 and 33, compare both requests with a CPU codebook gather, dot product, log-softmax and best-first expansion. All selected tokens and parents must match exactly.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_build_dflash2_tree.py
```

## Example

With two requests and budget 33, the inputs contain `[2,15,64]` candidate IDs. The product yields `[2,15,64,64]` transition biases. Each request produces 33 draft IDs in `tokens` and their parent node IDs in `parents`.
