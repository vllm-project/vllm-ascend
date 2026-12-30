# tree_target_sample

## Function

[`tree_target_sample`](../spec_decode/tree/target_sample.py) selects one
maximum score and its global token ID for each row on a vocabulary shard.
The tree is already fixed. The draft receives no temperature, seed or random
draw when [ranking the candidates](build_dflash2_tree.md).

A greedy row uses the unmodified target logits. A row with temperature `T > 0`
uses Gumbel-max on the target logits alone. The request seed, logical query
position and global token ID determine the draw. A permutation of request
slots or a different TP split preserves the sampled token.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `logits` | Input | Local target vocabulary | BF16 or FP32 | `[rows,vocab]` |
| `mapping` | Input | Request slot per row, negative for padding | INT32 or INT64 | `[rows]` |
| `positions` | Input | Logical query positions | INT32 or INT64 | `[rows]` |
| `temperatures`, `seeds` | Input | Request sampling state | FP32, INT64 | `[slots]` |
| `first_token` | Attribute | First global ID of this shard | Integer | Scalar |
| Return value | Output | Local best score and global token ID | FP32 | `[rows,2]` |

## Constraints

Use an Ascend 950 and a contiguous vocabulary axis. Token IDs must fit
exactly in FP32. Each tile covers 2048 columns. The lowest global token ID
wins an exact tie. Positive temperature requires unfiltered sampling.
The output is independent of input storage.

## Origin and Differences

The [GLM DSA model state](../../../worker/v2/model_states/tree_dsa.py)
gathers the winning pairs across TP ranks and reduces them to target token IDs.
The [shared tree sampler](../../../worker/v2/spec_decode/tree/rejection_sampler.py)
walks the matching branch and records the root-inclusive accepted path for
[commit](fused_tree_commit.md). With full logits the same sampler obtains the
target token IDs by categorical sampling or greedy argmax.

## Test Cases

Test a full-vocabulary draw against eight 19360-token shards, request
permutation, mixed temperatures, ties and the two-token probability law.

```bash
pytest -sv tests/e2e/pull_request/one_card/model_runner_v2/test_glm_tree_kernels.py -k tree_target_sample
```

## Example

For logits `[0, log(3)/2]` and temperature 0.5, token 1 has probability
0.75. A greedy request always selects token 1 for the same logits.
