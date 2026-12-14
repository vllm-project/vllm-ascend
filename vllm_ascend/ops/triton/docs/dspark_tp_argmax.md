# DSpark TP argmax

## Description

- **Function**. Select greedy draft and target IDs across tensor-parallel vocabulary shards on Atlas A3.
- **Formula**. Choose the smallest global token ID attaining the maximum score. Treat NaN as negative infinity.
- **Algorithm**. Each rank reduces tiles of 8192 scores. One all-gather exchanges FP32 scores and bit-packed local IDs. A second reduction adds the shard offset and breaks ties by global ID.

## Parameters

| Parameter | Direction | Description | Data type | Layout |
| --- | --- | --- | --- | --- |
| logits | Input | Draft or target scores after masking | BF16 or FP32 | Rows by local vocabulary |
| group | Input | TP group ordered by vocabulary shard | GroupCoordinator | N/A |
| result | Output | Global draft token IDs | INT64 | One per row |

## Constraints

TP4 ranks must have matching nonempty rows, equal unpadded shard widths and contiguous vocabulary columns. The global vocabulary must fit signed INT32. ACL graph replay uses the captured batch shape. The caller handles empty owners after the DP exchange.

## Origin and differences

This operator implements the tie and NaN rules of vLLM greedy_argmax on vocabulary shards. It transfers only the tile winners. The MiniMax Flash adapter uses it when enable_dspark_tp_markov is enabled with a fine-grained LM head and greedy drafting. Probability-based drafting and online acceptance estimation retain the original path.

## Greedy verification

On vLLM 0.34.0, the MiniMax adapter can also verify complete greedy target batches after the fixed-size DP exchange. On contiguous owner logits, `mask_stop_tokens_` updates only local stop scores in place when the next position is below the request minimum length. `verify_greedy_target` accepts matching draft IDs or applies the configured synthetic acceptance rates with the original NPU seed and position. A placeholder draft is always rejected. Output is an INT64 matrix with one row per request and one extra column for the bonus token. INT32 counts specify the valid prefix. Mixed or random requests retain full-vocabulary sampling.

## Test cases

Run the following on an A3 NPU. The test supplies the other three shards on the same device.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dspark_tp_argmax.py
```
