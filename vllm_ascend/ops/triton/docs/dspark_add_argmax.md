# dspark_add_argmax

## Description

- **Function**. Select each greedy MiniMax M3.1 Flash DSpark draft token from the base logits and Markov bias.
- **Formula**. Select the smallest index attaining the maximum of `bf16(base + bias)` after replacing NaNs with negative infinity.
- **Algorithm flow**. Each program reduces an 8192-element tile and stores its maximum and absolute ID. A second reduction merges the 25 tiles and writes the winning ID to both the current output column and a dense vector for the next embedding.
- **Supported modes**. Ascend A5, TP1, seven greedy steps, confidence head and identity vocabulary mapping.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| base, bias | Input | Per-step logits and corrections | BF16 | [N, 200064], unit vocabulary stride |
| values, indices | Workspace | Tile winners | FP32, int32 | [N, 25], contiguous |
| out | Output | One column of the draft buffer | int64 | [N], positive stride |
| prev | Output | IDs for the next embedding | int64 | [N], contiguous |
| BLOCK_SIZE | Attribute | Tile size | int | 8192 |

## Constraints

The model hook checks for nonempty inputs and a contiguous [N, 7] output on the same NPU. It declines probabilistic, top-k, recurrent, transformed or sharded sampling before the first write. A mismatched bias falls back to the original per-step sampler. A chain owns its workspace and reuses it on the capture or execution stream. A subsequent embedding must consume the packed IDs before they are overwritten. An all-NaN or all-negative-infinity row selects ID zero.

## Origin and Differences

Adapted from the two-stage reduction in [PR #20797](https://github.com/vllm-project/vllm-ascend/pull/20797). This specialization writes two ID layouts, restricts dispatch to the full MiniMax vocabulary and preserves the BF16 addition boundary. The XPress block writer uses a different anchor layout.

## Test Cases

```bash
pytest -q tests/e2e/pull_request/ops/singlecard_ops/triton/test_dspark_fusions.py -k 'greedy or chain'
```

Check cross-tile ties, a partial final tile, nonfinite values, BF16 rounding, untouched columns, anchor selection and the embeddings returned across seven steps.
