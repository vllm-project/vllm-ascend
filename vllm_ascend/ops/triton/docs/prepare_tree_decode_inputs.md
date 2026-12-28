# prepare_tree_decode_inputs

## Description

- **Function**: [`prepare_tree_decode_inputs`](../spec_decode/tree/input_prep.py) assembles the decode batch and returns three maps from logit rows to request slots, local offsets and packed tokens.
- **Formula**: For a query interval `[a,b)`, prefix `p` and `n` logits, slot `i` uses `RoPE = p + depth(i)`, `KV = p + i` and `seq_len = p + b - a`. Logit `j` reads token `b - n + j`.
- **Algorithm flow**: One program per request looks up its state, writes positions and expands the logit maps. It fills sampled and draft token slots after checking the prompt boundary. A final program zeros unused sequence lengths.
- **Supported modes**: Ascend NPU, decode-only preparation before eager execution or ACL graph replay in Model Runner V2.

## Parameters

`R` requests use `M` persistent slots, `B` draft columns and `L` logits. `T` and `N` are the allocated token and batch capacities.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `idx_mapping` | Input | Request slot per batch row | INT64 | `[R]` |
| `cu_num_logits`, `query_start_loc` | Input | Exclusive logit and token offsets | INT32 | `[R+1]` each |
| `num_computed_tokens`, `prefill_len` | Input | Cached token counts and prompt boundaries | INT32 | `[M]` each |
| `last_sampled_tokens` | Input | Most recent sampled ID per slot | INT64 | `[M,1]` |
| `draft_tokens` | Input | Proposed IDs without the root | INT64 | `[M,B]` |
| `tree_depths` | Input | Depths without the root | INT32 | `[M,B]` |
| `positions`, `kv_cache_positions` | Output | Depth-based RoPE and distinct cache positions | INT64 | `[T]` each |
| `seq_lens` | Output | Updated lengths, padded with zeros | INT32 | `[N]` |
| `input_ids` | Input/Output | Packed tokens with prompt slots preserved | INT32 | `[T]` |
| `total_num_logits` | Attribute | Final cumulative logit count `L` | int | Scalar |
| `num_new_sampled_tokens` | Attribute | Number of leading sampled IDs per logit interval | int | 0 or 1 |
| `block_t` | Attribute | Power-of-two token tile size | int | Positive scalar |
| `expanded_idx_mapping` | Output | Request slot per logit | Same as `idx_mapping` | `[L]` |
| `expanded_local_pos` | Output | Zero-based logit offset within the request | INT32 | `[L]` |
| `logits_indices` | Output | Packed token indices selected for logits | INT64 | `[L]` |

## Constraints

- Use contiguous vectors and unit inner strides on one NPU. Slot IDs must lie in `[0,M)` and each live query must contain a root.
- Both cumulative vectors start at zero. Each logit interval must fit its query interval. The draft and depth tables must cover every accessed column.
- Size graph buffers for `N >= R` and `T >= query_start_loc[R]`. Token padding keeps its prior contents.

## Origin and Differences

- **Origin**: Combines the V2 request expansion, input assembly and position preparation steps.
- **Differences**: Depth determines the rotary position. A separate packed offset prevents siblings from overwriting each other in the KV cache.

## Test Cases

Check the four modified buffers and all three returned maps against exact host values for reordered requests, short logit intervals, padding and both sampled-token counts.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_prepare_tree_decode_inputs.py
```

## Example

For `p=9`, depths `[1,1,2,2]` and five logits starting at token zero, the RoPE positions are `[9,10,10,11,11]` and KV positions are `[9,10,11,12,13]`. With one sampled ID `9` and drafts `[30,31,32,33]`, the input becomes `[9,30,31,32,33]`.
