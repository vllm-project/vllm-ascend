# prepare_tree_spec_pos_seq_lens

## Description

- **Function**: [`prepare_tree_spec_pos_seq_lens`](../spec_decode/tree/input_prep.py) writes RoPE positions, KV positions and sequence lengths for a batch containing both prompt and tree rows.
- **Formula**: At query offset `i` with prefix `p`, KV is `p+i`. RoPE is `p+i` for prefill and `p+depth(i)` for decode, with `depth(0)=0`. The length is `p+query_len`.
- **Algorithm flow**: Read the batch flag and mapped prefix for each row. Emit linear positions for prefill or look up the draft depths for decode. Clear unused request lengths in a separate program.
- **Supported modes**: Ascend NPU, mixed prefill and decode before eager execution or ACL graph replay.

## Parameters

`R` is the live batch size, `M` the slot capacity and `B` the draft budget. `T` and `N` include graph padding.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `idx_mapping` | Input | Persistent slot of each row | INT64 | `[R]` |
| `query_start_loc` | Input | Exclusive packed token offsets | INT32 | `[R+1]` |
| `is_prefilling` | Input | Batch-order prompt flags | BOOL | `[R]` |
| `num_computed_tokens` | Input | Prefix lengths in slot order | INT32 | `[M]` |
| `tree_depths` | Input | One-based depth of each draft | INT32 | `[M,B]` |
| `pos`, `kv_cache_positions` | Output | Caller-owned RoPE and KV positions | INT64 | `[T]` each |
| `seq_lens` | Output | Caller-owned lengths with zero padding | INT32 | `[N]` |

## Constraints

- Use contiguous vectors on one NPU. Depth rows require unit inner stride. Mapped slots must lie in `[0,M)`.
- Decode widths range from 1 to `B+1`. Prefill uses no depth entries. Keep padded requests outside `idx_mapping`.
- Keep graph buffer addresses stable with `N >= R` and enough token capacity for the final offset.

## Origin and Differences

- **Origin**: Extends the V2 linear position and length preparation step.
- **Differences**: The prefill flag uses batch order while the prefix and tree tables use persistent request slots.

## Test Cases

Compare mixed prompt, branching and root-only rows against CPU lists. Check the untouched token tail and zero-filled length padding.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_prepare_tree_spec_pos_seq_lens.py
```

## Example

For a three-token prompt with prefix 5 followed by a four-token tree with prefix 10 and depths `[1,1,2]`, the function writes `pos=[5,6,7,10,11,11,12]`, `kv_cache_positions=[5,6,7,10,11,12,13]` and `seq_lens=[8,14]`.
