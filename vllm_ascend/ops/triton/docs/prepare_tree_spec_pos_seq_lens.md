# prepare_tree_spec_pos_seq_lens

## Description

- **Function**: [`prepare_tree_spec_pos_seq_lens`](../spec_decode/tree/input_prep.py) corrects linear RoPE positions in place after KV slot mapping. vLLM prepares lengths and packs tokens before this call.
- **Formula**: For draft node `i`, add `depth(i) - i` to its linear position. The root has depth zero.
- **Algorithm flow**: Gather parent IDs by request slot and limit the valid count to the scheduled drafts. Compute depths by following ancestors with doubling jumps. Leave prompt, root and padding positions unchanged.
- **Supported modes**: Ascend NPU, mixed prefill and decode before eager execution or ACL graph replay.

## Parameters

`R` is the live batch size, `M` the slot capacity and `B` the draft budget. `T` includes graph padding.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `idx_mapping` | Input | Persistent slot of each row | INT64 | `[R]` |
| `query_start_loc` | Input | Exclusive packed token offsets | INT32 | `[R+1]` |
| `parents_by_req`, `counts_by_req` | Input | Parent IDs and valid draft counts by request slot | INT32 | `[M,B]`, `[M]` |
| `cu_num_logits` | Input | Exclusive offsets for scheduled root and draft logits | INT32 | `[R+1]` |
| `positions` | Input/Output | Linear positions corrected to RoPE positions | INT64 | `[T]` |
| `parents`, `depths`, `num_nodes` | Output | Parents, depths and valid counts in batch order | INT32 | `[R,B]`, `[R,B]`, `[R]` |

## Constraints

- Use contiguous tables on one NPU and valid request slots. Parent IDs precede their children.
- Each query ends in the root followed by the scheduled drafts. Never include graph padding in `idx_mapping`.
- Call once after slot mapping. Batches with zero drafts bypass the kernel.

## Origin and Differences

- **Origin**: Extends the V2 linear position and length preparation step.
- **Differences**: The output is in batch order. Siblings share a RoPE position while retaining distinct KV slots.

## Test Cases

Compare mixed prompt, branching and root-only rows against CPU lists. Check the untouched token tail and zero-filled length padding.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_prepare_tree_spec_pos_seq_lens.py
```

## Example

A tree starting at 10 with parents `[0,0,1]` uses KV positions `[10,11,12,13]`. The corrected RoPE positions are `[10,11,11,12]`.
