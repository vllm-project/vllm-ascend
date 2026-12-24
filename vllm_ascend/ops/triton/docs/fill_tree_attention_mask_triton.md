# fill_tree_attention_mask_triton

## Description

- **Function**: [`fill_tree_attention_mask_triton`](../spec_decode/tree/input_prep.py) writes the per-request FA3 attention mask in place. A zero byte permits a key and a one byte blocks it.
- **Formula**: For root position `p`, query `i` and key `j`, allow `j <= p` or a visible draft pair `visibility[i-1, j-p-1]` within the live query width. In causal mode allow exactly `j <= p+i`.
- **Algorithm flow**: Tile the query and key axes in blocks of 64 and 128. Mask the tail of each tile and bound both draft indices before loading visibility.
- **Supported modes**: Ascend NPU target attention with `fa3_custom_mask`, in eager execution and ACL graph replay. Mixed batches can use a separate causal launch.

## Parameters

`R` is the request count, `B` the draft budget, `Q` the query width including the root and `K` the key capacity.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `attn_mask` | Output | Caller-owned blocked-key mask | BOOL or INT8 | `[R,1,Q,K]` |
| `tree_visibility` | Input | Self and ancestor visibility, excluding the root | BOOL or INT8 | `[R,B,B]` |
| `root_kv_positions` | Input | Cached prefix lengths | INT32 or INT64 | `[R]` |
| `causal` | Attribute | Select linear attention, default `False` | bool | Scalar |

## Constraints

- Use byte-sized elements on one NPU. The final visibility dimension must have unit stride.
- For a complete tree mask, use `1 <= Q <= B+1` and allocate enough keys for each prefix plus its queries. Causal rows ignore visibility.
- For graph replay, retain the mask allocation used by FA3. Each launch writes only the rows named by `root_kv_positions`.

## Origin and Differences

- **Origin**: Developed for the Ascend tree attention backend.
- **Differences**: The explicit visibility table permits an ancestor while blocking its siblings, even when those keys occur earlier in the KV cache.

## Test Cases

Compare BOOL and INT8 masks against a CPU reference for root-only, truncated and full trees, two prefix lengths, partial query and key tiles, and causal rows.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fill_tree_attention_mask_triton.py
```

## Example

```python
import torch

from vllm_ascend.ops.triton.spec_decode.tree.input_prep import fill_tree_attention_mask_triton

visibility = torch.tensor([[[1, 0, 0], [0, 1, 0], [1, 0, 1]]], dtype=torch.bool, device="npu")
mask = torch.empty((1, 1, 4, 128), dtype=torch.int8, device="npu")
roots = torch.tensor([5], dtype=torch.int32, device="npu")
fill_tree_attention_mask_triton(mask, visibility, roots)
# Query 3 sees the root, node 1 and itself. Node 2 is a sibling of node 1.
assert mask[0, 0, 3, 5:9].tolist() == [0, 0, 1, 0]
```
