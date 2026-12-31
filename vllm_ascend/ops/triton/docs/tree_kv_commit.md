# Multi-Layer Tree Paged KV-Cache Commit (`tree_commit_kv_cache`)

## Description

- **Function**: Writes only the accepted draft tokens' K and V vectors into the paged KV cache across **all full-attention layers in a single Triton kernel launch**, after Split-KV Tree Attention verification and device-side greedy tree acceptance.
- **Formula**: For each layer `l`, request `b`, KV head `h`, and accepted step `k in [0, num_accepted[b])`:
  ```text
  src_tok  = query_start_loc[b] + accepted_pos[b, k]
  dst_pos  = prefix_lens[b] + k
  blk_id   = block_table[b, dst_pos // block_size]
  blk_off  = dst_pos % block_size
  k_cache[l][blk_id, blk_off, h] = k_src[l][src_tok, h]
  v_cache[l][blk_id, blk_off, h] = v_src[l][src_tok, h]
  ```
- **Algorithm flow** (grid `(num_layers, B, HKV)`):
  1. Each program checks `num_accepted[b] > 0` (early-exits skipped requests and hybrid-attention plain-chain rows where `num_accepted` is masked to `0`).
  2. Resolves layer `l`'s source scratch pointer (`k_src_addrs[l]`, `v_src_addrs[l]`) and paged KV cache pointer (`k_cache_addrs[l]`, `v_cache_addrs[l]`).
  3. Loops over `step in range(min(num_accepted[b], D_MAX))`, copying `HEAD_DIM` elements for both K and V directly into `(blk_id, blk_off, h)`.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR & 950DT (A5) Products; Eager and post-graph-replay commit.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `k_src_ref` | Input | Reference scratch K tensor `[T, HKV, D]` (dtype/stride template) | `bfloat16`/`float16` | ND |
| `k_cache_ref` | Input | Reference paged K cache `[num_blocks, block_size, HKV, D]` | `bfloat16`/`float16` | ND |
| `k_src_addrs`, `v_src_addrs` | Input | Per-layer scratch base pointers `[num_layers]` | `int64` | ND |
| `k_cache_addrs`, `v_cache_addrs` | Input | Per-layer paged KV base pointers `[num_layers]` | `int64` | ND |
| `query_start_loc` | Input | Cumulative token offsets `[B + 1]` | `int32` | ND |
| `accepted_pos` | Input | Accepted request-relative positions `[B, D_MAX]` | `int32` | ND |
| `num_accepted` | Input | Accepted token count per request `[B]` (masked `0` for stock-FIA chains) | `int32` | ND |
| `prefix_lens` | Input | Committed KV length prior to this verify step `[B]` | `int32` | ND |
| `block_table` | Input | Paged KV block table `[B, max_blocks]` | `int32` | ND |

## Constraints

- `num_accepted[b] <= D_MAX (6)`; `prefix_lens[b] + num_accepted[b] <= max_blocks * block_size`.
- `HEAD_DIM` power of two (`D = 256` on Qwen3.8-27B).
- Works across arbitrary paged block boundaries (e.g., `block_size = 128`, spanning `pos 126 -> 130`).
- Pure data-movement kernel: bit-exact (`0` ULP error).

## Origin and Differences

- **Origin**: Developed for Split-KV Tree Attention on `vllm-ascend`.
- **Differences**:
    - Replaces `reshape_and_cache` (which would write all rejected tree tokens and require post-accept compaction) with a deferred, accepted-only 1-launch commit across all full-attention layers.
    - Zero host synchronization; directly consumes device-side `greedy_accept_tree_device` outputs.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_tree_attn_npu.py
```

- Uses Qwen3.8-27B paged KV shapes (`HKV=4, D=256, block_size=128`) including cross-block-boundary commits (`pos 126 -> 130`), zero-accepted rows, and ragged mixed batches.
