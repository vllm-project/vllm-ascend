# GDN Tree Commit

## Description

- **Function**: Reconstruct and commit accepted GDN recurrent states across all GDN layers in a KV-cache group along arbitrary accepted DFS tree paths in a **single Triton kernel launch**, using the compact FP32 replay records emitted by [gdn_tree_verify.md](gdn_tree_verify.md).
- **Formula**: Starting from checkpoint `S_0 = state[src_idx]`, accumulate backward across `step_idx = commit_len - 1 .. 0` with `pos = accepted_pos[b, step_idx]` loading `(u_pos, k_pos, d_pos)` from `replay[replay_slot, h, pos]`:
  ```text
  S_{k+1} = S_k * d_pos + u_pos[:, None] * k_pos[None, :]
  ```
  Store `S_{commit_lens[b]}` to `state[final_state_indices[b]]` (and optionally an intermediate `boundary_recovery_lens[b]` checkpoint to `state[boundary_state_indices[b]]` when `align_mode=True`).
- **Algorithm flow** (1D grid `(cdiv(V, BV) * num_layers * head_groups * B,)`):
  1. Resolve layer pointers and block strides from `state_commit_cache_address_stride_table` (`[2, 2, num_layers]` storing `state` and `replay` base addresses + block strides).
  2. Skip padding rows where `src_idx <= null_block_id`, `final_state_idx <= null_block_id`, or `commit_lens[b] == 0`.
  3. On Ascend 950 (`is_950()`) with `K == V == 128`, uses the 2-head grouped kernel (`BH = 2`) for higher UB utilization; otherwise uses the single-head kernel with UB-budgeted `BV`.
  4. Accumulates decay products and rank-1 corrections indexed directly by `accepted_pos[b, step_idx]`, then loads `S_0` once and stores the final (and optional align boundary) checkpoint.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR & 950DT (A5) Products; Eager and post-graph-replay commit.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `state` | Input/Output | Reference GDN state tensor `[P, HV, V, K]` (dtype/stride template) | `float32`/`bfloat16` | ND |
| `replay` | Input | Reference replay tensor `[R, HV, Q, V + K + 1]` | `float32` | ND |
| `state_commit_cache_address_stride_table` | Input | Device address/stride table `[2, 2, num_layers]` | `int64` | ND |
| `state_indices` | Input | Source checkpoint block IDs `[B]` | `int32` | ND |
| `accepted_pos` | Input | Accepted request-relative tree node positions `[B, D_MAX]` | `int32` | ND |
| `commit_lens` | Input | Accepted path lengths per request `[B]` (`0..D_MAX`) | `int32` | ND |
| `final_state_indices` | Input | Destination checkpoint block IDs `[B]` | `int32` | ND |
| `boundary_state_indices` | Input | Optional align-mode boundary block IDs `[B]` | `int32` | ND |
| `boundary_recovery_lens` | Input | Optional align-mode boundary lengths `[B]` | `int32` | ND |
| `replay_indices` | Input (optional) | Batch-indexed replay slots `[B]` (default: `state_indices`) | `int32` | ND |
| `spec_query_len` | Attribute | Replay buffer slot width `Q` (up to `T_MAX = 16`) | `int` | Scalar |
| `align_mode` | Attribute | Whether to also emit boundary checkpoint | `bool` | Scalar |

## Constraints

- `0 <= accepted_pos[b, k] < spec_query_len` for all `0 <= k < commit_lens[b]`.
- `commit_lens[b] <= D_MAX (6)`.
- When vLLM partitions GDN layers across multiple KV-cache groups (e.g., 3 groups x 16 layers in Qwen3.8-27B), invoke once per KV-cache group with that group's address/stride table and block indices.

## Origin and Differences

- **Origin**: Extended from `vllm_ascend/ops/triton/gdn/gdn_recoverssm_commit.py`.
- **Differences**:
    - Indexes `accepted_pos[pid_b, step_idx]` directly inside the kernel rather than assuming contiguous `0 .. commit_len - 1` chain slots, eliminating per-layer replay-compaction copies and host syncs.
    - Supports compact batch-indexed `replay_indices` (`~1.6 GB` total across 48L vs. `~8.4 GB` page-indexed).
    - Bit-exact (`max_diff = 0.0`) against `gdn_recoverssm_commit` on chains (including `align_mode=True`).

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_gdn_tree_npu.py
```

- Verified bit-exact across multi-layer checkpoints on Ascend 950DT (A5) for both `align_mode=False` and `align_mode=True`.
