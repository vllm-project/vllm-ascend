# GDN Tree Verify

## Description

- **Function**: Verify an arbitrary ragged DFS draft tree over a paged Gated DeltaNet (GDN) recurrent checkpoint on Ascend. Computes exact per-token GDN outputs and emits compact FP32 replay records (`correction`, `k_norm`, `decay`) for post-accept state commit ([gdn_tree_commit.md](gdn_tree_commit.md)), leaving persistent checkpoints read-only.
- **Formula**: Identical GDN delta-rule recurrence to `gdn_recoverssm_verify`, evaluated along each tree node's root-to-node path `ancestors[i]`:
  ```text
  x = a + dt_bias
  softplus_x = log(1 + exp(softplus_beta * x)) / softplus_beta  (if <= softplus_threshold else x)
  g = -exp(A_log) * softplus_x
  d = exp(g)
  beta = sigmoid(b)
  q_hat = l2norm(q),  k_hat = l2norm(k)
  D = S_parent * d
  u = beta * (v - D @ k_hat)
  S_i = D + u[:, None] * k_hat[None, :]
  output_i = S_i @ (q_hat * scale)
  ```
- **Algorithm flow** (grid `(cdiv(V, BV), HV, B)` — processed per `(v_tile, value_head, request)` independently):
  1. Load the request's persistent checkpoint `S_ckpt` from `checkpoint_state[state_indices[b]]` into registers.
  2. Walk tokens `i = 0 .. query_len - 1` in DFS order (`parent[0] = -1`, `0 <= parent[i] < i`):
     - If `parent[i] == i - 1` (linear continuation — fast path on spines and chains), advance register state `S` directly with zero extra reads.
     - If `parent[i] != i - 1` (side-branch fork jump), rebuild `S` from `S_ckpt` by replaying the on-chip corrections along `ancestors[parent[i], :depth[parent[i]] + 1]` (at most `D_MAX - 1 = 5` steps).
  3. Store `(u, k_hat, d)` to `replay_cache[replay_slot, h, i]` and write `output_i`.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR & 950DT (A5) Products; Eager and `FULL_DECODE_ONLY` ACL graph capture/replay.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `A_log` | Input | Per-value-head log decay multiplier `[HV]` | `float32` | ND |
| `a` | Input | Per-token decay gate input `[T, HV]` | `bfloat16`/`float16`/`float32` | ND |
| `b` | Input | Per-token beta gate input `[T, HV]` | `bfloat16`/`float16`/`float32` | ND |
| `dt_bias` | Input | Per-value-head softplus bias `[HV]` | `bfloat16`/`float16`/`float32` | ND |
| `q`, `k` | Input | Per-token queries/keys `[1, T, HK, K]` | `bfloat16`/`float16`/`float32` | ND |
| `v` | Input | Per-token values `[1, T, HV, V]` | `bfloat16`/`float16`/`float32` | ND |
| `checkpoint_state` | Input | Paged GDN checkpoint pool `[P, HV, V, K]` (read-only) | `float32`/`bfloat16` | ND |
| `replay_cache` | Output | Compact replay record buffer `[R, HV, Q, V + K + 1]` | `float32` | ND |
| `query_start_loc` | Input | Cumulative token offsets `[B + 1]` | `int32` | ND |
| `state_indices` | Input | Incoming checkpoint block index per request `[B]` | `int32` | ND |
| `replay_indices` | Input (optional) | Batch-indexed replay slot per request `[B]` (default: `state_indices`) | `int32` | ND |
| `parent` | Input | Request-relative DFS parent index per token `[T]` (`-1` at root) | `int32` | ND |
| `ancestors` | Input (optional) | Precomputed ancestor table `[T, D_MAX]` | `int32` | ND |
| `depth` | Input (optional) | Node depth `[T]` (`0` at root) | `int32` | ND |
| `spec_query_len` | Attribute | Replay buffer slot width `Q` (`>= max_query_len`, up to `T_MAX = 16`) | `int` | Scalar |
| `out` | Output | Per-token GDN outputs `[1, T, HV, V]` | Same as `v` | ND |

## Constraints

- DFS topological ordering required: `parent[bos] == -1`, `0 <= parent[bos + i] < i` for `i > 0`.
- `query_len <= T_MAX (16)`, `depth[i] < D_MAX (6)`.
- `HV % HK == 0`; `K`, `V` powers of two for unmasked tile fast path (`K = V = 128` on Qwen3.8-27B).
- ACL-graph safe when `query_start_loc`, `state_indices`, `replay_indices`, `parent`, `ancestors`, `depth` reside in static device buffers (`validate=False`).

## Origin and Differences

- **Origin**: Extended from `vllm_ascend/ops/triton/gdn/gdn_recoverssm_verify.py` (RecoverSSM chain verify).
- **Differences**:
    - Supports arbitrary ragged DFS trees (`parent`, `ancestors`, `depth`) with zero-overhead chain fast path (`parent[i] == i - 1`).
    - Adds compact batch-indexed `replay_indices` (`[max_batch + 1, HV, T_MAX, V + K + 1]`, reducing replay memory across 48 layers from ~8.4 GB page-indexed to ~1.6 GB).
    - Bit-exact against `gdn_recoverssm_verify` on chains and against per-path sequential rebuilds on trees.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_gdn_tree_npu.py
```

- Uses Qwen3.8-27B GDN shapes (`HK=16, HV=48, K=128, V=128`, plus TP=2 `HK=8, HV=16`) on chains, `top2_then_chains`, deep branch trees, and Comb-16 `[3,3,2,2]` trees.
- Verified bit-exact (`max_diff = 0.0`) vs. upstream `gdn_recoverssm_verify` on chains and per-path reference on trees.
