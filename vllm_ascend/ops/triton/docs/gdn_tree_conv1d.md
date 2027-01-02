# GDN Tree Conv1d & Multi-Layer Conv-State Commit

## Description

- **Function**:
  1. `gdn_tree_conv1d`: Depthwise causal 1D convolution over arbitrary ragged DFS draft trees, reading `W - 1` committed history rows from `conv_state` and storing shifted candidate inputs back into `conv_state` in RecoverSSM's exact buffer layout (zero extra memory).
  2. `tree_compact_conv_state`: Single-launch multi-layer in-place compaction of `conv_state` across all GDN layers in a KV-cache group along each request's accepted tree path `accepted_pos[b, :commit_lens[b]]`.
- **Formula**: For token `i` at request offset `bos + i` with ancestor chain `(a_0, ..., a_{d-1}, a_d = i)` (`d = depth[bos + i]`):
  ```text
  For tap w = 0 .. W - 1 (lag = W - 1 - w):
    if d >= lag:
      val_w = x[bos + ancestors[bos + i, d - lag]]
    else:
      hist_idx = hist_offset[b] + (W - 1) + (d - lag)
      val_w = conv_state[block_id, hist_idx]
  y[bos + i] = act(bias + sum_{w=0}^{W-1} weight[w] * val_w)
  ```
- **Algorithm flow**:
    - `gdn_tree_conv1d` (grid `(B, cdiv(D, BLOCK_D))`): Loads `W - 1` committed history rows and weights into registers before any mutation, computes all `query_len` tree outputs using `ancestors`/`depth`, and writes `[h_1..h_{W-2}, x_0..x_{query_len-1}]` to `conv_state[block, 0 : (W - 2) + query_len]`.
    - `tree_compact_conv_state` (grid `(cdiv(D, BLOCK_D), B, num_layers)`): Loads all `W - 1` accepted-path history rows into registers before storing back to slots `0 .. W - 2` (in-place safe when `final_state_indices[b] == state_indices[b]`).
- **Supported modes**: Atlas A2, Atlas A3, and 950PR & 950DT (A5) Products; Eager and `FULL_DECODE_ONLY` ACL graph capture/replay.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Packed mixed QKV inputs `[T, D]` | `bfloat16`/`float16`/`float32` | ND |
| `conv_state` | Input/Output | Paged conv state `[num_blocks, state_len, D]` | Same as `x` | ND |
| `weight` | Input | Packed conv weights `[W, D]` (`weight[W-1]` is self tap) | Same as `x` | ND |
| `bias` | Input (optional) | Per-channel bias `[D]` | Same as `x` | ND |
| `conv_state_indices` | Input | Per-request conv block IDs `[B]` | `int32` | ND |
| `query_start_loc` | Input | Cumulative token offsets `[B + 1]` | `int32` | ND |
| `parent` | Input (optional) | Request-relative DFS parent indices `[T]` (required if `validate=True` or `ancestors`/`depth` omitted) | `int32` | ND |
| `ancestors` | Input (optional) | Precomputed ancestor table `[T, D_MAX]` | `int32` | ND |
| `depth` | Input (optional) | Precomputed node depth `[T]` | `int32` | ND |
| `hist_offset` | Input (optional) | Per-request starting history offset `[B]` (for mixed stock-to-tree steps) | `int32` | ND |
| `max_query_len` | Attribute | Maximum tokens per request (`<= T_MAX = 16`) | `int` | Scalar |
| `activation` | Attribute | `"silu"`, `"swish"`, or `None` | `str \| None` | Scalar |
| `out` | Output | Convolved outputs `[T, D]` | Same as `x` | ND |

## Constraints

- `2 <= W <= 6`; `conv_state.shape[1] >= (W - 1) + (max_query_len - 1)` (e.g., `3 + 15 = 18` for `W=4, T_MAX=16`).
- `hist_offset` enables lossless transitions between compacted tree steps (`offset = 0`) and uncompacted mixed prefill+decode steps (`offset = prev_num_accepted - 1`).

## Origin and Differences

- **Origin**: Built to match the layout of `vllm_ascend/ops/triton/mamba/causal_conv1d.py` (`causal_conv1d_update_varlen`) and `vllm_ascend/ops/triton/mamba/compact_conv_state.py`.
- **Differences**:
    - Replaces sequential `i - 1, i - 2, i - 3` taps with tree-ancestor indexing via `ancestors` and `depth`.
    - Adds `hist_offset` for mixed prefill+decode step transitions.
    - Compacts arbitrary accepted tree paths in-place across all layers in 1 Triton launch.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_gdn_tree_npu.py
```

- Uses Qwen3.8-27B GDN conv width (`W = 4`) across ragged mixed chain/tree batches, verifying output parity against FP32 reference, null-slot immutability, and exact in-place multi-layer conv-state compaction.
