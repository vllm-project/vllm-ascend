# spec_decode_dspark_swa_indices

## Description

- **Function**: Builds request-local logical sliding-window attention (SWA) indices and visible lengths for DSpark non-causal parallel drafting (`use_logical_indices=True` in `build_dspark_swa_indices`), supporting in-place writes into preallocated static output buffers and non-contiguous input strides inside captured `FULL` / `FULL_DECODE_ONLY` ACLGraphs.
- **Formula**:
    - For token row `t in [0, num_tokens)`: `req_idx = sum_{r=0}^{num_reqs-1} 1[t >= query_start_loc[r + 1]]`.
    - If `req_idx < num_reqs`:
        - `query_len = query_start_loc[req_idx + 1] - query_start_loc[req_idx]`
        - `prefix_len = seq_lens[req_idx] - query_len`
        - `start_pos = max(prefix_len - WINDOW_SIZE, 0)`
        - `visible_len = seq_lens[req_idx] - start_pos`
    - Else (padded carrier rows `t >= query_start_loc[num_reqs]`): `start_pos = 0`, `visible_len = 0`.
    - For column `c in [0, index_width)`: `indices[t, 0, c] = start_pos + c` if `c < visible_len`, else `-1`; `lengths[t, 0] = visible_len`.
- **Algorithm flow** (processed row by row, independently):
  1. Launch 2D grid `(num_tokens, ceil(index_width / BLOCK_COLS))` where `BLOCK_COLS = next_power_of_2(index_width)` and `BLOCK_REQS = next_power_of_2(max(1, num_reqs))`.
  2. Each token program loads `query_start_loc[(r + 1) * Q_STRIDE]` for `r < num_reqs` (masked with `0x7FFFFFFF`) and sums `token_idx >= req_ends` to locate `req_idx`.
  3. Active token rows (`req_idx < num_reqs`) load strided `query_start_loc` boundaries and `seq_lens[req_idx * SEQ_STRIDE]` to compute `start_pos` and `visible_len`; padded rows (`req_idx >= num_reqs`) evaluate `valid_req = False` so `visible_len = 0`.
  4. Write masked `int32` logical indices (`-1` beyond `visible_len`) into `indices_ptr` and `visible_len` (`0` on padded rows) into `lengths_ptr`.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products (standard SWA path; A5 packed-cache uses its dedicated packed planner).

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `query_start_loc` | Input | Cumulative query token offsets `[num_reqs + 1]` (contiguous or strided 1D view) | int32 / int64 | 1D |
| `seq_lens` | Input | Per-request sequence lengths `[num_reqs]` (contiguous or strided 1D view) | int32 / int64 | 1D |
| `num_tokens` | Input (attribute) | Total output token rows (including padded graph carrier rows) | int32 | scalar |
| `index_width` | Input (attribute) | Aligned logical SWA column width (`ceil((window_size + query_width) / 128) * 128`) | int32 | scalar |
| `window_size` | Input (attribute) | SWA sliding-window size (`WINDOW_SIZE` constexpr) | int32 | scalar |
| `Q_STRIDE` | Input (attribute) | `query_start_loc.stride(0)` constexpr for strided persistent views | int32 | scalar |
| `SEQ_STRIDE` | Input (attribute) | `seq_lens.stride(0)` constexpr for strided persistent views | int32 | scalar |
| `indices_output` | Output | Preallocated or freshly allocated contiguous logical index tensor `[num_tokens, 1, index_width]` | int32 | ND |
| `lengths_output` | Output | Preallocated or freshly allocated contiguous visible-length tensor `[num_tokens, 1]` | int32 | ND |

## Constraints

- `indices_output` and `lengths_output`, when supplied, must be contiguous `torch.int32` tensors on `query_start_loc.device` matching `(num_tokens, 1, index_width)` and `(num_tokens, 1)` respectively.
- Maximum linear element offset `(max_tokens - 1) * index_width + next_power_of_2(index_width)` must remain `< 2^31` so signed 32-bit pointer offsets inside `_build_dspark_swa_indices_kernel` cannot overflow; `AscendDSAV41MetadataBuilder` pre-checks this bound and falls back to host updates before buffer allocation if exceeded.
- Supports both eager execution and `NPUGraph` / `FULL` ACLGraph capture and replay with shrinking or growing active request counts inside a fixed bucket (`query_start_loc[num_active_reqs:] == active_tokens`), resetting all padded rows `[active_tokens, num_tokens)` to `indices = -1` and `lengths = 0`.
- `num_reqs` and `index_width` are marked `do_not_specialize` so request counts within the same `BLOCK_REQS` power-of-two bucket reuse one compiled kernel binary.

## Origin and Differences

- **Origin**: Developed for `vllm-ascend` from the logical-index branch (`use_logical_indices=True`) of `build_dspark_swa_indices` in `vllm_ascend/attention/dsa_v1.py`.
- **Differences**:
    - NPU adaptation for performance: fuses the multi-op PyTorch `arange` / `clamp` / `where` / `repeat_interleave` / `masked_fill` / `copy_` chain into a single Triton kernel launch writing directly into persistent graph buffers.
    - Modified for `vllm-ascend` in-graph draft metadata refresh: adds `indices_output` / `lengths_output` in-place output buffers and explicit `Q_STRIDE` / `SEQ_STRIDE` stride constants so `AscendDSAV41MetadataBuilder.update_draft_decode_metadata` can refresh SWA indices inside captured `FULL` ACLGraphs without host metadata rebuilds.

## Test Cases

Single-card NPU accuracy and `NPUGraph` replay tests cover `window_size in {128, 944}` (`index_width in {256, 1024}`), non-contiguous strided `query_start_loc` / `seq_lens` views with poison sentinels in skipped stride lanes, and multi-step `NPUGraph` replays shrinking and re-expanding active request counts at fixed buffer addresses (`rtol=0, atol=0` across all active and padded rows):

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dspark_swa_indices.py
```
