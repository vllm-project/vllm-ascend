# moe_lora_metadata

## Description

- **Function**: Fuses per-layer Ascend MoE LoRA routing metadata into single-launch Atlas A3 Triton kernels.
- **Formulas**:
    - `build_allgather_moe_lora_indices`: For every flat `(token, k)` index `i` with `0 <= dst = expanded_row_idx[i] < num_rows`:
        - `expert_out[dst] = topk_ids[i] - ep_offset`
        - `lora_out[dst] = token_lora_indices[i // top_k]` when `i // top_k < num_token_lora` and optional `padding_mask[i // top_k] == 0`, else `-1`
        - `active = (0 <= lora_id < num_slots) & (0 <= expert_id < num_experts) & (adapter_enabled[lora_id] != 0)`
        - `per_expert_out[dst] = lora_id * num_experts + expert_id` if `active` else `-1`
        - Optional `shared_out[dst] = lora_id` if `active` else `-1`
        - Optional `expand_2x_out[2*dst] = 2 * base`, `expand_2x_out[2*dst + 1] = 2 * base + 1` if `active` else `-1`
    - `build_moe_lora_indices_inplace`: Sequential 1D version for AlltoAll EP and direct `add_lora_fused_moe` calls.
    - `scatter_permute_lora_indices`: For `0 <= dst = rev_perm[i] < num_rows`, `out[dst] = src[i // top_k]` when `i // top_k < num_src`, else `-1` (replaces `repeat_interleave + argsort + gather`).
- **Supported modes**: Atlas A3 in both Eager and ACLGraph capture/replay (`FULL_DECODE_ONLY`).

## Parameters

| Parameter | Input/Output | Description | Data type |
| --- | --- | --- | --- |
| `expanded_row_idx` / `rev_perm` | Input | Original-to-sorted row destination indices `[num_rows]` | int32 / int64 |
| `topk_ids` / `expert_ids` | Input | Routed expert IDs `[num_rows]` | int32 / int64 |
| `token_lora_indices` / `token_lora_mapping` | Input | Per-token or per-row LoRA slot IDs (`-1` inactive) | int32 / int64 |
| `adapter_enabled` | Input | Per-slot adapter enable flags `[num_slots]` | int32 / int64 / bool |
| `group_list` | Input | Per-expert token counts (`group_list_type=1`) or prefix sums (`group_list_type=0`) bounding `active_rows` | int32 / int64 |
| `padding_mask` | Input (optional) | Per-token graph padding flags `[num_tokens]`; non-zero entries force `lora_id = -1` without a separate `MaskedFill` launch | bool / int32 / int64 |
| `expert_out`, `lora_out`, `per_expert_out`, `shared_out`, `expand_2x_out` | Output (in-place) | Preallocated fixed-address int64 workspace slices | int64 |

## Origin and Differences

- **Origin**: Ascend-native Triton routing metadata kernels authored for Atlas A3 MoE LoRA (`vllm_ascend/lora/fused_moe.py`, `vllm_ascend/lora/punica_npu.py`).
- **Differences from unfused path**: Replaces multi-launch index scatter/sort and separate per-layer buffer `fill_(-1)` with a single fused launch over preallocated fixed-address int64 workspaces.

## Constraints

- When `group_list` is omitted, callers of `build_allgather_moe_lora_indices` must pre-fill output slices with `-1`; when `group_list` (`<= 512` local experts) is supplied, the kernel clears the disjoint tail `[active_rows, num_rows)` directly in the same launch.
- Index inputs must be `int32` or `int64` on the same NPU device; `adapter_enabled` must be `int32`, `int64`, or `bool`.

## Test Cases

```bash
pytest -sv tests/ut/ops/triton/test_moe_lora_metadata.py
```
