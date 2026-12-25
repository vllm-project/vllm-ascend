# moe_init_routing_triton

## Description

- **Function**: Provides two lightweight Ascend A5 (950PR/950DT) Triton operators for small-batch DeepSeek-V4.1 pure-TP MoE decode (`EP=0`, `N = M * top_k <= 512`):
    1. `fast_moe_init_routing_mxfp8`: Replaces `npu_moe_init_routing_v2` for MXFP8 activations (`quant_mode=3` dynamic quantization or `quant_mode=-1` pre-quantized), computing the per-expert token histogram, stable expert-sorted row permutation index, and gathered FP8 activations + E8M0 scales in a single lock-free Triton kernel.
    2. `fast_moe_unpermute`: Replaces `npu_moe_token_unpermute` for small-batch decode (`M <= 64`, `EP=0`), gathering permuted BF16 expert outputs by `sorted_indices` and accumulating the weighted sum over `top_k` in FP32 before casting back to BF16.
- **Formula**:
    - `fast_moe_init_routing_mxfp8`: Given `hidden_states` (`[M, H]`), `topk_ids` (`[M, K]`, flattened to `ids[0..N-1]` with `N = M * K`):
        - `expert_tokens[e] = sum_{j=0}^{N-1} [ids[j] == e]` for `e in [0, E)`
        - `expanded_row_idx[orig] = sum_{j=0}^{N-1} [(ids[j] < ids[orig]) or (ids[j] == ids[orig] and j < orig)]`
        - `out_fp8[expanded_row_idx[orig]] = x_fp8[orig // K]`, `out_sf[expanded_row_idx[orig]] = x_sf[orig // K]`
    - `fast_moe_unpermute`: Given `permuted_tokens` (`[M * K, H]`, `bfloat16`), `sorted_indices` (`[M * K]`, `int32`), and `probs` (`[M, K]`, `bfloat16`):
        - `out[m, h] = bfloat16(sum_{k=0}^{K-1} float32(permuted_tokens[sorted_indices[m * K + k], h]) * float32(probs[m, k]))`
- **Algorithm flow** (processed row by row, independently):
    - `_fast_moe_gather_sort_mxfp8_kernel`:
        1. Launch a fixed 1D grid of `NUM_PROGS = 48` vector cores. Each program loads `ids[0..MAX_N-1]` once into UB (masking out-of-range lanes with `INT32_MAX`).
        2. Each program computes counts for its contiguous slice of `E_PER_PROG` experts via vectorized comparison and stores `exp_cnt_ptr`.
        3. Each program loops `orig = pid, pid + NUM_PROGS, ... < n_val`, computes the exact stable rank `pos` via vectorized `<` and tie-break comparison against `ids`, writes `exp_idx_ptr[orig] = pos`, and copies the source token's packed `int32` FP8 activation and E8M0 scale rows to `pos`.
    - `_fast_moe_unpermute_kernel`:
        1. Launch a 2D grid `(M, H // BLOCK_H)` where each program owns one output token `pid_m` and one hidden-dimension tile `offs_h`.
        2. Initialize an FP32 accumulator of length `BLOCK_H`, unroll `tl.static_range(K)` to load `src_row`, `w`, and `permuted_tokens[src_row, offs_h]`, accumulate `v * w` in FP32, and store the BF16 result to `out_ptr[pid_m, offs_h]`.
- **Supported modes**: 950PR&950DT Products (Ascend A5) for DeepSeek-V4.1 small-batch pure-TP MoE decode (`EP=0`); works in both eager and ACLGraph capture/replay modes.

## Parameters

> [!NOTE]
> All parameters are required unless marked optional.

### `fast_moe_init_routing_mxfp8`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `hidden_states` | Input | Token activations `[M, H]` (BF16 when `quant_mode=3`, or pre-quantized `float8_e4m3fn` when `quant_mode=-1`) | bfloat16 / float8_e4m3fn | ND |
| `topk_ids` | Input | Selected expert indices `[M, K]` | int32 | ND |
| `scale` | Input (optional) | Pre-quantized E8M0 scales `[M, H // 32]` (required when `quant_mode=-1`, `None` when `quant_mode=3`) | float8_e8m0fnu / uint8 | ND |
| `expert_num` | Input (attribute) | Total number of local experts `E` | int | scalar |
| `quant_mode` | Input (attribute) | `3` to invoke `npu_dynamic_mx_quant(scale_alg=1)` before sorting, or `-1` to sort pre-quantized inputs | int | scalar |
| `out_fp8` | Output | Expert-sorted quantized activations `[M * K, H]` | float8_e4m3fn | ND |
| `exp_idx` | Output | Mapping `orig_pair -> sorted_row` `[M * K]` | int32 | ND |
| `exp_cnt` | Output | Per-expert token counts `[E]` | int64 | ND |
| `out_sf` | Output | Expert-sorted E8M0 activation scales `[M * K, H // 32]` | float8_e8m0fnu | ND |

### `fast_moe_unpermute`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `permuted_tokens` | Input | Expert-sorted MLP outputs `[M * K, H]` | bfloat16 | ND |
| `sorted_indices` | Input | Permutation indices `orig_pair -> sorted_row` `[M * K]` (all entries valid in `[0, M * K)`) | int32 | ND |
| `probs` | Input | Routing weights `[M, K]` | bfloat16 | ND |
| `out` | Output | Weighted unpermuted token outputs `[M, H]` | bfloat16 | ND |

## Constraints

- Both wrappers require contiguous 2D inputs (`topk_ids` / `sorted_indices` `int32`), and are gated at the MoE dispatcher caller (`TokenDispatcherWithAllGather`) to Ascend A5 DeepSeek-V4.1 models via `is_deepseek_v41_vllm_config()`.
- `fast_moe_init_routing_mxfp8`: requires `topk_ids.shape[0] == hidden_states.shape[0]`, `expert_tokens_num_flag=True`, `expert_tokens_num_type=1`, `active_expert_range == [0, expert_num]`, `0 < M * K <= 512`, `active_num == M * K`, `H % 128 == 0`, and `expert_num > 0`.
- `fast_moe_unpermute`: requires `EP=0` (`num_experts_local == num_experts`, no negative/dropped indices), `permuted_tokens` and `probs` in `bfloat16`, `0 < M <= 64`, and `H > 0` with `H % 1280 == 0`.
- **JIT specialization and recompilation risk**:
    - `_fast_moe_gather_sort_mxfp8_kernel`: `H4`, `SF4`, `K`, `NUM_PROGS=48`, and `E_PER_PROG` are fixed by the model architecture (Target `H=5120, K=6, E=384` and Drafter `H=5120, K=3, E=128`), and `MAX_N` is bucketed into `{64, 128, 512}`. Because `n_val` is a runtime integer subject to Triton's default integer specialization and neither kernel is registered in Ascend JIT warmup, distinct alignment patterns for `N <= 512` may trigger a one-time JIT compilation on first use; under `FULL_DECODE_ONLY`, captured decode batch sizes compile during ACLGraph capture and incur no recompilation during graph replay.
    - `_fast_moe_unpermute_kernel`: `H` and `K` are fixed by the model architecture and `BLOCK_H` is chosen from `{1280, 2560, 5120}` (at most 2 constexpr variants for `H=5120`); likewise not registered in Ascend JIT warmup, so compilation happens on first encounter or during ACLGraph capture.

## Origin and Differences

- **Origin**: Developed from scratch for Ascend 950DT (A5) small-batch DeepSeek-V4.1 MoE decode.
- **Differences**:
    - NPU adaptation for performance: avoids the fixed ~17-19 us general-purpose multi-expert sorting overhead of `npu_moe_init_routing_v2` and the ~4.5 us overhead of `npu_moe_token_unpermute` on small decode batches (`N <= 512`) by performing lock-free vectorized rank/histogram computation and wide `int32` row copies in UB.
    - Modified for a specific vllm-ascend logic or different input parameters: integrated via `TokenDispatcherWithAllGather.token_dispatch` and `TokenDispatcherWithAllGather.token_combine` (`vllm_ascend/ops/fused_moe/token_dispatcher.py`), falling back seamlessly to CANN operators outside the small-batch DSV4.1 pure-TP decode regime.

## Test Cases

The single-card accuracy test covers real DeepSeek-V4.1 inference shapes (target `H=5120, E=384, K=6` and drafter `H=5120, E=128, K=3`, plus single-expert collision edge cases) and verifies bit-exact parity (`rtol=0, atol=0`) against `torch_npu.npu_moe_init_routing_v2` and `torch_npu.npu_moe_token_unpermute` / FP32 reference.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_moe_init_routing_triton.py
```
