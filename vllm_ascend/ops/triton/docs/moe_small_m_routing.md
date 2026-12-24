# Small-M UB-Resident MoE Routing & Token Unpermute

## Overview

`vllm_ascend/ops/triton/moe_small_m_routing.py` provides two zero-atomic, UB-resident Triton kernels for `EP == 1` (`TokenDispatcherWithAllGather`) small-batch MoE decode, enabled by default on Atlas A5 (with direct-call kernel APIs also supported and tested on Atlas A2):

- `small_m_moe_init_routing`: replaces `torch_npu.npu_moe_init_routing_v2` using a token-vectorized rank-and-scatter kernel that loads and quantizes each token once before scattering across its `top_k` expert destinations (excluding out-of-range/invalid expert IDs such as `-1` from rank counting and scattering while emitting `-1` in `expanded_row_idx`). Supports unquantized BF16/FP16 (`quant_mode == -1`), fused per-token symmetric dynamic INT8 quantization (`quant_mode == 1`, `hidden_size <= 2048`) matching chip-specific CANN rounding (`CAST_RINT` ties-to-even on Atlas A2; `scale = amax * (1.0f / 127.0f)`, FP32-to-FP16 `CAST_TRUNC`, and `CAST_ROUND` ties-away-from-zero on Atlas A5), and bit-exact fused OCP MXFP8 (`float8_e4m3fn` + `float8_e8m0fnu`, `quant_mode == 3`, `hidden_size % 64 == 0` on MXFP8-capable devices; shared E8M0 exponent derived from BF16-truncated group amax with carry threshold `0x3FE10000`).
- `small_m_moe_token_unpermute`: replaces `torch_npu.npu_moe_token_unpermute` on Atlas A5 (`M <= 16`) with contiguous 2048-element hidden-row DMA, 64-bit index bounds checking, and FP32 accumulation. On non-`FP8_OPTIMIZED` profiles (`BaseDeviceAdaptor`, e.g., Atlas A2 where both default caps are `0`), `can_use_small_m_moe_init_routing` additionally gates any enabled profile to provably in-range `EP == 1` routing (`expert_map is None`, `global_redundant_expert_num == 0`, `num_local_experts == num_experts`, excluding `mix_placement`, zero-expert model configs, and mismatched `topk_ids` width), so `TokenDispatcherWithAllGather.token_combine` calls `DeviceOperator.npu_moe_token_unpermute` directly with zero extra guard ops.

## Motivation

During small-batch MoE decode (e.g., Qwen4-35B-A3B `E=256, top_k=8, H=2048`), `aclnnMoeInitRoutingV3` launches a full-chip multi-core sort with cross-core synchronization barriers (`~10.8–17.4 us/layer` across `M=1..32`, accounting for `~4.6%–5.6%` of total decode time on W4A8MXFP). Eliminating global sort barriers via vectorized UB rank counting and quantizing each token once cuts routing latency by `2.49x–3.70x` on Atlas A5 across `quant_mode in (-1, 1, 3)` and `1.82x–3.01x` on Atlas A2, while contiguous-row unpermute speeds up `M=1..16` by `1.26x–1.77x` on Atlas A5.

## Hardware-Profile-Driven Asymmetric Caps & Guards

Each kernel is gated independently by hardware-profile caps (`0` disables the fast path on Atlas A2, Atlas A3, Atlas A6, and Atlas 300I DUO):

- **Atlas A5**: `small_m_moe_init_routing_max_tokens = 16`, `small_m_moe_unpermute_max_tokens = 16`.
- **Atlas A2**: `small_m_moe_init_routing_max_tokens = 0`, `small_m_moe_unpermute_max_tokens = 0` (disabled by default to avoid `M=2` dispatch+combine regressions relative to native CANN ops; direct-call kernel APIs remain available and tested).

### `can_use_small_m_moe_init_routing` (dispatch)

1. `HAS_TRITON` is True, `VLLM_BATCH_INVARIANT` is False, `enable_super_kernel` is False, and `profile.small_m_moe_init_routing_max_tokens > 0`.
2. `EP == 1` AllGather path: `expert_map is None`, `global_redundant_expert_num == 0`, `num_local_experts == num_experts <= 512`, `quant_mode in (-1, 1, 3)`, `dynamic_scale is None`, `not has_lora_active`, `hidden_size <= 2048` for `quant_mode == 1`, and `WeightFormat.MXFP8 in profile.native_weight_formats`, `act_quant_type in (None, torch.float8_e4m3fn)`, `hidden_size % 64 == 0` for `quant_mode == 3`.
3. Device/layout/dtype: `hidden_states` and `topk_ids` on the same NPU device, 2D, `hidden_states.dtype in (bfloat16, float16)`, `topk_ids.dtype in (int32, int64)`, `hidden_states.stride(-1) == 1`, `topk_ids.is_contiguous()`, `0 < M <= cap`, `0 < top_k <= 16`, `M * top_k <= 256`.

### `can_use_small_m_moe_token_unpermute` (combine; may activate independently of routing)

1. `HAS_TRITON` is True, `VLLM_BATCH_INVARIANT` is False, `enable_super_kernel` is False, and `profile.small_m_moe_unpermute_max_tokens > 0`.
2. `num_local_experts == num_experts`, `not has_lora_active`, `bias is None`.
3. Device/layout/dtype: `permuted_tokens`, `sorted_indices`, and `probs` on the same NPU device; `permuted_tokens.dtype in (bfloat16, float16)`, `sorted_indices.dtype in (int32, int64)`, `probs.dtype in (bfloat16, float16, float32)`; contiguous last dim on `permuted_tokens`/`probs`, contiguous 1D `sorted_indices`; `0 < M <= cap`, `0 < top_k <= 16`, `M * top_k <= 256`, `permuted_tokens.shape[0] == sorted_indices.shape[0] == M * top_k`.

## Dynamic Shapes & Zero Recompilation

`num_pairs`, `num_experts`, `hidden_size`, `num_permuted_rows`, and all row strides are marked `do_not_specialize`. Compile-time constants (`TOP_K`, `BLOCK_K`, `QUANT_MODE`, `INT8_A5_ROUND`, `BLOCK_H`, and tensor dtypes) are fixed per chip and model configuration; once compiled during startup ACLGraph capture or warmup for the serving tensor alignment, varying decode batch sizes incur `0` additional JIT recompilations and preserve full `NPUGraph` capture/replay compatibility.

## Verification

- **Unit tests**: `tests/ut/ops/fused_moe/test_moe_small_m_routing.py`.
- **NPU nightly tests**: `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_moe_small_m_routing_npu.py` (bit-exact `quant_mode=-1` BF16/FP16, exact `quant_mode=1` dynamic INT8 including +/- midpoints, invalid expert sentinel `-1` parity, INT64 `2**32` unpermute bounds guard, bit-exact `quant_mode=3` MXFP8 BF16/FP16 parity, `K=16`/`E=512`/hidden-tail shapes, NPUGraph replay with mutated inputs, and `serving_recompiles == 0`).
