# Small-M UB-Resident MoE Routing & Token Unpermute

## Overview

`vllm_ascend/ops/triton/moe_small_m_routing.py` provides two zero-atomic, UB-resident Triton kernels for `EP == 1` (`TokenDispatcherWithAllGather`) small-batch MoE decode across Atlas A2 and Atlas A5:

- `small_m_moe_init_routing`: replaces `torch_npu.npu_moe_init_routing_v2` for both unquantized BF16/FP16 (`quant_mode == -1`) and fused per-token symmetric dynamic INT8 quantization (`quant_mode == 1`, `hidden_size <= 2048`).
- `small_m_moe_token_unpermute`: replaces `torch_npu.npu_moe_token_unpermute` on Atlas A5 (`M <= 8`).

## Motivation

During small-batch MoE decode (e.g., Qwen4-35B-A3B `E=256, top_k=8, H=2048`), `aclnnMoeInitRoutingV3` launches a full-chip multi-core sort with cross-core synchronization barriers (`~10.4–16.8 us/layer` across `M=1..16`). Eliminating global sort barriers via packed `(expert_id * KEY_STRIDE + flat_idx)` UB rank counting and fusing pure-vector round-to-nearest-even dynamic INT8 quantization cuts routing latency by `1.82x–3.81x` on A5 and `1.82x–3.01x` (BF16) / `1.89x–2.51x` (`quant_mode=1` W4A8/W8A8) on A2.

## Hardware-Profile-Driven Asymmetric Caps & Guards

Dispatched only when **all** guards pass:

1. `HAS_TRITON` is True, `VLLM_BATCH_INVARIANT` is False, and `enable_super_kernel` is False.
2. `EP == 1` AllGather path: `expert_map is None`, `global_redundant_expert_num == 0`, `num_local_experts == num_experts <= 512`, `quant_mode in (-1, 1)`, `dynamic_scale is None`, `not has_lora_active`, `bias is None`, and `hidden_size <= 2048` for `quant_mode == 1`.
3. Measured hardware-profile caps (`0` disables the fast path on unvalidated chips such as A3 / A6 / Atlas 300I DUO):
   - **Atlas A5**: `small_m_moe_init_routing_max_tokens = 16`, `small_m_moe_unpermute_max_tokens = 8`.
   - **Atlas A2**: `small_m_moe_init_routing_max_tokens = 8`, `small_m_moe_unpermute_max_tokens = 0` (`aclnnMoeTokenUnpermute` is faster at `M >= 2` on A2).

## Dynamic Shapes & Zero Recompilation

`num_pairs`, `num_experts`, `hidden_size`, `num_permuted_rows`, and all row strides are marked `do_not_specialize`, yielding `0` serving-phase JIT recompilations across dynamic decode batch sizes and full `NPUGraph` capture/replay compatibility.

## Verification

- **Unit tests**: `tests/ut/ops/fused_moe/test_moe_small_m_routing.py`, `tests/ut/device/test_hardware_profile.py`.
- **NPU nightly tests**: `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_moe_small_m_routing_npu.py` (bit-exact `quant_mode=-1`, `quant_mode=1` dynamic INT8 parity, NPUGraph replay, and `serving_recompiles == 0` on A2 and A5).
