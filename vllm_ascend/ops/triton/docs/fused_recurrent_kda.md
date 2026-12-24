# fused_recurrent_kda

## Description

- **Function**: Recurrent forward pass of Kimi Delta Attention (KDA) linear attention for decode and speculative-decoding verification on Ascend NPUs. Optionally fuses Q/K L2 normalization (`use_qk_l2norm_in_kernel=True`), bounded decay-gate computation (`compute_gate=True`), `sigmoid(beta)` (`sigmoid_beta=True`), and direct output writeback (`out`).
- **Formula** (per sequence token `t`, value head `hv`, key head `h = hv // (HV // H)`):
    - Optional Q/K L2-norm: `q_t = q_t * rsqrt(sum(q_t^2) + 1e-6) * scale`, `k_t = k_t * rsqrt(sum(k_t^2) + 1e-6)`
    - Optional fused bounded gate (`compute_gate=True`): `gk_t = lower_bound * sigmoid(exp(a_log[hv]) * (g_t + g_bias[hv]))`
    - Optional beta sigmoid (`sigmoid_beta=True`): `beta_t = sigmoid(beta_t)`
    - State update (FP32): `H_t = H_{t-1} * exp(gk_t) + (beta_t * (v_t - H_{t-1} * exp(gk_t) @ k_t)) outer k_t`
    - Output: `o_t = H_t @ q_t`
- **Algorithm flow**:
  1. Validate varlen batch shape (`q.shape[0] == 1` when `cu_seqlens` is given) and optional `compute_gate` shapes (`g.shape[-2] == a_log.numel() == HV`, `g.shape[-1] == K`).
  2. Write directly to `out` only when `out` is contiguous, matches `v.shape`, `v.dtype`, and `v.device`, and shares no storage with any input tensor; otherwise write to a fresh `torch.empty_like(v)` and copy back after launch.
  3. Reuse `initial_state` in place only when `inplace_final_state=True`, `initial_state is not None`, and either `ssm_state_indices is not None` (continuous batching) or `initial_state.shape[0] >= total_tokens`; otherwise allocate `(total_tokens, HV, V, K)`.
  4. Return early without launching on empty inputs (`N == 0` or `T == 0`).
  5. Query Ascend UB capacity (`get_ub_size_bytes()`) and pick `BV = min(next_power_of_2(V), prev_power_of_2(ub_bytes // 24 // BK), 64)` (`BV=64` at `K=V=128`, `BV=32` at `K=256` on 192 KiB UB), then launch `(1, cdiv(V, BV), N * HV)` with `multibuffer=True`.
- **Supported modes**: Atlas A2 and Atlas A3 (verified on Ascend 910B4 / A2 in eager and `NPUGraph` modes).

## Parameters

| Parameter | Input/Output | Description | Data type |
| --- | --- | --- | --- |
| `q`, `k` | Input | Queries and keys `[B, T, H, K]` (`B=1` when `cu_seqlens` is provided) | fp16 / bf16 / fp32 |
| `v`, `g` | Input | Values `[B, T, HV, V]` and decay gate (or raw gate when `compute_gate=True`) `[B, T, HV, K]` | fp16 / bf16 / fp32 |
| `beta` | Input | Step size `[B, T, HV]` (scalar per head) or `[B, T, HV, V]` (headwise) | fp16 / bf16 / fp32 |
| `initial_state` | Input / In-place | Optional recurrent state cache `[num_slots, HV, V, K]` or `[B*T, HV, V, K]` | fp32 / bf16 / fp16 |
| `cu_seqlens` | Input (optional) | Packed variable-length sequence boundaries `[N + 1]` | int64 / int32 |
| `ssm_state_indices` | Input (optional) | State cache slot indices `[N]` (1D, one slot per sequence) or `[N, max_tok]` (2D) | int64 / int32 |
| `num_accepted_tokens` | Input (optional) | Accepted token count per sequence for speculative decoding `[N]` | int64 / int32 |
| `a_log`, `g_bias` | Input (optional) | Gate parameters `[HV]` and `[HV, K]` (or flattened `HV * K`) when `compute_gate=True` | fp32 |
| `out` | Output (optional) | Optional pre-allocated output tensor `[B, T, HV, V]` | same as `v` |
| `o`, `final_state` | Output | Attention output `[B, T, HV, V]` and updated recurrent state | `v.dtype`, state dtype |

## Constraints

- `NK == 1` (`BK = next_power_of_2(K)` must cover `K` in one tile); `HV` must be divisible by `H`.
- **Null-slot semantics (`state_idx <= 0`)**: When `ssm_state_indices` contains `<= 0` for a sequence, the kernel skips state loads/stores and returns early without writing that sequence's rows of `o`. Callers reusing persistent graph buffers (`out`) own initialization of padding/null rows.
- **Specialization keys**:
    - Compile-time (`tl.constexpr`): `B`, `H`, `HV`, `K`, `V`, `BK`, `BV`, `stride_init_state_token`, `stride_final_state_token`, `stride_indices_seq`, `stride_indices_tok`, `USE_INITIAL_STATE`, `INPLACE_FINAL_STATE`, `IS_BETA_HEADWISE`, `USE_QK_L2NORM_IN_KERNEL`, `IS_VARLEN`, `IS_CONTINUOUS_BATCHING`, `IS_SPEC_DECODING`, `IS_KDA`, `COMPUTE_GATE`, `HAS_G_BIAS`, `SIGMOID_BETA`.
    - Runtime (`do_not_specialize`): `N`, `T`, `scale`, `lower_bound`. `scale` and `lower_bound` are normalized to `float` on the host.

## Test Cases

- **CPU unit tests**: `tests/ut/ops/test_fused_recurrent_kda.py`
- **NPU E2E tests**: `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_recurrent_kda_npu.py`

```bash
pytest -sv tests/ut/ops/test_fused_recurrent_kda.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_recurrent_kda_npu.py
```
