# GDN Periodic-Checkpoint ReplaySSM Standard Decode

## Description

- **Function**: Perform periodic-checkpoint ReplaySSM autoregressive decoding for Gated DeltaNet (GDN) layers on Ascend A2/A3/A5 without mutating the checkpoint state on non-flush steps.
- **Formula**: Given checkpoint $S_0 \in \mathbb{R}^{V \times K}$ and $t \in [0, L-1]$ cached history steps $\{(d_j, \hat{k}_j, g_j)\}_{j=0}^{t-1}$ with cumulative log-decay $G_j = \sum_{r=0}^{j} g_r$:
    - **Non-flush step** ($t < L - 1$, `is_flush == 0`):

        $$S_{\text{prev}} \hat{q}_t = e^{g_t}\left(e^{G_{t-1}} S_0 \hat{q}_t + \sum_{j=0}^{t-1} e^{G_{t-1}-G_j} \langle \hat{k}_j, \hat{q}_t \rangle d_j\right)$$
        $$S_{\text{prev}} \hat{k}_t = e^{g_t}\left(e^{G_{t-1}} S_0 \hat{k}_t + \sum_{j=0}^{t-1} e^{G_{t-1}-G_j} \langle \hat{k}_j, \hat{k}_t \rangle d_j\right)$$
        $$d_t = \beta_t (v_t - S_{\text{prev}} \hat{k}_t), \qquad o_t = S_{\text{prev}} \hat{q}_t + d_t \langle \hat{k}_t, \hat{q}_t \rangle$$

        Checkpoint $S_0$ stays read-only; $(d_t, \hat{k}_t, g_t)$ are appended at `write_pos`.
    - **Flush step** (`is_flush != 0`):

        $$\Delta S = \sum_{j=0}^{t-1} e^{G_{t-1}-G_j} d_j \hat{k}_j^\top = \tilde{D}^\top K_{\text{hist}}, \qquad S_t = e^{g_t}(e^{G_{t-1}} S_0 + \Delta S) + d_t \hat{k}_t^\top$$

- **Algorithm flow**:
    1. **Small-batch unified fast-path** (`B * HV <= 64`, ACLGraph / Pure-AIV mode): `_gdn_replayssm_unified_small_kernel` fuses Q/K L2-norm, gating, replay history, checkpoint streaming, and flush fallback into a single kernel launch (30 launches across 30 GDN layers) with adaptive `BV=32/64` row-block splitting and `i_v == 0` record-write ownership.
    2. **Medium-batch fused Non-Flush** (`B * HV <= 256`, `K == BK`, `V == 128`, `L <= 32`): `_gdn_replayssm_fused_nf_kernel` eliminates the separate precompute launch and 8 intermediate HBM scratch buffers, using vectorized upper-triangular (`triu`) suffix decay for `BC <= 16`, unmasked disjoint `d_cache` loads, vectorized `all_fl` fast-skip, and adaptive `BV=32/64/128` row splitting.
    3. **Large-batch Non-Flush** (`B * HV > 256` or general geometry): `_gdn_replayssm_precompute_vec_kernel` (3D `[H_STEP, BC, BK]` chunk-vectorized with `triu` suffix decay, unmasked `k_cache` burst, and `all_fl` fast-skip; general fallback `_gdn_replayssm_precompute_kernel`) + `_gdn_replayssm_nf_kernel` (Pure-AIV `BV=128` unmasked full-tile DMA with 192 KB UB `S_0` double-buffering, unmasked `d_cache`/`wq`/`wk` loads, and `all_fl` fast-skip).
    4. **Flush path**:
        - Outside ACLGraph capture (`use_cube_bmm_flush=True`): `_gdn_fl_prep_dk_vec_kernel` (chunk-vectorized `triu` decay + 3D `tl.permute` writing contiguous `[H_STEP*BC, RATIO*V]` MTE3 bursts; general fallback `_gdn_fl_prep_dk_kernel`) + AscendC Cube `torch.bmm` (pre-cached transposed/grouped views) + `_gdn_fl_finish_aiv_kernel` (`tl.fma` unmasked finish).
        - Inside ACLGraph capture or zero-sync Pure-AIV mode: `_gdn_replayssm_fl_aiv_gqa_kernel` (GQA key-head shared Q/K, alpha-fused unroll-by-2 backward decay, and compile-time BF16/FP16 `h0` preload overlap when `B * H >= num_vcores * 8`; general fallback `_gdn_replayssm_fl_aiv_kernel`), both with vectorized `any_flush == 0` fast-skip.
- **Supported modes**: Eager, `PIECEWISE` ACLGraph, and `FULL_DECODE_ONLY` ACLGraph on Atlas A2, Atlas A3, and 950PR&950DT Products (shared Triton Pure-AIV + `torch.bmm` path; verified on Atlas A3 `Ascend910_9382`, A2/A5 hardware benchmarks pending CI).

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `mixed_qkv` | Input | Post-conv1d packed `[Q, K, V]` | `bfloat16` / `float16` | `[B, 2*H*K + HV*V]`, row-contiguous |
| `a`, `b` | Input | Raw gate and beta projections | `bfloat16` / `float32` | `[B, HV]` |
| `A_log`, `dt_bias` | Input | Per-value-head gate constants | `float32` / `bfloat16` | `[HV]` |
| `initial_state` | Input/Output | Paged checkpoint state (read-only on non-flush, updated in-place on flush) | `float32` or `bfloat16` | `[P, HV, V, K]`, explicit strides supported |
| `d_cache`, `k_cache`, `g_cache` | Input/Output | Bounded replay ring caches (`L` slots) | `bf16`, `bf16`, `fp32` | `[P_buf, HV, L, V]`, `[P_buf, H, L, K]`, `[P_buf, HV, L]` |
| `out` | Output | Decoded output buffer (written in-place and returned alongside `initial_state`) | `bfloat16` / `float16` | `[B, HV, V]`, contiguous |
| `ssm_state_indices` | Input | Physical checkpoint slot IDs (`<= null_block_id` skipped) | `int32` / `int64` | `[B]` |
| `write_pos`, `is_flush` | Input | Per-row cursor in `[0, L-1]` and flush mask | `int32`, `int8`/`bool` | `[B]` |
| `buf_state_indices` | Input (Optional) | Compact active-slot ring buffer IDs (defaults to `ssm_state_indices`) | `int32` / `int64` | `[B]` |
| `scale` | Attribute (Optional) | Query scaling factor (defaults to `K**-0.5`) | `float` | Scalar |
| `softplus_beta`, `softplus_threshold` | Attribute | Softplus parameters for gate computation (defaults `1.0`, `20.0`) | `float` | Scalar |
| `use_qk_l2norm_in_kernel` | Attribute | Enable fused Q/K L2 normalization (default `True`) | `bool` | Scalar |
| `block_v`, `nk` | Attribute (Optional) | Value tile size and key split overrides for non-flush kernel | `int` | Scalar |
| `has_flush`, `has_non_flush` | Attribute (Optional) | Host-side dispatch hints avoiding D2H sync | `bool` | Scalar |
| `use_cube_bmm_flush` | Attribute | Offload rank-`L` flush outer products to Cube `torch.bmm` outside capture (default `True`) | `bool` | Scalar |
| `null_block_id` | Attribute | Upper bound for inactive/null slot IDs (default `0`) | `int` | Scalar |

## Constraints

- `HV` must be an integral multiple of `H` (`HV % H == 0`); non-power-of-two `HV` (e.g., `HV=12, 24, 48`) is supported.
- `mixed_qkv` must be 2D row-contiguous (`stride(-1) == 1`) with width `2 * H * K + HV * V`; `out` must be contiguous.
- `write_pos` must be 1D `int32` in `[0, L - 1]`; `is_flush` must be 1D `int8` or `bool`; `softplus_beta > 0`.
- Explicit page and head strides on `initial_state` are preserved for hybrid KV pools.
- Null slots (`ssm_state_indices <= null_block_id`) emit zero output and leave checkpoint/ring buffers untouched.
- Empty batches (`B == 0`) return `(out, initial_state)` immediately without launching kernels.
- Static module-level scratch caches (`_GDN_REPLAY_SCRATCH`, `_GDN_REPLAY_FL_SCRATCH`) are keyed by `(device, shape/dtype)` for ACLGraph pointer stability and assume single-stream sequential layer execution per device. Autograd is N/A.

## Origin and Differences

- **Origin**: Follows the periodic-checkpoint ReplaySSM algorithm (*Cache SSM Inputs, Not State*, arXiv:2610.13778) and upstream vLLM `--use-replayssm --replayssm-buffer-len L` semantics.
- **Differences**:
    - Ascend A3 vector/cube specialization: single-launch unified small-batch kernel (`B * HV <= 64`), fused medium-batch NF (`B * HV <= 256`), 3D chunk-vectorized `triu` precompute + `BV=128` Pure-AIV streaming NF (`B * HV > 256`).
    - Ascend Cube `torch.bmm` rank-`L` flush offload with 3D `tl.permute` contiguous MTE3 preparation and pre-cached views; GQA-shared unroll-by-2 alpha-fused Pure-AIV flush with BF16/FP16 `h0` preload and `any_flush`/`all_fl` fast-skip for `FULL_DECODE_ONLY` ACLGraph.
    - Explicit 4D checkpoint strides and compact `buf_state_indices` ring indirection (`O(max_num_seqs)` ring memory).

## Test Cases

- **Reference implementation**: Independent FP64 sequential GDN recurrence (`_gdn_ref_step_fp64`) in [test_gdn_replayssm_decode_npu.py](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_gdn_replayssm_decode_npu.py).
- **Coverage** (9 parameterized NPU E2E cases): multi-window (`2*L + 3` steps) parity across FP32/BF16, padded hybrid KV-pool strides, null-page isolation, compact `buf_state_indices`, non-power-of-two `HV=12, L=8`, `torch.npu.NPUGraph` zero-sync capture/replay across flush boundaries, flush-only & all-null isolation, and staggered mixed NF+FL continuous batching.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_gdn_replayssm_decode_npu.py
```

## Example

With checkpoint window `L = 16`, decode steps `0..14` run with `write_pos = step` and `is_flush = 0`: `initial_state` stays read-only while `(d_t, k_hat_t, g_t)` are appended to `(d_cache, k_cache, g_cache)`. On step `15`, `write_pos = 15` and `is_flush = 1` replay the 15 cached updates together with the current token into `initial_state` in-place, after which the caller resets `write_pos` to `0` for the next window.
