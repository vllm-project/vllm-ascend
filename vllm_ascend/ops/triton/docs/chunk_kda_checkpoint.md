# Chunk KDA Prefill Checkpoint (`chunk_kda` / `chunk_gated_delta_rule_fwd_h_kda`)

## Description

- **Function**: Compute chunkwise KDA prefill output and final state on Ascend NPUs while optionally snapshotting chunk-start recurrent checkpoints (`STORE_CHECKPOINT=True`).
- **Formula**: For each sequence `i` and head `h`, iterate over 64-token chunks `t = 0 .. NT - 1`:

  ```text
  if STORE_CHECKPOINT and checkpoint_offset[i] > 0 and t * BT == checkpoint_offset[i]:
      ckpt = H.to(checkpoint_state.dtype); checkpoint_state[i, h] = ckpt; H = ckpt.to(float32)
  v_new = v_t - w_t @ H.T; H = H * exp2(gk_last) + k_t.T @ v_new_decayed
  ```

- **Algorithm flow**:
  1. `chunk_kda` / `chunk_kda_with_fused_gate` expands optional gate fusion (`raw_beta` / `safe_gate`), runs intra-chunk WY/decay stages, and calls `chunk_gated_delta_rule_fwd_h_kda`.
  2. `chunk_gated_delta_rule_fwd_h_kda` validates NPU placement, index/checkpoint dtypes, shapes, and contiguity, then runs the recurrence and stores boundary snapshots when `t * BT == checkpoint_offset[i]`.
  3. `chunk_gla_fwd_o_gk` produces `o` (updating `v` in place).
- **Supported modes**: General Ascend Triton kernel for eager and piecewise NPU graph inference (with `@eager_break_during_capture` outermost); hardware-verified on Atlas A2 and Atlas A3, with Atlas A5 pending hardware verification.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `q`, `k`, `v` | Input (`v` updated in place) | Queries/keys `[B, T, Hg, K]` and values `[B, T, H, V]` | FP16 / BF16 / FP32 | ND |
| `g` / `raw_g`, `beta` / `raw_beta` | Input | Log decay (`g`/`raw_g` `[B, T, H, K]`) and update gate (`[B, T, H]`) | FP16 / BF16 / FP32 | ND |
| `A_log`, `g_bias` | Input | Per-head log decay scale `[H]` (or `[1, 1, H, 1]`) and optional bias | FP32 / act dtype | ND |
| `scale`, `safe_gate`, `lower_bound` | Attribute | Query scale (`K**-0.5` if `None`) and gate activation options | float / bool / `None` | Scalar |
| `initial_state`, `output_final_state` | Input / Attribute | Optional initial state `[N, H, V, K]` and final-state flag | FP16 / BF16 / FP32, bool | Contiguous ND |
| `use_qk_l2norm_in_kernel`, `prebuilt_meta` | Attribute | In-kernel Q/K L2 norm flag and optional chunk metadata | bool, Object / `None` | Scalar / N/A |
| `cu_seqlens`, `checkpoint_offsets` | Input | Cumulative lengths `[N + 1]` and per-seq checkpoint offsets `[N]` | INT32 / INT64 | Contiguous 1D ND |
| `checkpoint_state` | Output | Recurrent checkpoint buffer `[N, H, V, K]` on NPU, or `None` | FP16 / BF16 / FP32 | Contiguous 4D ND |
| `o`, `final_state` | Output | Attention output `[B, T, H, V]` and final state `[N, H, V, K]` or `None` | Same as `v`, FP32 | ND / Contiguous ND |

## Constraints

- `k`, `w`, `u`, `cu_seqlens`, `checkpoint_state`, and `checkpoint_offsets` must reside on the same NPU device (`device.type == "npu"`).
- `cu_seqlens` and `checkpoint_offsets` require `int32`/`int64` and are normalized to contiguous; `checkpoint_state` and `checkpoint_offsets` must be provided together with contiguous `checkpoint_state` of shape `(N, H, V, K)` (`fp16`/`bf16`/`fp32`) and `checkpoint_offsets` of shape `(N,)`.
- `K <= 256` (`BT = 64`); positive `checkpoint_offsets[i]` must align to `64 * k` before sequence end; serving requires `--additional-config '{"kda_internal_prefill_checkpoints": true}'`.

## Origin and Differences

- **Origin**: FLA KDA chunkwise prefill kernels (`vllm/models/kimi_k3/nvidia/ops/third_party/kda/chunk.py`) integrated with `MambaSpec` internal prefill checkpoints.
- **Differences**: Added `STORE_CHECKPOINT`, `checkpoint_state`/`checkpoint_offsets`, `int64` offsets, dtype rounding at export boundaries, NPU input guards, and `raw_beta`/`safe_gate`/`lower_bound=None` support in `chunk_kda_with_fused_gate`.

## Accuracy

- **Golden reference**:
    - Base chunkwise KDA output `o` and final state `final_state`: float32 `naive_recurrent_kda` reference in `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_chunk_kda_npu.py` (ported from FLA's naive recurrence).
    - Checkpoint export and warm resume: split-prefix cold execution vs warm resume initialized from `checkpoint_state` (plus `offset == 0` identity vs checkpoint-disabled baseline).
- **Accuracy criteria**:
    - Checkpoint export (`checkpoint_state == prefix_ht.to(ckpt_dtype)`), warm resume (`resume_o == cold_o[:, s:e]` and `resume_ht == cold_ht`), and zero-offset preservation require **bit-exact equality** (`torch.equal`, `rtol=0, atol=0`), because the kernel rounds the recurrent state through `checkpoint_state.dtype` at the export boundary so cold and resumed paths share identical state bits.
    - Single-operator floating-point comparison against the float32 golden reference follows the Ascend Triton mixed-tolerance standard (`abs(actual - golden) <= atol + rtol * abs(golden)` for `>= 99%` of elements and `max_abs <= cap`), alongside the existing `NPU_RMSE_RATIO_O = NPU_RMSE_RATIO_HT = 0.005` check:

| Output dtype | `rtol` | `atol` | Max abs error cap |
| --- | --- | --- | --- |
| FP16 | `2^-9` | `2^-9` | `0.1` |
| BF16 | `2^-6` | `2^-6` | `1` |
| FP32 | `2^-10` | `2^-16` | `0.01` |

## JIT Specialization and Autotune

- `@triton.autotune` uses a single static config (`BV=64, num_warps=4, num_stages=3`) keyed on `["H", "K", "V", "BT"]` (fixed per model configuration with `BT=64`), so autotune incurs zero per-request re-tuning during serving.
- `do_not_specialize=["T"]` prevents sequence-length-driven recompilation across varying prefill lengths.
- `do_not_specialize_on_alignment=["checkpoint_state", "checkpoint_offsets"]` prevents pointer-alignment specialization variants for checkpoint buffers.
- `STORE_CHECKPOINT` is a single boolean `tl.constexpr` (`False` when disabled, `True` when enabled), adding at most one compiled variant per active `(H, Hg, K, V, BT, dtype, USE_INITIAL_STATE)` combination with zero serving-phase shape-driven recompilation.

## Test Cases

The single-card NPU suite covers:

- `test_chunk_kda_checkpoint_resume_equivalence`: single-sequence and packed varlen prefill checkpoints across `(dtype, ckpt_dtype)` pairs `(fp16, fp16)`, `(bf16, bf16)`, and `(bf16, fp32)`, asserting bit-exact `torch.equal` resume outputs.
- `test_chunk_kda_checkpoint_zero_offset_guard`: mixed zero/non-zero `checkpoint_offsets`, asserting sentinel preservation and bit-exact equivalence to checkpoint-disabled execution when `offset == 0`.
- `test_chunk_kda_checkpoint_wide_head_dim`: wide head dimensions `D in {192, 256}` verifying bit-exact checkpoint state export and warm resume.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_chunk_kda_npu.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/test_kda_checkpoint.py
```
