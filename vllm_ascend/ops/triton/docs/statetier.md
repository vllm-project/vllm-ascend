# StateTier Value-Axis INT8 Snapshot & Restore Kernels (`statetier`)

## 1. Overview & Purpose

- **Source**: `vllm_ascend/ops/triton/mamba/statetier.py`
- **Production Callers**: `NPUModelRunner.update_requests()` (calls `StateTierWorkerContext.run_restores()`) and `NPUModelRunner.execute_model()` (calls `StateTierWorkerContext.run_snapshots()`), gated by `--additional-config '{"statetier_config":{"enabled":true}}'` with prefix caching enabled on eligible hybrid models.
- **Scope**: Hybrid Attention + Recurrent (GDN + optional PLE) models whose cache adapter exposes a compatible shared-slab backing layout (`supports_r5_ple_checkpoint=True`, e.g. Qwen4 non-HiSparse hybrid layouts) with non-speculative decoding (`num_speculative_blocks == 0`), single-stage topology (`PP/DCP/PCP == 1`), and standard `Scheduler`/`AsyncScheduler`. Non-QSA hybrid models, HiSparse attention (`hisparse_config`), planar FP8 `r5` layouts with PLE, ReplaySSM, PP/DCP/PCP > 1, KV-transfer connectors, specialized Ascend schedulers (`RecomputeScheduler`, `DyntraLBScheduler`), and speculative decoding (`num_speculative_blocks > 0`) automatically fall back to native Mamba prefix caching.
- **Motivation**: Active sequences execute with a single exact FP32 GDN running slot while resting checkpoints are packed `N:1` (4:1 on `H_v=16/32, D_v=128, D_k=128`) as value-axis INT8 SSM + FP32 per-row scales + BF16 conv (+ optional BF16 PLE conv in `r5`) inside borrowed shared slab blocks, freeing KV capacity and increasing effective prefix-cache capacity under high concurrency.

## 2. Source & Differences

- **Origin**: New Ascend-native Triton operator with no upstream CUDA/vLLM counterpart.
- **Ascend-Specific Design Choices**:
    - Value-axis quantization reduces along the innermost contiguous key axis `D_k` (stride 1) for Ascend AI Vector Core SIMD efficiency.
    - Subnormal value rows (`scale < 1e-30`) are masked to exact zero with a safe divisor (`safe_scale = tl.where(valid, raw_scale, 1.0)`) so `1.0 / scale` never overflows to `Inf`/`NaN`.
    - All base addresses and pointer casts (`tl.pointer_type(...)`) are computed once outside inner `D_v` / copy loops to comply with `triton-ascend` AxisInfo rules, and all stores explicitly cast to target element types.
    - Async H2D op staging uses a fixed-depth pinned host/device ring (`_OP_RING_SLOTS=8`) and synchronizes the active NPU stream before growing ring buffers beyond `_INITIAL_OP_CAP=128`.

## 3. Algorithm

For each `(op_idx, layer_idx, head_idx)` program in `statetier_state_transfer_kernel`:

1. **Snapshot (`launch_statetier_snapshot`, `IS_RESTORE=False`)**:
    - Reads FP32 GDN SSM `S[h, v, k]` from the active running block's `r2` region in `ROW_TILE=16` tiles along `D_v` with contiguous `D_k` inner stride.
    - Computes per-value-row symmetric scale `s_v = max_k |S[h, v, k]| / 127.0` (clamped to `0` when `< 1e-30`), quantizes `q = clamp(round_away_from_zero(S / s_v), -127, 127)` to `int8`, and writes packed `(q, s_v)` into the resting checkpoint block's `r0` sub-slot.
    - Program `head_idx == 0` copies BF16 conv state verbatim (32-bit word copy) into the same sub-slot, and `(layer_idx == 0, head_idx == 0)` copies optional PLE conv state verbatim across `PLE_R5_SLOTS` pages in `r5`.
2. **Restore (`launch_statetier_restore`, `IS_RESTORE=True`)**:
    - Reads `(q, s_v)` from the resting sub-slot in `r0` and writes dequantized FP32 `q.to(fp32) * s_v` into the target running block's `r2` region.
    - Program `head_idx == 0` restores BF16 conv state (and optional PLE conv state on `layer_idx == 0`) verbatim.

## 4. Parameters & Constraints

- **Python Wrappers**: `launch_statetier_snapshot(...)` and `launch_statetier_restore(...)` (called by `StateTierWorkerContext.run_snapshots` / `run_restores`); callers must not invoke `statetier_state_transfer_kernel[grid]` directly. Wrapper validation runs even on 0-op batches.
- **Shape & Alignment Constraints**:
    - GDN SSM dtype must be `torch.float32` with `D_v > 0`, `D_v % 16 == 0`, and `D_k in (64, 128, 256)`.
    - `conv_bytes`, `ple_bytes`, and `r5_page_bytes` must be 4-byte aligned.

## 5. Verification Baseline & Accuracy Standard

- **Golden Reference**: PyTorch FP32 value-axis symmetric INT8 quantize/dequantize (`scale = x.abs().amax(dim=-1, keepdim=True) / 127.0`, subnormal mask `>= 1e-30`, round-half-away-from-zero, clamp `[-127, 127]`, multiply by `scale`).
- **Acceptance Criteria**:
    - Dequantized FP32 SSM vs PyTorch golden reference: `>= 99.9%` elements within `atol=2^-16, rtol=2^-10` and `abs_diff <= scale_ref + 1e-5`, zero `NaN`/`Inf`.
    - Conv state and PLE conv state round-trip: exact bit equality (`torch.equal == True`).

## 6. JIT Specialization & Warmup

- **Specialization**: `NUM_GDN_GROUPS`, `OP_STRIDE`, `D_V`, `D_K`, `ROW_TILE`, `COPY_I32_BLOCK`, `HAS_PLE`, `PLE_R5_SLOTS`, and `IS_RESTORE` are fixed per model geometry (`2` compiled variants total at startup: snapshot and restore).
- **`do_not_specialize`**: `backing_ptr` and `ple_base_ptr` are marked `do_not_specialize` so address-alignment variations never trigger recompilation. `num_ops` only affects launch `grid[0]`, resulting in `0` serving-time recompilations.
- **Warmup**: No separate warmup matrix is required; the two geometry variants compile on first snapshot/restore step.

## 7. Test Entrypoints

Pure CPU pool & integration unit tests:

```bash
pytest tests/ut/core/test_statetier.py
```

Single-card Ascend NPU Triton accuracy test:

```bash
pytest tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_statetier.py
```
