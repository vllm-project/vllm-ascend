# GDN RecoverSSM TileLang Operators

## Description

- **Function**: Standalone Ascend 950PR/950DT TileLang operators for Gated DeltaNet (GDN) speculative decoding verification (`verify`), acceptance planning (`plan`), convolution history DMA compaction (`compact`), and recurrent state replay commit (`state_commit` / `generic_commit`).
- **Formula**:
    - **Verify**: For each active request row $r$, GQA key head $h_k$, value head $h_v$, and speculative token $t \in [\text{begin}_r, \text{end}_r)$:
    $$g_t = \exp\!\left(-\exp(A_{\log}[h_v]) \cdot \operatorname{softplus}(a_{t,h_v} + \text{dt\_bias}[h_v])\right), \quad \beta_t = \sigma(b_{t,h_v})$$
    $$\hat{k}_t = \frac{k_t}{\|k_t\|_2 + \epsilon}, \quad \hat{q}_t = \frac{q_t}{\|q_t\|_2 + \epsilon}$$
    $$\delta_t = \beta_t \left(v_t - (g_t S_{t-1})^\top \hat{k}_t\right), \quad S_t = g_t S_{t-1} + \delta_t \hat{k}_t^\top, \quad o_t = \text{scale} \cdot S_t^\top \hat{q}_t$$
    Each speculative step records $(\delta_t, \hat{k}_t, g_t)$ into the FP32 replay buffer $R[\text{page}, h_v, \text{pos}, 0:257]$ without mutating the checkpoint state $S[\text{page}]$.
    - **Plan & Commit**: After rejection sampling accepts $c_r \in [0, L]$ tokens, `plan` resolves the destination page (and optional align boundary page / cut index), `compact` copies convolution history via double-buffered UB DMA, and `state_commit` replays $c_r$ accepted FP32 records onto the checkpoint state $S[\text{src}] \to S[\text{dst}]$ (plus optional boundary snapshot $S[\text{mid}]$).
- **Algorithm flow**:
    - `FusedVerifyJitKernel` (`gdn_recoverssm_verify_fused`): Persistent `T.MixedKernel(cube_block_cap, sids=2)` distributing `rows * hk` tasks across AIC/AIV pairs. Each Cube core computes `rhs @ lhs^T` (`16x128 @ (ratio*128 x 128)^T`) and `rhs @ rhs^T` (`16x16`) into L0C and transfers directly to paired AIV UB via `T.dual_copy` (zero GM/workspace round-trip). Each AIV runs `T.SimtVF(threads=256)` to compute gates/L2 norms once per head in UB and fuse the 4-step speculative recurrence, replay writeback, and BF16 output writeback.
    - `SimtVerifyJitKernel` (`gdn_recoverssm_verify_simt`): General SIMT fallback (`T.Kernel(block_cap)` + `T.SimtVF`) supporting FP32 checkpoint states and arbitrary speculative windows $L \in [1, 32]$.
    - `PlanJitKernel` (`gdn_recoverssm_plan`): `T.Kernel(grid_blocks)` + `T.SimtVF(threads=32)` writing the 6-row commit plan tensor `P`.
    - `CompactJitKernel` (`compact_dma`): `T.Kernel(block_cap)` with 2-slot double-buffered UB DMA (`MTE2`/`MTE3` flags) for contiguous channel runs, and scalar `T.SimtVF` fallback for non-contiguous channels.
    - `StateCommitJitKernel` (`gdn_recoverssm_state_commit`): `T.Kernel(block_cap)` with 2-slot double-buffered UB DMA and `T.SimdVF()` vector recurrence over 4-row groups (`row_group=4`) and static head groups (`parts_per_task`).
    - `GenericCommitJitKernel` (`gdn_recoverssm_generic_commit`): `T.Kernel(block_cap)` + `T.SimtVF(threads=512)` general commit fallback for FP32 states or $L > 4$.
- **Supported products**: 950PR&950DT Products

## Parameters

> [!NOTE]
> All parameters are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `A_log` | Input | Per-V-head decay log parameter `[HV]` | `bfloat16` / `float32` | ND |
| `a`, `b` | Input | Per-token decay and update gates `[T, HV]` or `[1, T, HV]` | `bfloat16` | ND |
| `dt_bias` | Input | Per-V-head softplus bias `[HV]` | `bfloat16` / `float32` | ND |
| `q`, `k`, `v` | Input | Query `[1, T, HK, 128]`, Key `[1, T, HK, 128]`, Value `[1, T, HV, 128]` (supports strided packed-conv views) | `bfloat16` | ND |
| `checkpoint_state` | Input/Output | Mamba checkpoint state `[P, HV, 128, 128]` | `bfloat16` / `float32` | ND |
| `replay_cache` | Input/Output | Per-step replay records `[P, HV, L, 257]` (`delta[128]`, `k_norm[128]`, `decay[1]`) | `float32` | ND |
| `query_start_loc` | Input | Prefix sum token offsets `[B + 1]` | `int32` / `int64` | ND |
| `state_indices` | Input | Per-request source Mamba page IDs `[B]` (page `0` is reserved null page) | `int32` / `int64` | ND |
| `out` | Output | Verified GDN attention output `[1, T, HV, 128]` | `bfloat16` | ND |
| `accepted`, `mapping`, `table`, `computed` | Input | Rejection sampling counts, optional row mapping, align block table, and computed token lengths | `int32` / `int64` | ND |
| `state_table`, `conv_table`, `plan` | Input/Output | Per-layer device pointer/stride tables `[4 * num_layers]` and commit plan buffer `[6, capacity]` | `int64` / `int32` | ND |
| `spec_query_len` | Attribute | Speculative verification window $L \in [1, 32]$ (fused AIC+AIV path requires $L = 4$) | `int` | Scalar |
| `max_cube_blocks`, `max_vector_blocks` | Attribute | Physical AIC / AIV block caps queried per device | `int` | Scalar |

## Constraints

- **Shape, dtype, stride, alignment, and value-range constraints**:
    - `head_k_dim == head_v_dim == 128`, `1 <= hk`, `hv % hk == 0`, `hv // hk <= 16`, `1 <= spec_query_len <= 32`.
    - Fused AIC+AIV verify requires `spec_query_len == 4`, `checkpoint_state.dtype == bfloat16`, `hv // hk <= 4`, `checkpoint_state.stride()[-2:] == (128, 1)`, `checkpoint_state.stride(0) % 128 == 0`, `checkpoint_state.stride(1) == 16384`, and 16-element alignment on `q`/`k` strides and storage offsets; otherwise falls back to `SimtVerifyJitKernel`.
    - Vectorized BF16 commit requires `spec_query_len <= 4`, `checkpoint_state.dtype == bfloat16`, `checkpoint_state.stride()[-2:] == (128, 1)`, and `replay_cache.stride(-1) == 1`; otherwise falls back to `GenericCommitJitKernel`.
    - Page ID `0` is the reserved null page; out-of-range or null pages produce zero outputs and no state mutation.
- **On-chip buffer/UB limits, persistent workspace, ACL Graph, and `torch.compile` support**:
    - `CompactJitKernel` caps UB staging to $\le 128\text{ KiB}$ per vector core (`compact_geometry`).
    - `FusedVerifyJitKernel` transfers Cube L0C results directly to AIV UB via `T.dual_copy` without allocating global workspace.
    - All 6 kernels compile with `target="ascend", execution_backend="tvm_ffi"` under a single `JITImpl` per wrapper class and run inside `torch.npu.graph` (ACL Graph) capture/replay as well as under `torch.ops.vllm.qwen_gdn_attention_core` custom-op boundaries.
- **Compile-key domain, specialization boundaries, and JIT warmup scope**:
    - All 6 kernels subclass `_GDNTileLangJitKernel(AscendTileLangJitKernel)` (one `JITImpl` per wrapper, `kernel_args=()`, compile-time `key` passed as keyword arg) and integrate with the upstream `JitWarmupRegistry` (`docs/source/developer_guide/Design_Documents/tilelang_jit_warmup.md`).
    - Runtime-varying dimensions (`rows`, `tokens`, `pages`, `batch`, `width`, `table_stride0`) are passed via `T.dynamic(...)` tensor shapes and `T.int32` scalar parameters — they are **excluded** from `CompileKey`, guaranteeing **0 compilations during serving** and **0 cache misses during ACL Graph capture**.
    - Per-worker ownership: `GDNRecoverSSMKernelSet` holds dedicated per-worker kernel instances (zero module-level mutable caches; zero top-level `tilelang` imports).

| Kernel Wrapper | Static `CompileKey` | Runtime Dynamic Inputs (Excluded from Key) | Warmup Variants / Worker |
| --- | --- | --- | :---: |
| `FusedVerifyJitKernel` | dtypes, strides, `hk`, `hv`, `window`, `cube_block_cap`, `normalize`, `scale`, `sp_beta`, `threshold` | `T.dynamic` extents + `rows`, `tokens`, `pages` | 2 (strided packed-conv & contiguous QKV) |
| `SimtVerifyJitKernel` | dtypes, strides, `hk`, `hv`, `window`, `tile_v`, `block_cap`, `normalize`, `scale`, `sp_beta`, `threshold` | 12 `T.dynamic` extents + `rows`, `pages` | 0 (BF16 `L=4`) or 2 (FP32 / `L>4`) |
| `PlanJitKernel` | dtypes, 1D strides, `table_col_stride`, `capacity`, `window`, `block_size`, `mapped`, `align`, `grid_blocks` | 6 `T.dynamic` extents + `batch`, `width`, `table_stride0` | 2 per unique `block_size` (`mapped=False/True`) |
| `CompactJitKernel` | `layers`, `hv`, `window`, `channels`, `hist`, `capacity`, `index_stride`, `index_dtype`, `conv_dtype`, `align`, `block_cap`, `shared_dim_stride` | `PageIds` `T.dynamic` + `batch`, `pages` | 1 |
| `StateCommitJitKernel` | `layers`, `hv`, `window`, `capacity`, `index_stride`, `index_dtype`, `state_dtype`, `ss_inner`, `rs_inner`, `align`, `block_cap`, `value_tile`, `parts_per_task` | `PageIds` `T.dynamic` + `batch`, `pages` | 1 |
| `GenericCommitJitKernel` | `layers`, `hv`, `window`, `channels`, `hist`, `capacity`, `index_stride`, `index_dtype`, `state_dtype`, `conv_dtype`, `ss_inner`, `rs_inner`, `align`, `conv`, `block_cap`, `value_tile` | `PageIds` `T.dynamic` + `batch`, `pages` | 0 (BF16 `L=4`) or 2 (`conv=False/True`) |

## Origin and Differences

- **Origin**: Developed from scratch for Ascend 950PR/950DT to accelerate the upstream vLLM RecoverSSM GDN speculative verification and commit contract (`vllm_ascend/attention/recoverssm_gdn.py`).
- **Differences**:
    - Fuses Q/K L2 normalization, gate computation, Cube state/Gram projections (`T.dual_copy`), speculative recurrence, and replay record capture into a single AIC+AIV kernel on 950PR/950DT.
    - Fuses multi-layer acceptance planning, convolution history UB DMA compaction, and SIMD vectorized state commit to eliminate per-layer launch overhead and synchronize with ACL Graph capture.

## Test Cases

CPU unit tests (dispatch, lowering, and `JitWarmupRegistry` integration):

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv \
  tests/ut/ops/tilelang/test_tilelang_gdn_dispatch.py \
  tests/ut/ops/tilelang/test_tilelang_gdn_lowering.py \
  tests/ut/model_executor/warmup/test_gdn_recoverssm_tilelang_warmup.py
```

Single-card Ascend 950 accuracy tests (comparing against the FP32 PyTorch / Triton RecoverSSM reference):

```bash
pytest -sv \
  tests/e2e/nightly/single_node/ops/tilelang/test_tilelang_gdn_recoverssm.py
```
