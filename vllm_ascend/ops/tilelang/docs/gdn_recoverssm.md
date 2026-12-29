# GDN RecoverSSM TileLang Operators

## Description

- **Function**: Standalone Ascend 950PR/950DT TileLang operators for Gated DeltaNet (GDN) speculative decoding verification (`verify`), acceptance planning (`plan`), convolution history DMA compaction (`compact`), and recurrent state replay commit (`state_commit` / `generic_commit`).
- **Formula**:
    - **Verify**: For each active request row $r$, GQA key head $h_k$, value head $h_v$, and speculative token $t \in [\text{begin}_r, \text{end}_r)$:
    $$g_t = \exp\!\left(-\exp(A_{\log}[h_v]) \cdot \operatorname{softplus}(a_{t,h_v} + \text{dt\_bias}[h_v])\right), \quad \beta_t = \sigma(b_{t,h_v})$$
    $$\hat{k}_t = \frac{k_t}{\sqrt{\|k_t\|_2^2 + 10^{-6}}}, \quad \hat{q}_t = \frac{q_t}{\sqrt{\|q_t\|_2^2 + 10^{-6}}}$$
    $$\delta_t = \beta_t \left(v_t - g_t S_{t-1} \hat{k}_t\right), \quad S_t = g_t S_{t-1} + \delta_t \hat{k}_t^\top, \quad o_t = \text{scale} \cdot S_t \hat{q}_t$$
    Each speculative step records $(\delta_t, \hat{k}_t, g_t)$ into the FP32 replay buffer $R[\text{page}, h_v, \text{pos}, 0:257]$ without mutating the checkpoint state $S[\text{page}]$.
    - **Plan & Commit**: After the sampler selects a prefix of $c_r \in [0, L]$ input positions, `plan` resolves the destination page (and optional aligned boundary page and step), `compact` copies convolution history via double-buffered UB DMA, and `state_commit` replays $c_r$ accepted FP32 records onto the checkpoint state $S[\text{src}] \to S[\text{dst}]$ (plus optional boundary snapshot $S[\text{boundary}]$).
- **Algorithm flow**:
    - `ChunkedVerifyJitKernel` (`gdn_recoverssm_verify_chunked`): Chunked verify uses a persistent `T.MixedKernel(cube_block_cap, sids=2)` distributing `rows * hk` tasks across AIC/AIV pairs. Each Cube core packs K/Q rows in `probes_l1` and computes `projection_l0c = probes_l1 @ state_l1.T` (16 × (ratio × 128)) and `gram_l0c = probes_l1 @ probes_l1.T` (16 × 16). `T.dual_copy` transfers the initial state projections and pairwise dot products directly to `projection_ub` and `gram_ub` on the paired AIVs. Each AIV runs `T.SimtVF(threads=256)` to compute gates/L2 norms once per head in UB and fuse the two- to eight-step speculative recurrence, replay writeback, and BF16 output writeback.
    - `PlanJitKernel` (`gdn_recoverssm_plan`): `T.Kernel(grid_blocks)` + `T.SimtVF(threads=32)` writing the 6-row commit plan tensor `P`.
    - `CompactJitKernel` (`compact_dma`): `T.Kernel(block_cap)` with 2-slot double-buffered UB DMA (`MTE2`/`MTE3` flags) for contiguous channel runs, and scalar `T.SimtVF` fallback for non-contiguous channels.
    - `StateCommitJitKernel` (`gdn_recoverssm_state_commit`): `T.Kernel(block_cap)` with 2-slot double-buffered UB DMA and `T.SimdVF()` vector recurrence over 4-row groups (`row_group=4`) and static head groups (`parts_per_task`).
    - `GenericCommitJitKernel` (`gdn_recoverssm_generic_commit`): `T.Kernel(block_cap)` + `T.SimtVF(threads=512)` fused state and optional convolution update for cases outside the SIMD contract.
- **Supported products**: 950PR&950DT Products

## Layout and tuning choices

- Verify and Commit share one replay layout. With head dimension $D=128$, the delta starts at zero, the normalized key at $D$ and decay at $2D$. Only the SIMD staging buffer rounds the 257 FP32 elements up to 264 for 32-byte row alignment. The two key loads start at offsets 128 and 192.
- The six plan rows hold total accepted length, length without a snapshot, length with a snapshot, destination page, boundary page and boundary step. The two split lengths preserve the Triton layout. Compact and state replay consume the total length and the three destination fields.
- Generic Commit assigns 128 threads per state row. A 512-thread block handles four rows at a time. The 64-row tile keeps 16 state values per thread. Windows longer than four use a 32-row tile to halve this count and a grid cap of at least 128 to allow more tasks in flight. These defaults can trade launch overhead for parallelism. Their performance depends on the workload.
- Host caches bound the number of per-device wrapper sets (16), Chunked eligibility decisions (128) and tensor layouts (512). Layouts vary across more inputs than device wrappers. These limits control CPU cache retention and do not select the algorithm or set the maximum batch size.

## Parameters

> [!NOTE]
> All parameters are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `A_log` | Input | Per-V-head decay log parameter `[HV]` | `bfloat16` / `float32` | ND |
| `a`, `b` | Input | Per-token decay and update gates `[T, HV]` or `[1, T, HV]` | `bfloat16` | ND |
| `dt_bias` | Input | Per-V-head softplus bias `[HV]` | `bfloat16` / `float32` | ND |
| `q`, `k`, `v` | Input | Query `[1, T, HK, 128]`, Key `[1, T, HK, 128]`, Value `[1, T, HV, 128]` (supports strided packed-conv views) | `bfloat16` | ND |
| `checkpoint_state` | Input/Output | Mamba checkpoint state `[P, HV, 128, 128]` | `bfloat16` for Verify, `bfloat16` / `float32` for Commit | ND |
| `replay_cache` | Input/Output | Per-step replay records `[P, HV, L, 257]` (`delta[128]`, `k_norm[128]`, `decay[1]`) | `float32` | ND |
| `query_start_loc` | Input | Prefix sum token offsets `[B + 1]` | `int32` / `int64` | ND |
| `state_indices` | Input | Per-request source Mamba page IDs `[B]` (page `0` is reserved null page) | `int32` / `int64` | ND |
| `out` | Output | Verified GDN attention output `[1, T, HV, 128]` | `bfloat16` | ND |
| `accepted`, `mapping`, `table`, `computed` | Input | Rejection sampling counts, optional row mapping, align block table, and computed token lengths | `int32` / `int64` | ND |
| `state_table`, `conv_table`, `plan` | Input/Output | Contiguous pointer/stride tables (state `[2, 2, layers]`, conv `[4, layers]`, or flat four fields per layer) and contiguous plan `[6, capacity]` | `int64` / `int32` | ND |
| `spec_query_len` | Attribute | Speculative verification window $L \in [1, 32]$ (Chunked Verify supports $L \in [2, 8]$) | `int` | Scalar |
| `max_cube_blocks`, `max_vector_blocks` | Attribute | Physical AIC / AIV block caps queried per device | `int` | Scalar |

## Constraints

- **Shape, dtype, stride, alignment, and value-range constraints**:
    - `head_k_dim == head_v_dim == 128`, `1 <= hk`, `hv % hk == 0`, `hv // hk <= 16`, `1 <= spec_query_len <= 32`.
    - Each request owns a half-open token range with `0 <= begin <= end <= T` and `end - begin <= spec_query_len`. Empty rows and unused trailing tokens are allowed. Verify skips invalid spans on device. The caller must pass the same valid offsets to Commit, which has no token buffer to check against.
    - Page zero is reserved for padding. Each active request needs an exclusive writable replay page. The scheduler owns page uniqueness. Writable state, replay, output and convolution views must have non-overlapping strides. Keep all pointer targets alive through the last graph replay.
    - A mapped row refers to the original sampler arrays. Plan checks it against the shortest applicable array before indexing and checks page IDs before packing them into int32. Invalid rows have zero commit length. In aligned mode the block size covers at least one window.
    - **Chunked Verify** uses one target position plus the configured number of drafts. For windows of two to four, each vector subcore receives four K and four Q slots. For windows of five to eight, each subcore receives eight K and eight Q slots and the operator requires two value heads per key head. The kernel fills unused slots with token zero's vectors. Only the configured positions enter the recurrence, and only live positions produce outputs and replay records. The kernel loads BF16 checkpoint rows of width 128 with dense heads, so the inner strides must be (16384, 128, 1) and the page stride must be divisible by 128. Each vector core assigns 64 threads per value head, limiting one key head to four value heads with 256 threads.
    - The checkpoint and Q/K rows must start on 32-byte boundaries for the BF16 copies. Q/K have unit inner stride. Call `can_use_chunked_verify(q, k, checkpoint, window)` on the actual views before dispatch. There is no batch-size threshold.
    - TileLang Verify rejects incompatible inputs. The caller selects [Triton Recurrent Verify](../../triton/docs/gdn_recoverssm_verify.md) for FP32 checkpoints, misaligned Q/K views and other unsupported layouts. Both algorithms write the same FP32 replay format. Commit selection is independent of Verify.
    - Vectorized Commit supports windows of up to four positions and eight-position windows with or without boundary alignment. It requires `checkpoint_state.dtype == bfloat16`, `checkpoint_state.stride()[-2:] == (128, 1)`, and `replay_cache.stride(-1) == 1`. Other cases use `GenericCommitJitKernel`. The eight-position SIMD path replays the accepted prefix in two groups of up to four steps. The accumulator stays in FP32 across both groups. When a request crosses a page, the same kernel saves a BF16 copy after the dynamic boundary step (1 through 7) and continues from the FP32 accumulator. An exact page end requires only the final store. The convolution kernel saves the matching history.
    - Page ID `0` is the reserved null page; out-of-range or null pages produce zero outputs and no state mutation.
- **On-chip buffer/UB limits, persistent workspace, ACL Graph, and `torch.compile` support**:
    - `CompactJitKernel` caps UB staging to $\le 128\text{ KiB}$ per vector core (`compact_geometry`).
    - `ChunkedVerifyJitKernel` transfers Cube L0C results directly to AIV UB via `T.dual_copy` without allocating global workspace.
    - All five TileLang kernels compile with `target="ascend", execution_backend="tvm_ffi"` under a single `JITImpl` per wrapper class and run inside `torch.npu.graph` (ACL Graph) capture/replay as well as under `torch.ops.vllm.qwen_gdn_attention_core` custom-op boundaries.
- **Compile-key domain, specialization boundaries, and JIT warmup scope**:
    - All five TileLang kernels subclass `_GDNTileLangJitKernel(AscendTileLangJitKernel)` (one `JITImpl` per wrapper, `kernel_args=()`, compile-time `key` passed as keyword arg) and integrate with the upstream `JitWarmupRegistry` (`docs/source/developer_guide/Design_Documents/tilelang_jit_warmup.md`).
    - Default registration uses contiguous int32 request metadata. For additional graph inputs, call `register_warmup` again with a `GDNWarmupLayout` for each distinct layout before capture. This can specify offset and sampler dtypes, the page-index stride and the Q/K/V token, head and element strides. Use `index_dtype` for page IDs. If Verify and Commit use different layouts, register both. Other layouts need eager compilation before capture.
    - Rebuild pointer tables after replacing a cache tensor. A captured graph still refers to its original buffers, so discard it and capture again after an address change.
    - Batch size, page count, token count, block-table width and row pitch are dynamic. Changing these alone reuses the same compilation. A new layout or dtype can still require a new key. TileLang warmup covers packed and contiguous QKV views for eligible kernels. The registry prepares TileLang kernels only.
    - The operator reuses its per-device kernel instances during warmup and serving. Commit tables contain tensor views and layout metadata. They hold no kernels or execution callbacks.

| Kernel Wrapper | Static `CompileKey` | Runtime Dynamic Inputs (Excluded from Key) | Warmup Variants / Worker |
| --- | --- | --- | :---: |
| `ChunkedVerifyJitKernel` | dtypes, strides, `hk`, `hv`, `window`, `cube_block_cap`, `normalize`, `scale`, `sp_beta`, `threshold`, `zero_output_padding` | `T.dynamic` extents + `rows`, `pages` | 2 layouts × 2 padding modes for Qwen3.6, 2 for Qwen4 BF16, otherwise 0 |
| `PlanJitKernel` | dtypes, 1D strides, `table_col_stride`, `capacity`, `window`, `block_size`, `mapped`, `align`, `grid_blocks` | 6 `T.dynamic` extents + `batch`, `width`, `table_stride0`, `requests`, `pages` | 2 per unique `block_size` (`mapped=False/True`) |
| `CompactJitKernel` | `layers`, `hv`, `window`, `channels`, `hist`, `capacity`, `index_stride`, `index_dtype`, `conv_dtype`, `align`, `block_cap`, `shared_dim_stride` | `PageIds` `T.dynamic` + `batch`, `pages` | 1 on the SIMD path, otherwise 0 |
| `StateCommitJitKernel` | `layers`, `hv`, `window`, `capacity`, `index_stride`, `index_dtype`, `state_dtype`, `ss_inner`, `rs_inner`, `align`, `block_cap`, `value_tile`, `parts_per_task` | `PageIds` `T.dynamic` + `batch`, `pages` | 1 on the SIMD path, otherwise 0 |
| `GenericCommitJitKernel` | `layers`, `hv`, `window`, `channels`, `hist`, `capacity`, `index_stride`, `index_dtype`, `state_dtype`, `conv_dtype`, `ss_inner`, `rs_inner`, `align`, `conv`, `block_cap`, `value_tile` | `PageIds` `T.dynamic` + `batch`, `pages` | 0 (SIMD path) or 2 (`conv=False/True`) |

## Origin and Differences

- The operators implement GDN state recovery for speculative decoding on Ascend 950PR/950DT. The companion framework change (#25161) provides backend-neutral Verify and Commit entry points.
- **Differences**:
    - Fuses Q/K L2 normalization, gate computation, Cube state/Gram projections (`T.dual_copy`), speculative recurrence, and replay record capture into a single AIC+AIV kernel on 950PR/950DT.
    - A group shares one acceptance plan across layers. The optimized BF16 path launches separate kernels for planning, convolution compaction and state commit. The generic path uses a single commit kernel after planning.

## Test Cases

CPU unit tests (dispatch, lowering, and `JitWarmupRegistry` integration):

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv \
  tests/ut/ops/tilelang/test_tilelang_gdn_dispatch.py \
  tests/ut/model_executor/warmup/test_gdn_recoverssm_tilelang_warmup.py
```

Single-card Ascend 950 tests check W2/W3/W4, padded and short requests, strided QKV and untouched padding against a PyTorch FP64 reference.

```bash
pytest -sv \
  tests/e2e/nightly/single_node/ops/tilelang/test_tilelang_gdn_recoverssm.py
```
