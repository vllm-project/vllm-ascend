# try_qsa_indexer_prepare (`qsa_c8_qli_query` & `qsa_c8_idx_k_compress`)

## Description

- **Function**: Fuses Qwen4Exp (`Qwen4-35B-A3B`) and `Qwen3.8-Flash-Next` QSA Indexer `QLIv2` query RMSNorm + partial NeoX MRoPE + symmetric INT8 C8 / FP8 E4M3 quantization + head padding (`_qsa_qli_query_kernel`) and Indexer `K` 4:1 group mean-pooling + RMSNorm + MRoPE + INT8 C8 / FP8 compressed-key page writes + ring-buffer tail state commits (`_qsa_idx_k_compress_kernel`) into two `< 48 KB` UB hardware-double-buffered Triton vector kernels.
- **Formula**:
  - Indexer `Q` zero-centered RMSNorm (`D = 128`), BF16 partial NeoX MRoPE (`ROPE_DIM = 64`), quantization, and `QLIv2` head padding (`PADDED_HEADS = max(4, next_pow2(H_iq))`):

    ```text
    iq_norm = bf16(iq * rsqrt(mean(iq^2) + index_q_eps) * (index_q_weight + 1.0))
    iq_rot  = partial_neox_mrope_bf16(iq_norm, cos, sin)
    scale_q = max(max_d(|iq_rot|) / 127.0, INT8_C8_SCALE_MIN)    (or max_d(|iq_rot|) / 448.0 for FP8)
    code_q  = clamp(round_c8_symmetric(iq_rot, scale_q), -127, 127)
    w_head  = 1 / sqrt(128) for h < H_iq else 0
    ```

  - Indexer `K` 4:1 group mean-pooling across current chunk and historical `compressor_state_cache`, RMSNorm, MRoPE, and paged cache write:

    ```text
    k_pool  = bf16(sum_{tap=0..3} raw_k[first + tap] / 4)
    k_norm  = bf16(k_pool * rsqrt(mean(k_pool^2) + index_k_eps) * (index_k_weight + 1.0))
    k_rot   = partial_neox_mrope_bf16(k_norm, cos(pos[first]), sin(pos[first]))
    ```

- **Algorithm flow**:
  1. `_qsa_qli_query_kernel` tiles `num_live_tokens` by `BM_IQ = 4` across persistent AIV programs, gathering MRoPE `(cos, sin)` once per 4-token tile, normalizing/rotating/quantizing all active query heads, and padding `INT8` codes, `FP16` scales, and `FP16` score weights when `index_num_q_heads < PADDED_HEADS`.
  2. `_qsa_idx_k_compress_kernel` dispatches `BG_K = 8` vectorized 8-group tiles on prefill (`num_work >= 32` and `num_work >= 2 * num_requests`) for interior request groups (`work_in_request >= 1`) and `BG_K = 1` per-request parallel work items on decode or boundary groups (`work_in_request == 0`), committing the retained `min(query_len, state_size)` raw keys and 3D MRoPE coordinates to `compressor_state_cache` / `rope_position_cache` on `work_in_request == 0` after `tl.debug_barrier()`.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products (`INT8` C8 `[P, 32, 1, 132]` packed compressed-key pages and `FP8_E4M3` separate-scale pages), supporting eager and `NPUGraph` execution as well as zero-copy strided slices (`stride(-1) == 1`) from merged `QKV + Indexer` projections. Unsupported configurations return `None` without mutating caller state and fall back to the decomposed Indexer path.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `index_qk` | Input | Projected Indexer `[Q, K]` rows `[rows, (index_num_q_heads + 1) * 128]` (contiguous or strided slice) | `bf16` | 2D (`stride(-1) == 1`) |
| `positions` | Input | Token position IDs (`[T]` 1D or `[1/3, T]` 3D MRoPE) | `int32` / `int64` | 1D / 2D (`stride(-1) == 1`) |
| `cos_sin` | Input | Precomputed NeoX rotary `[cos, sin]` cache `[max_pos, 64]` | `bf16` | 2D (`stride(-1) == 1`) |
| `index_q_weight`, `index_k_weight` | Input | Zero-centered Indexer Q/K RMSNorm weights `[128]` | `bf16` | Contiguous 1D |
| `compressor_state_cache` | Input/Output | Per-request raw-key ring buffer `[num_state_blks, state_size, 1, 128]` | `bf16` | Paged 4D (`stride(-1) == 1`) |
| `rope_position_cache` | Optional Input/Output | Per-request 3-axis MRoPE ring buffer `[num_state_blks, state_size, 1, 3]` | `int64` | Paged 4D (`stride(-1) == 1`) |
| `compressor_state_table` | Input | Request-to-ring-block mapping `[num_reqs, ...]` | `int32` / `int64` | 2D |
| `raw_slots`, `compressed_slots` | Input | Ring-cache and compressed-page slot mappings for live tokens `[num_live_tokens]` | `int32` / `int64` | Contiguous 1D |
| `query_start_loc` | Input | Cumulative request query offsets `[num_reqs + 1]` | `int32` / `int64` | Contiguous 1D |
| `logical_positions` | Input | Per-token logical sequence positions `[num_live_tokens]` | `int32` / `int64` | Contiguous 1D |
| `k_work_metadata` | Input | `(request_idx, work_in_request)` pairs `[num_k_work, 2]` | `int32` / `int64` | 2D |
| `compressed_cache` | Input/Output | Paged compressed-key cache (`[P, 32, 1, 132]` `int8` or `[P, page, 1, 128]` `fp8_e4m3fn`) with dense intra-page rows (`stride(1) == width`, `stride(-1) == 1`) | `int8` / `fp8_e4m3fn` | Paged 4D (`stride(1) == width`, `stride(-1) == 1`) |
| `num_live_tokens` | Attribute | Active token count (`0 < num_live_tokens <= index_qk.shape[0]`) | `int` | Scalar |
| `index_num_q_heads`, `index_head_size` | Attribute | Local Indexer query heads (`1..64`) and head width (`128`) | `int` | Scalar |
| `index_q_eps`, `index_k_eps` | Attribute | Indexer Q and K RMSNorm epsilons | `float` | Scalar |
| `rope_dim`, `compress_ratio` | Attribute | Rotary width (`64`) and group compression ratio (`4`) | `int` | Scalar |
| `fuse_qli_query` | Attribute | Launch `_qsa_qli_query_kernel` and emit `qli_out` (`False` when `skip_topk` reuses selection) | `bool` | Scalar |
| `fp8_scale_cache` | Optional Input/Output | Separate FP32 scale cache `[P, page, 1]` enabling FP8 E4M3 mode when provided | `fp32` | Paged 3D |
| `(ok, qli_out)` | Output | `(True, (qli_codes, qli_scales, qli_weights))` on success, or `None` on fallback | `bool`, `int8`/`fp8`, `fp16`/`fp32` | Contiguous ND |

## Constraints

- Requires `index_head_size == 128`, `rope_dim == 64`, `compress_ratio == 4`, `0 < index_num_q_heads <= 64`, `compressor_state_cache.shape[1] >= 3`, non-empty `k_work_metadata`, and dense intra-page compressed rows (`compressed_cache.stride(1) == comp_w`, i.e., `132` for INT8 C8 and `128` for FP8 E4M3, as guaranteed by `create_cache_component_views` and packed `indexer_cache_views`); padded intra-page token strides (such as `[P, 32, 1, 160][..., :128]`) return `None` at the boundary without mutating padding and fall back to `try_qsa_compress_groups_norm_rope_store`.
- Cross-core WAR safety on `compressor_state_cache` / `rope_position_cache`: within any request chunk `[chunk_start, chunk_end]`, only `work_in_request == 0` can satisfy `first < chunk_start` and read historical ring entries, and only `work_in_request == 0` commits the retained tail `min(query_len, state_size)` entries after `tl.debug_barrier()`.
- All dynamic token/work/request counts, pool capacities, and tensor strides are marked `do_not_specialize=(...)`, bounding steady-state compilations to `1` for `_qsa_qli_query_kernel` and `<= 2` (`BG_K in {1, 8}`) for `_qsa_idx_k_compress_kernel`.
- Upstream override registration: N/A (Ascend QSA Indexer model-layer operator).

## Origin and Differences

- **Origin**: Developed for Ascend INT8 C8 and FP8 QSA Indexer as the quantized counterpart to upstream `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py`, unifying `triton_qsa_rmsnorm_mrope`, `prepare_qli_query`, `qsa_compress_groups_with_ratio`, `store_qsa_c8_rows`, and `qsa_store_key_position_rows`.
- **Differences**:
  - NPU adaptation for performance: fits both kernels within `< 48 KB` UB for automatic `bishengir` hardware double-buffering, vectorizes interior prefill groups at `BG_K = 8`, and switches to `BG_K = 1` per-request parallel dispatch on decode;
  - Modified for `vllm-ascend` quantized Indexer formats: emits CANN `QuantLightningIndexerV2` head-padded INT8/FP8 queries and `[P, 32, 1, 132]` packed INT8 C8 (or separate-scale FP8) compressed-key pages directly.

## Test Cases

`qli_codes`, `qli_scales`, `qli_weights`, `compressor_state_cache`, and `rope_position_cache` match the unfused 4-kernel reference chain bit-for-bit (`torch.equal`), and `compressed_cache` matches within `rtol=1e-6, atol=1e-7` on FP16 scales and `<= 1` INT8 code step across `2` and `4` index query heads, small/decode and tiled (`T > 256`) batches, and contiguous vs zero-copy sliced projections.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_c8.py
```
