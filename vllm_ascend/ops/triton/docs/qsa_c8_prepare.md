# qsa_c8_prepare

## Description

- **Function**: Fuses Qwen4Exp / Qwen3.8-Flash-Next INT8 C8 pre-`QuantLightningIndexerV2` and main QKV/Gate/KV-cache preparation on the caller stream (`try_qsa_c8_prepare`), replacing five separate operators (`split_qkv_rmsnorm_mrope_kernel`, `_compress_qsa_groups_with_ratio_kernel`, `_store_qsa_key_position_rows_kernel`, `_quantize_and_pad_qli_query`, and `store_qsa_c8_kv_rows`) on prefill and six operators (also fusing main INT8 C8 query quantization `quantize_qsa_query` while skipping temporary BF16 Q/KV writes) on decode.
- **Formula**:
    - Main Q/K RMSNorm + partial NeoX MRoPE (`D = 256`, `D_rope = 64`): `y = (x / sqrt(mean(x^2) + eps)) * (1 + w)`, rotating the leading 64 dims with interleaved `[11, 11, 10]` T/H/W `(cos, sin)`.
    - Dynamic INT8 C8 Main Q / Main K / QLI Q / Compressed Indexer K quantization: `scale = max(max(|x|) / 127, eps_fp32)`, `code = clamp(round_c8_symmetric(x, scale), -127, 127)`.
    - Static INT8 C8 Main V quantization: `v_code = clamp(nearbyint(v / v_scale), -128, 127)`.
    - Indexer K ratio-4 group pooling: `k_pool = bf16(sum_{t=0..3} k_{first+t} / 4)`, followed by RMSNorm + interleaved MRoPE (`D_idx = 128`, `D_rope = 64`) and INT8 + FP16 scale page store (`[P, L, 1, 132]`).
- **Algorithm flow** (processed across `<= num_vectorcore` AIV programs):
  1. **Decode and small batches (`T <= 256` or `fuse_main_c8_query=True`)**: Execute `_qsa_c8_prepare_small_kernel` in a single launch to avoid multi-kernel launch overhead during decode and graph capture.
  2. **Large prefill chunks (`T > 256`)**: Dispatch UB-fitted (`< 64 KB` per stage so hardware multi-buffering stays active) stages on the same stream:
     - `_qsa_main_q_gate_kernel`: 8 KB 1D row bursts for main Q RMSNorm+MRoPE and zero-cast BF16 `gate_output` split;
     - `_qsa_main_kv_c8_kernel`: `BM = 8` vectorized main K/V RMSNorm+MRoPE and 32B-cacheline-aligned INT8 C8 KV + FP32 `key_scales` page writes;
     - `_qsa_qli_query_kernel`: `BM = 4` unified masked QLIv2 query RMSNorm+MRoPE+INT8 quantization with 32B-aligned FP16 scales/weights;
     - `_qsa_idx_k_compress_kernel`: `BG = 8` vectorized Indexer K 4:1 group pooling, INT8 page store, and `work_in_request == 0` `tl.debug_barrier()`-guarded ring-tail state commit (`compressor_state_cache` and `rope_position_cache`).
- **Supported modes**: Atlas A2 and Atlas A3 Products (ModelSlim INT8 C8 QSA + dynamic INT8 `QuantLightningIndexerV2`, eager and graph-capture decode).

## Parameters

> [!NOTE]
> All parameters are required unless marked Optional.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `projection` | Input | Merged `[T_pad, 2*Q + 2*KV + IdxQ + IdxK]` or main `[T_pad, 2*Q + 2*KV]` QKV+Gate projection | `bf16` | Contiguous 2D |
| `index_projection` | Optional Input | Separate `[T_pad, IdxQ + IdxK]` projection when `fuse_indexer_projection=False` | `bf16` | Contiguous 2D |
| `positions` | Input | 1D `[T_pad]` or 3-axis `[3, T_pad]` MRoPE token positions | `int32` / `int64` | Stride-1 last dim |
| `cos_sin` | Input | Rotary embedding `[cos, sin]` cache `[R, 64]` | `bf16` | Contiguous rows |
| `q_weight`, `k_weight`, `index_q_weight`, `index_k_weight` | Input | Zero-centered RMSNorm weights (`[256]` and `[128]`) | `bf16` | Contiguous 1D |
| `gate_output` | In-place Output | Attention output gate `[T_pad, Q]` | `bf16` | Contiguous 2D |
| `compressor_state_cache`, `rope_position_cache` | In-place Read/Write | Raw-K ring buffer `[B, S, 1, 128]` and optional MRoPE position ring `[B, S, 1, 3]` | `bf16`, `int64` | Paged 4D |
| `compressor_state_table`, `raw_slots`, `query_start_loc`, `logical_positions`, `compressed_slots` | Input | Request state-ring table and per-token Indexer slot/position metadata | `int32` / `int64` | 1D/2D |
| `k_work_metadata` | Input | Precomputed `(request_id, work_in_request)` pairs `[W, 2]` from `QSAIndexerMetadataBuilder` | `int32` / `int64` | 2D |
| `compressed_cache` | In-place Output | Paged INT8 compressed Indexer key + FP16 scale packet `[P, L, 1, 132]` | `int8` | Paged 4D |
| `main_key_cache`, `main_value_cache`, `main_key_scale_cache`, `main_v_scale`, `main_slot_mapping` | Optional Input / In-place Output | Paged INT8 C8 main K/V caches (`BLNHC` or `BLHNC`), FP32 K scales, static FP32 V scale, and main slot mapping | `int8`, `fp32`, `int32` / `int64` | Paged 3D/4D, 1D |
| `write_bf16_qkv`, `fuse_qli_query`, `fuse_main_c8_query` | Attributes | Toggle BF16 `(q, kv)` output, inline QLI query quantization, and inline Main C8 query quantization | `bool` | Scalars |
| `q_output`, `kv_output`, `c8_query_out`, `qli_out` | Outputs | Optional BF16 `(q, kv)`, Main INT8 `(q_codes, q_scales)`, and QLIv2 `(q_codes, q_scales, weights)` | `bf16`, `int8`, `fp32`, `fp16` | Contiguous ND |

## Constraints

- Requires `head_size == 256`, `index_head_size == 128`, `rope_dim == 64`, `compress_ratio == 4`, positive local head counts (`0 < index_num_q_heads <= 64`, including non-power-of-two `num_q_heads` such as `12` on Qwen3.8-Flash-Next), and non-empty `k_work_metadata`.
- Unsupported configurations (`pcp_context`, `qsa_dcp_batches`, `hisparse`, `q_rot`, `select_rows`, non-contiguous projections) return `None` from `try_qsa_c8_prepare(...)` and fall back to the decomposed QSA preparation path without mutating caller state.
- Cross-core WAR safety on `compressor_state_cache` / `rope_position_cache`: within any request chunk `[chunk_start, chunk_end]`, only `work_in_request == 0` can satisfy `first < chunk_start` and read historical ring entries, and only `work_in_request == 0` commits the retained tail `min(query_len, state_size)` entries after `tl.debug_barrier()`.

## Origin and Differences

- **Origin**: Developed for Ascend INT8 C8 QSA as the counterpart to upstream `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py`, unifying `split_qkv_rmsnorm_mrope_kernel`, `_compress_qsa_groups_with_ratio_kernel`, `_store_qsa_key_position_rows_kernel`, `_quantize_and_pad_qli_query`, `store_qsa_c8_kv_rows`, and `quantize_qsa_query`.
- **Differences**:
    - NPU adaptation for performance: decouples 8 KB 1D main `Q + Gate` bursts (`70%` MBU) from `BM = 8` 32B-cacheline-aligned INT8 C8 KV page writes on prefill (`T > 256`) so every stage stays within `< 64 KB` UB for automatic hardware double-buffering, while keeping a single-launch kernel for decode (`T <= 256`);
    - Modified for `vllm-ascend` INT8 C8 formats: reuses `c8_utils.round_c8_symmetric` for unbiased symmetric INT8 quantization across `BLNHC` and `BLHNC` KV layouts without modifying Union BF16 adapter layers.

## Test Cases

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/qwen4_exp/test_qsa_dualstream.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_c8.py
```
