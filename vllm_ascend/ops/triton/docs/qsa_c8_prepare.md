# qsa_c8_prepare

## Description

- **Function**: Fuses Qwen4Exp / Qwen3.8-Flash-Next INT8 C8 pre-`QuantLightningIndexerV2` and main QKV/Gate/KV-cache preparation on the caller stream (`try_qsa_c8_prepare`), replacing five separate operators (`split_qkv_rmsnorm_mrope_kernel`, `_compress_qsa_groups_with_ratio_kernel`, `_store_qsa_key_position_rows_kernel`, `_quantize_and_pad_qli_query`, and `store_qsa_c8_kv_rows`) on prefill and six operators (also fusing main INT8 C8 query quantization `quantize_qsa_query` while skipping temporary BF16 Q/KV writes) on decode.
- **Single-operator modules**:
    - [qsa_c8_prepare.py](../qwen4_exp/qsa_c8_prepare.py): Public entry point `try_qsa_c8_prepare(...)`, input validator, and single-launch small-batch/decode kernel `_qsa_c8_prepare_small_kernel` (`T <= 256` or `fuse_main_c8_query=True`).
    - [qsa_c8_main_q_gate.py](../qwen4_exp/qsa_c8_main_q_gate.py): `_qsa_main_q_gate_kernel` (`<= 8` heads = `8 KB` 1D row bursts, `<= 24 KB` UB) for main Q RMSNorm+MRoPE, zero-cast BF16 `gate_output` split, and shared `[11, 11, 10]` MRoPE device helpers.
    - [qsa_c8_main_kv.py](../qwen4_exp/qsa_c8_main_kv.py): `_qsa_main_kv_c8_kernel` (`BM_KV = 8`, `<= 48 KB` UB) for vectorized main K/V RMSNorm+MRoPE and 32B-cacheline-aligned INT8 C8 KV + FP32 `key_scales` page writes.
    - [qsa_c8_qli_query.py](../qwen4_exp/qsa_c8_qli_query.py): `_qsa_qli_query_kernel` (`BM_IQ = 4`, `<= 48 KB` UB) for unified masked QLIv2 query RMSNorm+MRoPE, INT8 quantization, and `{4, 8, 16, 32, 64}` head padding.
    - [qsa_c8_idx_k_compress.py](../qwen4_exp/qsa_c8_idx_k_compress.py): `_qsa_idx_k_compress_kernel` (`BG_K = 8`, `<= 32 KB` UB) for vectorized Indexer K 4:1 group pooling, INT8 + FP16 scale page writes (`[P, L, 1, 132]`), and `work_in_request == 0` `tl.debug_barrier()`-guarded ring-tail state commits (`compressor_state_cache` and `rope_position_cache`).
- **Formula**:
    - Main Q/K RMSNorm + partial NeoX MRoPE (`D = 256`, `D_rope = 64`): `y = (x / sqrt(mean(x^2) + eps)) * (1 + w)`, rotating the leading 64 dims with interleaved `[11, 11, 10]` T/H/W `(cos, sin)`.
    - Dynamic INT8 C8 Main Q / Main K / QLI Q / Compressed Indexer K quantization: `scale = max(max(|x|) / 127, eps_fp32)`, `code = clamp(round_c8_symmetric(x, scale), -127, 127)`.
    - Static INT8 C8 Main V quantization: `v_code = clamp(nearbyint(v / v_scale), -128, 127)`.
    - Indexer K ratio-4 group pooling: `k_pool = bf16(sum_{t=0..3} k_{first+t} / 4)`, followed by RMSNorm + interleaved MRoPE (`D_idx = 128`, `D_rope = 64`) and INT8 + FP16 scale page store.
- **Supported modes**: Atlas A2 and Atlas A3 Products (ModelSlim INT8 C8 QSA + dynamic INT8 `QuantLightningIndexerV2`, eager and graph-capture decode).

## Parameters

> [!NOTE]
> All parameters are required unless marked Optional.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `projection` | Input | Merged `[T_pad, 2*Q + 2*KV + IdxQ + IdxK]` or main `[T_pad, 2*Q + 2*KV]` QKV+Gate projection | `bf16` | Contiguous 2D |
| `index_projection` | Optional Input | Separate `[T_pad, IdxQ + IdxK]` projection when `fuse_indexer_projection=False` | `bf16` | Contiguous 2D |
| `positions` | Input | 1D `[T_pad]` or 3-axis `[3, T_pad]` MRoPE token positions | `int32` / `int64` | Stride-1 last dim |
| `cos_sin` | Input | Rotary embedding `[cos, sin]` cache `[R, 64]` | `bf16` | Stride-1 last dim |
| `q_weight`, `k_weight`, `index_q_weight`, `index_k_weight` | Input | Zero-centered RMSNorm weights (`[256]` and `[128]`) | `bf16` | Contiguous 1D |
| `gate_output` | In-place Output | Attention output gate `[T_pad, Q]` | `bf16` | Contiguous 2D |
| `compressor_state_cache`, `rope_position_cache` | In-place Read/Write | Raw-K ring buffer `[B, S, 1, 128]` and optional MRoPE position ring `[B, S, 1, 3]` | `bf16`, `int64` | Paged 4D |
| `compressor_state_table`, `raw_slots`, `query_start_loc`, `logical_positions`, `compressed_slots` | Input | Request state-ring table and per-token Indexer slot/position metadata | `int32` / `int64` | 1D/2D |
| `k_work_metadata` | Input | Precomputed `(request_id, work_in_request)` pairs `[W, 2]` from `QSAIndexerMetadataBuilder` | `int32` / `int64` | 2D |
| `compressed_cache` | In-place Output | Paged INT8 compressed Indexer key + FP16 scale packet `[P, L, 1, 132]` | `int8` | Paged 4D |
| `main_key_cache`, `main_value_cache`, `main_key_scale_cache`, `main_v_scale`, `main_slot_mapping` | Optional Input / In-place Output | Paged INT8 C8 main K/V caches (`BLNHC` or `BLHNC`), FP32 K scales, static FP32 V scale, and main slot mapping | `int8`, `fp32`, `int32` / `int64` | Paged 3D/4D, 1D |
| `write_bf16_qkv`, `fuse_qli_query`, `fuse_main_c8_query` | Attributes | Toggle BF16 `(q, kv)` output, inline QLI query quantization, and inline Main C8 query quantization | `bool` | Scalars |
| `q_output`, `kv_output`, `c8_query_out`, `qli_out` | Outputs | Optional BF16 `(q, kv)`, Main INT8 `(q_codes, q_scales)`, and QLIv2 `(q_codes, q_scales, weights)` | `bf16`, `int8`, `fp32`, `fp16` | Contiguous ND |

## JIT specialization and compilation counts

Dynamic token counts (`total_rows`, `num_live_tokens`, `num_store_rows`, `num_k_work`, `num_requests`), pool capacities (`main_capacity`, `num_compressor_state_blocks`, `compressed_num_slots`), rotary table capacity/stride (`rotary_cache_rows`, `rotary_cache_stride`), and outer cache/position strides (`position_stride_axis`, `stride_kc_*`, `stride_vc_*`, `stride_ks_*`, `stride_compressor_state_*`, `stride_rope_*`, `compressed_stride_*`) are all annotated with `do_not_specialize=(...)`. Only static model/TP geometry and mode flags remain `tl.constexpr`:

| Kernel | `tl.constexpr` specialization axes | Expected steady-state variants per model TP rank |
| --- | --- | --- |
| `_qsa_main_q_gate_kernel` | `NUM_Q_HEADS`, `Q_CHUNK_HEADS`, `INPUT_ROW_SIZE`, `MAIN_EPS`, `SINGLE_POS_AXIS`, `WRITE_BF16_QKV` | `1` (prefill `T > 256` only) |
| `_qsa_main_kv_c8_kernel` | `NUM_Q_HEADS`, `NUM_KV_HEADS`, `INPUT_ROW_SIZE`, `MAIN_EPS`, `SINGLE_POS_AXIS`, `MAIN_PAGE_SIZE`, `KS_CONTIG_TOKEN`, `WRITE_BF16_QKV`, `FUSE_MAIN_C8_KV_STORE`, `BM_KV` | `1` (prefill `T > 256` only) |
| `_qsa_qli_query_kernel` | `NUM_INDEX_Q_HEADS`, `PADDED_INDEX_Q_HEADS`, `INDEX_EPS`, `SINGLE_POS_AXIS`, `BM_IQ` | `1` (prefill `T > 256` only) |
| `_qsa_idx_k_compress_kernel` | `INDEX_K_EPS`, `COMPRESSOR_STATE_SIZE`, `LOAD_ROPE_POSITIONS`, `SINGLE_POS_AXIS`, `COMPRESSED_PAGE_SIZE`, `BG_K` (`1` vs `8`) | `<= 2` (`BG_K=8` for normal chunks `W >= 32`, `BG_K=1` only if `W < 32`) |
| `_qsa_c8_prepare_small_kernel` | Static head/page/eps geometry, `SINGLE_POS_AXIS`, `WRITE_BF16_QKV`, `FUSE_QLI_QUERY`, `FUSE_MAIN_C8_QUERY`, `FUSE_MAIN_C8_KV_STORE` | `<= 2` (`1` decode variant + `1` small-prefill `T <= 256` variant) |

## Constraints

- Requires `head_size == 256`, `index_head_size == 128`, `rope_dim == 64`, `compress_ratio == 4`, positive local head counts (`0 < index_num_q_heads <= 64`, including non-power-of-two `num_q_heads` such as `12` on Qwen3.8-Flash-Next), and non-empty `k_work_metadata`.
- Unsupported configurations (`pcp_context`, `qsa_dcp_batches`, `hisparse`, `q_rot`, `select_rows`, non-contiguous projections) return `None` from `try_qsa_c8_prepare(...)` and fall back to the decomposed QSA preparation path without mutating caller state.
- Cross-core WAR safety on `compressor_state_cache` / `rope_position_cache`: within any request chunk `[chunk_start, chunk_end]`, only `work_in_request == 0` can satisfy `first < chunk_start` and read historical ring entries, and only `work_in_request == 0` commits the retained tail `min(query_len, state_size)` entries after `tl.debug_barrier()`.
- Upstream override registration: N/A (Ascend ModelSlim INT8 C8 QSA model-layer operator).

## Origin and Differences

- **Origin**: Developed for Ascend INT8 C8 QSA as the counterpart to upstream `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py`, unifying `split_qkv_rmsnorm_mrope_kernel`, `_compress_qsa_groups_with_ratio_kernel`, `_store_qsa_key_position_rows_kernel`, `_quantize_and_pad_qli_query`, `store_qsa_c8_kv_rows`, and `quantize_qsa_query`.
- **Differences**:
    - NPU adaptation for performance: keeps every prefill (`T > 256`) kernel under `< 64 KB` UB so `bishengir` activates automatic hardware double-buffering (`70%` MBU on main `Q + Gate`, 32B-cacheline-aligned `key_scales` bursts on `BM = 8` C8 KV writes), while keeping a single-launch kernel for decode (`T <= 256`);
    - Modified for `vllm-ascend` INT8 C8 formats: reuses `c8_utils.round_c8_symmetric` for unbiased symmetric INT8 quantization across `BLNHC` and `BLHNC` KV layouts without modifying Union BF16 adapter layers.

## Test Cases

BF16 outputs (`q_output`, `kv_output`, `gate_output`) and `compressor_state_cache` / `compressed_cache` / `main_value_cache` match the unfused 6-kernel reference chain bit-for-bit (`torch.equal`), and dynamic INT8 codes (`main_q_codes`, `qli_q_codes`, `main_key_cache`) match CPU FP32 `round(x / scale).clamp(-127, 127)` (`0-ULP` against the stored device scale, `<= 1` INT8 code step against scalar-unit 1D `amax / 127` scale reduction).

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/qwen4_exp/test_qsa_dualstream.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_c8.py
```
