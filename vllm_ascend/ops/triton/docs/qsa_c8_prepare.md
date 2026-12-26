# qsa_c8_prepare

## Description

- **Function**: Fuses all Qwen4Exp INT8 C8 pre-`QuantLightningIndexerV2` and main QKV/cache preparation work into one persistent AIV launch (`qsa_c8_prepare`), replacing five kernels (`split_qkv_rmsnorm_mrope_kernel`, `_compress_qsa_groups_norm_mrope_store_segments_kernel`, `_store_qsa_key_position_rows_kernel`, `_quantize_qli_query_blocked`, `_store_c8_kv_rows`) on Union prefill and six kernels (also adding inline main INT8 C8 query quantization and skipping BF16 Q/KV writes) on non-Union INT8 GBSA / decode.
- **Formula**:
    - Main Q/K RMSNorm + partial NeoX MRoPE (`D = 256`, `D_rope = 64`): `y = (x / sqrt(mean(x^2) + eps)) * (1 + w)`, rotating the leading 64 dims with interleaved `[11, 11, 10]` T/H/W `(cos, sin)`.
    - Inline INT8 C8 Main Q / Main K / QLI Q / Compressed Indexer K dynamic quantization: `scale = max(max(|x|) / 127, eps_fp32)`, `code = clamp(round_c8_symmetric(x, scale), -127, 127)`.
    - Inline INT8 C8 Main V static quantization: `v_code = clamp(nearbyint(v / v_scale), -128, 127)`.
    - Indexer K ratio-4 group pooling: `k_pool = bf16(sum_{t=0..3} k_{first+t} / 4)`, followed by shared RMSNorm + interleaved MRoPE (`D_idx = 128`, `D_rope = 64`) and INT8 + FP16 scale page store (`[P, L, 1, 132]`).
- **Algorithm flow** (processed row by row and per `k_work_metadata` item across `<= num_vectorcore` persistent AIV programs):
  1. Partition `total_rows` evenly across `block_dim <= num_vectorcore` AIV cores. For each assigned token, split `[Q | Gate | K | V]` (and merged or separate `[IdxQ | IdxK]`), write `gate_output` in place, apply Main Q/K RMSNorm + partial MRoPE, quantize and store NHD/HND Main INT8 C8 KV pages inline (`FUSE_MAIN_C8_KV_STORE=True`), and either write BF16 `(q, kv)` (`WRITE_BF16_QKV=True`, Union prefill) or quantize INT8 C8 Main Q inline (`FUSE_MAIN_C8_QUERY=True`, non-Union INT8 GBSA / decode). When `FUSE_QLI_QUERY=True`, normalize, rotate, quantize, and head-pad Indexer Q (`{4, 8, 16, 32, 64}`) with `1 / sqrt(128)` FP16 weights in the same pass.
  2. Traverse `k_work_metadata` (`[num_k_work, 2] = (request_id, work_in_request)`) strided by `num_programs`. Each valid `(request_id, work_in_request)` pools its 4 raw Indexer K tokens (reading historical entries across `chunk_start` from `compressor_state_cache` / `rope_position_cache` only when `work_in_request == 0`) and invokes the shared `_norm_mrope_store_compressed_k` helper to write the `[P, L, 1, 132]` INT8 page.
  3. On `work_in_request == 0` only, execute `tl.debug_barrier()` after all historical ring reads retire on that core, then commit the request's retained suffix `min(query_len, state_size)` raw keys and MRoPE positions into `compressor_state_cache` and `rope_position_cache`.
- **Supported modes**: Atlas A2 and Atlas A3 Products (ModelSlim INT8 C8 QSA + dynamic INT8 `QuantLightningIndexerV2`, eager and graph-capture decode).

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `projection`, `index_projection` | Input | Merged `[T_pad, 2Q + 2KV + IdxQ + IdxK]` or separate `[T_pad, 2Q + 2KV]` + `[T_pad, IdxQ + IdxK]` projections | `bf16` | Contiguous 2D |
| `positions`, `cos_sin` | Input | 1D/2D MRoPE positions (`[T_pad]` or `[3, T_pad]`) and rotary table `[R, 64]` | `int32` / `int64`, `bf16` | Strided 1D/2D |
| `q_weight`, `k_weight`, `index_q_weight`, `index_k_weight` | Input | Zero-centered RMSNorm weights (`256`, `256`, `128`, `128`) | `bf16` | Contiguous 1D |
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
- Unsupported configurations (`pcp_context`, `qsa_dcp_batches`, `hisparse`, `q_rot`, non-contiguous projections) return `None` from `try_qsa_c8_prepare(...)` and execute the existing decomposed QSA preparation path without state mutation.
- Cross-core WAR safety on `compressor_state_cache` / `rope_position_cache`: within any request chunk `[chunk_start, chunk_end]`, only `work_in_request == 0` can satisfy `first < chunk_start` and read historical ring entries, and only that same work item commits the retained tail `min(query_len, state_size)` entries after `tl.debug_barrier()`.
- Upstream override registration: N/A (Ascend Qwen4Exp INT8 C8 QSA preparation helper; supports eager and graph-capture decode).

## Origin and Differences

- **Origin**: Ascend INT8 C8 counterpart to upstream `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py` (`_qsa_prepare_kernel`), unifying `split_qkv_rmsnorm_mrope_kernel`, `_compress_qsa_groups_norm_mrope_store_segments_kernel`, `_store_qsa_key_position_rows_kernel`, `_quantize_qli_query_blocked`, `store_qsa_c8_kv_rows`, and `quantize_qsa_query`.
- **Differences**:
    - NPU adaptation for performance: uses persistent `<= num_vectorcore` AIV cores and shares `_norm_mrope_store_compressed_k` with `qsa_compressed_cache.py` to avoid intermediate HBM round-trips and duplicated kernel math;
    - Modified for vllm-ascend INT8 C8 formats: adds inline dynamic INT8 C8 Main Q/K + static INT8 V quantization (`BLNHC`/`BLHNC`), head-padded INT8 QLIv2 query quantization, and `do_not_specialize` runtime batch/stride controls (at most 2 steady-state variants per layer geometry: Union prefill and non-Union INT8 GBSA / decode).

## Test Cases

Single-operator accuracy compares every output buffer (`gate_output`, `compressed_cache`, `compressor_state_cache`, `rope_position_cache`, `qli_out`, BF16 `(q, kv)` or inline INT8 C8 `(q_codes, q_scales)`, and `LBNHC`/`LBHNC` paged INT8 K/V codes) bit-for-bit (`torch.equal`, `rtol=0, atol=0`), with 1-ULP FP32 tolerance (`rtol=1e-6, atol=1e-7`) on multi-KV-head dynamic `k_scales`, against the unfused reference chain across Qwen4Exp and Qwen3.8-Flash-Next head configurations.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/qwen4_exp/test_qsa_dualstream.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_c8.py
```
