# qsa_c8_prepare

## Description

- **Function**: Fuses all Qwen4Exp INT8 C8 pre-`QuantLightningIndexerV2` and main QKV/cache preparation work into one persistent 48-AIV-core launch (`qsa_c8_prepare`), reaching single-kernel pre-indexer parity with upstream `_qsa_prepare_kernel`:
  1. Main Q/K RMSNorm + partial NeoX MRoPE + output gate split (`gate_output` written in place).
  2. Optional inline Main INT8 C8 Query dynamic quantization (`FUSE_MAIN_C8_QUERY=True`) and inline Main NHD/HND INT8 C8 KV cache quantization/writes (`FUSE_MAIN_C8_KV_STORE=True`) for decode (`T <= 256`), or BF16 `q, kv` output (`WRITE_BF16_QKV=True`) for Union prefill.
  3. Optional inline Indexer Q RMSNorm + MRoPE + `QuantLightningIndexerV2` INT8 dynamic quantization, head padding (`4/8/16/32/64`), and `1/sqrt(D)` weight initialization (`FUSE_QLI_QUERY=True`).
  4. `k_work_metadata`-driven Indexer K 4-token group pooling + RMSNorm + MRoPE + INT8 C8 compressed cache/scale write, paired with same-core (`work_in_request == 0` after `tl.debug_barrier()`) commit of each request's retained raw-K + MRoPE position ring-buffer suffix (`min(query_len, state_size)` rows).
- **Supported modes**: Atlas A2 and Atlas A3 Products (INT8 C8 QSA + dynamic INT8 LightningIndexerV2).

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `projection`, `index_projection` | Input | Merged `[T_pad, 2Q + 2KV + IdxQ + IdxK]` or separate `[T_pad, 2Q + 2KV]` + `[T_pad, IdxQ + IdxK]` projections | `BF16` | Contiguous 2D |
| `positions`, `cos_sin` | Input | 1D/2D MRoPE positions (`[T_pad]` or `[3, T_pad]`) and rotary table `[R, 64]` | `INT32`/`INT64`, `BF16` | Strided 1D/2D |
| `q_weight`, `k_weight`, `index_q_weight`, `index_k_weight` | Input | Zero-centered Gemma RMSNorm weights (`256`, `256`, `128`, `128`) | `BF16` | Contiguous 1D |
| `gate_output` | In-place Output | Attention output gate `[T_pad, Q]` | `BF16` | Contiguous 2D |
| `compressor_state_cache`, `rope_position_cache` | In-place Read/Write | Raw-K ring buffer `[B, S, 1, 128]` and optional MRoPE position ring `[B, S, 1, 3]` | `BF16`, `INT64` | Paged 4D |
| `k_work_metadata` | Input | Precomputed `(request_id, work_in_request)` pairs `[W, 2]` from `QSAIndexerMetadataBuilder` | `INT32` | 2D |
| `compressed_cache` | In-place Output | Paged INT8 compressed Indexer key + FP16 scale packet `[P, L, 1, 132]` | `INT8` | Paged 4D |
| `main_key_cache`, `main_value_cache`, `main_key_scale_cache` | Optional In-place Output | Paged INT8 C8 main K/V caches and FP32 K scales (decode path) | `INT8`, `FP32` | Paged 3D/4D |
| `q_output`, `kv_output`, `c8_query_out`, `qli_out` | Return Outputs | Optional BF16 `(q, kv)`, decode INT8 `(q_codes, q_scales)`, and QLIv2 `(q_codes, q_scales, weights)` | `BF16`, `INT8`, `FP32`, `FP16` | Contiguous ND |

## Constraints

- Requires `head_size == 256`, `index_head_size == 128`, `rope_dim == 64`, `compress_ratio == 4`, power-of-two local head counts, and non-empty `k_work_metadata` (`pcp_context is None`, `dcp_batches is None`, `hisparse is None`, `q_rot is None`).
- Cross-core WAR safety on `compressor_state_cache` / `rope_position_cache`: only `work_in_request == 0` can cross `chunk_start` to read historical ring entries, and only that same work item writes the request's retained tail `min(query_len, state_size)` entries after `tl.debug_barrier()`.

## Origin and Differences

- **Origin**: Ascend INT8 C8 counterpart to upstream `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py` (`_qsa_prepare_kernel`), unifying `split_qkv_rmsnorm_mrope_kernel`, `_compress_qsa_groups_norm_mrope_store_segments_kernel`, `_store_qsa_key_position_rows_kernel`, `_quantize_qli_query_blocked`, `store_qsa_c8_kv_rows`, and `quantize_qsa_query`.
- **Differences**: Uses persistent `<= 48` AIV vector cores instead of 1-warp CUDA CTAs, adds inline dynamic INT8 C8 Main Q/K + static INT8 V quantization and QLIv2 head-padded INT8 query quantization, and preserves BF16 rounding boundaries for bit-exact parity.

## Test Cases

```bash
pytest -q tests/ut/models/qwen4_exp/test_qsa_dualstream.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_c8.py
```
