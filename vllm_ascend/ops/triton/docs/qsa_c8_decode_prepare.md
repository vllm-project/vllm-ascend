# qsa_c8_decode_prepare

## Description

- **Function**: Fuses the four INT8 C8 Decode QSA preparation kernels (`_qsa_main_q_gate_kernel`, `_qsa_main_kv_c8_kernel`, `_qsa_qli_query_kernel`, and `_qsa_idx_k_compress_kernel`) into a single UB-double-buffered Triton vector kernel (`_qsa_c8_decode_prepare_kernel`) for small-batch / Decode steps (`0 < num_live_tokens <= 256`, `plan is None`), eliminating three kernel launches and redundant MRoPE `(cos, sin)` / position loads per layer.
- **Algorithm flow**:
  1. Launches `min(vector_cores, total_rows)` persistent programs where each program processes one token per iteration.
  2. For padded ACLGraph rows (`tok >= num_live_tokens`), extracts and stores BF16 `gate_output` only.
  3. For live rows (`tok < num_live_tokens`), resolves MRoPE `(cos, sin)` once and reuses it across:
     - Main Q RMSNorm + partial NeoX MRoPE + symmetric INT8 C8 quantization + BF16 Gate split;
     - Main K RMSNorm + partial NeoX MRoPE + INT8 C8 paged K/V cache writes (`LBNHC` and `LBHNC`);
     - Optional Indexer `QLIv2` query RMSNorm + MRoPE + INT8 quantization + head padding (`FUSE_QLI_QUERY = True`);
     - Indexer K 4:1 group compression, planar INT8 C8 compressed page writes, and WAR-safe ring-tail state commit on each request's unique commit row `min(first_erow, qe - 1)` after `tl.debug_barrier()`, directly via `token_to_req` and `query_start_loc` (no `k_work_metadata` required).
- **Supported modes**: Atlas A2 and Atlas A3 (`INT8` C8 main KV pages + planar `[P, 32, 1, 132]` `INT8` compressed indexer pages), supporting eager and `NPUGraph` execution.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `projection` | Input | Packed main `[Q+Gate, K, V]` (or fused QKV+Indexer) projection `[total_rows, ...]` | `bf16` | 2D (`stride(-1) == 1`) |
| `index_qk` | Input | Projected Indexer `[Q, K]` rows `[rows, (index_num_q_heads + 1) * 128]` | `bf16` | 2D (`stride(-1) == 1`) |
| `positions`, `cos_sin` | Input | Token position IDs (`[T]` or `[1/3, T]`) and NeoX rotary `[cos, sin]` cache `[max_pos, 64]` | `int32`/`int64`, `bf16` | 1D/2D, 2D |
| `q_weight`, `k_weight`, `index_q_weight`, `index_k_weight` | Input | Zero-centered RMSNorm weights (`[256]` main, `[128]` indexer) | `bf16` | 1D |
| `gate_output` | Output | Extracted BF16 gate `[total_rows, num_q_heads * 256]` | `bf16` | 2D |
| `main_key_cache`, `main_value_cache`, `main_key_scale_cache`, `main_v_scale`, `main_slot_mapping` | Input/Output | Main INT8 C8 paged KV cache (`LBNHC` / `LBHNC`), K/V scales, and slot mapping | `int8`, `fp32`, `int64` | Paged 4D / 3D / 2D / 1D |
| `compressor_state_cache`, `rope_position_cache`, `compressor_state_table`, `raw_slots` | Input/Output | Per-request Indexer raw-key and optional 3D MRoPE ring buffers and mappings | `bf16`, `int64`, `int32` | Paged 4D / 2D / 1D |
| `query_start_loc`, `logical_positions`, `compressed_slots`, `token_to_req`, `compressed_cache` | Input/Output | Request boundaries, token positions, compressed page slots, token owners, and planar INT8 C8 compressed cache | `int32`/`int64`, `int8` | 1D / Paged 4D |
| `c8_q_out`, `qli_out` | Output | `(q_codes, q_scales)` and optional `(qli_codes, qli_scales, qli_weights)` | `int8`, `fp32`/`fp16` | Contiguous ND |

## Constraints

- Requires `head_size == 256`, `index_head_size == 128`, `rope_dim == 64`, and `compress_ratio == 4`; contract violations raise `ValueError`.
- Reuses device helpers from `qsa_c8_main_q_gate.py`, `qsa_c8_main_kv.py`, `prepare_qli_query.py`, and `qsa_c8_idx_k_compress.py` for bit-exact parity.
- All dynamic dimensions, capacities, and strides are marked `do_not_specialize=(...)`.
- Upstream override registration: N/A (Ascend QSA Decode model-layer operator).

## Origin and Differences

- **Origin**: Fuses `qsa_c8_main_prepare` (`_qsa_main_q_gate_kernel`, `_qsa_main_kv_c8_kernel`) and `qsa_indexer_prepare` (`_qsa_qli_query_kernel`, `_qsa_idx_k_compress_kernel`) for Decode steps.
- **Differences**: Executes all four stages in a single kernel launch per Decode layer with shared MRoPE `(cos, sin)` lookup and direct `token_to_req` indexing.

## Test Cases

Verified against the four-kernel chain across single-token Decode (`bs=16, qlen=1`), MTP Decode (`bs=16, qlen=2`), ACLGraph padding (`total_rows > num_live_tokens`), and both `LBNHC` and `LBHNC` KV layouts.

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_qwen4_exp_c8.py -k decode_prepare
```
