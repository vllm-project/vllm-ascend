# qsa_c8_main_prepare (`qsa_c8_main_q_gate` & `qsa_c8_main_kv`)

## Description

- **Function**: Fuses Qwen4Exp (`Qwen4-35B-A3B`) and `Qwen3.8-Flash-Next` INT8 C8 QSA main attention `Q` zero-centered RMSNorm + partial NeoX MRoPE, BF16 `Gate` split, inline symmetric INT8 C8 query quantization, and main `K`/`V` RMSNorm + MRoPE + paged INT8 C8 KV cache writes into two `< 48 KB` UB hardware-double-buffered Triton vector kernels (`_qsa_main_q_gate_kernel` and `_qsa_main_kv_c8_kernel`). Standalone `store_qsa_c8_kv_rows` delegates directly to `_qsa_main_kv_c8_kernel` with `APPLY_K_NORM_ROPE = False`, replacing the legacy `_store_c8_kv_rows` kernel.
- **Formula**:
    - Zero-centered RMSNorm (`w_eff = weight + 1.0`, `D = 256`) and partial interleaved `[11, 11, 10]` NeoX MRoPE (`ROPE_DIM = 64`):

    ```text
    x_norm = x * rsqrt(mean(x^2) + main_eps) * (weight + 1.0)
    x_rot[0:32]  = x_norm[0:32] * cos - x_norm[32:64] * sin
    x_rot[32:64] = x_norm[32:64] * cos + x_norm[0:32] * sin
    ```

    - Symmetric dynamic INT8 C8 quantization for main `Q` and main `K`, and static per-channel INT8 quantization for main `V`:

    ```text
    scale = max(max_d(|bf16(x_rot)|) / 127.0, INT8_C8_SCALE_MIN)
    code  = clamp(round_c8_symmetric(bf16(x_rot), scale), -127, 127)
    v_i8  = clamp(nearbyint(v / v_scale), -128, 127)
    ```

- **Algorithm flow** (processed across persistent AIV programs):
  1. `_qsa_main_q_gate_kernel` partitions `total_rows` across vector cores, splitting interleaved `[Q, Gate]` head chunks (`pick_q_chunk_heads`), writing BF16 `gate_output` in place, applying RMSNorm + MRoPE to `Q`, and emitting BF16 `q_out` and/or inline INT8 `(q_codes, q_scales)` for `num_live_tokens`.
  2. `_qsa_main_kv_c8_kernel` tiles rows by `BM_KV = 8` on prefill (`total_rows > 256`) and `BM_KV = 1` on decode (`total_rows <= 256`), supporting both fused `qkv_proj` (`APPLY_K_NORM_ROPE = True`) and standalone `store_qsa_c8_kv_rows` (`APPLY_K_NORM_ROPE = False`): same-page consecutive 8-slot tiles emit 2 KB INT8 `K`/`V` bursts and contiguous 32-byte (`8 x 4B`) FP32 `key_scales` bursts; cross-page, strided-slot, or tail tiles loop over individual rows with 1D contiguous DMA bursts.
- **Supported modes**: Atlas A2 / Atlas A3 (`INT8` C8 paged KV caches in `LBNHC` and `LBHNC` layouts, contiguous or strided projections, weights, gate views, and slot mappings) and 950PR&950DT Products (`MXFP8` Union prefill Q/K/V + Gate preparation with `FUSE_KV_STORE = False`), supporting both eager execution and `NPUGraph` (`FULL_DECODE_ONLY` ACLGraph) capture/replay. Contract violations raise `ValueError` deterministically without operator-level fallback branches.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `projection` | Input | Packed main QKV+Gate (+ optional merged Indexer QK) projection `[total_rows, width]` (`width >= 2 * (q_size + kv_size)`) | `bf16` | 2D (contiguous or row-strided) |
| `positions` | Input | Token position IDs (`[T]` 1D or `[1/3, T]` 3D MRoPE) | `int32` / `int64` | 1D / 2D |
| `cos_sin` | Input | Precomputed NeoX rotary `[cos, sin]` cache `[max_pos, 64]` | `bf16` | 2D |
| `q_weight`, `k_weight` | Input | Zero-centered main Q/K RMSNorm weight vectors `[256]` | `bf16` | 1D (contiguous or strided) |
| `gate_output` | Output (in-place) | Caller-allocated BF16 output gate buffer `[total_rows, num_q_heads * 256]` | `bf16` | ND (`stride(-1) == 1`) |
| `num_live_tokens` | Attribute | Active non-padded token prefix (`0 < num_live_tokens <= total_rows`) | `int` | Scalar |
| `num_q_heads`, `num_kv_heads` | Attribute | Local query and KV head counts per TP rank | `int` | Scalar |
| `head_size`, `rope_dim` | Attribute | Main head dimension (`256`) and rotary width (`64`) | `int` | Scalar |
| `main_eps` | Attribute | RMSNorm epsilon | `float` | Scalar |
| `write_bf16_qkv` | Attribute | Emit BF16 `(q_out, kv_out)` tensors when `True` | `bool` | Scalar |
| `fuse_main_c8_query` | Attribute | Emit prequantized INT8 `(q_codes, q_scales)` for live rows when `True` | `bool` | Scalar |
| `main_key_cache`, `main_value_cache` | Optional Input/Output | Paged INT8 main K/V caches (`LBNHC` or `LBHNC`), updated in place when provided | `int8` | Paged 4D (`stride(-1) == 1`) |
| `main_key_scale_cache` | Optional Input/Output | Paged dynamic FP32 K scale cache `[num_blocks, num_kv_heads, page_size]` (or `[..., 1]`) | `fp32` | Paged 3D / 4D |
| `main_v_scale` | Optional Input | Static per-channel FP32 V quantization scale `[num_kv_heads, 256]` | `fp32` | ND |
| `main_slot_mapping` | Optional Input | Paged KV slot indices covering all live tokens (`numel() >= num_live_tokens`; contiguous or strided) | `int32` / `int64` | 1D / ND |
| `(q_out, kv_out, c8_q_out)` | Output | Optional contiguous BF16 `q_out` `[T, Q]`, transposed `[T, 2, KV]` `kv_out` view, and INT8 `(q_codes, q_scales)` | `bf16`, `int8`, `fp32` | Contiguous `q_out` / per-plane contiguous `kv_out` |

## Constraints

- Requires `head_size == 256`, `rope_dim == 64`, `0 < num_live_tokens <= total_rows`, positive `num_q_heads` and `num_kv_heads` (including non-power-of-two `num_q_heads = 12`), and `write_bf16_qkv or fuse_main_c8_query`.
- When `main_key_cache` is provided, `validate_qsa_c8_kv_cache_and_scales` enforces matching 4D `INT8` paged `K`/`V` caches (`128`-token `LBNHC`/`LBHNC`, inner stride `1`), `FP32` `main_key_scale_cache` `[num_blocks, num_kv_heads, page_size]` (or `[..., 1]`), `FP32` `main_v_scale` `[num_kv_heads, 256]` on the same device, and `main_slot_mapping.numel() >= num_live_tokens`; violating any contract raises `ValueError`.
- Dynamic token counts (`total_rows`, `num_live`, `num_store_rows`), capacities (`main_cap`, `rotary_rows`), and runtime strides (`pos_stride_axis`, `rotary_stride`, `s_in_row`, `s_k_row`, `s_v_row`, `s_k_head`, `s_v_head`, `s_slot`, `s_gate_row`, `s_kc_*`, `s_vc_*`, `s_ks_*`) are marked `do_not_specialize=(...)`.
- Upstream override registration: N/A (Ascend ModelSlim INT8 C8 QSA model-layer operator).

## Origin and Differences

- **Origin**: Replaces `_store_c8_kv_rows` in `store_qsa_c8_kv_rows.py` and unifies `split_qkv_rmsnorm_mrope_kernel`, `quantize_qsa_query`, and `store_qsa_c8_kv_rows` on `AscendQwen4ExpQSAAttention`.
- **Differences**: Keeps each kernel's working set `< 48 KB` UB for automatic `bishengir` hardware double-buffering, coalesces prefill `key_scales` into 32B cacheline bursts, generalizes row/head/slot strides without operator-level fallbacks, and preserves bit-exact unbiased symmetric INT8 rounding (`c8_utils.round_c8_symmetric`).

## Test Cases

BF16 outputs (`gate_output`, `q_out`, `kv_out`) and static-scale INT8 `main_value_cache` match the unfused kernel chain bit-for-bit (`torch.equal`), and dynamic INT8 codes (`q_codes`, `main_key_cache`) match CPU FP32 `round(x / device_scale).clamp(-127, 127)` (`0` ULP against stored device FP32 scales, `<= 1` INT8 code step against unfused 1D scalar scale reduction) across `LBNHC`/`LBHNC`, `(8, 2)` and `(12, 1)` head configs, decode, small prefill, strided views, and cross-page (`slot + 5`) tiled prefill.

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_qwen4_exp_c8.py -k "main_prepare or rounding"
```
