# try_qsa_compress_groups_norm_rope_store

Pool, normalize and rotate QSA keys before writing compressed slots.

[Implementation](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qwen4_exp/qsa_compressed_cache.py#L214) · [Caller](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/qsa.py)

## Description

- **Function**: Fuses 4-token group mean pooling, weighted RMS normalization, NeoX `[11, 11, 10]` MRoPE (or 1D RoPE), and paged compressed-cache store into a single Triton operator (`try_qsa_compress_groups_norm_rope_store`) for Qwen3.8-Next QSA indexer keys.
- **Formula**: Pools 4 consecutive raw keys in FP32 with BF16 round-to-nearest-even boundary parity, normalizes with `weight + 1` over `head_dim = 128`, rotates the leading 64 channels in two 32-element aligned segments (`[0:32]`, `[32:64]`) while passing `[64:128]` unchanged, and writes valid compressed slots directly to `compressed_cache`.
- **Algorithm flow** (processed per scheduled token row):
  1. Launch one program per scheduled token row (`num_rows`).
  2. Skip invalid or out-of-range `compressed_slots` rows without touching cache memory.
  3. Accumulate 4 raw key taps from the current chunk or `compressor_state_cache` using three 32B-aligned vector segments (`32 + 32 + 64` BF16 elements) to avoid scalar loop lowering on Ascend AIV.
  4. Compute FP32 RMS scale, apply `norm_weight + 1`, load rotary cache rows directly by clamped position, rotate the two 32-channel halves, and store into the paged `compressed_cache` slot.
- **Supported modes**: Atlas A3 and Atlas A5 (`head_dim = 128`, `compress_ratio = 4`, BF16). Unsupported layouts return `False` and fall back to the existing three-step path.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `raw_keys` | Input | Uncompressed indexer keys `[num_rows, 1, 128]` | BF16 | Strided ND |
| `raw_positions` | Input | Canonical 3-axis RoPE positions `[num_rows, 1, 3]` | INT32 / INT64 | Strided ND |
| `compressor_state_cache` | Input | Rolling raw key state cache `[blocks, state_size, 1, 128]` | BF16 | Paged ND |
| `compressor_state_table` | Input | Per-request state block table `[num_reqs, ...]` | INT32 | 2D ND |
| `token_to_req`, `query_start_loc`, `logical_positions`, `compressed_slots` | Input | Per-token request/slot metadata | INT32 / INT64 | Contiguous 1D |
| `norm_weight` | Input | Indexer `k_layernorm` weight `[128]` | BF16 | Contiguous 1D |
| `rotary_cache` | Input | Cosine/sine lookup table `[max_pos, 64]` | BF16 | Contiguous inner dim |
| `compressed_cache` | Output (in-place slot write) | Paged compressed key cache `[blocks, page_size, 1, 128]` | BF16 | Contiguous inner dim |
| `norm_eps` | Attribute | RMSNorm epsilon | `float` | Scalar |

## Constraints

- Requires `compress_ratio == 4`, `head_dim == 128`, `rotary_cache.shape[1] == 64`, BF16 tensors on NPU, and unit inner stride on `norm_weight`, `rotary_cache`, and `compressed_cache`.
- Preserves exact BF16 intermediate rounding boundaries of the unfused `_compress_qsa_groups` -> `qsa_rmsnorm_mrope` -> `_store_qsa_cache_rows` pipeline.

## Origin and Differences

- **Origin**: Fuses `qsa_compress_groups_with_ratio`, `qsa_rmsnorm_mrope`, and `qsa_store_cache_rows` in `vllm_ascend/models/qwen4_exp/qsa.py`.
- **Differences**: Partitions each 128-dim head into `32 + 32 + 64` BF16 vector segments (64B / 64B / 128B, all 32B-aligned) to eliminate intermediate global-memory roundtrips while avoiding scalar loop fallback in `triton-ascend`.

## Test Cases

```bash
pytest -sv tests/ut/ops/test_qsa_compressed_cache.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_compress_groups_with_ratio.py -k segmented
```
