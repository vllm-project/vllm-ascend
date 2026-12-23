# pack_qsa_c8_kv

## Description

- **Function**: Provides 2D burst-DMA group-index packing (`pack_qsa_group_indices_2d_npu`, with optional block-only output for Union prefill) and fused 1D group-index packing + multi-head NHD/HND INT8 C8 KV cache quantization/writes (`pack_qsa_group_indices_and_store_c8_kv_npu`) for Qwen4Exp QSA.
- **Formula**:
  - Complete-group bound: `G_valid = clamp(min((pos + 1) // R, seq_len // R), 0, B_topk)`; group lanes `c < G_valid` copy `block_indices[row, c]`, else `-1`.
  - Optional residual tail (`WRITE_RESIDUAL=True`): `tail_start = ((pos + 1) // R) * R`, `T_valid = clamp(min((pos + 1) - tail_start, R - 1), 0, seq_len - tail_start)`; tail lanes `t < T_valid` write `tail_start + t`, else `-1`.
  - Fused INT8 C8 KV write: dynamic per-token/head symmetric INT8 K (`scale = max(max(|K|) / 127, eps)` via `round_c8_symmetric`) and static per-channel INT8 V (`nearbyint(V / v_scale)` clamped to `[-128, 127]`).
- **Algorithm flow**:
  1. `pack_qsa_group_indices_2d_npu`: tiles `BLOCK_M = 8` rows per program and splits the power-of-two `BLOCK_TOPK` store from the small `TAIL_BLOCK` store (avoiding padding 515 columns up to 1024); omits the residual store when `write_residual=False` so pure Union prefill receives contiguous `[N, 512]` block IDs without a downstream `Slice` copy.
  2. `pack_qsa_group_indices_and_store_c8_kv_npu`: launches `max(selection_rows, store_rows)` programs to pack compact indices and quantize/store multi-head NHD or HND (`PA_BNBD`) INT8 C8 KV rows in a single AIV kernel for small-batch decode.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products (2D packing); Atlas A2 and Atlas A3 for INT8 C8 KV cache writes.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `block_indices` | Input | Top-k group IDs from LightningIndexerV2 `[N, block_topk]` | `INT32` | Strided 2D |
| `query_positions`, `token_to_req` | Input | Per-token logical positions and request IDs `[N]` | `INT32` / `INT64` | Contiguous 1D |
| `sequence_lengths` | Input | Per-request sequence lengths `[R]` | `INT32` / `INT64` | Strided 1D |
| `out` | Output | Packed selection buffer `[N, block_topk + ratio - 1]` or `[N, block_topk]` | `INT32` | Strided or contiguous 2D |
| `key`, `value` | Optional Input | Current K/V rows `[S, H, D]` or `[S, H * D]` (fused C8 decode path) | `BF16` | Strided 2D/3D, unit inner stride |
| `key_cache`, `value_cache` | Optional In-place Output | Paged INT8 K/V caches `[P, 128, H, D]` (NHD) or `[P, H, 128, D]` (HND) | `INT8` | Paged 4D, unit inner stride |
| `key_scale_cache` | Optional In-place Output | Paged dynamic FP32 K scales `[P, H, 128, 1]` or `[P, H, 128]` | `FP32` | Paged 3D/4D |
| `v_scale` | Optional Input | Calibrated static per-channel V scale `[H, D]` | `FP32` | ND |
| `slot_mapping` | Optional Input | Physical KV cache slots `[S]` | `INT32` / `INT64` | Contiguous 1D |
| `block_topk`, `compress_ratio`, `write_residual` | Attributes | Group selection width, compression ratio, and residual-tail toggle | `int`, `int`, `bool` | Scalars |

## Constraints

- Requires power-of-two `block_topk > 0` (`>= 32` when `write_residual=True`) and `1 <= compress_ratio - 1 <= 16`.
- Fused INT8 C8 KV write supports NHD and HND (`PA_BNBD`) 128-token paged INT8 caches without `source_row_map` (`T <= 256` in model dispatch); invalid or negative slots leave cache pages untouched.
- Upstream override registration: N/A (dispatched via `pack_qsa_group_indices_npu` in `vllm_ascend/ops/triton/qwen4_exp/qsa.py`).

## Origin and Differences

- **Origin**: Split out from `pack_qsa_group_indices_npu` (`vllm_ascend/ops/triton/qwen4_exp/qsa.py`) and `store_qsa_c8_kv_rows` (`vllm_ascend/ops/triton/qwen4_exp/store_qsa_c8_kv_rows.py`).
- **Differences**: Replaces 1024-padded 1D row packing with split `BLOCK_M=8` 2D burst DMA, supports contiguous block-only Union packing (`write_residual=False`), and fuses multi-head NHD/HND INT8 C8 KV quantization into decode selection packing.

## Test Cases

```bash
pytest -q tests/ut/ops/test_qsa_group_packing_contract.py tests/ut/models/qwen4_exp/test_qsa_dualstream.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_c8.py
```
