# fused_gdn_gating

## Description

- **Location**:
`vllm_ascend/ops/triton/fused_gdn_gating.py` — `fused_gdn_gating_kernel`, wrapper `fused_gdn_gating_patch`
- **Function**: Computes the gating pair of the GDN (Gated DeltaNet) linear attention in one fused kernel: the log-decay gate `g` and the interpolation coefficient `beta_output`. It replaces the host-side torch chain `g = -exp(A_log) * softplus(a + dt_bias); beta = sigmoid(b)` in `vllm_ascend/attention/gdn.py` (Qwen3-Next / Qwen3.5 hybrid GDN models). Entry: `DeviceOperator.fused_gdn_gating` (A2/950PR&950DT Products) → `fused_gdn_gating_patch` → `fused_gdn_gating_kernel`. The A5 ChunkGDN Chunk32 prefill path requests raw beta (`output_raw_beta=True`) because the downstream operator applies sigmoid internally.
- **Formula** (per token `t`, per head `h`, computed in fp32):
    - `x = a[t, h] + dt_bias[h]`, `bx = beta * x`
    - `softplus(x) = (1/beta) * log1p(exp(bx))` when `bx <= threshold`, else `x` (overflow guard matching `torch.nn.functional.softplus(beta, threshold)`). To preserve accuracy in the deep negative tail in fp32 (where `1 + exp(bx)` rounds to `1` for `bx <= -17` and CANN `libdevice.log1p` currently lowers to `log(1 + u)`), the kernel uses the Kahan-compensated expression `u = exp(bx); y = 1 + u; where(y == 1, u, log(y) * (u / (y - 1)))`.
    - `g[t, h] = -exp(A_log[h]) * softplus(a[t, h] + dt_bias[h])` (stored as fp32)
    - `beta_output[t, h] = sigmoid(b[t, h])` by default or raw `b[t, h]` when `output_raw_beta=True` (stored in `b`'s dtype)
- **Algorithm flow**:
  1. Host side: return pre-shaped empty tensors `[1, batch, num_heads]` immediately when `batch == 0` or `num_heads == 0`. Materialize `.contiguous()` on `a`/`b` only when `stride(-1) != 1` (and on `A_log`/`dt_bias` if non-contiguous); row-strided 2-D views such as `ba.chunk(2, dim=-1)` pass zero-copy via `stride_a_row` and `stride_b_row`. Ensure Triton device properties are initialized via `init_device_properties_triton()`.
  2. Host side tiling:
     - `BLK_HEADS = max(16, min(128, next_power_of_2(num_heads)))`
     - `BLK_BATCHES = 32 if BLK_HEADS >= 128 else 64` (keeps `BLK_BATCHES * BLK_HEADS <= 4096`, i.e. 16 KiB per fp32 tile, so compensated `log1p` intermediates stay inside the 192 KiB VectorCore UB for `num_heads >= 128`).
     - `progs = min(num_vectorcore, ceil(num_tokens / BLK_BATCHES))`, `ROW_ITER = ceil(ceil(num_tokens / BLK_BATCHES) / progs)`, grid `(progs, seq_len=1)` — avoids launching idle cores for small batches.
  3. Kernel side: iterate over head tiles (`COL_ITER = ceil(num_heads / BLK_HEADS)`) in the **outer** loop, hoisting `A_log`, `dt_bias`, and `-exp(A_log)` loads/compute once per head tile; iterate over `ROW_ITER` token tiles in the **inner** loop using `stride_a_row` / `stride_b_row` for `a` / `b` reads and dense row-major offsets for `g` / `beta_output` stores.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products. Used directly by `vllm_ascend/attention/gdn.py` (which now passes strided `ba` views through without eager `.contiguous()` copies on the `in_proj_qkv`, fallback projection, and prefill gating paths); works in both eager and graph-capture modes.

## Parameters

> [!NOTE]
> All parameters are required unless a default is shown.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `A_log` | Input | Per-head log decay scale `[num_heads]` | fp16 / bf16 / fp32 | ND |
| `a` | Input | a-projection pre-activation `[num_tokens, num_heads]`; row-strided views (`stride(-1) == 1`) are consumed zero-copy via `stride_a_row`, while `stride(-1) != 1` triggers `.contiguous()` | fp16 / bf16 / fp32 | ND |
| `b` | Input | b-projection pre-sigmoid `[num_tokens, num_heads]`; same stride contract as `a` via `stride_b_row` | fp16 / bf16 / fp32 | ND |
| `dt_bias` | Input | Per-head dt bias `[num_heads]` | fp16 / bf16 / fp32 | ND |
| `beta` | Input | Softplus beta (default `1.0`) | fp32 | scalar |
| `threshold` | Input | Softplus threshold (default `20.0`) | fp32 | scalar |
| `output_raw_beta` | Attribute | When `True`, the second output is raw `b` rather than `sigmoid(b)` (default `False`); used when the downstream kernel applies sigmoid internally | bool | scalar |
| `g` | Output | Contiguous log-decay gate `[1, num_tokens, num_heads]`, always fp32 | fp32 | ND |
| `beta_output` | Output | Contiguous `sigmoid(b)` by default or raw `b` when `output_raw_beta=True`, shape `[1, num_tokens, num_heads]` | same as `b` | ND |

## Constraints

- `a`, `b`: `[num_tokens, num_heads]`; `A_log`, `dt_bias`: `[num_heads]` with matching `num_heads`.
- **Non-contiguous inputs**: Row-strided 2-D views (`stride(-1) == 1`, e.g. `ba.chunk(2, dim=-1)`) are read directly using `stride_a_row` and `stride_b_row` without copying. Views with non-unit inner head stride (`stride(-1) != 1`, e.g. transposed `.t()`) fall back to `.contiguous()` because non-unit inner strides lower to elementwise gather in `triton-ascend` (15x slower and prone to UB overflow on widened head tiles on 910B2C).
- **Empty inputs**: `num_tokens == 0` or `num_heads == 0` returns empty output tensors immediately without launching the kernel.
- **Tiling**: `BLK_HEADS = max(16, min(128, next_power_of_2(num_heads)))`, `BLK_BATCHES = 32 if BLK_HEADS >= 128 else 64`, grid `(min(num_vectorcore, cdiv(num_tokens, BLK_BATCHES)), 1)`.
- `seq_len`, `NUM_HEADS`, `NUM_BATCHES`, `stride_a_row`, `stride_b_row`, `beta`, `threshold`, `ROW_ITER` are `do_not_specialize`, preventing recompilation across varying token counts, strides, or scalar parameters. `OUTPUT_RAW_BETA` selects a compile-time branch for the second output.
- Standalone cold-process calls are safe because the wrapper invokes `init_device_properties_triton()` lazily.
- Only for inference (prefill/decode) on NPU.

## Origin and Differences

- **Origin**: Math adapted from vllm's `qwen3_next.py` (`Qwen3NextGatedDeltaNet` gating, see source-file header). First landed with Qwen3-Next support (#2917) and extracted into `vllm_ascend/ops/triton/fused_gdn_gating.py` by #4304.
- **Differences**:
    - NPU adaptation for performance: fuses `softplus + exp + mul` and `sigmoid` into one Triton launch, puts the head loop outside the row loop to hoist `A_log`/`dt_bias`/`-exp(A_log)`, widens `BLK_HEADS` from `8` up to `128` (halving `BLK_BATCHES` to `32` at `BLK_HEADS == 128` for UB headroom), and caps grid size to `min(num_vectorcore, ceil(num_tokens / BLK_BATCHES))`;
    - Stride support & accuracy hardening: consumes row-strided `a`/`b` (`stride(-1) == 1`) zero-copy via `stride_a_row`/`stride_b_row`, falls back to `.contiguous()` for `stride(-1) != 1`, guards empty tensors, and uses compensated `log1p(exp(bx))` for exact fp32 negative softplus tails;
    - Returns `g` pre-shaped `[1, num_tokens, num_heads]` in fp32 while `beta_output` preserves `b`'s dtype (or passes raw `b` when `output_raw_beta=True`).

## Test Cases

> [!NOTE]
> Single-operator accuracy test cases are placed under `tests/e2e/nightly/single_node/ops/singlecard_ops/triton`.

`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_gdn_gating.py` compares `fused_gdn_gating_patch` against `fused_gdn_gating_pytorch` across:

- `test_fused_gdn_gating_matches_reference`: processed-beta and raw-beta (`output_raw_beta=True`) reference parity.
- `test_fused_gdn_gating_empty_input`: `num_tokens=0` empty-input guard with `num_heads=32` across `bf16 / fp16 / fp32`.
- `test_fused_gdn_gating_non_contiguous_and_shapes`: `num_tokens ∈ {1, 16, 64, 2048}`, `num_heads ∈ {1, 4, 8, 24, 32, 48, 128}`, `dtype ∈ {bf16, fp16, fp32}` for both row-strided `ba.chunk(2, dim=-1)` views and inner-strided transposed `.t()` views (checking FP32 `g` and output-dtype `beta` separately).
- `test_fused_gdn_gating_npu_graph_replay`: NPUGraph capture and replay with fresh buffer values.
- `test_fused_gdn_gating_negative_softplus_tail`: deep negative tails (`a + dt_bias` down to `-40`, including `-20` with `A_log = 20` yielding `g ≈ -1.0`) across `beta ∈ {0.5, 1.0, 2.0}`.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_gdn_gating.py
```
