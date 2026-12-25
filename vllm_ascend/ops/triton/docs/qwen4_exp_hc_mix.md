# Qwen4Exp HC combine and mix

## Description

`AscendTextGatedResidual.combine_and_mix` calls `try_hc_combine_mix`
for eligible prefill and mixed batches. The [hardware profile](../../../device/hardware_profile.py)
selects the minimum row threshold, projection tile, and normalization storage mode.

| Device | Minimum mix rows | M | N | K | Normalization |
| --- | ---: | ---: | ---: | ---: | --- |
| A2 | 3072 | 32 | 64 | 128 | Materialized |
| A3 | 2816 | 64 | 128 | 256 | Materialized |
| A5 | 3072 | 64 | 128 | 256 | Recomputed on-chip |

On A2, A3 and A5, three [Triton kernels](../qwen4_exp/hc_prefill.py)
compute the updated residual, the mixed block input and the next injection
weights without hardcoding fixed checkpoint dimensions. Stream count, hidden
width, low-rank projection width, padded gate rows and `eps` are derived from
the live tensors and model configuration. Both projections use `tl.dot` with
BF16 inputs and FP32 accumulation.

For each row with `C` streams of width `H`, final injection weights `w` and
previous block output `b`, the pseudocode below uses FP32 arithmetic and
explicit BF16 boundaries:

```text
r[c] = bf16(x[c] + b * w[c])
inv[c] = rsqrt(mean(square(r[c])) + eps)
n[c] = bf16((r[c] * inv[c]) * (1 + gamma[c]))
d = bf16(flatten(n) @ down.T) / C
low = bf16(silu(d[:R]))
injection = bf16(2 * sigmoid(d[R:R + C]))
gate = bf16(low @ up.T)
scaled_gate[c] = (1 / C) / (1 + exp(-gate[c]))
mixed = bf16(sum_c(n[c] * scaled_gate[c]))
```

## Parameters

| Tensor | Direction | Shape | Dtype |
|---|---|---|---|
| residual | input | M × (C·H) | BF16 |
| block_output | input | M × H | BF16 |
| injection | input | M × C | BF16 |
| gamma | input | C·H | FP32 |
| down | input | (R + G) × (C·H) | BF16 |
| up | input | (C·H) × R | BF16 |
| combined | output | M × (C·H) | BF16 |
| mixed | output | M × H | BF16 |
| next_injection | output | M × C | BF16 |

## Constraints

- `C` must be in `1..8`. `H` (`16..4096`), `R` (`16..512`), and the padded gate
  slice `G >= C` (`16..64`) must be powers of two, with `H` divisible by the
  effective `N` and `K` tile sizes.
- Row offsets (including the final `M`-padded tile) must fit in signed 32-bit
  pointer indexing.
- The model uses this path only when CANN `TextGatedResidual` is available so
  both paths exchange final injection weights. When the extension is absent,
  the model delegates to upstream vLLM, which exchanges logits.
- Small decode graphs (`rows <= 256`) retain priority via the NZ decomposed path.
  The prefill kernels require contiguous tensors with zero storage offsets on a
  single NPU and ND weights/gamma; internally blocked NZ activations are cast
  to ND before pointer access.
- When Dynamo traces an eligible model, `try_hc_combine_mix` emits
  `vllm::qwen4_exp_ascend_hc_combine_mix`, which checks concrete runtime row
  counts and layouts and falls back to `combine_final` plus `TextGatedResidual`
  for smaller or partially padded batches.

## On-Chip Reuse and Memory Traffic

1. **Residual update and RMSNorm.** Each program reuses the block row across
   all streams in UB, stores the BF16 combined residual, and computes per-stream
   `rsqrt` inverse RMS in FP32.
2. **Down projection, SiLU and injection.** Each on-chip input tile `[BLOCK_M, BLOCK_K]`
   feeds both the low-rank `tl.dot` and the masked gate `tl.dot`.
3. **Up projection and on-chip gated mixing.** Each program computes a `[BLOCK_M, BLOCK_N]`
   gate tile per stream, scales its sigmoid in FP32, and multiplies by the
   normalized stream tile immediately on-chip without materializing a full-width
   `M × (C·H)` gate tensor to HBM.

A2/A3 materialize BF16 normalized rows. A5 stores only FP32 inverse RMS scales
(`C × M`, 64 KiB at 4,096 rows instead of 64 MiB) and reconstructs each BF16
normalized tile on-chip in `_load_norm` before both projection consumers.

## Test Cases

```bash
pytest -q tests/ut/ops/test_{qwen4_exp_hc,hc_combine_rowpair_cpu,hc_compile_scope,textgr_decomposed_cpu}.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_hc_moe_tiling.py
```

## Example

```python
from vllm_ascend.ops.triton.qwen4_exp.hc import try_hc_combine_mix

result = try_hc_combine_mix(residual, block_output, injection, gamma, down, up, eps=1e-6)
if result is not None:
    combined, mixed, next_injection = result
```
