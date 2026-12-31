# Qwen4Exp HC combine and mix

## Description

`AscendTextGatedResidual.combine_and_mix` calls `try_hc_combine_mix`
for eligible prefill and mixed batches. The [HC operator](../qwen4_exp/hc_prefill.py)
selects the runtime row policy, projection tile and normalization strategy.

| Device | Existing large-batch entry (rows) | M | N | K | Normalization |
| --- | ---: | ---: | ---: | ---: | --- |
| A3 | 2816 | 64 | 128 | 256 | Materialized |
| A5 | 3072 | 64 | 128 | 256 | Recomputed on-chip |

On A5 the existing grouped projection shape can also enter below the
large-batch cutoff. Only full intermediate blocks with C = 4, H = 2048,
R = 256 and 16 padded gate columns qualify for this extension. With M local
rows, a projection tile of BM × BN and P reported Cube cores, require both

- `M >= R`. Two logical BF16 reads of the normalized activation have the
  same element count as the two low-rank weight matrices at M = R.
- `floor(M / BM) * (H / BN) >= P > 0`. Complete Up tiles can fill a Cube wave.

This heuristic screens candidates. Cache reuse and launch costs still
require measurement. Missing core information disables the extension.
Other shapes, final mixers and A3 keep the original row policy.

On A3 and A5, three Triton kernels per row group
compute the updated residual, the mixed block input and, for intermediate
mixers, the next injection weights. Stream count, hidden
width, low-rank projection width, padded gate rows and `eps` are derived from
the live tensors and model configuration. Both projections use `tl.dot` with
BF16 inputs and FP32 accumulation.

Count local rows after HC sequence parallel sharding. For example, a
4096-token step with HC SP across two ranks has 2048 rows per rank.
Those rows can qualify on A5 for the intermediate mixer above. On A3
only the standalone residual update can qualify at that size.
A2 and batch-invariant mode bypass both new prefill paths.

In MTP, the attention input uses `mix` alone. The mixer before MoE uses
`combine_and_mix` with a packed down projection. The final mixer after MoE
uses the same three kernels with a rank-only down weight (`G = 0`). It
consumes the previous injection but skips the next injection dot, sigmoid
and store. The graph op returns a zero-column third tensor to preserve its
schema. The model sees `None`, as it does on the CANN path. This also applies
to the target model's final mixer.

For each row with `C` streams of width `H`, final injection weights `w` and
previous block output `b`, the pseudocode below uses FP32 arithmetic and
explicit BF16 boundaries:

```text
r[c] = bf16(x[c] + b * w[c])
inv[c] = rsqrt(mean(square(r[c])) + eps)
n[c] = bf16((r[c] * inv[c]) * (1 + gamma[c]))
d = bf16(flatten(n) @ down.T) / C
low = bf16(silu(d[:R]))
next_injection = bf16(2 * sigmoid(d[R:R + C])) if G else None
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
  slice `G` (16, 32 or 64 for intermediate mixers) must be powers of two.
  Only the first `C` rows of a padded slice contribute, so a single 16-column
  Cube tile suffices. Final mixers omit the slice. The effective `N` and `K`
  tile sizes must divide `H`.
- Row offsets (including the final `M`-padded tile) must fit in signed 32-bit
  pointer indexing for both the residual and the low-rank activation.
- The model uses this path only when CANN `TextGatedResidual` is available so
  both paths exchange final injection weights. When the extension is absent,
  the model delegates to upstream vLLM, which exchanges logits.
- Small decode graphs (`rows <= 256`) retain priority via the NZ decomposed path.
  The prefill kernels require contiguous tensors on a single NPU and ND
  weights/gamma. Only the ND residual can have a nonzero storage offset,
  aligned to a complete row. Internally blocked NZ activations are cast to
  ND before pointer access.
- When Dynamo traces an eligible model, `try_hc_combine_mix` emits
  `vllm::qwen4_exp_ascend_hc_combine_mix`, which checks concrete runtime row
  counts, column geometry and layouts before launching prefill. Eligible
  `1..32`-row batches can use [HC Decode Mix](qwen4_exp_hc_decode.md).
  Partial blocks run masked `combine_final` before standalone Mix.

## On-Chip Reuse and Memory Traffic

1. **Residual update and RMSNorm.** Each program reuses the block row across
   all streams in UB, stores the BF16 combined residual, and computes per-stream
   `rsqrt` inverse RMS in FP32. With four streams of up to 2048 elements on
   the recompute path, one load fetches all injection weights for a row.
   The kernel retains the four rounded updates, reduces their squares
   independently and then computes the inverse RMS values. This preserves
   the original one-dimensional reduction order for each stream.
2. **Down projection, SiLU and injection.** Each on-chip input tile `[BLOCK_M, BLOCK_K]`
   feeds both the low-rank and gate projections. The four-stream recompute
   path fills the 16-row gate tile by repeating the four live weight rows.
   Other configurations mask the padded rows. Only live injection columns
   are written to the output.
3. **Up projection and on-chip gated mixing.** Each program computes a `[BLOCK_M, BLOCK_N]`
   gate tile per stream, scales its sigmoid in FP32, and multiplies by the
   normalized stream tile immediately on-chip without materializing a full-width
   `M × (C·H)` gate tensor to HBM.

A3 materializes BF16 normalized rows. A5 stores FP32 inverse RMS scales
and reconstructs each BF16 normalized tile in `_load_norm` at both projection
consumers. At 4096 local rows, four streams and width 2048 per stream,
the normalization workspace shrinks from 64 MiB to 64 KiB. Both projections
still read the combined residual on A5. The low-rank activation crosses
kernel boundaries on both devices.

Eager execution processes the entire batch in one group to limit host
launch overhead. During NPU graph capture, the recompute path with four
streams, H = 2048 and R = 256 groups rows into one Down tile per Cube
core. For example, 28 cores and a 64-row tile give groups of 1792 rows.
Each group runs all three kernels before the next starts, shortening the
interval between storing the combined residual and reading it in both
projections. The kernels write directly into slices of the outputs and
reuse the scale and activation buffers on the same stream. The last group
uses its actual row count as the stride between streams in the scale
buffer. Other configurations retain one group. Physical HBM traffic
depends on cache behavior and requires device profiling.

## Test Cases

`test_hc_combine_mix_dynamic_dispatch` compiles the runtime dispatcher as a
CPU custom op with stand-ins for the device kernels. It checks full prefill,
short batches and a block with one fewer live row than the residual.
Both traced and runtime outputs retain all residual rows. The final mixer
returns an empty injection tensor of shape `[M, 0]` inside the op.

```bash
pytest -q tests/ut/ops/test_{qwen4_exp_hc,hc_combine_rowpair_cpu,hc_compile_scope,textgr_decomposed_cpu}.py
pytest -q tests/e2e/pull_request/ops/singlecard_ops/triton/test_qwen4_exp_hc_moe_tiling.py
```

## Example

```python
from vllm_ascend.ops.triton.qwen4_exp.hc import try_hc_combine_mix

result = try_hc_combine_mix(residual, block_output, injection, gamma, down, up, eps=1e-6)
if result is not None:
    combined, mixed, next_injection = result
```
