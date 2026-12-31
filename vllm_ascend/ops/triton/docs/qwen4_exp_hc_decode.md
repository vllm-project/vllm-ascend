# Qwen4Exp HC Decode Mix

## Description

[AscendTextGatedResidual](../../../models/qwen4_exp/hc_fused.py) routes
compiled non-NZ `mix` and `combine_and_mix` calls through
[hc.py](../qwen4_exp/hc.py) and [hc_decode.py](../qwen4_exp/hc_decode.py).
This model-specific optimization targets compiled graphs that selected the ND
branch during tracing while leaving the existing NZ branch and large-batch
[HC prefill path](qwen4_exp_hc_mix.md) intact.

For a residual with M rows, C streams of width H, and low rank R, let
W = C × H. Each row follows these steps.

1. Apply grouped Gemma RMSNorm to produce BF16 Z. Eligible A3/A5
   `combine_and_mix` calls with full block rows fuse the residual update
   and normalization in `_hc_combine_final_norm`.
2. Split the W dimension of the Down projection across Cubes. Each program
   computes one FP32 partial dot product for up to 32 rows and 64 output
   columns. Read only the first R columns and, for intermediate mixers, the
   next C injection columns of the projection result.
3. Sum the partials in FP32. Round to BF16 before scaling by 1/C. Apply SiLU
   to the first R values to get BF16 A and twice the sigmoid to any injection
   logits. The result is already an injection weight.
4. For each stream s, compute a tile of the BF16 gate G_s from A and the
   corresponding rows of Up. Accumulate Z_s × sigmoid(G_s) in FP32 and
   divide the sum by C. Write the BF16 result directly without a full
   M × W gate tensor.

The same implementation targets Atlas A2, A3 and Ascend 950. Hardware
validation and performance measurements are pending for all three.

## Parameters

| Parameter | Role | Description | Data type | Format |
| --- | --- | --- | --- | --- |
| `x` | Input | Residual (before or after pending Combine), [M, W] | BF16 | ND |
| `gamma` | Input | Gemma norm offset, [W] | FP32 | ND |
| `down` | Input | Merged projection, [at least R + C, W] or [R, W] for the final mixer | BF16 | ND |
| `up` | Input | Output projection, [W, R] | BF16 | ND |
| `streams`, `rank` | Attributes | C and R | Integer | Scalar |
| `eps` | Attribute | RMSNorm epsilon | Float | Scalar |
| `use_combine` | Attribute | Produce the next injection weights | Boolean | Scalar |
| `mixed` | Output | Block input, [M, H] | BF16 | ND |
| `injection` | Output | [M, C] or None for the final mixer | BF16 | ND |

## Constraints

- The candidate covers 1 to 32 **local** rows, including graph padding.
  This is a single M tile. Any compiled ND call meeting the guards can
  qualify, including a short prefill. There is no scheduler-mode check.
- C = 4. H must be a multiple of 64 up to 4096, R a multiple of 64 up to 512.
  All tensors must be contiguous on the same NPU; only the ND residual `x`
  may start at a whole-row storage offset after HC sequence-parallel sharding.
  The operator reads live weights, including a padded Down such as [272, 8192].
- Let N be R + C or R. Choose the largest power of two S dividing W / 128
  with S × ceil(N / 64) no greater than the device's reported Cube count.
  Missing device information or fewer than two splits selects CANN. The
  per-call FP32 scratch holds S × M × round_up(N, 64) elements. There are no
  atomics, retained scratch tensors or cross-stream handoffs.
- Eager ND calls keep CANN (or `hc_prefill` above the prefill threshold).
  Compiled standalone `mix` calls emit `vllm::qwen4_exp_ascend_hc_decode_mix`
  only when static column geometry and dtypes are eligible; compiled A3/A5
  `combine_and_mix` calls share `vllm::qwen4_exp_ascend_hc_combine_mix` and
  dispatch `1..32` rows to `try_decode_mix` at runtime. H = 2560 and R = 320
  qualify for fused decode even though prefill requires power-of-two dimensions.
  With fewer live block rows than residual rows, masked Combine runs first
  and standalone Mix can still use Split-K. Batch-invariant mode,
  unsupported layouts, missing Triton or missing capture detection keep CANN.
- Runtime row counts do not specialize the three projection kernels.
  Geometry, split count, rank tiling, fused combine-norm and the injection
  variant can change the compiled code. The runner's non-capturing warmup
  executes the same compiled operator. On each worker thread, capture requires
  a previously warmed device, row count, geometry, epsilon, split count and
  combine mode. Cold captures use CANN. Replay uses the recorded path.

## Origin and differences

This is a Triton alternative to the compiled CANN Mix call. It preserves
the BF16 projection boundaries of the decomposed implementation. Split-K
changes FP32 reduction order, so model validation must check rounding
sensitivity. Reduced gate storage alone does not establish an HBM or
latency improvement.

## Test cases

Run the CPU dispatch checks and the single-card NPU comparison from the
repository root.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/ops/test_qwen4_exp_hc.py -k decode
pytest -q tests/e2e/pull_request/ops/singlecard_ops/triton/test_qwen4_exp_hc_fused.py -k 'compiled_nd_decode or nz_combine'
```

The NPU test starts with a 512-row trace and unprepared NZ copies, warms
the small bucket for both `mix` and `combine_and_mix`, checks whether the
launch received fused normalization during warmup and capture, and replays
A, B, A inputs. For service measurements, separately
confirm the chosen path on target and draft layers. Compare equal graph
buckets, cold weights and repeated calls against the same checkpoint on the
base revision.
