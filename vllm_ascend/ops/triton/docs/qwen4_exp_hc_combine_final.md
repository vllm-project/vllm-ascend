# qwen4_exp_hc_combine_final

## Description

- **Function**: Write one pending Qwen4Exp decoder-block output into the HC residual, optionally scaling the block output by the final per-stream injection weights emitted by the AscendC `TextGatedResidual` operator. This model-specific helper is called by `AscendTextGatedResidual.combine` and is not a framework-wide HC replacement.
- **Formula**: For token row `m`, HC stream `c`, and hidden channel `h`:
  `output[m, c, h] = residual[m, c, h] + block_output[m, h] * injection[m, c]`.
  When `injection` is `None`, its scale is one. `injection` contains final weights; this operator does not apply sigmoid or divide by the HC count.
- **Algorithm flow** (processed row by row, independently):
  1. On NPU, the wrapper checks the residual width, block-output and injection shapes, inner strides, and common device; it allocates an output matching the residual.
  2. Eligible A3/A5 prefill rows use one Triton program per row. Other inputs use the row-pair path or a general grid over token rows, HC streams and 1024-element tiles.
  3. Each program loads residual and block values, promotes them to FP32, optionally multiplies the block by its final stream weight, adds the residual, and stores in the residual dtype.
  4. Empty row batches return the empty output without launching a kernel. CPU callers use the Torch reference fallback; the NPU path calls the Triton wrapper directly.

### A3/A5 prefill

`combine_final` converts internally blocked activations to ND before
dispatch. The [HC operator](../qwen4_exp/hc_prefill.py)
selects a single-row Triton kernel on Atlas A3 and A5 from 2048 local rows
upward (within 32-bit pointer range), including odd counts. The kernel
requires dense BF16 inputs, 1 to 8 streams with a
power-of-two stream width up to 4096, a block output for every row, and final
injection weights per row. Block and injection storage offsets must be zero.
An ND residual view can start at a whole-row offset after SP sharding.
Batch-invariant mode retains the previous dispatch.

Each program reuses the block row across all streams in UB. It multiplies
and adds in FP32, rounds the result to BF16 and returns the updated
residual without normalization. The grid contains one program per input row,
so the last row needs no padding.

For eligible batches, the model's
`combine_and_mix` uses the [three-stage Triton path](qwen4_exp_hc_mix.md)
on A3 and A5, including grouped RMSNorm. A2 keeps its existing dispatch.

### Row-pair and fused-norm variants

- `_hc_combine_final_rowpair` handles full block-output batches on A2/A3/A5 with at least 16 rows, at most 8 channels and group width at most 4096. It supports odd row counts and independent row strides. The general kernel covers inputs outside this range.
- `_hc_combine_final_norm` / `_hc_combine_final_norm_segmented`: Fuses final-weight residual combine with grouped Gemma RMSNorm (`rows >= 80` selects the 2-segment reduction variant) for ACLGraph-captured `AscendTextGatedResidual.combine_and_mix` (`rows <= 256`), paired with `_hc_down_silu_inject` for merged down/injection activation.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `residual` | Input | Existing HC residual, shape `[M, C * H]`; determines output shape and dtype | BF16, FP16 and FP32 covered by A3 tiling tests; Qwen4Exp uses BF16 | 2D ND, inner stride 1 |
| `block_output` | Input | Pending decoder-block result, shape `[B, H]`, with `0 <= B <= M` | BF16, FP16 and FP32 covered by A3 tiling tests; Qwen4Exp uses BF16 | 2D ND, inner stride 1 |
| `injection` | Input | Optional final HC weights, shape `[M, C]`; may be `None` | BF16, FP16 and FP32 covered by A3 tiling tests; Qwen4Exp uses BF16 | 2D ND, inner stride 1 |
| `hc_count` | Input attribute | Number of HC streams `C`; Qwen4Exp uses 4 | Integer | Scalar |
| `output` | Output | Combined HC residual, shape `[M, C * H]` | Same dtype as `residual` | 2D ND |

## Constraints

- `residual`, `block_output`, and a non-`None` `injection` must be on the same device.
- Inputs must be rank 2, with `residual.shape == [M, C * H]`, `block_output.shape == [B, H]` for `0 <= B <= M`, and, when present, `injection.shape == [M, C]`. Partial block-output rows select the general path, which masks the missing block-output loads to zero.
- `hc_count` must be positive and divide the residual width. `residual`, `block_output`, and optional `injection` must have unit inner stride.
- The result is out-of-place and has the residual dtype. Arithmetic is performed in FP32 before the final store.
- The model path is inference-only. The wrapper allocates and returns the output tensor directly without custom-op registration or fake metadata. No Triton warmup registration is used.
- `GROUP_DIM`, `HC_COUNT`, `HAS_INJECTION`, and `BLOCK_SIZE` are compile-time parameters of the general path. The tested Qwen4Exp configurations use four streams of width 2048 or 2560. The grid depends on the row count. Input pointer dtypes, optional weights and compiler or device settings can affect Triton cache reuse. The operator does not use autotuning.

## Origin and Differences

After checking for the single-row prefill specialization, the wrapper uses row-pair/channel reuse when the device
is A2/A3/A5, `rows >= 16`, `block_rows == rows`, `hc_count <= 8` and
`group_dim <= 4096`, after validating the common input contract. There is no
dtype condition in the row-pair selector. BF16, FP16 and FP32 inputs can all take the row-pair path.
Each program reuses block-output values across the HC channels. Inputs outside
the selector's bounded regime retain the general stream-tiled implementation.
Both paths honor input row strides, optional final injection weights,
FP32 arithmetic and out-of-place output.

`test_qwen4_exp_hc_moe_tiling.py` covers this specialization and fallback with empty,
decode-sized and prefill-sized batches, strided rows and multiple dtypes.

- **Origin**: Developed for the Qwen4Exp AscendC `TextGatedResidual` integration. It is not copied from the upstream logits-based combine kernel.
- **Differences**:
    - The upstream/Triton HC combine consumes injection logits and applies `2 * sigmoid(logits / hc_count)`. `TextGatedResidual` returns final injection weights, so this helper multiplies by them directly to avoid transforming them twice.
    - It combines the pending block output and final weights in one Triton kernel, leaving checkpoint handling and HC mix orchestration in the model adapter.

## Test Cases

`test_hc_prefill_combine_final` calls standalone `combine_final` at one row
below, at and one row above the operator threshold (currently 2047,
2048 and 2049 rows). It checks which calls launch the prefill kernel and
compares all BF16 bits, including the odd last row, with a Torch FP32
reference rounded to BF16.

On CPU, `test_final_combine_dispatch` checks row-pair and masked dispatch
for short, strided and partial blocks. `test_hc_prefill_fallback` verifies that
A2 and batch-invariant mode retain row-pair dispatch for eligible inputs.

The integration test uses Qwen4Exp's production dimensions (`C=4`, `H=2560`, BF16) and representative token counts. It compares the integration and final-weight combine against Torch references, and covers empty rows, absent/present injection, invalid shapes and strides, and the CPU reference fallback. Deterministic final-weight cases retain exact comparisons. The fused HC mix comparisons use the repository's dtype-specific `assert_dcp_close` criterion: at least 99% of elements must meet its absolute/relative tolerance, and the maximum absolute error must satisfy its dtype-specific cap.

`test_hc_channels_and_fallback` covers strided BF16, FP16 and FP32 inputs
with and without injection. On A3 the row-pair path starts at 16 rows.
The cases at 15, 16 and 17 rows check this boundary with `atol=rtol=1e-5`.

```bash
pytest -q tests/ut/ops/test_qwen4_exp_hc.py
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_qwen4_exp_hc_fused.py
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_qwen4_exp_hc_moe_tiling.py
```
