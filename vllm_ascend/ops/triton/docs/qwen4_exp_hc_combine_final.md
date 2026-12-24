# qwen4_exp_hc_combine_final

## Description

- **Function**: Write one pending Qwen4Exp decoder-block output into the HC residual, optionally scaling the block output by the final per-stream injection weights emitted by the AscendC `TextGatedResidual` operator. This model-specific helper is called by `AscendTextGatedResidual.combine` and is not a framework-wide HC replacement.
- **Formula**: For token row `m`, HC stream `c`, and hidden channel `h`:
  `output[m, c, h] = residual[m, c, h] + block_output[m, h] * injection[m, c]`.
  When `injection` is `None`, its scale is one. `injection` contains final weights; this operator does not apply sigmoid or divide by the HC count.
- **Algorithm flow** (processed row by row, independently):
  1. On NPU, the wrapper checks the residual width, block-output and injection shapes, inner strides, and common device; it allocates an output matching the residual.
  2. The wrapper selects the bounded row-pair/channel-reuse path described below, or the general path whose grid assigns programs to token rows, HC streams, and hidden-dimension tiles of 1024 elements.
  3. Each program loads residual and block values, promotes them to FP32, optionally multiplies the block by its final stream weight, adds the residual, and stores in the residual dtype.
  4. Empty row batches return the empty output without launching a kernel. CPU callers use the Torch reference fallback; the NPU path uses the registered `PrivateUse1` custom op.
- **Device dispatch and validation**: The row-pair selector enables A2/A3/A5. The current main-based operator and integrated-model evidence reported in this PR is from A3; this does not establish current A2/A5 device coverage.

### Row-pair and fused-norm variants

- `_hc_combine_final_rowpair`: Selected on the supported A2/A3/A5 path for full block-output rows with at least 16 rows, at most 8 channels and group width at most 4096. These named limits bound the tuning regime, not the valid interface. The kernel handles odd final rows and independent row strides; neither even row counts nor fully contiguous tensors are required. Small-row calibration favors the stream-tiled path, while unrolling 9 channels is slower in the measured A3 case. Widths outside the bounded regime retain the general path. Device evidence applies only to the explicitly tested hardware/revision.
- `_hc_combine_final_norm` / `_hc_combine_final_norm_segmented`: Fuses final-weight residual combine with grouped Gemma RMSNorm (`rows >= 80` selects the 2-segment reduction variant) for ACLGraph-captured `AscendTextGatedResidual.combine_and_mix` (`rows <= 256`), paired with `_hc_down_silu_inject` for merged down/injection activation.

### Deferred MoE addition

With `ascend_fusion_config.fuse_moe_hc_add` enabled, `combine_final` also accepts
a `(shared, routed)` pair. Both tensors must have the same shape, dtype and
device, with unit inner strides. The registered op takes the routed tensor
as an optional last argument. Both schedules add the two values in FP32 and
round the sum to the expert dtype before applying the gate. The general
schedule masks both loads for missing rows. The CPU fallback pads the sum
with zeros. Neither input is mutated.

Passing a routed pointer instead of `None` creates a separate Triton
specialization. Its row stride is independent of the shared stride.
`test_hc_combine_rowpair_cpu.py` exercises masked and row-pair address
calculations. `test_qwen4_exp_hc_fused.py` compares the NPU path against
a materialized sum and checks graph replay with updated addends.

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
- The model path is inference-only. The registered fake implementation supplies output metadata for graph tracing. No Triton warmup registration is used.
- `GROUP_DIM`, `HC_COUNT`, `HAS_INJECTION`, and `BLOCK_SIZE` are compile-time parameters. Qwen4Exp fixes `C=4` and `H=2560`, so these do not vary with token count. `M` controls the launch grid and does not enter a `constexpr`; `injection=None` versus a tensor creates a separate specialization. Input pointer dtypes and compiler/device settings can also affect Triton cache reuse. The operator does not use autotuning.

## Origin and Differences

The wrapper selects the row-pair/channel-reuse implementation when the device
is A2/A3/A5, `rows >= 16`, `block_rows == rows`, `hc_count <= 8` and
`group_dim <= 4096`, after validating the common input contract. There is no
dtype condition in this selector, and no requirement for `hc_count == 4` or
`group_dim == 2560`; those are Qwen4Exp's production dimensions, not dispatch
restrictions. BF16, FP16 and FP32 inputs can all take the row-pair path.
Each program reuses block-output values across the HC channels. Inputs outside
the selector's bounded regime retain the general stream-tiled implementation.
Both paths honor input row strides, optional final injection weights,
FP32 arithmetic and out-of-place output.

`test_qwen4_exp_hc_moe_tiling.py` covers this specialization and fallback with empty,
decode-sized and prefill-sized batches, strided rows and multiple dtypes.
This added coverage does not turn the historical A3 measurements below into
validation results for the current main-based revision.

- **Origin**: Developed for the Qwen4Exp AscendC `TextGatedResidual` integration. It is not copied from the upstream logits-based combine kernel.
- **Differences**:
    - The upstream/Triton HC combine consumes injection logits and applies `2 * sigmoid(logits / hc_count)`. `TextGatedResidual` returns final injection weights, so this helper multiplies by them directly to avoid transforming them twice.
    - It combines the pending block output and final weights in one Triton kernel, leaving checkpoint handling and HC mix orchestration in the model adapter.

## Test Cases

The integration test uses Qwen4Exp's production dimensions (`C=4`, `H=2560`, BF16) and representative token counts. It compares the integration and final-weight combine against Torch references, and covers empty rows, absent/present injection, invalid shapes and strides, and the CPU reference fallback. Deterministic final-weight cases retain exact comparisons. The fused HC mix comparisons use the repository's dtype-specific `assert_dcp_close` criterion: at least 99% of elements must meet its absolute/relative tolerance, and the maximum absolute error must satisfy its dtype-specific cap.

`test_qwen4_exp_hc_moe_tiling.py` separately covers BF16, FP16 and FP32 with empty, small and large batches, strided rows, and absent/present injection. On A3, rows 31 and above in that table satisfy the row-pair selector; rows 0 and 1 exercise the general/empty path. These tiling comparisons use `atol=rtol=1e-5`.

Historical validation: the relocated module and model adapter passed all 18 cases on A3 with the pinned vLLM `0.33.0+empty` runtime (`4ba787ec`). The executed source files were checked against PR revision `25b9290a224711c2cf2eae49056b567aa747a02c` by SHA256. This historical run is distinct from the later main-based validation reported in the PR.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_hc_fused.py
```
