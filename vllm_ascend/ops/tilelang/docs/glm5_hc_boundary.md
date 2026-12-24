# GLM-5.3-Flash Fused mHC Post-Pre

## Description

- **Function** — At the attention or FFN boundary, update the four residual streams and prepare the next sublayer input. [Glm5NextDecoderLayer.hc_post_pre](../../../models/glm5next/model.py) calls `torch.ops.vllm.glm5_tilelang_hc_boundary` on eligible workers.
- **Supported products** — Ascend 950PR and 950DT.
- **Formula** — For a token with residual matrix `R`, sublayer output `x`, incoming vector `p` and incoming combination matrix `C`, compute `U = BF16(Cᵀ R + p xᵀ)`. The 24 projection values are `z = W flatten(U) / sqrt(mean(U²) + rms_eps)`. The first four logits produce `g = sigmoid(scale[0] * z[:4] + base[:4]) + hc_eps`. The next four produce `new_post = 2 * sigmoid(scale[1] * z[4:8] + base[4:8])`. Apply 20 Sinkhorn iterations to the remaining 4 × 4 logits after scaling by `scale[2]` and adding `base[8:]`. The collapsed input is `BF16(gᵀ U)`. Apply RMSNorm with `gamma` and `norm_eps` when `apply_norm` is true.

### Algorithm flow

1. Each `T.MixedKernel` block processes up to 16 token rows at a time. Two Vector subcores compute HCPost in FP32, round the residual to BF16 and write it to the output. They also send the rounded values to Cube through compact NZ buffers. Cube projects them using HF32 inputs and FP32 accumulation.
2. Each projection covers a contiguous segment of the flattened residual. For single-vector square reductions a block reuses the five input vectors across two output streams. Each stream has its own Cube accumulator and a separate buffer per 512-column panel. Wider reductions keep the streams independent. For short, evenly sized chunks the kernel unrolls both loops while keeping a separate horizontal sum per chunk. Cube writes the 24 projection values directly to global memory. Vector computes the square sum in HCPre reduction order and writes the remaining eight columns. The second kernel reads the sum from column 24.
3. Up to 64 Vector blocks reduce the partial projections, compute the gates and run Sinkhorn. Four accumulators sum segments by index modulo four and merge as `(0 + 3) + (1 + 2)`. The kernel rounds the collapsed input to BF16 before optional RMSNorm.

The updated residual also feeds the next boundary. The only inter-kernel scratch tensor holds FP32 partial projections. Each call allocates its own tensor. ACL Graph retains the captured allocation.

| Local rows M | Scratch shape | Bytes per token |
| --- | --- | --- |
| 1–256 | [M, 32, 32] | 4,096 |
| 257–512 | [M, 16, 32] | 2,048 |

## Parameters

All tensors are contiguous on the current NPU. M counts local token rows after padding. Inputs are read-only.

| Parameter | Role | Description | Data type | Shape |
| --- | --- | --- | --- | --- |
| `x` | Input | Attention or FFN output | BF16 | [M, 4096] |
| `residual` | Input | Incoming streams | BF16 | [M, 4, 4096] |
| `post` | Input | Sublayer output scales | FP32 | [M, 4, 1] |
| `comb` | Input | Source-to-destination coefficients | FP32 | [M, 4, 4] |
| `weight` | Input | Projection W | FP32 | [24, 16384] |
| `scale`, `base` | Input | Logit scales and offsets | FP32 | [3], [24] |
| `gamma` | Input | RMSNorm weight | BF16 | [4096] |
| `iterations` | Attribute | Sinkhorn iterations, fixed at 20 | int | Scalar |
| `rms_eps`, `hc_eps`, `norm_eps` | Attribute | Model epsilons for projection, mixing and final normalization | float | Scalar |
| `apply_norm` | Attribute | Apply RMSNorm inside the second kernel, default true | bool | Scalar |
| `updated` | Output | Updated streams U | BF16 | [M, 4, 4096] |
| `new_post`, `new_comb` | Output | Coefficients for the next HCPost | FP32 | [M, 4, 1], [M, 4, 4] |
| `y` | Output | Next sublayer input | BF16 | [M, 4096] |

## Constraints

Eligible Ascend 950 workers use TileLang automatically. The implementation requires the Ascend TileLang backend, JIT warmup, BF16 activations, four streams, hidden size 4096, 20 Sinkhorn iterations and post multiplier 2. Batch-invariant execution uses native HC operators. KV producers with prefill context parallel size greater than one keep native HCPost and HCPre to preserve the HCPre reduction order. Standalone HCPre at the first layer, final HCPost and draft layers are unchanged.

At a pipeline boundary, a decoder layer that receives `post` and `comb` fuses the deferred HCPost with its attention HCPre. If the sender has already applied HCPost, the receiver runs only HCPre on the completed streams. A stage without decoder layers forwards the incoming state. The attention-to-FFN boundary remains eligible for fusion in either case.

Quantized dense FFNs that pass a projection to `maybe_fused_rms_norm_quant` keep RMSNorm outside the operator. This preserves the explicit MXFP8 activation and scale output consumed by the linear layer. Other eligible boundaries fuse RMSNorm.

| Local rows M | Fused boundary dispatch on eligible workers |
| --- | --- |
| 0 | Return empty outputs without launching HC kernels. |
| 1–512 | TileLang for both paths. |
| Above 512 | Native HCPost and HCPre on both paths. |

The custom op selects the implementation at runtime so one dynamic graph can cover both paths. Above 512 rows the native HCPre reduction order changes, which can affect BF16 rounding and MXFP8 scales. Unsupported layouts also use native HC operators. Views with a storage offset misaligned to 32 bytes are copied before launch. In the projection kernel, each Vector subcore reads, updates and writes only its valid rows. SIMD zeroes the unused rows of the on-chip Cube input. Both subcores participate in every handoff, even when one has no valid rows. For more than 32 rows, up to 32 persistent Cube blocks reuse the projection weights in L1.

| Local rows M | Projection segment | Square reduction chunk | Rows per Vector block in the second kernel |
| --- | --- | --- | --- |
| 1–32 | 512 | 512 | 1 |
| 33–48 | 512 | 320 | 1 |
| 49–64 | 512 | 256 | 1 |
| 65–80 | 512 | 192 | 2 |
| 81–128 | 512 | 128 | 2 |
| 129–256 | 512 | 64 | 4 |
| 257–384 | 1,024 | 64 | 3 |
| 385–512 | 1,024 | 64 | 4 |

The worker registers projection and mixing separately. Warmup traces `_BoundaryKernel.dispatch` over the supported tilings. At runtime the same method returns one `CompileKey` per stage, pairing the stage name with the factory arguments. Both stages specialize on the hidden size, split count and scratch width. Projection also uses the square reduction chunk. Mixing uses the row group, iteration count, epsilons and normalization mode. M remains dynamic.

Fused RMSNorm needs seven projection keys and five mixing keys. Quantized dense FFNs add five mixing keys for external RMSNorm. The per-device `AscendTileLangJitKernel` uses scalar factory arguments for compile-only warmup. Both stages resolve their executables from the native JIT cache before either stage launches. A missing specialization during ACL Graph capture raises an error. The custom op registers a FakeTensor implementation for `torch.compile`.

## Origin and Differences

The two TileLang kernels implement the GLM-5.3-Flash equations used by `npu_hc_post`, `npu_hc_pre_v2` and `npu_rms_norm`. Fusing HCPost with the next projection avoids a separate residual read for that projection. The residual and the collapsed input retain their BF16 rounding points. The projection reduction order can change low bits of the coefficients.

## Test Cases

The CPU tests cover dispatch, explicit norm-quant handoff and JIT registry behavior. The pipeline test checks the order of fused and standalone calls and the final output with one stage, two stages and empty stages. The single-card test compares eager execution and ACL Graph replay after changing the input against the three native operators. It checks the residual bitwise and applies the [operator accuracy thresholds](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md) to all four outputs.

```bash
pytest -q tests/ut/ops/tilelang/test_glm5_hc_boundary.py tests/ut/models/test_glm5next_mhc.py tests/ut/model_executor/warmup/test_glm5_hc_warmup.py
pytest -q tests/ut/models/test_glm5next_pp.py::test_tilelang_mhc_across_pipeline_stages
pytest -q tests/e2e/pull_request/one_card/test_glm5_hc_boundary.py
```

## Example

After attention, a quantized dense FFN keeps RMSNorm with its input quantizer.
For 113 BF16 rows of width 4096, the last 16-row tile has one valid row.
Both Vector subcores supply the Cube input, with zeros in the unused rows.
Only the valid row updates the residual and partial projections. The second
kernel returns the unnormalized input for the external RMSNorm.
[The graph test](../../../../tests/e2e/pull_request/one_card/test_glm5_hc_boundary.py)
checks the selected path and compares replay with native output after changing the input.
