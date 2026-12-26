# GLM-5.3-Flash Split-K mHC

## Description

The GLM-5.3-Flash decoder calls `torch.ops.vllm.glm5next_mhc_post_pre_rmsnorm`
to finish the previous residual mixing step, calculate the next mixing
coefficients and normalize the next sublayer input. The optimized path targets
Ascend A2. Other device families retain the native model path.

For each row and output stream j, the mixed residual is
`r[j] = post[j] * x + sum_i(comb[i,j] * residual[i])`. The projection of
the flattened four streams is scaled by their inverse RMS. The first eight
channels feed the pre and post sigmoid gates. The last 16 channels form a
4 × 4 matrix normalized by Sinkhorn iterations. The pre gates combine the
streams into one BF16 vector before the final weighted RMSNorm.

## Parameters

All inputs are required. T is the local row count, H is 4096. The model
passes dense tensors on the same device. The operator allocates new outputs
and leaves all inputs unchanged.

| Parameter | Direction | Description | Data type | Layout |
| --- | --- | --- | --- | --- |
| `x` | Input | Previous sublayer output | BF16 | [T, H] |
| `residual` | Input | Residual streams | BF16 | [T, 4, H] |
| `post`, `comb` | Input | Previous mixing coefficients | FP32 | [T, 4, 1], [T, 4, 4] |
| `hc_fn_fp32`, `hc_fn_bf16` | Input | Original and rounded projections | FP32, BF16 | [24, 4H] |
| `hc_fn_kn32` | Input | Transposed rounded projection with eight zero columns | BF16 | [4H, 32] |
| `hc_scale`, `hc_base` | Input | Gate scales and offsets | FP32 | [3], [24] |
| `norm_weight` | Input | RMSNorm weight | BF16 | [H] |
| `rms_eps`, `hc_eps` | Attribute | Positive normalization and mixing epsilons | float | Scalar |
| `sinkhorn_iters` | Attribute | Number of row/column normalizations, 20 in this model | int | Scalar |
| Mixed residual | Output | Updated streams | BF16 | [T, 4, H] |
| Next post and comb | Output | Updated coefficients | FP32 | [T, 4, 1], [T, 4, 4] |
| Normalized input | Output | Next sublayer input | BF16 | [T, H] |

## Constraints

The layer requires four residual streams, post multiplier 2, matching RMS
epsilons and initialized packed weights. The MTP layer skips packing. Loading
new weights updates both nonpersistent buffers in place to preserve graph
addresses. Checkpoint projections remain FP32 for native execution.

The custom op checks T at runtime so one compiled model can handle both
prefill and decode. T=1–4 uses vector projection with 32 K splits for up
to two rows and 16 otherwise. T=5–192 uses Cube with 16, 32 or 64 rows
per tile at the 16 and 64 row boundaries. K is split 16 ways through
32 rows and eight ways above that. Larger inputs use native HcPost,
HcPre and RMSNorm. Tile sizes, split counts and Sinkhorn iterations
specialize the kernels. There is no separate warmup registry entry.

## Origin and Differences

Adapted from [vLLM Ascend PR #27204](https://github.com/vllm-project/vllm-ascend/pull/27204)
for the A2 GLM-5.3-Flash configuration. The A2 path switches to Cube at
five rows and reduces only the relevant channels for each gate. BF16
projection weights and a different reduction order can change rounding.

## Test Cases

CPU tests check eligibility, runtime dispatch, fake output metadata and
weight reload. The single-card test compares all four outputs to the native
Ascend operators at the dispatch and tiling boundaries. It uses matching
rounded weights, the repository's BF16 and FP32 tolerance criteria, and
exact comparison on native fallback.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m pytest -q tests/ut/models/test_glm5next_mhc.py
python3 -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_glm5_next_mhc.py
```
