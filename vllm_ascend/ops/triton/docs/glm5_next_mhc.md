# GLM-5.3-Flash deferred mHC and RMSNorm

## Description

- **Function**: combine the previous sublayer output with four residual streams,
  project the result into the next mixing coefficients and normalize the next input.
- **Formula**: for each token, compute `R = comb.T @ residual + post * x`.
  Project flattened BF16 R with the BF16 mixing weights and scale by its
  reciprocal RMS. Apply the learned scales and biases, sigmoid for the pre
  and post gates and Sinkhorn normalization for the mixing matrix. Round
  `pre @ R` to BF16 before the final weighted RMSNorm.
- **Algorithm flow**: for 1–12 local tokens the vector cores split the hidden
  dimension and reduce partial projections and sums of squares. For 13–192
  tokens a vector kernel materializes R and its squared norm, Cube computes
  eight partial projections, and a vector kernel reduces and normalizes them.
- **Supported modes**: Atlas A3, eager and full decode graphs.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| x | Input | Sublayer output | BF16 | [T, H] |
| residual | Input | Four streams | BF16 | [T, 4, H] |
| post, comb | Input | Deferred gates and mixing matrix | FP32 | [T, 4, 1], [T, 4, 4] |
| hc_fn_fp32 | Input | Native projection for long prefills in dynamic graphs | FP32 | [24, 4H] |
| hc_fn_bf16, hc_fn_kn32 | Input | Projection and padded transpose | BF16 | [24, 4H], [4H, 32] |
| hc_scale, hc_base | Input | Projection scales and biases | FP32 | [3], [24] |
| norm_weight | Input | RMSNorm weight | BF16 | [H] |
| rms_eps, hc_eps | Attribute | Positive normalization constants | float | Scalar |
| sinkhorn_iters | Attribute | Number of iterations | int | Scalar |
| residual, post, comb, y | Output | Fresh streams, gates, matrix and input | BF16, FP32, FP32, BF16 | Same shapes as residual, post, comb and x |

## Constraints

The model enables the fused kernels in `torch.ops.vllm.glm5next_mhc_post_pre_rmsnorm`
only for H = 4096, 1 ≤ T ≤ 192, four streams, post multiplier 2 and a
standalone RMSNorm sharing the projection epsilon. T counts rows **after**
sequence sharding. Weights are contiguous on the same device. The last eight
columns of the packed transpose are zero. Inputs are read-only. Each layer
keeps two sets of nonpersistent BF16 weights (3.5 MiB total) for graph replay.
Eager calls outside the token range use the model's native path directly.
A compiled graph can cover both long prefills and short decode batches.
The operator checks the actual token count at runtime and uses native
HcPost, HcPre and RMSNorm outside the fused range. Unloaded weights and
fused quantization always use the original model path.

## Origin and Differences

The operator implements the GLM model's deferred HcPost, HcPre and RMSNorm
sequence on Ascend. It keeps FP32 accumulation and uses BF16 projection
weights in place of the native FP32 weights. Compare with a tolerance.

## Test Cases

`pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_glm5_next_mhc.py`
