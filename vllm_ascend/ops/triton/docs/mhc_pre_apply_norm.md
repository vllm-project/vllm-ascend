# mhc_pre_apply_norm

## Description

GLM-5.3-Flash applies the newly computed pre-mix to the current residual.
DeepGEMM-Ascend returns both tensors, but its normalized activation uses a
previous pre-mix. This kernel replaces that activation before attention or FFN.
It targets Ascend 950PR and 950DT.

Each program handles one token. It accumulates four weighted streams in FP32,
rounds once to BF16 as in HcPre and evaluates RMSNorm in FP32.

```text
v = bf16(sum(pre[i] * state[i] for i in 0..3))
out = bf16(v * rsqrt(mean(v ** 2) + eps) * weight)
```

## Parameters

| Parameter | Direction | Shape or meaning | Data type | Format |
| --- | --- | --- | --- | --- |
| state | Input | [T, 4, 4096] updated residual | BF16 | ND |
| pre | Input | [T, 4] current coefficients | FP32 | ND |
| weight | Input | [4096] RMSNorm weight | BF16 | ND |
| eps | Attribute | Positive RMSNorm epsilon | float | Scalar |
| out | Output | [T, 4096] caller-owned activation | BF16 | ND |

## Constraints

All tensors must be contiguous and on one device. The output must not alias
an input. Empty batches skip the launch. Only the grid depends on T. Warm up
before graph capture. The enclosing custom op allocates all four results.

## Origin and differences

This kernel implements the stream reduction in vLLM's `mhc_pre_torch`
together with RMSNorm. It reuses the private activation buffer allocated by
DeepGEMM and leaves the deferred post and combination coefficients unchanged.

## Test cases

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_glm5next_deepgemm_mhc.py
```
