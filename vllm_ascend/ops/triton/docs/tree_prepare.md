# Packed GDN inputs for tree verification

## Description

`prepare_tree_verify` normalizes the query and key vectors and computes
the two GDN gates in one Triton launch. The subsequent tree Verify kernel
shares these results across value heads and value tiles. On Ascend 910 it reads V from
the convolution output. On 950 it keeps this view for up to 64 packed
tokens, then copies V once to reduce repeated strided loads. The threshold
uses the captured token count, including padding. The operator never writes its inputs.

```text
norm(x) = x / sqrt(sum(x * x) + 1e-6)
z = a + dt_bias
g = -exp(a_log) * softplus(z, threshold=20)
beta = sigmoid(b)
```

The reductions and gates use FP32 arithmetic. Normalized vectors and beta
are rounded to BF16 before Verify. Programs process 32 query or key vectors
or a gate tile of 64 tokens by eight heads. Token and block counts are
runtime arguments. Head counts and dtypes can select new JIT variants.

## Parameters

Let `T` be the number of tokens, `HK` the number of key heads per rank,
`HV` the number of value heads per rank and `D` the head dimension.

| Parameter | Direction | Description | Data type | Layout |
| --- | --- | --- | --- | --- |
| qkv | Input | Packed convolution result | BF16 | T, (2 HK + HV) D |
| a, b | Input | Gate projections | BF16 | T, HV |
| a_log | Input | Log scale | FP32 | HV |
| dt_bias | Input | Gate bias | BF16 or FP32 | HV |
| num_k_heads, num_v_heads, head_dim | Input | HK, HV and D | int | Scalars |
| q, k | Output | Normalized vectors | BF16 | 1, T, HK, D |
| v | Output | Values, possibly aliasing qkv | BF16 | 1, T, HV, D |
| g | Output | Log decay | FP32 | 1, T, HV |
| beta | Output | Update gate | BF16 | 1, T, HV |

## Constraints

The caller selects pure tree RecoverSSM decode with equal key and value
dimensions. Inputs must be contiguous on the same NPU, with `T > 0`,
`D = 128` and `HV = 3 * HK` divisible by eight. Unsupported layouts return
`None` before allocation. Mixed batches keep their existing token selection.

## Origin and Differences

The [comb-tree verifier](https://github.com/vllm-project/vllm-ascend/pull/23879)
computes gates and normalizes Q/K inside Verify. This implementation moves
that work into one launch shared by all value heads and tiles. It combines
the gate computation from
[fused GDN gating](../fused_gdn_gating.py) with the L2 normalization used
by the GDN attention layer. The existing unpacked path remains the fallback.

## Test Cases

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_tree_recoverssm_npu.py
```

## Example

```python
inputs = prepare_tree_verify(qkv, a, b, a_log, dt_bias, 8, 24, 128)
if inputs is not None:
    q, k, v, g, beta = inputs
```
