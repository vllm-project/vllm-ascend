# Indexed gated RMSNorm for GLM KDA

## Description

- **Function**: Apply per-head gated RMSNorm and select token rows in one kernel.
  The GLM caller is `Glm5NextKDA` in `models/glm5next/kda.py`. It passes
  `pcp_context.padded_gather_idx` to the shared `rms_norm_gated` implementation.
- **Formula**: For output token `m`, head `h` and feature `d`, let
  `t = token_indices[m] % T`. The sigmoid-gated result is
  `y[m,h,d] = (x[t,h,d] / sqrt(mean(x[t,h,:]^2) + eps) * weight[d] + bias[d]) * sigmoid(g[t,h,d])`.
  An absent weight is one; an absent bias is zero.
  The existing activation argument also supports SiLU and Swish.
- **Algorithm flow**: Map an output token to its input token, retain the head
  coordinate, load the features and gate, reduce the squared features in FP32,
  apply affine parameters and the gate, and store directly in selected order.
  This avoids a separate output indexing kernel and its intermediate tensor.
- **Supported modes**: The shared Triton implementation supports Atlas A2/A3.
  The AIV projection integration is enabled on Atlas A3. Other product families
  retain their existing dispatch; no new support is claimed here.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Attention output `[..., T, H, D]` | FP16/BF16 in this integration | Dense ND |
| `g` | Input | Gate with the same logical token/head/features | Same as `x` | Dense ND or packed BFG view |
| `weight` | Input, optional | Per-feature scale, shape `[D]` | Same as `x` | ND |
| `bias` | Input, optional | Per-feature shift, shape `[D]` | Same as `x` | ND |
| `token_indices` | Input, optional | Output-to-input token mapping `[M]` | int32/int64 | ND; contiguous conversion if needed |
| `eps` | Attribute | RMS denominator stabilization, default `1e-6` | Scalar float | N/A |
| `activation` | Attribute | Existing gate activation; GLM uses `sigmoid` | String | N/A |
| `residual`, `prenorm`, `out` | Attribute/Input | Must be `None`, `False`, `None` for indexed execution | Existing wrapper types | N/A |
| `y` | Output | Selected output `[..., M, H, D]` | Same as `x` | Contiguous ND |

## Constraints

- Indexed execution requires one-dimensional integer indices and `x.ndim >= 3`.
  Valid indices lie in `[-T, T)`; negative indices and repeated indices are
  supported. The head axis is never indexed. Empty selections return an empty
  output without launching the indexed kernel.
- The fused path accepts contiguous `[T,H,D]` or `[1,T,H,D]` inputs with `D <= 512`.
  A packed gate must have feature stride one, head stride `D`, and token stride
  `H + 2*H*D`, matching the BFG projection. General batches and layouts use the
  original normalization followed by token indexing.
- GLM currently uses a head dimension of 128 and BF16 core attention output.
  FP16 is also covered for the shared operator. `H` depends on the model's
  configured linear head count and TP/PCP partitioning.
- Indexed execution cannot combine with residual, prenorm or caller-owned
  output. Weight and bias, when present on the fused path, have shape `[D]`.
- Index buffers already on the input device and contiguous are reused. The
  kernel narrows loaded token indices internally. Address arithmetic uses int64
  when any input/output/packed-gate span reaches `2**31` elements.
- Graph replay requires the usual stable tensor storage and capture-compatible
  caller. This change adds no allocation-free output argument for indexed mode.

### JIT specialization

`layer_norm_gated_fwd_kernel` declares `T`, `Y_ROWS`, `eps`, `G_ROW_STRIDE` and
`G_COL_STRIDE` in `do_not_specialize`. Token-count and selected-count changes
within a tile bucket therefore do not by themselves require new variants.
The launch grid depends on the selected row count and does not specialize the
kernel.

`D`, `H`, `BD`, `BT`, activation, layout flags, statistics/padding flags,
normalization mode and address width are compile-time parameters. Pointer
dtypes, index presence/dtype, and residual/affine heuristics also distinguish
variants. The row tile is 4 for at most 256 input head rows, 16 for at most
768 rows, and 32 otherwise; `D > 256` caps it at 16. Crossing those boundaries
can compile a new variant. The indexed kernel has no autotuning decorator.
Cache observations must distinguish these intentional variants from token-only
recompilation, and distinguish operator replay from model service startup.

## Origin and Differences

- **Origin**: Extends `rms_norm_gated` and `layer_norm_gated_fwd_kernel` in
  `vllm_ascend/ops/triton/kda/kda.py`.
- **Differences**: Adds optional token selection during normalization, preserving
  head identity and packed-gate strides. GLM PCP can write the token order needed
  by its output collective directly. Existing non-indexed callers keep their
  contract.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_glm_kda_indexed_norm.py
pytest -sv tests/e2e/nightly/single_node/ops/multicard_ops_a3/test_glm_collective_matmul.py
```

The device regression uses FP16/BF16 and int32/int64 indices, dense and packed
gates, rank-three and rank-four inputs, repeated/negative/non-contiguous indices,
empty output and batch-two fallback. It covers both row-tile boundaries and a
4096-token input selecting 512 PCP rows. These are contract and boundary shapes;
the head-count cases do not assert a particular model checkpoint configuration.

The FP32 reference preserves the original rounded input values. At least 99%
of elements must satisfy `abs(error) <= atol + rtol * abs(reference)`, with
`rtol = atol = 2**-9` for FP16 and `2**-6` for BF16. Maximum absolute error must
also be at most 0.1 and 1.0 respectively. Input, gate, weight and index storage
contents must remain unchanged.

The A3 distributed regression exercises actual AllGatherMatmul and
MatmulReduceScatter with 2/4/8 ranks, both dtypes, and K=256/1024. It checks request
order against separate HCCL collectives and FP32 matmul, and verifies that the
fused device functions ran. It requires the corresponding number of NPU devices.
Dedicated nightly entries `glm-kda-indexed-norm` and
`glm-kda-collective-matmul` run the single-card and multi-card tests. The latter
uses an eight-device A3 runner to cover all three group sizes.
