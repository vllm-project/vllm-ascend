# GDN gated RMSNorm with a packed Z gate

## Description

- **Function** — Normalize the recurrent GDN output and apply its gate in one
  Triton kernel. The kernel reads Z from the original QKVZ projection and writes
  a dense BF16 activation for the output projection.
- **Formula** — For token `t`, head `h`, and feature `d`, read
  `z[t, h, d] = qkvz[t, (z_head_offset + h) * D + d]` and set
  `rms[t, h] = rsqrt(mean(x[t, h, :] ** 2) + eps)`. Compute
  `y[t, h, d] = bf16(x[t, h, d] * rms[t, h] * weight[d] * gate(z[t, h, d]))`.
  The gate is SiLU or sigmoid. The kernel
  evaluates the normalization and gate in FP32.
- **Algorithm flow** — Map each kernel row to its token and local head, use the
  input strides to locate X and Z, and reduce across the feature dimension.
  Write each head directly into its dense output row.
- **Supported modes** — Atlas A3 and A5 Qwen GDN with a non-interleaved QKVZ
  projection. The model uses the existing gated norm path for other layouts
  and devices.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | GDN result | BF16 | `[T, H, D]`, unit feature stride |
| `qkvz` | Input | Packed projection with Z as its final `H` heads | BF16 | `[T, (z_head_offset + H) * D]`, unit feature stride |
| `weight` | Input | RMSNorm weight reused across heads | Model weight dtype | Dense `[D]` |
| `eps` | Attribute | Epsilon added to the mean square | Python float | Scalar |
| `z_head_offset` | Attribute | Number of heads preceding Z in the packed projection | Python int | Scalar |
| `activation` | Attribute | Gate activation | Python string | `silu`, `swish`, or `sigmoid` |
| `output` | Output | Gated normalized activation | BF16 | Dense `[T, H * D]` |

## Constraints

- `T` is the token count, `H` is the number of local value heads, and `D` is
  the value head size. Inputs share an NPU device and have a unit feature
  stride. Token rows may be padded or broadcast, and the X head dimension
  may be strided.
- The Qwen fast path requires `D = 128`, a non-interleaved BF16 QKVZ
  projection, and RMSNorm before the gate with no bias or grouping. The
  standard norm handles other cases, including PCP and token counts for
  which the signed 32-bit packed offset bound cannot be proved.
- A zero-token input returns a dense empty output without launching a
  kernel. The operator does not mutate the input tensors.
- The functional operator allocates the output and kernel scratch inside
  its dispatch. The fake implementation returns matching shape, dtype,
  device, and layout metadata for graph tracing.
- The head count, Z head offset, activation, and tile sizes are compile-time
  parameters. `X_STRIDED_TOKENS` keeps a simple addressing path for dense token
  rows and a separate variant for padded and broadcast rows. The runtime
  `x_token_stride` skips value and alignment specialization. Changing its
  value within the same variant and scalar type reuses that variant.
  Pointer dtype and alignment class, scalar type, and compiler settings
  can still affect specialization. Eager and graph modes use the same
  wrapper.

## Origin and Differences

- **Origin** — Extends the existing [gated norm kernel](../layernorm_gated.py)
  with packed QKVZ addressing and a functional wrapper.
- **Integration** — The [Qwen GDN forward path](../../../attention/gdn.py)
  passes its recurrent output and the original projection directly to the
  wrapper. The graph keeps the output and scratch allocations inside the
  norm operation, avoiding materialization of the flattened Z gate and
  copies of temporary output buffers.

## Test Cases

The single-card tests compare with the existing BF16 gated RMSNorm on a
materialized Z tensor and check the FP32 reference formula with BF16
`rtol = atol = 2^-6`. The contribution criteria require at least 99% of
elements within the combined tolerance and a maximum absolute error of at
most 1. The tests cover the 120-token Qwen TP4 and 300-token TP2 shapes, a TP8
shape, empty and single-token inputs, padded views, and broadcast token
rows. Graph replay is checked before and after changing the inputs.
FakeTensor cases cover output metadata and the forward-path fallback for
symbolic token counts.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_gdn_rms_norm_packed_z.py
```
