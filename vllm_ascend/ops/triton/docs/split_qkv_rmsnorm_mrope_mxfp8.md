# Split QKV, RMSNorm, MRoPE and MXFP8 cache writes

## Description

- **Location** — `linearnorm/split_qkv_rmsnorm_mrope_mxfp8.py`.
- **Function** — `triton_split_qkv_rmsnorm_mrope_mxfp8` prepares the TND input
  for Quant Flash Attention (QFA) from a packed projection.
  `triton_qfa_sigmoid_mul` gates the result into a separate output buffer.
- **Formula** — Q and K use `MRoPE(x * rsqrt(mean(x**2) + eps) * (1 + w))`.
  The effective weight and rotated values round to BF16. Q and K use dynamic
  MX scaling over groups of 32 channels. V uses its static reciprocal scale.
  E4M3 payloads saturate at ±448. The output is the attention result multiplied
  by the BF16-rounded sigmoid of the gate.
- **Algorithm** — One launch splits Q and gate, reads rotary rows from position
  IDs, normalizes and rotates Q/K, quantizes Q/K/V and writes K, K scales and V
  to PA_NZ slots. Aligned runs of 16 slots use tiled stores. Other runs use
  masked scatter. A second launch after QFA gates only the live output rows.
- **Supported mode** — Ascend 950 eager MXFP8 prefill. The runner populates
  static V scales. The C8 backend runs QFA and coordinates KV transfer.

## Qwen3.5 dispatch

`AscendQwen3NextAttention.forward` in [the Qwen3.5 worker patch](../../../patch/worker/patch_qwen3_5.py)
checks the projected QKV before gathering rotary rows. The fast path requires
eager causal MXFP8 prefill, an owned cache, interleaved MRoPE and an output
gate. It supports a local cache or a MooncakeConnectorV2 producer. The model
uses the backend's TND prefill threshold and passes only live rows to
`plan_mxfp8_prefill`. This wrapper validates the inputs and returns a callable
that runs the same kernel as `triton_split_qkv_rmsnorm_mrope_mxfp8`.

A rejected plan leaves the connector and cache untouched. The existing
attention path handles short inputs, decode, MTP, graph execution, shared KV,
unsupported transfer configurations and incompatible layouts. After successful
validation, `AscendC8MXFPAttentionBackendImpl.run_packed_mxfp8_prefill` waits
for KV, launches preparation, notifies the connector, runs QFA and saves the
layer. Failures propagate without retrying the step. The backend returns the
native TND view and the gate tensor to the model.

`apply_qfa_output_gate(attention, gate, *, padded_tokens)` passes the TND view
directly to `triton_qfa_sigmoid_mul`. It allocates the projection input, zeros
only the padded tail and returns a flat BF16 view of shape
`[padded_tokens, H * 256]`. The live input rows are never copied into an
intermediate attention buffer. The model applies its usual output projection.

## Parameters

T is the live token count, H the local query head count and K the local KV head count.
All preparation arguments except `out` are required.

| Parameter | Direction | Meaning | Data type | Shape or layout |
| --- | --- | --- | --- | --- |
| x | Input | Per-head query and gate pairs followed by K then V | BF16 | [T, 512 × (H + K)] |
| qw, kw | Input | Raw RMSNorm weights | BF16 | [256] each |
| positions | Input | Shared or per-axis position IDs | INT32 or INT64 | [T] or [3, T], unit last stride |
| table | Input | Concatenated cosine and sine rows | BF16 | [positions, 64] |
| inv | Input | Per-channel V reciprocal scales | BF16, FP16 or FP32 | [256 × K] |
| slots | Input | Owned cache slots | INT32 or INT64 | [T] |
| cache | In/out | K, K scales, V and static V scales in packet order | E4M3 payloads and byte scales | PA_NZ with 512-token pages |
| hq, hk | Attribute | H and K | Integer | Scalars |
| eps | Attribute | RMSNorm epsilon | Float | Scalar |
| sections | Attribute | Three interleaved MRoPE half-widths | Integers | Sum of 32 |
| out | Output | Optional tuple of Q, scales and gate | E4M3, UINT8, BF16 | [N, H, 256], [N, H, 4, 2], [N, 256 × H], N ≥ T |

Preparation returns the live T rows of Q, scale bytes and gate. Without `out`
it allocates these three tensors. Unsupported layouts return `None` before
any output or cache write.

`triton_qfa_sigmoid_mul(x, gate, out)` takes BF16 attention results [T, H, 256],
a BF16 gate [T, 256 × H] and a BF16 destination [N, H, 256] with N ≥ T.
It returns the destination and raises `ValueError` for incompatible layouts.

## Constraints

- T ≥ 1024 for preparation. Supported (H, K) pairs are (4, 1), (8, 1), (8, 2)
  and (16, 1). Head and rotary widths are 256 and 64.
- Use contiguous tensors on one device except for the specified position and
  cache strides. Inputs must be finite, position IDs valid and live slots unique.
  Negative slots skip writes. Each reusable output needs independent storage
  separate from inputs and cache. Reuse only after prior consumers finish.
- Token count, page count, packet pitch, position stride and table length are
  runtime values. Head counts, rotary sections and epsilon specialize the kernel.
  Graph capture and KV-sharing consumers are outside the supported path.

## Origin and Differences

The packed path builds on #27214 and the 16:1 layout in #27521.
Position lookup and slot checks run inside the preparation kernel.
The gate writes directly to a separate padded destination without a copy
or an in-place update of the attention input.

## Test Cases

CPU tests check buffer reuse, capacity, aliasing, layout rejection and packet
pitch forwarding. Ascend 950 tests compare Q and scale bytes, gate and raw
cache against split QKV, native quantization and cache scatter. The BF16 gate
must satisfy `rtol=0.008` and `atol=1e-5` at every element, with a maximum
absolute error of 1.0. Padding must be unchanged.

At the 1,024-token threshold, the 4/1 layout covers all 12 combinations
of INT32/INT64 positions, INT32/INT64 slots and BF16/FP16/FP32 reciprocal
scales with both contiguous and fragmented mappings. The scale values are
exactly representable in all three dtypes for comparison with the native
BF16 reference. A negative final slot must leave the corresponding cache
bytes unchanged. The reference scatters only the valid rows.

```bash
pytest -q tests/ut/patch/worker/test_qwen3_5_mxfp8_prefill.py
pytest -q tests/ut/ops/triton/test_split_qkv_rmsnorm_mrope_mxfp8.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_split_qkv_rmsnorm_mrope_mxfp8.py
```

## Example

```python
from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope_mxfp8 import (
    triton_qfa_sigmoid_mul,
    triton_split_qkv_rmsnorm_mrope_mxfp8,
)

prepared = triton_split_qkv_rmsnorm_mrope_mxfp8(
    x, qw, kw, positions, table, inv, slots, cache,
    hq=16, hk=1, eps=1e-6, sections=(11, 11, 10),
    out=(q_buffer, scale_buffer, gate_buffer),
)
if prepared is not None:
    q, scales, gate = prepared
    attention = run_tnd_qfa(q, scales, cache)
    triton_qfa_sigmoid_mul(attention, gate, output)
```
