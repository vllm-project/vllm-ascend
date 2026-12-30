# `qsa_sigmoid_mul_` and `qsa_sigmoid_mul_quant`

## Description

- **Function**:
    - `qsa_sigmoid_mul_`: Apply the Qwen4Exp QSA attention output gate in place and
      clear rows outside a caller-specified live prefix.
    - `qsa_sigmoid_mul_quant`: Fuse the QSA output gate with per-token symmetric
      INT8 dynamic quantization (`PreparedLinearInput`) in a single Triton launch,
      eliminating the intermediate BF16/FP16 HBM round-trip and separate
      `npu_dynamic_quant` launch before W8A8 `o_proj`.
- **Formula**, for row `r` and column `c`:

  ```text
  gated[r, c] = cast_dtype(output[r, c] * sigmoid(gate[r, c]))  if r < num_actual_tokens
                0                                               otherwise

  # qsa_sigmoid_mul_quant (per-token symmetric INT8 dynamic quantization):
  amax[r]     = max_c |gated[r, c]|
  scale[r]    = amax[r] / 127.0          (0.0 when amax[r] == 0)
  quant[r, c] = clamp(nearbyint(gated[r, c] / safe_scale[r]), -127, 127)
                where safe_scale[r] = scale[r] if amax[r] > 0 else 1.0
  ```

- **Algorithm flow**: Launch one program per element or row tile. Load the output and
  gate for live rows, promote to FP32, evaluate sigmoid and multiplication, and
  store in the output dtype. Mask columns outside the row width. Invalid rows
  are written as zero without reading their input values.
- **Supported modes**: FP16, BF16 and FP32 NPU tensors, eager execution and NPU
  graph capture/replay. The production QSA optimization bundle is enabled on
  Ascend A2/A3/A5 only when all companion modules are available. Other devices or
  unsupported model configurations retain the existing QSA model path.
- **Production caller**: `AscendQwen4ExpQSAAttention.forward` in
  `vllm_ascend/models/qwen4_exp/qsa.py`, between attention and `o_proj`. When
  `o_proj` is a bias-free, `input_is_parallel=True`, W8A8 dynamic INT8
  `AscendRowParallelLinear` without a custom op and `width <= 2048` (non-MTP
  target layers), it calls `torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_quant`
  and passes the result as `PreparedLinearInput` to `o_proj` (dispatching to the
  fused Triton kernel for `rows <= 128` and falling back internally to
  `qsa_sigmoid_mul_` + `npu_dynamic_quant` for larger prefill batches without
  introducing Dynamo shape guards). Otherwise it calls
  `torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_`. Both paths pass the
  **physical row count**, because attention already zeros graph-padding output
  and projection writes the gate for every physical row. Reading live attention
  metadata during Dynamo profiling can incorrectly specialize this count to zero.

## Parameters

### `qsa_sigmoid_mul_`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `output` | Input/Output | Attention result, overwritten by its gated value | FP16/BF16/FP32 Tensor | `[rows, width]`, ND, inner stride 1 |
| `gate` | Input | Gate logits; unchanged | Same dtype/device/shape as `output` | ND, inner stride 1 |
| `num_actual_tokens` | Attribute | Length of the live row prefix; production uses `rows` | Python int | Scalar |

There is no return value, allocation or synchronization in `qsa_sigmoid_mul_`.
The custom-op schema declares `output` mutable; its fake implementation returns
`None` without running device code.

### `qsa_sigmoid_mul_quant`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `output` | Input | Attention result; unchanged | FP16/BF16 Tensor | `[rows, width]`, ND, inner stride 1 |
| `gate` | Input | Gate logits; unchanged | Same dtype/device/shape as `output` | ND, inner stride 1 |
| `num_actual_tokens` | Attribute | Length of the live row prefix; production uses `rows` | Python int | Scalar |
| `quant` | Output | Per-token symmetrically quantized activations | INT8 Tensor | `[rows, width]`, ND, contiguous |
| `scale` | Output | Per-token quantization scales (`0.0` for zero rows) | FP32 Tensor | `[rows]`, ND, contiguous |

`qsa_sigmoid_mul_quant` does not mutate its inputs; its custom-op schema has
`mutates_args=[]` and its fake implementation allocates empty `(quant, scale)`
outputs of matching shapes/dtypes for Dynamo/ACLGraph tracing.

## Constraints

- Both matrices reside on the same NPU and have identical supported dtype and
  shape. Their storage must not overlap; rows within either tensor must not
  overlap. The production caller allocates separate dense output and gate buffers.
- The last stride is one. Independent positive outer strides may include row
  padding. The wrapper checks matching shapes, inner strides and the tile-width
  limit. Device, supported dtype and live-prefix bounds are caller preconditions;
  the QSA caller provides matching buffers and uses the physical row count.
- `qsa_sigmoid_mul_` supports `width <= 8192` (covering TP1 width 6144).
  `qsa_sigmoid_mul_quant` requires `width <= 2048` (fitting a full row in UB for
  the single-pass row-wise `amax` reduction) and matching FP16/BF16 dtypes.
  Inside `qsa_sigmoid_mul_quant`, the fused Triton kernel executes for
  `rows <= 128` (measured NPUGraph decode speedup on Ascend 910B2C:
  `1.20x–1.84x` for `rows <= 64`, `1.07x` at `rows = 128`); larger prefill
  batches (`rows > 128`) fall back internally to `qsa_sigmoid_mul_` plus
  `torch_npu.npu_dynamic_quant` so the custom op remains shape-guard free under
  `torch.compile` and `VLLM_COMPILE`.
- `0 <= num_actual_tokens <= rows`. Empty rows or an empty width are a no-op.
- Live inputs are finite. No input-value assumption is made for invalid rows;
  even NaNs in those rows must produce exact zero output. Gate is never modified.
- Shape, layout and the Python row count are fixed during an individual graph
  capture. Input contents can change between replays. This interface does not
  read a device-side dynamic token count. Invoke the operator once for the
  intended configuration before graph capture to complete its initial compilation.
- Below 128 physical rows, use one row per program and
  `BLOCK_SIZE = next_power_of_2(width)` to retain decode parallelism. At 128 or
  more rows, dense inputs use flat 8192-element blocks, avoiding row-padding
  computation. Strided inputs group up to eight rows per program, with a budget
  of 8192 tile elements to bound local storage. The fixed eight-warp launch
  policy avoids autotuning during capture.
- This operator does not replace an upstream Triton kernel. Override-table
  registration and upstream signature/count tests are **N/A**.

## Origin and Differences

- **Origin**: Evolves the QSA output-gate kernel first introduced in PR #24537.
  The computation is the existing expression `output * torch.sigmoid(gate)`.
  The Ascend implementation adds no new model computation or weights.
- **Differences**:
    - `qsa_sigmoid_mul_` fuses sigmoid, multiplication and optional invalid-row
      clearing into one launch using FP32 intermediate arithmetic, writing in place.
    - `qsa_sigmoid_mul_quant` additionally fuses per-token symmetric INT8 dynamic
      quantization into the same UB pass, rounding through `output.dtype` before
      computing `scale = tl.div_rn(amax, 127.0)` and
      `nearbyint(tl.div_rn(x, safe_scale))` (guarding `safe_scale` on `scale > 0.0`
      to avoid FTZ subnormal division-by-zero) to match two-step
      `qsa_sigmoid_mul_` + `torch_npu.npu_dynamic_quant`.
- **Compatibility**: The model selects this implementation through its
  capability and input-contract checks. Unsupported configurations retain the
  established QSA path.

## Test Cases

The reference evaluates `output.float() * sigmoid(gate.float())` for live rows,
casts to the output dtype, and sets remaining rows to zero. At least 99% of
elements must satisfy `abs(actual - reference) <= atol + rtol * abs(reference)`;
all elements must meet the maximum absolute error limit:

| Output dtype | rtol | atol | Maximum absolute error |
| --- | --- | --- | --- |
| FP16 | `2^-9` | `2^-9` | 0.1 |
| BF16 | `2^-6` | `2^-6` | 1 |
| FP32 | `2^-10` | `2^-16` | 0.01 |

Padding zeros, unmodified gate and row-padding storage are compared exactly.
Cases use Qwen3.8-Flash-Next's 24 query heads and head dimension 256: widths
768/1536/3072/6144 for TP8/4/2/1. Rows cover single-token decode, MTP3 verification,
graph padding and chunked prefill, including empty inputs, partial/all/zero live
rows, extreme gate logits, independent row strides, graph replay and the real
registered custom op under fullgraph Dynamo tracing.

For `qsa_sigmoid_mul_quant`, the reference runs `qsa_sigmoid_mul_` followed by
`torch_npu.npu_dynamic_quant`: `scale` must match within `atol=1e-6, rtol=1e-5`
(exact `0.0` on all-zero or inactive rows) and `quant` must match within at most
1 ULP (`max |actual - ref| <= 1`) on tie boundaries, with exact `0` on inactive
rows and untouched input buffers.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_sigmoid_mul.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/ops/triton/qwen4_exp/test_gate.py
```
