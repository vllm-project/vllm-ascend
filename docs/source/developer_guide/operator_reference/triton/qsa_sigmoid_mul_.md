# qsa_sigmoid_mul_

Apply an in-place QSA gate and clear padded rows.

[Implementation](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qwen4_exp/gate.py#L48) · [Caller](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/qsa.py)

## Description

- **Function**: Apply the Qwen4Exp QSA attention output gate in place and clear
  rows outside a caller-specified live prefix. This is a model-layer operator.
- **Formula**, for row `r` and column `c`:

  ```text
  output[r, c] = output[r, c] * sigmoid(gate[r, c])  if r < num_actual_tokens
                 0                                otherwise
  ```

- **Algorithm flow**: Launch one program per element or row tile. Load the output and
  gate for live rows, promote to FP32, evaluate sigmoid and multiplication, and
  store in the output dtype. Mask columns outside the row width. Invalid rows
  are written as zero without reading their input values.
- **Supported modes**: FP16, BF16 and FP32 NPU tensors, eager execution and NPU
  graph capture/replay. The production QSA optimization bundle is enabled on
  Ascend A3/A5 only when all companion modules are available. Other devices or
  unsupported model configurations retain the existing QSA model path.
- **Production caller**: `AscendQwen4ExpQSAAttention.forward` in
  `vllm_ascend/models/qwen4_exp/qsa.py`, between attention and `o_proj`. It calls
  `torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_`. The caller passes the
  **physical row count**, because attention already zeros graph-padding output
  and projection writes the gate for every physical row. Reading live attention
  metadata during Dynamo profiling can incorrectly specialize this count to zero.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `output` | Input/Output | Attention result, overwritten by its gated value | FP16/BF16/FP32 Tensor | `[rows, width]`, ND, inner stride 1 |
| `gate` | Input | Gate logits; unchanged | Same dtype/device/shape as `output` | ND, inner stride 1 |
| `num_actual_tokens` | Attribute | Length of the live row prefix; production uses `rows` | Python int | Scalar |

There is no return value, allocation or synchronization in the wrapper. The
custom-op schema declares `output` mutable; its fake implementation returns
`None` without running device code.

## Constraints

- Both matrices reside on the same NPU and have identical supported dtype and
  shape. Their storage must not overlap; rows within either tensor must not
  overlap. The production caller allocates separate dense output and gate buffers.
- The last stride is one. Independent positive outer strides may include row
  padding. The wrapper checks matching shapes, inner strides and the tile-width
  limit. Device, supported dtype and live-prefix bounds are caller preconditions;
  the QSA caller provides matching buffers and uses the physical row count.
- `width <= 8192` bounds the row kernel's local storage. The target model's
  widest supported configuration, TP1, uses width 6144.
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
- **Differences**: Fuse sigmoid, multiplication and optional invalid-row clearing
  into one launch; use FP32 intermediate arithmetic; write into the existing
  attention output buffer instead of creating a separate gated result.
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

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_sigmoid_mul.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/ops/triton/qwen4_exp/test_gate.py
```
