# Mistral MLA key RoPE

## Description

- **Function**: `try_slice_k_rope` extracts and rotates the positional part of
  Mistral Large 4's projected KV. This is a model-specific decode optimization.
- **Formula**: for adjacent BF16 coordinates `(x, y)`, return
  `[R(x*c-y*s), R(y*c+x*s)]` in two 32-coordinate halves. `R` is BF16
  round-to-nearest, ties-to-even.
- **Algorithm flow**: one program per token loads the last 64 values of a
  576-value row and writes the rotated split-half layout.
- **Supported modes**: NPU BF16, 1–8 tokens. The wrapper has no chip-specific
  restriction; production availability follows the Mistral SFA backend.
  Production enables the fusion on A5 with Triton available; other devices
  retain native key RoPE. A5 arithmetic is validated; A2/A3 kernel execution
  remains unverified.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `kv` | Input | Projected KV, 512 content and 64 positional values | BF16 | Contiguous `[T,1,1,576]` |
| `cos`, `sin` | Input | Gathered frequencies, first 32 values used | BF16 | `[T,1,1,64]`, last stride 1 |
| Return | Output | Rotated positional key | BF16 | Contiguous `[T,1,1,64]` |

## Constraints

- All tensors use the same NPU; inputs contain finite values. The second
  frequency half repeats the first. Row strides may include gathered-table padding.
- Unsupported inputs return `None` before launching, for caller fallback.
- Inputs are read-only. A fresh output is allocated; cache storage is outside
  this operator.
- Caller: `AscendSFAImpl` in `attention/sfa_v1.py`. Eligible Mistral decode
  batches use this preparation automatically in FULL graph mode. Eager and
  PIECEWISE execution retain native key RoPE because this small operator's
  Python/Triton dispatch cost can exceed the native eager path. No separate
  fusion switch is required.
- Token count affects grid only. Cosine/sine row strides are constexpr layout
  choices. Tensor dtype and pointer alignment class can create specializations.
  No autotune or production warmup registration is introduced.
- The wrapper uses the same launch rule in eager execution and graph capture.
  Unit buffer checks do not establish full-model ACL graph replay correctness.

## Origin and Differences

- **Origin**: new NPU fusion of the existing projected-K slice and
  `torch_npu.npu_interleave_rope` call in Mistral SFA.
- **Differences**: one launch replaces separate slicing/materialization and
  rotation. The 512 content values are not returned or modified. The output
  keeps Ascend's split-half coordinate layout and BF16 rounding.

## Test Cases

The test covers 1/4/8-token decode, the 9-token fallback, padded table row
strides, invalid dtype/layout and read-only inputs. Arithmetic uses the BF16
criteria: at least 99% of elements satisfy `atol=rtol=2**-6`, and maximum
absolute error is at most 1. The retained original cases require exact equality.
Graph replay checks updated query/key inputs at both the one-token and eight-token boundaries.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mistral_mla_decode_fusions.py
```

## Example

```python
from vllm_ascend.ops.triton.mistral_mla_k_rope import try_slice_k_rope

key_pe = try_slice_k_rope(kv, cos, sin)
if key_pe is None:
    key_pe = existing_key_rope_path(kv, cos, sin)
```

## Validation evidence

See the [preparation validation report](mistral_preparation_validation.md) for
device coverage, graph replay, historical performance, JIT analysis,
service-log observations and their limits.
