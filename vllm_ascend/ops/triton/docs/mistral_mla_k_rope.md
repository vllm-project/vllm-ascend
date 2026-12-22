# Mistral MLA key RoPE

## Description

- **Function**: `slice_k_rope` extracts and rotates the positional part of
  Mistral Large 4's projected KV. This is a model-specific decode optimization.
- **Formula**: for adjacent BF16 coordinates `(x, y)`, return
  `[R(x*c-y*s), R(y*c+x*s)]` in two 32-coordinate halves. `R` is BF16
  round-to-nearest, ties-to-even.
- **Algorithm flow**: one program per token loads the last 64 values of a
  576-value row and writes the rotated split-half layout.
- **Supported modes**: NPU BF16, 1–128 tokens. The wrapper has no chip-specific
  restriction; production availability follows the Mistral SFA backend.
  This model is deployed on Ascend 950 (A5), where the arithmetic is validated.
  Production requires Triton and a FULL decode graph.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `kv` | Input | Projected KV, 512 content and 64 positional values | BF16 | Contiguous `[T,1,1,576]` |
| `cos`, `sin` | Input | Gathered frequencies, first 32 values used | BF16 | `[T,1,1,64]`, last stride 1 |
| Return | Output | Rotated positional key | BF16 | Contiguous `[T,1,1,64]` |

## Constraints

- All tensors use the same NPU; inputs contain finite values. The second
  frequency half repeats the first. Row strides may include gathered-table padding.
- The caller supplies the KV view and both RoPE tables with the device
  placement and per-row layouts listed above. The A5 adaptor checks the
  token count, dtypes, KV contiguity and RoPE table row counts before
  calling the wrapper.
- Inputs are read-only. A fresh output is allocated; cache storage is outside
  this operator.
- `custom_kv_rmsnorm_rope` in `attention/sfa_v1.py` calls
  `DeviceOperator.mistral_mla_key_rope` for Mistral layers with RoPE.
  The A5 adaptor selects fusion for eligible FULL decode batches. Eager and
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

DeviceOperator tests cover 1/16/17/128-token decode and fallback at 129 tokens.
Direct wrapper tests cover padded table row strides and read-only inputs.
Arithmetic uses the BF16 criteria: at least 99% of elements satisfy `atol=rtol=2**-6`, and maximum
absolute error is at most 1. The retained original cases require exact equality.
Graph replay checks updated key inputs at 12, 16 and 128 tokens.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mistral_mla_k_rope.py
```

CPU tests in `tests/ut/attention/test_mistral_fusion_defaults.py` verify
that unsupported inputs bypass the fused wrapper.

## Example

Call the wrapper directly only for inputs that satisfy the constraints above.
Use `DeviceOperator` for automatic fallback.

```python
from vllm_ascend.ops.triton.mistral.mla_k_rope import slice_k_rope

key_pe = slice_k_rope(kv, cos, sin)
```

## Validation results

On Ascend 950DT with CANN 9.3.0, the expanded MLA Q and K RoPE fusion suite passed
51/51 cases, including FULL graph replay with changed inputs at 12 and 16 decode
tokens and fallback at 17. See [PR #39](https://github.com/tgrhn/vllm-ascend/pull/39)
for the test details and benchmark results.

In the earlier baseline run, the combined MLA Q/K device suite passed 24 cases,
including exact output comparison and changed-input graph replay at T=1 and T=8. The
device validation used Ascend 950DT, CANN 9.3.0 and vLLM 0.34.0.

The paired operator benchmark used nine AB/BA groups and 20 calls per group. Synchronized wall medians include Python, allocation and dispatch.

| Tokens | Native (us) | Fused (us) | Latency change |
| ---: | ---: | ---: | ---: |
| 1 | 34.051 | 64.192 | +88.52% |
| 8 | 38.010 | 58.237 | +53.21% |

With FULL decode graph replay, median latency changed from 1.289 to 1.107 us/call at T=1 and from 2.362 to 1.142 us/call at T=8. Outputs matched exactly.
