# Step5 software E4M3FN encoding

## Description

- **Function**: Internal Triton helpers in `step5/fp8_software.py` encode
  Step5 indexer Q and region-summary values as E4M3FN bytes entirely on
  the NPU. The public entry points remain `fused_indexer_qkz_norm_rope`,
  `update_decode`, `update_verify` and `update_prefill`; callers do not
  launch a separate quantization kernel.
- **Formula**: Round to nearest, ties to even, using the E4M3FN format
  (exponent bias 7, three fraction bits, subnormal step `2^-9`). Signed
  zero is preserved. The maximum finite value is 448; the tie at 464
  rounds to 448, and values above 464 become NaN. Infinity and NaN also
  encode as NaN. NaN sign and payload are unspecified. This preserves the
  nonsaturating encoding used by the A3 Step5 adaptation; some PyTorch CPU
  versions instead saturate out-of-range values when casting to FP8.
- **Algorithm flow**: For normal values, round the FP32 significand to
  three fraction bits and adjust the exponent bias. For subnormals,
  round the magnitude in units of `2^-9`, including promotion to the
  minimum normal. Merge the sign with the resulting byte. The indexer
  first rounds to its input dtype; summary updates first round to BF16.
- **Supported modes**: A3 uses this implementation when its hardware
  profile advertises `STEP5_SOFTWARE_FP8`. A5 retains the original native
  FP8 conversions. The helper introduces no CPU transfers or readbacks.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `value` | Input | Values computed by the enclosing indexer or summary kernel | fp32 / bf16 | Triton tensor |
| `INPUT_DTYPE` | Attribute | Indexer dtype rounded to before encoding | bf16 in Step5 | constexpr |
| `OUTPUT_DTYPE` | Attribute | uint8 selects software encoding; existing float outputs use native conversion | Triton dtype | constexpr |
| return value | Output | E4M3FN payload, or the indexer's original output dtype on the native path | uint8 / native dtype | Same shape as input |

## Constraints

- Model-specific helper, with no standalone Python operator API. Step5
  uses proxy width 256, 32 RoPE dimensions and 1/4/16 local Q heads.
- Public dtypes remain unchanged: Q is `torch.float8_e4m3fn`, K/Z are
  BF16, and summary storage is uint8. The Q byte view aliases its newly
  allocated FP8 output and does not modify any input.
- The wrapper makes the dispatch decision from the hardware profile.
  Summary kernels receive `SOFTWARE_FP8` as a constexpr; the indexer
  specializes on the output pointer type. Each choice is fixed per
  device, so it adds no token-dependent specialization.
- Existing shape, stride, graph-capture and in-place contracts belong to
  the enclosing operators. A3's int64 indexer positions require a device
  int32 conversion; see [the indexer contract](step5_indexer_qkz_norm_rope.md).
- No warmup registration is added. Hardware compilation counts, operator
  and model accuracy, and matched performance measurements must be
  validated on the submitted revision before merge.

## Origin and Differences

- **Origin**: Implements E4M3FN round-to-nearest-even conversion with
  integer and FP32 arithmetic for the A3 stack that lacks native FP8
  conversion in these Triton kernels, preserving its existing
  nonsaturating overflow behavior.
- **Differences**: Native A5 conversion remains in place. Software
  encoding writes the same byte format after the same intermediate BF16
  rounding, so downstream indexer and summary-cache layouts are unchanged.
  It can be replaced by native conversion when that stack provides the
  same rounding, nonfinite and overflow behavior and passes these tests.

## Test Cases

The independent rounding oracle is CPU PyTorch's `float8_e4m3fn` cast for
finite values with magnitude at most 464. Tests define nonfinite/overflow
inputs explicitly as NaN, because CPU PyTorch versions differ in saturation
policy. Tests compare all finite bytes exactly, including both zero signs,
and compare NaN classification for nonfinite/overflow cases. They cover every BF16 bit
pattern and every adjacent finite E4M3FN pair's FP32 midpoint and immediate
neighbors, both signs, the subnormal/normal transition and overflow at 464.
Exact cases detect omitted BF16 rounding in indexer stores and in all
three summary-update modes. The indexer suite also covers production
shapes up to 8192 tokens and both int32/int64 position tensors.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_step5_fp8_software.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_step5_indexer_qkz_norm_rope.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_step5_summary_update.py
```
