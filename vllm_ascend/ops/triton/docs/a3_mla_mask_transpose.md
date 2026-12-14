# A3 MLA mask and transpose

## Description

- **Function** — Pack sliding-window MLA output for the value projection while clearing masked tokens.
- **Formula** — `result[h,t,d] = 0 if mask[t] else output[t,h,d]`.
- **Algorithm flow** — Each program reads one token and head, selects zero or the original 16-bit payload for its 512 elements, and writes a contiguous row in head-major order.
- **Supported modes** — Atlas A3 eager execution and ACL graph replay in the A3 MLA adapter.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `output` | Input | Provider rows | BF16 | Contiguous [8, 6, 512] |
| `mask` | Input | True clears the entire token | bool | Contiguous [8] |
| Return value | Output | Packed rows or `None` if unsupported | BF16 | Contiguous [6, 8, 512] |

## Constraints

Both inputs must be on the same NPU. The adapter calls this helper only
when normalizing a sliding window without softmax LSE. The measured shape
has seven draft tokens and one anchor. The adapter retains its existing
path for other shapes, unsupported layouts and installations without Triton.

The grid has 48 programs and all three dimensions are fixed at compile time.
Masks and payloads can change at replay. The helper writes a fresh 48 KiB
tensor and preserves its inputs. It uses no workspace or host reads.

## Origin and Differences

- **Origin** — Implemented for `A3MLAAdapter.attention` in vLLM Ascend.
- **Differences** — The reference masks in place and returns a transposed view. This operator writes the transposed output directly, avoiding a strided input to V-up.

## Test Cases

The adapter tests check which query rows to mask and how callers pass the mask.

```bash
pytest -sv tests/ut/attention/test_a3_mla_sink.py -k mask
```

To check the kernel on A3, replay empty, alternating and full masks with
changing BF16 inputs. Compare the output bits with a CPU mask followed by
a transpose, including signed zero and nonfinite values.
