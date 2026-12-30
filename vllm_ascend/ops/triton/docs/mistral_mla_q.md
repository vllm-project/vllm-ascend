# Mistral MLA query preparation

## Description

- **Function**: `ssmax_split_rope` prepares the content and RoPE query lanes
  for Mistral Large 4 BF16 decode.
- **Formula**: with BF16 rounding `R`, SSMax is
  `scale = R(R(R(log(position + 1)) * R(slope)) + R(bias))`. The content output is
  `R(q_content * scale)`. The RoPE output first rounds the rotated raw query,
  then applies and rounds SSMax: `R(R(RoPE(q_rope)) * scale)`.
- **Algorithm flow**: one program handles one token/head pair. It scales the
  64 content values, rotates 32 adjacent query pairs, rounds the rotation,
  scales the rotated values, and writes the two 32-value halves separately.
- **Supported modes**: NPU BF16 decode with Triton available. This model is
  deployed on Ascend 950 (A5), where the arithmetic is validated. The wrapper
  itself has no chip-specific restriction. CUDA is not accepted.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `query` | Input | Raw projected query, `[tokens, heads, 128]` | BF16 | Contiguous |
| `log_positions` | Input | One log position per token | BF16/FP32 | Contiguous `[tokens]` |
| `weight`, `bias` | Input | SSMax slope and intercept, one per head | BF16/FP32 | Contiguous `[heads]` |
| `cos`, `sin` | Input | Gathered RoPE tables, with the frequency half repeated | BF16 | `[tokens, 1, 1, 64]`, last stride 1 |
| Return value 0 | Output | Scaled content lane | BF16 | Contiguous `[tokens, heads, 64]` |
| Return value 1 | Output | Rotated and scaled query, in split-half layout | BF16 | Contiguous `[tokens, heads, 64]` |

## Constraints

- All inputs reside on the same NPU. `1 <= tokens <= 16` and `1 <= heads <= 64`.
  The TP8 deployment uses eight local query heads.
- This operator handles the 64-content/64-RoPE layout. NoPE layers use the
  ordinary attention path and are not rotated.
- The wrapper allocates both outputs and does not modify its inputs.
- Inputs contain finite values. The caller supplies contiguous BF16 or FP32
  SSMax vectors. The model computes log positions in FP32. The A5 adaptor
  checks the token and head counts, query layout and both rotary tables
  before calling the wrapper.
- `AscendMistralMLAAttention._prepare_sfa_query` passes the projection and
  optional SSMax inputs to `DeviceOperator.mistral_mla_query`. The A5 adaptor
  selects fusion for eligible decode queries and prepares both query lanes
  natively otherwise. Native rotation writes into the projected query.
- Cosine/sine row strides and the head count specialize the JIT kernel. Token
  count changes the launch grid. There is no autotuning or new warmup policy.
- RoPE must precede SSMax for the target Attention query. The Indexer has a
  different upstream contract and continues to scale before rotation.
- Shape-compatible graph capture reuses the same wrapper. Ascend ACL Graph
  correctness and performance still require device validation.

## Origin and Differences

- **Origin**: Mistral Large 4 query preparation and the upstream
  [SSMax reference](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/models/mistral/amd/ssmax.py).
- **Differences**: the query/key projection and key rotation remain outside
  this operator. The output RoPE lane uses Ascend's split-half layout instead
  of the upstream interleaved layout. Both layouts represent the same paired
  coordinates, but BF16 rotation and SSMax must retain their intermediate
  rounding order. Cross-device arithmetic may still differ from an Ascend
  operator; a portable-kernel test does not validate that device boundary.

## Test Cases

The test compares both outputs exactly against RoPE followed by upstream SSMax
through `DeviceOperator` for fused batches of 1 and 16 tokens and native
batches of 17 and 128 tokens. Direct wrapper tests cover local head counts
of 1, 8, 16, 32 and 64, BF16/FP32 scaling inputs, padded table row strides
and input immutability.
These arithmetic cases apply both BF16 criteria: at least 99% of elements within
`atol=rtol=2**-6`, and maximum absolute error at most 1.
Graph replay cases update query, key and log-position inputs between replays.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mistral_mla_q.py
```

Target query ordering, NoPE behavior, SSMax enabled and disabled, and
graph-padding rows are covered by `tests/ut/models/test_mistral_large4.py`.
Full-model accuracy and end-to-end performance require separate Ascend
validation; single-operator tests do not establish those results.

CPU tests in `tests/ut/attention/test_mistral_fusion_defaults.py` verify
that unsupported inputs bypass the fused wrapper.

## Example

Call the wrapper directly only for inputs that satisfy the constraints above.
Use `DeviceOperator` for automatic fallback.

```python
from vllm_ascend.ops.triton.mistral.mla_q import ssmax_split_rope

q_content, q_rope = ssmax_split_rope(query, log_positions, slope, bias, cos, sin)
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
| 1 | 164.268 | 118.057 | -28.13% |
| 8 | 168.426 | 117.013 | -30.53% |
