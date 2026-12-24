# Mistral Indexer query preparation

## Description

- **Function**: `fused_indexer_query` prepares the BF16 query for Mistral
  Large 4's FP8 Indexer and packs scoring weights when needed. Quantization,
  key-cache writes and top-k selection remain outside this operator.
- **Formula**: `scale=R(R(R(log_position)*R(slope))+R(bias))`;
  `scaled=R(query*scale)`. Rotate adjacent pairs in the first 64 coordinates
  of `scaled`, rounding to BF16; retain the scaled 64-coordinate tail.
  `R` is BF16 round-to-nearest, ties-to-even.
- **Algorithm flow**: distribute token/head tiles across vector cores. Small
  batches use four heads per tile; batches at least as large as the vector-core
  count use 32. One tile owns each complete packed 32-weight output row.
- **Supported modes**: NPU BF16 query; 32 local heads, head width 128, RoPE
  width 64. The automatic production path requires A5, FP8 indexer
  cache, SSMax, PCP/DCP size 1 and non-fused SSMax. Other paths use the existing
  query preparation. This model is deployed on Ascend 950 (A5).

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `query` | Input | Projected query | BF16 | Contiguous `[T,32,128]` |
| `weights` | Input | Scoring weights | BF16 | `[T,32]`, contiguous or stride `(160,1)` |
| `log_positions` | Input | `log(position+1)` per token | BF16/FP32 | Contiguous `[T]` |
| `slope`, `bias` | Input | SSMax parameters per head | BF16/FP32 | Contiguous `[32]` |
| `cos`, `sin` | Input | Gathered rotary frequencies | BF16 | `[T,...,32 or 64]`, singleton inner axes, last stride 1 |
| Return 0 | Output | Scaled and rotated query | BF16 | Contiguous `[T,32,128]` |
| Return 1 | Output | Scoring weights | BF16 | Contiguous `[T,32]` |

## Constraints

- `T>0`; finite inputs, all on the same NPU. For 64-wide tables the second
  half repeats the first.
- The caller supplies contiguous BF16 or FP32 SSMax vectors. The model computes
  log positions in FP32. The A5 adaptor checks the query, scoring weights
  and both RoPE tables before calling the wrapper.
- No input is modified. Contiguous input weights are returned by alias;
  noncontiguous supported weights are copied to a fresh contiguous tensor.
- `AscendMistralIndexerBackend._prepare_indexer_query` calls
  `DeviceOperator.mistral_indexer_query` with or without scoring weights.
  The A5 adaptor attempts fusion only when weights are available. Native
  preparation preserves the original weights or their absence.
- This Indexer applies SSMax **before** RoPE. Target MLA query preparation has
  the opposite order and a different coordinate layout.
- `tokens` is runtime with `do_not_specialize`. Layout strides, fixed model
  dimensions, head tiling and weight-packing choice are constexpr. Crossing
  the vector-core tiling boundary is a necessary variant.
- No autotune or new production warmup registration. Eager and graph calls
  reuse the same wrapper; full-model graph validation remains separate.

## Origin and Differences

- **Origin**: new fusion of Mistral Indexer SSMax, non-NeoX
  `rope_forward_triton_siso`, and scoring-weight packing.
- **Differences**: adjacent-pair interleaved output is preserved; BF16
  intermediate SSMax rounding is retained with floating-point fusion disabled.
  The NPU reference converts the split-half result of
  `npu_interleave_rope` back to interleaved coordinates for comparison.

## Test Cases

Tests cover contiguous and stride-160 weights, 32/64-wide and padded RoPE
tables, BF16/FP32 scaling inputs (including FP32 logs with BF16 parameters),
decode batches and an 8192-token prefill shape. A DeviceOperator test
checks that native preparation preserves stride-33 scoring weights.
Query arithmetic uses both BF16 criteria: at least 99% within
`atol=rtol=2**-6`, maximum absolute error at most 1. Packed weights and input
immutability use exact comparison. Aliasing is asserted separately.
The single-row stride-160 case remains logically contiguous and returns the
input weights by alias. Graph replay verifies updated query and packed weights.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mistral_indexer_q.py
```

CPU tests in `tests/ut/attention/test_mistral_fusion_defaults.py` verify
that unsupported inputs bypass the fused wrapper.

## Example

Call the wrapper directly only for inputs that satisfy the constraints above.
Use `DeviceOperator` for automatic fallback.

```python
from vllm_ascend.ops.triton.mistral.indexer_q import fused_indexer_query

query, weights = fused_indexer_query(query, weights, log_positions, slope, bias, cos, sin)
```

## Validation evidence

## Validation results

The Indexer Q device suite passed 17 cases, covering both tilings, packed and contiguous weights, mixed parameter dtypes, fallback, and changed-input packed-weight graph replay. The device validation used Ascend 950DT, CANN 9.3.0 and vLLM 0.34.0.

The paired operator benchmark used nine AB/BA groups and 20 calls per group. Synchronized wall medians include Python, allocation and dispatch.

| Tokens | Native (us) | Fused (us) | Latency change |
| ---: | ---: | ---: | ---: |
| 8 | 147.901 | 82.265 | -44.38% |
| 512 | 143.517 | 79.077 | -44.90% |

The synthetic specialization audit reported five startup cache misses and zero additional replay misses. The hook can include disk-cache loads.
