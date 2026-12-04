# Vision QKV extraction, RoPE, and padding

## Description

The kernel reads packed Qwen vision QKV and writes the padded inputs for
FIA. For each Q and K head, it computes `x0 * cos - x1 * sin` and
`x1 * cos + x0 * sin` from the two halves. It copies V and fills columns
72 through 127 with zeros in all outputs.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `qkv_proj` | Input | Packed projection with eight heads per plane | BF16 | Contiguous `[T, 1728]` |
| `cos_half`, `sin_half` | Input | Half-width rotary tables for the same tokens | BF16 | Contiguous `[T, 36]` |
| Q, K, V | Output | Padded FIA inputs, with zero tails | BF16 | Contiguous `[T, 8, 128]` each |

## Constraints

Inputs stay unchanged on the same NPU. Outputs share one allocation with
disjoint storage ranges. The adapter targets Qwen3.5-35B-A3B TP2 in eager
mode on A2 with CPU sequence boundaries. Compiled callers, ACL graph capture,
and inputs outside this contract use generic attention.

## Origin and Differences

The existing Qwen path extracts Q/K/V, runs CANN RoPE, and pads each input
before FIA. [Standalone Triton RoPE](../rope.py) also takes unpacked Q/K.
The fused kernel writes the padded layout directly from the packed projection
and reuses the same FIA call and unpadding.

The grid uses the device's reported vector-core count and four-token tiles.
Token count and tile scheduling are runtime arguments. Alignment and backend
options can still affect specialization. An operator-only run on 910B3
observed one cache entry across eight token counts from 1 to 8,160.

## Test Cases

The A2/A3 nightly suite checks Q/K and single and packed FIA outputs against
a PyTorch FP32 reference cast to BF16 (`atol=rtol=0.01`). It checks V and
padding exactly and skips A5 and 310P.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_vision_qkv_rope_pad.py
```

### Performance comparison on 910B3

All paths use the same packed BF16 projection and rotary tables. The CANN
baseline uses the existing Qwen extraction, `npu_rotary_mul`, and
`_maybe_pad_qkv`. The standalone Triton baseline substitutes
`rope_forward_triton` in that same sequence. The attention measurement
includes sequence metadata, the same FIA settings, unpadding, and output
layout conversion. It excludes the QKV and output linear projections.

Median wall time per call in microseconds, measured with vLLM 0.30.0,
PyTorch 2.10.0, torch-npu 2.10.0.post4, and Triton 3.2.0 on one 910B3.
Each shape and path was warmed up before timing. The three paths ran in
shuffled order for 25 rounds, each with 12 calls followed by synchronization.

| Tokens (sequences) | CANN prep | Triton RoPE prep | Fused prep | CANN attention | Triton RoPE attention | Fused attention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 41 (1) | 394.6 | 526.7 | 257.5 | 706.3 | 836.7 | 570.8 |
| 1024 (1) | 408.7 | 553.7 | 275.6 | 759.1 | 901.0 | 617.5 |
| 8160 (4) | 404.1 | 725.5 | 277.7 | 1051.1 | 1434.6 | 942.2 |

Across all five shapes, fusion reduced preprocessing time versus CANN by 31.3% to
34.7% and attention time by 10.4% to 19.2%. Compared with standalone Triton
RoPE, the reductions were 50.2% to 61.7% and 31.5% to 34.3% respectively.
Padded Q/K/V and attention outputs were bitwise equal across all three paths
for these inputs.
