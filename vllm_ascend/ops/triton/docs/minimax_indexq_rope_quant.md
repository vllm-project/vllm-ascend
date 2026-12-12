# MiniMax-M3 fused Index Q RoPE and quantization

## Description

`minimax_indexq_rope_quant` rotates one normalized BF16 Index Q and K
head. It then quantizes the rotated Q for CANN IndexScore V2.

For each token, the kernel loads the sine and cosine values indexed by that
token's position. It applies partial NeoX RoPE and rounds the rotated values
to BF16. It computes the maximum absolute value of the rounded Q row,
returns its FP32 scale as `amax * (1 / 127)`, and quantizes Q with
`round_to_even(Q * (127 / amax))`, clamped to `[-127, 127]`. A zero row
gets scale 1. K remains BF16 for the regular index-cache writer.

The production dispatcher enables this path for 32,768-row eager prefills
on Atlas A3 with TP4 and unsharded Index Q. Other batches use the existing
preparation.

## Parameters

| Parameter | Direction | Description | Data type | Layout |
| --- | --- | --- | --- | --- |
| `query`, `key` | Input | Normalized Index Q and K | BF16 | Contiguous `[tokens, 128]` |
| `positions` | Input | Row indexes into the RoPE table | INT32 or INT64 | Contiguous `[tokens]` |
| `cos_sin_cache` | Input | Concatenated cosine and sine values | BF16 | Contiguous `[positions, 64]` |
| Quantized Q | Output | IndexScore V2 query | INT8 | `[tokens, 128]` |
| Query scale | Output | Positive scale for each query row | FP32 | `[tokens, 1]` |
| Rotated K | Output | Index K for cache insertion | BF16 | `[tokens, 128]` |

## Constraints

All tensors share the same NPU device and the token count is positive.
Positions must be nonnegative and
smaller than the table length. The first 64 channels use NeoX RoPE.
The other channels retain their original BF16 values. The model uses
the fusion only for eager, unsharded prefill.

## Origin and differences

An Ascend-specific composition of the existing BF16 RoPE and CANN
dynamic quantization stages. The kernel loads the trigonometric table
once for Q and K and keeps the rounded Q row on chip until quantization.
It returns the same Q, scale and K tensors consumed by the split path.

## Test cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_minimax_indexq_rope_quant.py
```

The A3 test compares the production 32K prefill chunk at an offset of
96K with the original RoPE and quantization calls. It includes zero rows
and rounding boundaries. The reference comparison is bit-exact.
