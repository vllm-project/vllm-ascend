# Engram SSD row packing

## Description

`UnifiedEngramSSDRuntime._queue` calls `pack_rows` on the producing NPU
stream for demand lookups and next-chunk prefetch, immediately before D2H.
It reads the strided token-major int32 hashes `[tokens, 2, total_columns]`,
selects the rank's contiguous range of hash columns, and writes into the
runtime's preallocated contiguous int32 output. The optional contiguous mask
has one entry per token. The caller owns the input, mask and output lifetimes.

## Parameters

| Input | Type | Meaning |
| --- | --- | --- |
| hashes | int32 device tensor | Token, layer and global column axes |
| mask | Optional contiguous token mask | Zero drops all columns of a token |
| output | Contiguous int32 device buffer | Layer-major destination |
| col_start, col_count | Integers | Local column slice |
| bases, sizes | Two integers each | Packed layer offsets and valid row counts |

## Constraints

For each layer, the kernel flattens tokens then selected columns. Valid local
row IDs are in `[0, sizes[layer])`; it adds the layer's packed global base.
Masked tokens and out-of-range IDs become `-1`. Layer 0 precedes layer 1.
The written prefix contains exactly `2 * tokens * col_count` entries; empty
input skips the launch. The caller supplies an output with sufficient capacity
and bases and sizes representable in signed int32.

## Origin and differences

This model-specific Triton kernel packs IDs; the existing host-UVA gather
reads and dequantizes the eventual cache slots. On a Triton cache miss the
first nonempty launch compiles the specialization. Compile-time parameters
include the column slice, layer bases and sizes, mask presence and tile size.
Subsequent matching launches reuse the compiled kernel.

## Test cases

```bash
python -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_engram_ssd_lookup.py -k pack_rows_exact
```
