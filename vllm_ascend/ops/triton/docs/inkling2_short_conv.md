# Inkling 2 Mini paged short convolution

## Description

- **Function** — Apply one short-convolution stream and commit its current inputs
  to the owning convolution cache.
- **Formula** — Start the FP32 accumulator at the current input and add the
  weighted history in native tap order. Scale by the inverse square root of
  `taps + 1` for static taps or `2 * taps + 1` for dynamic taps, then round to BF16.
- **Algorithm flow** — A program processes a tile of channels for one token.
  It reads history from the current request's input rows or the block table.
  Positions before the start of the sequence contribute zero.
- **Supported modes** — Ascend 950, BF16, breakable PIECEWISE replay.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x`, `out` | Input, output | Current rows and convolution results | BF16 | Token, channel |
| `weight` | Input | Static taps or base taps for dynamic convolution | BF16 or FP32 | Channel, tap for static and tap, channel for dynamic |
| `dynamic` | Optional input | Per-token head and tap deltas | BF16 | Token, flattened head and tap |
| `cache` | Input/output | Packed convolution streams | BF16 | Page, head, offset, channel |
| `pos`, `seq`, `starts` | Input | Absolute positions, request IDs and request start rows | Integer | Contiguous vectors |
| `blocks` | Input | Physical page per request and logical block | Integer | Request, block |
| `slots` | Input | Destination for each active row | Integer | Contiguous vector |
| `offset`, `width` | Attribute | Start and channel count of the stream in each cached head | Integer | Scalar |

## Constraints

The model selects the kernel for up to 16 rows. The channel stride of the
input and the cache is one, and the output is contiguous. Dynamic tap deltas
are contiguous within a row. Each valid slot is unique. Negative slots and
padded rows leave the cache untouched. Each launch updates only its stream,
and current rows are read from the input tensor, independent of the order of
cache writes.

## Origin and Differences

- **Origin** — Developed from the Inkling 2 Mini native graph convolution order.
- **Differences** — Reads paging metadata on device and combines the history
  load, convolution and cache write for each of the four streams.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_inkling2_cache.py -k paged_short_conv
```
