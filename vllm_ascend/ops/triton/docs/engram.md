# Engram kernels

## Responsibilities

Model code owns embedding tables, request state and auxiliary streams. The
Triton implementations live in `ops/triton`; moving them does not change the
table layout or arithmetic.

| Source | Operation and layout |
| --- | --- |
| `engram_lookup.py` | Gather global hash IDs from a local vocabulary shard. Device tables and registered host tables support BF16, INT8/FP32 scales and MXFP8/E8M0 scales. Each program writes one token/head row; out-of-shard IDs produce zeros and head padding remains untouched. |
| `engram_lookup.py`: `_decode_e8m0` | Decode unsigned exponent bytes. Code 0 represents `2^-127`, and 255 represents NaN. Mask sign extension before constructing FP32 bits. |
| `engram_hash.py` | Map tokens to requests, read preceding tokens from the current chunk, lookback window or slot cache, then calculate per-layer n-gram hashes. Image/dead tokens stop valid history. Empty requests must not steal another request's tokens. |
| `engram_lookback.py` | Gather the tokens preceding each request's chunk from device token history. Respect request-state reordering and fill missing history and padded requests with `-1`. |
| `engram_gate.py` | Fuse the FP32 normalization, key/query weighting, gate and residual addition used by native A5 Engram checkpoints. Retain the unfused operation order rather than contracting the residual into an FMA. |

## HY4 Flash on Ascend 950DT

HY4 keeps table ownership and checkpoint loading in its model layer. The
worker schedules native host lookup and owns the pinned buffers until
the device has consumed them. The model uses the V4.1 host registration
implementation for private and DP-shared UVA tables.

- `engram_lookup.py` gathers HY4 rows into FP32 outputs shaped
  `[tokens, local_heads, width]`. A negative hash produces zero. A positive
  hash outside the local vocabulary is clamped to the shard boundary. FP8
  tables use one BF16 scale per row. Contiguous BF16 mappings retain their
  batched and repeated-row paths.
- `try_gather_flash_engram_int8_rows` serves dedicated A5 Prefill with
  CPU-offloaded groupwise INT8 checkpoints. It takes strided, two-dimensional
  int32 or int64 hashes and registered, contiguous INT8 codes and FP32 scales.
  The scale shape is `[local_vocab_rows, groups]`, with `groups` dividing
  `width`. It returns FP32 `[tokens, local_heads, width]`, with zero for hashes
  outside the local vocabulary shard. The model uses its CPU prefetch when
  the mapped lookup cannot accept the input.
- The INT8 lookup reuses the existing BF16 planner and checks all local heads
  before sharing a row. Small or low-reuse batches gather directly. A group
  that divides the column tile uses one scale load and broadcasts it on the
  NPU. The INT8 gather grid is capped by the available vector cores and the
  number of row tiles. The launcher specializes on layout and quantization
  shapes. Token counts remain runtime values in the reader and the planner's
  search bound varies with the bit length of the batch.
- `engram_gate.py` applies HY4's learned per-channel residual scales. The
  single-channel, four-channel and fused-residual Prefill paths use the same
  gate calculation, including BF16 rounding after scaling, square root and sign.
  Decode retains its packed and individual projection paths.

## Current hardware usage

Hash generation and lookback gathering are shared model paths, including A3.
Lookup also serves A3 BF16/INT8 tables; its MXFP8 path is selected by
`ENGRAM_MXFP8`, currently an A5 capability. The fused `engram_gate.py` path is
selected by `ENGRAM_UNROTATED_GATE`, also currently an A5 capability. Moving
these kernels into `ops/triton` does not change their hardware routing. These
call-path descriptions do not establish A3 runtime validation or CI coverage.

## Memory and synchronization

Host lookup receives an NPU-visible pointer table created after ACL host-memory
registration. Pointers identify chunks so large tables do not require 32-bit
offset arithmetic across the whole allocation. The model must keep registrations
alive until the consuming stream finishes. Kernel execution does not register or
release host memory.

Output has shape `[tokens * pad_heads, width]`. Only `local_heads` rows per token
are written, starting at output head zero; `head_start` selects the corresponding
input ID columns. These two offsets must not be confused.

## HY4 INT8 accuracy test

The test multiplies the INT8 codes by their group scales in FP32 on the CPU
and compares exact values after applying the shard mask. It covers the HY4
16-head, 96-wide layout, high- and low-reuse batches, and strided hashes that
include invalid IDs and shard offsets above the int32 range.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_flash_int8_engram.py
```
