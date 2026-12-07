# PLE host lookup

## Description

- **Function**: Gather selected Qwen3.8-Flash-Next / Qwen4 PLE embedding rows stored
  in CANN-registered host memory (BF16 or globally scaled FP8 E4M3FN) directly into a
  caller-provided NPU BF16 output. Group-32 quantized INT8/MXFP8 lookup is documented
  separately in [ple_lookup_quantized.md](ple_lookup_quantized.md).
- **Formula**: For an owned global ID `i`, let row `r = i - shard_start` when
  `global_rows` is false, or `r = i` when it is true. For each output column
  `c < width`, `output[i, c] = table[r, c]` when `is_fp8` is false, or
  `output[i, c] = BF16(float(e4m3fn(table_bytes[r, c])))` when `is_fp8` is true
  (the caller applies the global FP32 scale in `dequantize()`); non-owned IDs and
  columns outside `width` produce zero.
- **Algorithm flow** (one program per requested row, independently): load the
  ID, check shard ownership, select the host allocation chunk through the
  device pointer table, load the row from registered host memory, and store it
  to the output. Columns outside the width are masked.
- **Supported modes**: BF16 host lookup supports Atlas A2, Atlas A3, and
  Atlas A5 (950PR&950DT Products). Globally scaled FP8 (`is_fp8=True`) requires
  Atlas A5 (native `float8e4nv` decode) and raises `NotImplementedError` on
  devices without FP8 support. The shared-table `global_rows=True` path only
  supports BF16.

## Parameters

All parameters are required except `global_rows` and `is_fp8`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `ptrs` | Input | Device addresses of registered host chunks | NPU INT64 | Contiguous 1-D |
| `ids` | Input | Global embedding IDs to gather | NPU INT32/INT64 | Any shape; flattened and copied to contiguous when needed |
| `output` | Output | BF16 rows written in place | NPU BF16 | `(*ids.shape, width)`, contiguous; last dimension is `width` |
| `start`, `end` | Attribute | Inclusive/exclusive global ID bounds owned by the caller | Python int | `0 <= start < end` |
| `chunk` | Attribute | Rows represented by one pointer-table entry | Python int | Positive |
| `global_rows` | Attribute | Interpret IDs as absolute shared-table rows instead of shard-local rows | Python bool | Keyword-only; default `False` |
| `is_fp8` | Attribute | Decode raw 1-byte FP8 E4M3FN host rows into unscaled BF16 output | Python bool | Keyword-only; default `False`; incompatible with `global_rows=True` |

When `global_rows=False`, the pointer table must cover `end - start` rows and
IDs are shard-local indices offset by `start`. When `global_rows=True`, IDs
address the shared table directly, so the pointer table must cover rows up to
`end - 1`. Both modes keep the same ownership check.

## Constraints

- The table is BF16 (when `is_fp8=False`) or FP8 E4M3FN (when `is_fp8=True`);
  the output must be contiguous BF16 with positive `width` matching the table
  row width. `is_fp8=True` requires Atlas A5 and cannot be combined with
  `global_rows=True`.
- `start`, `end`, and `chunk` must be Python integers with `0 <= start < end`
  and `chunk > 0`.
- `ids` must have `int32` or `int64` dtype. `ptrs` must be contiguous 1-D
  `int64` and cover every row reachable for the selected mode; `chunk` must
  match the host allocation layout.
- All device tensors must be on the same NPU. Host allocations must remain
  registered and alive until all eager and graph work completes.
- IDs outside `[start, end)`, including negative IDs, are zeroed without an
  error because other ranks may own them.
- The output must not alias the pointer table, IDs or host storage. Only the
  output is modified. Empty IDs perform no launch after validation.
- NPU graph replay is supported; graphs must be torn down before closing host
  buffers.

## Origin and Differences

- **Origin**: Derived from the existing Engram host-UVA gather in
  `ops/triton/engram_lookup.py`; the production caller is
  `AscendPLEHostEmbedding._lookup` in `models/qwen4_exp/ple_embedding.py`.
- **Differences**: Adds `global_rows` so a shared BF16 host table can be indexed
  by absolute row while a private host table keeps shard-local rows, and adds
  `is_fp8` on Atlas A5 to decode 1-byte FP8 E4M3FN host rows into unscaled BF16
  output before caller-side global-scale dequantization. All modes perform the
  same ownership check and zeroing. This is a model-support feature; no
  throughput improvement is claimed.

## Test Cases

The device tests compare BF16 output exactly (`rtol=0`, `atol=0`) against a
PyTorch reference. Cases cover private and shared row addressing, shard and
chunk boundaries, non-owned and negative IDs, empty IDs, non-contiguous ID
views, all finite FP8 E4M3FN encodings (subnormals, fractionals, negatives, and
`±448.0`), non-unit global-scale dequantization through `AscendPLEHostEmbedding`,
and NPU graph replay.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_ple_host_lookup.py
```

Model-level dataset accuracy and latency/throughput must be reported separately
in the PR, with software revisions, checkpoint, hardware, parallelism, offload
settings, graph/MTP settings and evaluation parameters.

## Example

```python
from vllm_ascend.ops.triton.qwen4_exp.ple_lookup import lookup

lookup(shared_ptrs, ids, output, vocab_start, vocab_end, rows_per_mapping, global_rows=True)
```
