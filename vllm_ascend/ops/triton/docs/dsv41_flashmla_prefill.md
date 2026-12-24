# DeepSeek V4.1 FlashMLA Prefill Operators

## Description

- **Function** — Build the descriptors used to gather paged KV and map each
  query's attention indices to rows of the gathered buffer.
- **Formula** — For request `r`, let `L` be its sequence length, `Q` its new
  query rows, and `W` the sliding window. The SWA gather spans
  `[max(0, L - Q - W + 1), L)`. Compressed KV spans `[0, L // ratio)`
  when enabled. Each request stores its SWA rows followed by its compressed
  rows. Its buffer offset is the total rows of the preceding requests.
- **Algorithm flow** — `build_prefill_plan` computes request offsets and
  splits each gather range at physical page boundaries in one launch.
  `combine_prefill_indices` finds each query's request from the cumulative query
  offsets. It rebases valid SWA and compressed indices into the gather buffer
  and fills invalid and padding entries with `-1` in one launch.
- **Supported modes** — FlashMLA prefill on Ascend 950.

## Parameters

| Parameter | Direction | Description | Data type | Layout |
| --- | --- | --- | --- | --- |
| `query_starts` | Input | Cumulative query offsets starting at zero | INT32 | Contiguous vector |
| `seq_lens` | Input | Sequence length for each request | INT32 | Contiguous vector |
| `swa_pages`, `long_pages` | Input | Page tables indexed by request and logical page | INT32 | Strided matrices |
| `group` | Attribute | Nonempty request ranges in the caller's workspace group, in request order | PrefillRequestRange | Host sequence |
| `window`, `ratio`, `swa_page_rows`, `long_page_rows` | Attribute | SWA window, compression ratio, and rows per page | Integers | Scalars |
| `plan` | Output of build, input to pack | Request geometry and gather descriptors | INT32 | Contiguous matrices |
| `swa`, `long` | Input | SWA and compressed attention indices for this group | INT32 or INT64 | Strided matrices |
| `swa_lens`, `long_lens` | Input | Optional number of valid elements in each index row | INT32 or INT64 | Strided vectors |
| `first_req`, `first_row` | Attribute | First request and first query row in the group | Integers | Scalars |
| `output` | Output | Preallocated gather-buffer indices, written in place | INT32 | Matrix with unit column stride |

## Constraints

- The query and sequence tensors describe the same batch. A workspace group
  contains at least one query and spans consecutive requests, which may include
  requests with no query rows. Each `group` entry holds the request ID, query
  row range, SWA range, and compressed row count.
- Use `ratio = 0` for SWA-only layers and pass `None` for the compressed page
  table, indices, and lengths. Otherwise the page tables must cover each
  requested logical page. Absent length tensors leave values subject to the
  index range check alone. Input and output buffers reside on the same device.
- A geometry row contains the SWA start and end, gather-buffer offset, and
  compressed row count. A gather segment contains the physical page, inclusive
  and exclusive row boundaries within that page, and destination row offset.
- The output holds both index columns and any caller-requested alignment
  padding. The caller owns workspace allocation, reuse, and stream ordering.
  The operators run as part of prefill outside graph replay.
- The kernels specialize by tiling, layout, and optional inputs. Request and
  query offsets remain runtime values. The request tile rounds the group size
  up to a power of two.
- For groups of up to 64 requests, whole-row packing reuses request offsets
  across the 128 SWA columns and each complete block of 128 compressed
  columns. It requires an unpadded output and a compressed width divisible
  by 128. Other layouts and larger groups use column tiles.
- A program packs 64 rows for SWA-only INT32 indices. With compressed
  indices or INT64 SWA indices it packs 16 rows to limit on-chip buffer use.

## Origin and Differences

- This implementation is specific to the Ascend FlashMLA prefill path.
- The descriptor kernel builds gather geometry on the device. The packing
  kernel combines index rebasing, length masking, and padding in one launch.

## Test Cases

The A5 nightly tests run each operator on the current NPU and compare the
results against a bit-exact CPU reference. Descriptor cases cover contexts from one
token to 1M, partial pages and empty requests within a group. Index cases
exercise 2,047/2,048/2,049 query rows and groups of eight and nine requests
at the tile-selection boundaries, with strided inputs and padded outputs.
Groups of 17 and 33 requests exercise larger request tiles. Groups of 64
and 65 requests cover both sides of the whole-row packing limit.
INT64 cases cover SWA-only rows, two compressed tiles, and out-of-range
indices whose low 32 bits identify a valid row.
A composed test checks that the resulting indices select the expected physical
KV rows.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dsv41_flashmla_prefill.py
```
