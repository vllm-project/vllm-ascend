# Vision SWA index expansion

## Description

`expand_vision_swa_indices` expands the per-token visible intervals produced by
the DeepSeek vision DSA prefill builder into physical paged KV slots. A
page-sized group can cross one KV page boundary. Each tile reads the two page
IDs once per visible group and broadcasts them to its columns. Columns outside
the visible interval are set to `-1`.

For column `j` inside the visible length, `p = start + j`. The slot is
`block_table[request, clamp(p // block_size, 0, pages - 1)] * block_size + p % block_size`.

The Triton path is available on NPU through the vision DSA metadata builder.
It was validated on Ascend 910B3 with eager execution and ACLGraph replay.

## Parameters

| Parameter | Input/output | Dtype | Shape or value |
| --- | --- | --- | --- |
| `block_table` | Input | int32 | `[requests, pages]`, unit column stride |
| `request_ids` | Input | int32 | `[tokens]`, valid block-table row for each query |
| `starts` | Input | int32 | `[tokens]`, first visible logical token |
| `lengths` | Input | int32 | `[tokens]`, visible interval length |
| `block_size` | Input | int | 32, 64, or 128 |
| `width` | Input | int | SWA window size plus maximum image-token count |
| Return value | Output | int32 | `[tokens, 1, width]`, contiguous |

## Constraints

The builder passes nonempty token and page dimensions and contiguous per-token
metadata on the same device. The table can have a padded row stride. The
builder enables Triton for int32 query offsets and sequence lengths. It converts
the derived token metadata to int32 before launch and uses its tensor path for
wider inputs, unsupported layouts and other page sizes. The kernel uses
fixed tile sizes and runtime token counts, widths, and row strides. Page size
determines the compile-time shift and mask. Graph replay allows metadata values
to change while the captured tensor shapes and addresses are fixed.

## Origin and differences

DeepInfer expands sliding-window indices on device from compact interval
metadata. This implementation applies that approach to vLLM-Ascend's existing
vision intervals and paged block table. It avoids materializing a copy of the
request block table for each token and avoids intermediate dense position and
page-number tensors.

## Test cases

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_vision_swa_indices.py
python benchmarks/benchmark_vision_swa_indices.py --rounds 3 --pairs 80
```

The tests compare slots and lengths exactly with the tensor implementation for
mixed text and vision requests, chunk and page boundaries, strided tables, and
changed metadata at ACLGraph replay. The benchmark times the complete metadata
builder and records latency and peak incremental allocated memory.
