# Packed-cache slot mapping

## Description

DeepSeek V4.1 on Model Runner V2 uses separate Triton kernels for pointer
tables and grouped slots. Both use `_store_slot_coordinates` to write the
page and row indices.

- **Ascend 950PR/950DT (A5) FULL decode replay** uses a table of pointers to
  independent cache groups. The attention metadata builder queues compatible
  causal decode groups. Before FlashMLA SWA reads their flat slots,
  `flush_packed_cache_slot_mappings` launches the mapper and clears the queue.
- **Atlas A2/A3 compact PCP prefill** uses `build_grouped_slot_coordinates` to
  convert all selected SWA groups in one launch. Bounded replay runs this step
  eagerly in both `NONE` and `FULL_DECODE_ONLY` modes. On A5 the SWA writer
  consumes each compact group's flat slots directly, including `-1` padding.

## Parameters

### Packed-cache groups

Each group supplies INT32 or INT64 physical slots, INT64 positions and INT32
query boundaries. The mapper writes INT32 page/row coordinates of shape
`[T, 2]` and INT64 flat slots of shape `[T]`. It divides valid physical slots
by the compression ratio, then uses the page size to compute the page and row.
At ratio 2, only completed pairs produce slots. Invalid slots, graph padding
and skipped updates produce `-1`.

### Compact PCP prefill

| Parameter | Role | Description | Data type | Shape |
| --- | --- | --- | --- | --- |
| `global_slots` | Input | Physical slots in compact global token order, with independent group and token strides | INT32 or INT64 | `[C, T]` |
| `group_specs` | Input | Contiguous pairs of source group ID and storage page size | INT32 | `[G, 2]` |
| `coords` | Output | Caller-owned, contiguous page and row coordinates | INT32 | `[G, T, 2]` |
| `warmup` | Attribute | Compile without reading or writing tensor data, defaults to `False` | bool | scalar |

## Constraints

All tensors in a launch must reside on the same NPU.

### Packed-cache dispatch and descriptor reuse

A batch shares the device, positions and query boundaries, token and request
counts, page size, compression ratio, skip-update policy, input strides and
slot dtype. Each group has its own contiguous output buffers. Page size,
compression ratio and slot dtype specialize the kernel. Counts and the
skip-update flag are runtime inputs.

The flush reuses a device pointer table while the ordered input and output
addresses match the cached descriptor. On a cache miss, it builds a new table
from host addresses during metadata preparation.

Prefill, PCP and graph capture bypass the pointer queue. Custom mapping backends keep
their own dispatch. Unsupported groups and singleton batches use the
single-group mapper. Overlapping output byte ranges on the same device trigger ordered single-group
execution for the entire queue, including views with different starting addresses.
Non-contiguous outputs also take this ordered path.

### Compact PCP prefill

For each pair `(group_id, page_size)`, the mapper reads one row of
`global_slots`. The group ID must be in `[0, C)` and the page size must be
positive. Each nonnegative slot maps to `(slot // page_size, slot % page_size)`.
Negative slots map to `(-1, -1)`. Empty batches require no launch.

`AscendDSAV41PCPTailMetadataBuilder` deduplicates the pairs at initialization.
Builders with the same pair share a coordinate row. For each batch of `T` tokens the caller
views the first `G * T` rows of its persistent coordinate buffer as
`[G, T, 2]`. One-token warmup uses the runtime slot dtype.

## Origin and differences

The mapper follows `AscendDSAV41MetadataBuilder._build_cache_slots`. Compact
PCP prefill uses uncompressed SWA slots, reads page sizes from `group_specs`
and writes only coordinates. It needs no per-step pointer table.

## Example

Run on an Atlas A2 or A3 with vLLM Ascend, Torch NPU and Triton-Ascend installed.
With 128 slots per page, slot `130` maps to page `1`, row `2`.

```python
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.packed_cache_slot_mapping import build_grouped_slot_coordinates

slots = torch.tensor([[130, -1]], dtype=torch.int32, device="npu")
specs = torch.tensor([[0, 128]], dtype=torch.int32, device="npu")
coords = torch.empty((1, 2, 2), dtype=torch.int32, device="npu")
build_grouped_slot_coordinates(slots, specs, coords)
result = coords.cpu().tolist()
assert result == [[[1, 2], [-1, -1]]]
print(result)
```

## Test cases

The [A5 nightly tests](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_packed_cache_slot_mapping.py)
compare the batched outputs with the single-group mapper and a PyTorch
reference. They also cover mixed slot dtypes, persistent buffers and fully and partially
overlapping outputs. The A2/A3 cases in the same file check exact coordinates
for reordered groups, mixed page sizes, negative slots, 64-bit addresses,
strided reads and changing batch sizes.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_packed_cache_slot_mapping.py
```
