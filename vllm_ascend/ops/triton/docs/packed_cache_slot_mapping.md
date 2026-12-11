# Packed-cache slot mapping

During A5 MRV2 FULL decode replay, the attention metadata builder queues
compatible causal decode groups. Before FlashMLA SWA reads their flat slots,
`flush_packed_cache_slot_mappings` launches the mapper and clears the queue.

## Inputs and outputs

Each group supplies INT32 or INT64 physical slots, INT64 positions and INT32
query boundaries. The mapper writes INT32 page/row coordinates of shape
`[T, 2]` and INT64 flat slots of shape `[T]`. It divides valid physical slots
by the compression ratio, then uses the page size to compute the page and row.
At ratio 2, only completed pairs produce slots. Invalid slots, graph padding
and skipped updates produce `-1`.

## Dispatch and descriptor reuse

A batch shares the device, positions and query boundaries, token and request
counts, page size, compression ratio, skip-update policy, input strides and
slot dtype. Each group has its own contiguous output buffers. Page size,
compression ratio and slot dtype specialize the kernel. Counts and the
skip-update flag are runtime inputs.

The flush reuses a device pointer table while the ordered input and output
addresses match the cached descriptor. On a cache miss, it builds a new table
from host addresses during metadata preparation.

Prefill, PCP and graph capture bypass batching. Custom mapping backends keep
their own dispatch. Unsupported groups and singleton batches use the
single-group mapper. Overlapping output byte ranges on the same device trigger ordered single-group
execution for the entire queue, including views with different starting addresses.
Non-contiguous outputs also take this ordered path.

## Validation

The [A5 nightly tests](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_packed_cache_slot_mapping.py)
compare the batched outputs with the single-group mapper and a PyTorch
reference. They also cover mixed slot dtypes, persistent buffers and fully and partially
overlapping outputs.
