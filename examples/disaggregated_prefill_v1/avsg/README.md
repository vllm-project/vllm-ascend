# AVSG for disaggregated decode on Ascend

Use vLLM Core `c410543d9` with its native HiSparse layout and Resident policy.
Core allocates the Host source and interleaved Hot pages, tracks residency,
and schedules writeback and prefetch. It can reuse resident history on a
prefix hit and reclaim the same pages under memory pressure.

## Installation

Use a CANN revision that includes both
[#1486, strided Copy](https://gitcode.com/cann/cann-recipes-infer/pull/1486) and
[#1506, Match with resident pages](https://gitcode.com/cann/cann-recipes-infer/pull/1506).
Apply #1486 first, then #1506. Build and install `avsg_match`, `avsg_copy`,
and the matching PyTorch extension together on the decode nodes.
Use the extension that registers the `npu_avsg_match.resident` overload
and the operator library that exports `aclnnAvsgMatchV2`. The connector
binds this overload once per index group. The default Match API is unchanged.
Source the installed vendor environment before starting
the worker. AVSG loads the wheel's extension library directly. Avoid
importing `custom_ops` in the worker startup script. Its package initializer
can replace the native NPU indexer, which handles the interleaved Key view.

Use a separate process to check both registrations and the indexer binding.

```python
import torch
import torch_npu
from vllm_ascend.hisparse.cache_ops import _load_avsg

indexer = torch_npu.npu_quant_lightning_indexer
_load_avsg()
assert torch_npu.npu_quant_lightning_indexer is indexer
print(torch.ops.custom.npu_avsg_match.resident)
print(torch.ops.custom.npu_avsg_copy)
```

## Configuration

Set `"enable_avsg": true` in the decode HiSparse connector's
`kv_connector_extra_config`. For MultiConnector, put the flag on the
HiSparse child. The flag is local to this connector so that the same
worker can use an independent transport connector. Omit the flag for the
native HiSparse resolver and gather.

Use packed INT8 C8, power-of-two pages, and TopK up to 2,048 aligned to
64. The Hot capacity per request must be a power of two up to 8,192, a
multiple of both the page size and TopK, and large enough for TopK times
the maximum query count. At most four queries per request are supported.
The TP8 deployment uses 128-token pages, TopK 2,048, MTP3 and 8,192 Hot
slots per request. For the shared Host pool on A2 and A3, reserve 2 MiB
huge pages on the decode host. Each tensor-parallel rank needs a local
NPU mapping of the same shared memory.

## Execution

One Match per indexer group filters future tokens, resolves Resident and
Hot addresses, and packs valid rows in TopK order. The group keeps its
own hash with two int32 words per logical Hot slot. Core maps a batch row
to a stable request state. The connector clears that state across groups
on admission or resume, including reuse of the same ID and pages. Batch
reordering and appending pages preserve hits. A runner that replaces live
pages without preserving their contents must clear the affected state
before replay.
Only nonresident misses require a Host read. Each layer runs one strided
Copy on the existing prefetch stream, then native C8 sparse attention
reads the physical rows. Padded graph queries are excluded from both Copy
and attention. For example, three four-query requests in a four-request
graph use cumulative ends `[4, 8, 12, 12]`.
