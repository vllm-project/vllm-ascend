# HiSparse on Ascend

## Feature Introduction

HiSparse keeps a Host mirror of sparse MLA KV rows and refills only the missing
rows selected by attention. This reduces the NPU cache capacity needed for long
contexts. The experimental Ascend backend supports A2/A3 through the arch22
resolver and 950PR&950DT Products through the SIMT resolver. 950PR&950DT Products require a SIMT-capable CANN 9.2
toolchain; build the custom operators for the target architecture.

### Working Principle

HiSparse keeps recent KV rows in the NPU Resident cache and uses the NPU Hot
cache for rows refilled from Host memory. The resolver checks the selected rows
against both NPU caches. Resident and Hot
hits can be read directly. For misses, HiSparse refills only the missing rows
from the Host KV mirror into Hot before attention runs. With speculative decoding,
the resolver considers the selected rows for all query tokens of a request
together before evicting Hot rows.

### Usage Scenarios

Use HiSparse with Model Runner V2 for sparse RoPE MLA/SFA models serving long
contexts. A2/A3 support INT8 C8 KV: Main KV stores INT8 values, BF16 RoPE and
FP32 scales; Indexer KV stores INT8 values with FP16 scales. 950PR&950DT Products retain BF16 KV
and native C8 (E4M3FN values with FP32 scales), with independent Main and
Indexer KV dtype selection. The A2/A3 extension does not add a BF16 HiSparse
serving path or change the existing non-HiSparse BF16 path.

On a single A3 or Ascend 950 node with colocated Prefill and Decode, you can
[combine HiSparse with AscendStore](#combining-hisparse-with-ascendstore)
to offload historical KV to local DDR and reuse full KV blocks from MemCache
across requests.

### Constraints and Limitations

| Category | Constraint |
| --- | --- |
| Hardware and software | A2/A3 with the arch22 custom operators, or 950PR&950DT Products with a SIMT-capable CANN 9.2 toolchain. |
| Cache formats | A2/A3: INT8 C8. 950PR&950DT Products: BF16 or native E4M3FN C8. C4 and TurboQuant are outside the current support scope. |
| Parallelism and transport | Single-instance serving supports PCP request sharding. For layerwise P/D transfer, use eager Prefill, equal TP sizes and PP=PCP=DCP=1 on both endpoints. DCP is unsupported. |
| Host storage | Use eager Host mirroring. With PCP > 1, each worker has a private Host pool. |
| Concurrent Host Pool Initialization | Initializing multiple HiSparse Host pools concurrently on the same host via MemFabric contends for contiguous host physical pages; `offload.initialize()` may fail even when total free host memory appears sufficient. |
| TopK | The existing SFA requirement of divisibility by 128 applies. |
| Feature mutual exclusion | HiSparse and `additional_config.sparse_kv_offload_config.enabled` cannot be enabled together. |

If HiSparse Host pool initialization fails, check the MemFabric logs for `Try HalMemCreate failed ret:6`. See [FAQ 26](../../faqs.md#faq-host-pinned-memory-207001) for checks and recovery commands, including how to check the number of free 2 MB blocks and when to drop caches or compact memory.

## Feature Usage

### Usage Example

Set `MODEL_PATH` to a compatible sparse MLA model and start the server with
Model Runner V2. The following example uses BF16 KV on 950PR&950DT Products:

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve "$MODEL_PATH" \
  --block-size 128 \
--kv-cache-dtype bfloat16 \
--attention-config '{"indexer_kv_dtype":"bf16","hisparse_config":{"eager_host_mirror":true}}' \
--kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":4}}'
```

For native C8 on 950PR&950DT Products, replace the two dtype options with:

```bash
--kv-cache-dtype fp8 \
--attention-config '{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true}}'
```

For A2/A3 INT8 C8, use a compatible INT8 KV model and replace the two dtype
options with:

```bash
--kv-cache-dtype int8 \
--attention-config '{"indexer_kv_dtype":"int8","hisparse_config":{"eager_host_mirror":true}}'
```

These options select KV-cache quantization independently of model-weight
quantization; keep the weight-quantization options required by the model.

On A3 with HDK 25.5.1, select MemFabric in the HiSparse connector to provide
AIV Host-memory mapping. The SDK must include the A3 AccOffload extension.
If the extension is missing, source the CANN environment and build it with
`mfcli kernel install --soc-version A3`.

```bash
--kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":4,"transfer_backend":"memfabric"}}'
```

For a `MultiConnector` configuration, put `transfer_backend` in the
`HiSparseConnector` child's extra configuration. This setting selects
the private Host allocator. Omitting it uses native ACL Host-memory registration.

For SFA serving with separate Prefill and Decode instances, pair `HiSparseConnector` with `MooncakeConnectorV2` on Decode.
On both endpoints, set `transfer_backend` to `"memfabric"` in the Mooncake connector's
`kv_connector_extra_config`. By default, Decode pulls KV. Set `use_layerwise` to `true`
on both endpoints to push each layer from Prefill as it becomes ready, and use the
[D-first proxy](layerwise_and_sparse_kv_cache_offloading.md#4-start-the-pd-proxy).

### Prefetch three follower layers with URMA on Ascend 950

For native packed C8 KV and FULL decode graphs on Ascend 950, a four-layer
index-sharing group can use eight AICPU-driven UDMA streams for its three
followers. Each rank allocates a private MemFabric LOCAL Host pool. The graph
publishes its compact refill plan to Host memory. A Host worker builds copy
descriptors for the current replay, and the AICPU submits the transfers on the
eight streams. The leader gathers its own rows and runs ordinary sparse
attention. Each follower waits for its own refill before reading its Hot cache.

This option requires a MemFabric SDK extension exposing
`memfabric_hybrid.offload.OFFLOAD_FLAG_A5_URMA_8`, instance-based LOCAL
allocation and `Executor.AICPU`. The Python bindings, native libraries and
installed AICPU kernel must be compatible. Availability in a stock MemFabric
wheel is not guaranteed. Set up the Host-to-device URMA transport on each rank
before starting the server. Build the vLLM Ascend package for Ascend 950 with
the CANN BiSheng toolchain (`ASCConfig.cmake`) to include the plan exporter.

Use the native FP8 C8 HiSparse settings above with Model Runner V2, a private Host
pool and a full decode graph. Add the following options to the service command.

```bash
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
--additional-config '{"enable_hisparse_urma_prefetch":true}'
```

The option defaults to `false`. To verify the transfer on an Ascend 950 with the
extension installed, run the focused test in the matching vLLM Ascend checkout.
It replays changing refill plans and checks the bytes copied for the leader and
all three followers, including untouched Hot rows and page padding.

```bash
pytest -q -rs tests/e2e/pull_request/one_card/test_hisparse_integration.py::test_urma_prefetch_graph_refills_three_followers
```

Set `"hisparse_urma_descriptor_backend":"device"` in the same additional
configuration to generate all three followers' descriptors in one Ascend C
SIMT launch. The default `"host"` uses the Host plan mailbox and descriptor
workers. In the device mode, each valid refill row produces one descriptor.
The eight lanes consume the packets after a device event. With either backend,
each follower's attention stream waits for that layer's eight payload events.
The HiSparse decode groups share one producer stream per NPU from the separate
SyncLaunch stream pool. The device backend supports up to 1024 decode rows in
the resolver workspace. It needs a SIMT-capable CANN build and the same
eight-lane MemFabric SDK as the Host descriptor backend.

Measure decode performance on the target deployment. Compare the Host and
device descriptor backends with the same model, tensor parallel size, graph mode,
input/output lengths and request concurrency. Report prefetch duration and
decode time per output token separately.

### Combining HiSparse with AscendStore

AscendStore saves and restores Host Source and NPU Indexer pages. HiSparse
manages the Host Source, Resident, and Hot buffers.

Use the vLLM Core revision pinned by the matching vLLM Ascend build with
Ascend HiSparse support. Keep the attention options above and pass the following
JSON to `--kv-transfer-config`.

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"host_pool_gib": 4}
      },
      {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"backend": "memcache", "load_async": true}
      }
    ]
  }
}
```

See [KV Cache Pool](kv_cache_pool_ascend_store.md) for MemCache setup and
[AscendStore settings](#ascendstore-settings) for the required options.
See [Monitoring AscendStore prefix reuse](#monitoring-ascendstore-prefix-reuse)
for the metrics to check after startup.
The Mooncake storage backend for AscendStore is deferred pending a fix for
[PUT timeout data corruption](https://github.com/kvcache-ai/Mooncake/issues/4491).

#### Qualifying direct Mooncake Store transfers over MemFabric

The `mooncake_memfabric` backend registers the CPU address of HiSparse's
mapped Host Source and the device address of the NPU Indexer with the Store.
The Store reads and writes the tensors directly through its own TENT engine.
The private HiSparse mapping stays live through Store teardown. The pool
worker registers complete 2 MiB ranges only when they fit in the underlying
tensor storage. Transfers retain their original addresses and byte lengths.
The live HiSparse connector retains the PUT timeout admission check above.

Run the following check on a dedicated two-host pool with Ascend devices,
the MemFabric Offload and Trans APIs, and a Mooncake build with TENT and
MemFabric support. Use the same TENT settings on the remote holder and
test client. Set `MF_STORE_PROTOCOL` to the transport supported by both
endpoints (`device_rdma` or `device_urma`).

Use MemFabric Trans for the existing HiSparse allocations. If your Mooncake
build supports GVA, leave `transports.memfabric.gva.enabled` unset or false.
GVA publishes whole buffers allocated by its own context.

Mooncake reads the TENT configuration and selects the transport. The example
below routes both Host Source and Indexer transfers exclusively through MemFabric.

```bash
export MC_USE_TENT=1 MF_STORE_PROTOCOL=device_rdma MC_STORE_MEMCPY=0
unset MC_FORCE_TCP
export MC_TENT_CONF='{"transports":{"memfabric":{"enable":true}},"policy":[{"name":"default_memory","segment_type":"memory","transports":["memfabric"]}]}'
```

Start a dedicated master and metadata service as described in [KV Cache
Pool](kv_cache_pool_ascend_store.md). On the remote host, select the NPU
before starting the Store client and contribute a DDR segment. For example,
run the following holder with `METADATA_SERVER` and `MASTER_SERVER` set to
the endpoints from the client configuration:

```python
import os
from threading import Event

import torch
import torch_npu
from mooncake.store import MooncakeDistributedStore
from vllm.utils.network_utils import get_ip

torch.npu.set_device(0)
store = MooncakeDistributedStore()
rc = store.setup(get_ip(), os.environ["METADATA_SERVER"], 1 << 30, 0,
                 "ascend", "", os.environ["MASTER_SERVER"])
if rc != 0:
    raise RuntimeError(f"Remote holder setup failed: {rc}")
try:
    Event().wait()
finally:
    store.close()
```

On the test host, set `MOONCAKE_CONFIG_PATH` to a Mooncake JSON file with
the same master and metadata endpoints, `protocol="ascend"`,
`global_segment_size=0`, and `preferred_segment=false`. From the repository
root run:

```bash
python benchmarks/qualify_hisparse_memfabric.py --isolated-test-pool --device 0
```

The check uses one A5 C8 Host Source object and one scattered Indexer object.
It reads both into distinct offsets, compares every byte, and removes its
private keys on success. Check the transport logs on both hosts for the
MemFabric installation and selected data protocol. Discard the isolated
pool after an unconfirmed operation. This check exercises transfer
correctness. Serving throughput and token latency require a model run.

If the Hub revision resolver is unavailable, pin the checkpoint commit when sharing
a persistent pool. Use a versioned directory when replacing local weights.

#### Request-sharded decode with AscendStore

Use the AscendStore configuration above and set `--prefill-context-parallel-size`
greater than 1.
Run Prefill and Decode on the same node with DCP=1, PP=1, and KVPP disabled.
The `FULL` graph mode is unsupported.
Reuse existing external cache entries with PCP=1, and warm the cache after enabling PCP or changing TP or PCP size.

### Verifying the Feature

Send a request and check the server's metrics endpoint for the HiSparse miss
counter. The counter can stay at zero when selected rows are already on the NPU.

```bash
curl -fsS http://127.0.0.1:8000/metrics | grep '^vllm:hisparse_cache_misses_total'
```

#### Monitoring AscendStore prefix reuse

Check the server's `/metrics` endpoint for
`vllm:external_prefix_cache_hits_total` to track prefix hits in MemCache and
`vllm:ascend_store_load_get_keys_total` to track keys read by AscendStore.
A request served from the local prefix cache may leave both counters unchanged.

## Configuration Parameters

| Parameter | Description |
| --- | --- |
| `hisparse_config` | Enables Core HiSparse for the supported sparse Attention backend. |
| `eager_host_mirror` | Keep `true` for this foundation; Core maintains the Host KV mirror. |
| `host_pool_gib` | Host pool size in GiB. With PCP > 1, budget this amount per worker for the planned context lengths and concurrency. |
| `device_buffer_size` | Per-request Hot capacity in KV rows. It must hold the deduplicated union of rows selected during speculative verification and fit the resolver's on-chip UB budget. |
| `kv_cache_dtype` / `indexer_kv_dtype` | Select main and Indexer KV formats independently from model-weight quantization. |
| `use_layerwise` (`MooncakeConnectorV2`) | Set in `kv_connector_extra_config` on both Prefill and Decode. With `false` (default), Decode pulls KV from Prefill. With `true`, Prefill pushes each layer's KV to Decode as it becomes ready. |

### AscendStore settings

For whole-block caching in a single Prefill/Decode instance, use the following settings.

| Parameter | Description |
| --- | --- |
| `kv_connector` / `kv_role` | In `--kv-transfer-config`, use `MultiConnector` with one `HiSparseConnector` and one `AscendStoreConnector`. Set `kv_role=kv_both` on the parent and both children. |
| `backend` / `load_async` | In the AscendStore child's `kv_connector_extra_config`, set `backend=memcache` and `load_async=true`. |
| `use_layerwise` / `discard_partial_chunks` | For whole-block caching, set `use_layerwise=false` and `discard_partial_chunks=true` on `AscendStoreConnector`. |
| `protocol` | Set to `host_tcp` in the MemCache local configuration. |
| `hisparse_config.eager_host_mirror` | Set to `true` in `--attention-config`, including for Prefill-only saves. |
| `prefill_context_parallel_size` | Use `1`, or a larger size with the request-sharded decode configuration above. |

To fall back to local computation after an external load fails, set
`kv_load_failure_policy=recompute` in `--kv-transfer-config`.
