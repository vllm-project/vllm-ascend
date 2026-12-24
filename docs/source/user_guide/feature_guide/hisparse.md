# HiSparse on Ascend

This document introduces HiSparse on Ascend, which keeps a Host mirror of sparse MLA KV rows and refills only the missing rows selected by attention to reduce the NPU cache capacity needed for long contexts, and describes how to configure, verify, and tune it for sparse RoPE MLA/SFA models served by Model Runner V2 on A3 and 950PR&950DT Products.

## Feature Introduction

HiSparse keeps a Host mirror of sparse MLA KV rows and refills only the missing
rows selected by attention. This reduces the NPU cache capacity needed for long
contexts. The experimental Ascend backend supports A3 through the arch22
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
contexts. A3 supports INT8 C8 KV: Main KV stores INT8 values, BF16 RoPE and
FP32 scales; Indexer KV stores INT8 values with FP16 scales. 950PR&950DT Products retain BF16 KV
and native C8 (E4M3FN values with FP32 scales), with independent Main and
Indexer KV dtype selection. The A3 extension does not add a BF16 HiSparse
serving path or change the existing non-HiSparse BF16 path.

On a single A3 or Ascend 950PR&950DT node with colocated Prefill and Decode, you can
[combine HiSparse with AscendStore](#combining-hisparse-with-ascendstore)
to offload historical KV to local DDR and reuse full KV blocks across requests.
MemCache is supported. Experimental direct Mooncake Store transfers have been
tested on Ascend 950 with HIXL `ub_ctp`.

### Constraints and Limitations

| Category | Constraint |
| --- | --- |
| Hardware and software | A3 with the arch22 custom operators, or 950PR&950DT Products with a SIMT-capable CANN 9.2 toolchain. |
| Cache formats | A3: INT8 C8. 950PR&950DT Products: BF16 or native E4M3FN C8. C4 and TurboQuant are outside the current support scope. |
| Parallelism and transport | Single-instance serving supports PCP request sharding; DCP is unsupported on HiSparse instances. For P/D Pull, Decode requires PCP=1 and DCP=1, while Prefill may enable DCP. For layerwise P/D transfer, use eager Prefill, equal TP sizes and PP=PCP=DCP=1 on both endpoints. |
| Host storage | Use eager Host mirroring. With PCP > 1, each worker has a private Host pool. |
| Concurrent Host Pool Initialization | Initializing multiple HiSparse Host pools concurrently on the same host via MemFabric contends for contiguous host physical pages; `offload.initialize()` may fail even when total free host memory appears sufficient. |
| TopK | The existing SFA requirement of divisibility by 128 applies. |
| Feature mutual exclusion | HiSparse and `additional_config.sparse_kv_offload_config.enabled` cannot be enabled together. |

If HiSparse Host pool initialization fails, check the MemFabric logs for `Try HalMemCreate failed ret:6`. See [FAQ 26](../../faqs.md#faq-host-pinned-memory-207001) for checks and recovery commands, including how to check the number of free 2 MB blocks and when to drop caches or compact memory.

## Feature Usage

### Usage Example

For a single instance that runs both Prefill and Decode, use the basic example
below or [combine HiSparse with AscendStore](#combining-hisparse-with-ascendstore)
to reuse prefixes through [MemCache](#memcache) or
[Mooncake Store over HIXL](#experimental-direct-mooncake-store-transfers-over-hixl).
For separate instances, see [Prefill DCP with HiSparse on Decode](#prefill-dcp-with-hisparse-on-decode).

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

For A3 INT8 C8, use a compatible INT8 KV model and replace the two dtype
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

#### Fused C8 decode with QLIH and Copy-SFA

Set `enable_hisparse_fused` in `--additional-config` to enable the same fused
decode path on A3 and Ascend 950. The default is `false` and uses HisparseResolveResidency.
On eligible Ascend 950 C8 workloads, the default path overlaps refills
with attention and prefetches KV rows for layers that reuse the index.
Enabling Copy-SFA disables that separate overlap path for the group.
Use Model Runner V2, HiSparseConnector (directly or nested in MultiConnector),
PCP=1, PP=1, block size 128, TopK 2048 and a C8 cache. Rebuild the extension
and custom operators together when updating a source installation.

For GLM-5.2, add these flags to the colocated example. On A3, set
`--kv-cache-dtype int8` and `"indexer_kv_dtype":"int8"` in the attention
configuration. On Ascend 950, use FP8 for both caches.

```bash
--spec-method mtp --spec-tokens 3 \
--additional-config '{"enable_hisparse_fused":true}'
```

- A3 and Ascend 950 prepare block tables and fill flags for the next index
  group on AICPU during pure decode. Mixed batches, piecewise graphs and
  microbatches use the Torch planner. All layers in the group share one
  selection and refill plan. Unsupported fused decode layouts raise an error.
- QLIH selects TopK tokens and identifies misses on AI Core. FE updates
  slot mappings and selects eviction candidates on AICPU while Copy-SFA
  refills the cache and computes attention. Use zero to three speculative
  tokens and a multiple of 32 hot slots per request.
- Both caches must use INT8 on A3 or FP8 on Ascend 950. Unsupported devices,
  incompatible cache dtypes and missing native operators fail at startup.
  Fused decode never falls back to HisparseResolveResidency.
- With MTP3, keep `index_share_for_mtp_iteration` enabled for the single
  draft attention layer. The first draft pass selects rows. The next two
  reuse the source IDs and destination slots of the accepted row.

On Ascend 950 the private pinned Host pool is allocated on CPUs local to
the NPU when the worker's CPU mask permits it. The worker restores its CPU
affinity after allocation. MemFabric and shared pools keep their existing
placement. Set `enable_cpu_binding` to `false` in `--additional-config` to
disable CPU binding.

On A3, INT8 caches retain the 128-row logical block with 16-row physical
alignment. If any request needs more than 512 distinct rows, Copy-SFA
prefetches the batch before attention. A3-only builds group these transfers
in double buffers of up to eight rows each. With 32 local query heads, the
standard A3 kernel keeps intermediate attention sums on chip and looks
up KV addresses in parallel for full 2,048-token selections.

For BF16 queries with 64 heads, the Ascend 950 pipeline can interleave
steady refills with attention when every active request needs at most
1,024 distinct rows. One larger request makes the batch finish transfers
before attention. First fills and incremental appends also complete before
attention. When at least eight cores are free and the batch needs at most
1,024 steady rows in total, idle vector lanes handle the transfers.

Check a complete pure decode step on GLM-5.2 with MTP3. With fused decode
and the AICPU planner active, expect 22 calls each to `HisparsePreparePlan`,
`HisparseFusedQuantLightningIndexerHit` and `HisparseFindEvict`, plus
81 calls to `HisparseFusedScatterCopyQuantSparseFlashAttention`. A fused step should have no `HisparseResolveResidency`
calls. Check for positive refill counts to confirm that Host offload
occurred. Resident-only requests can use the same operators.

#### Prefill DCP with HiSparse on Decode

Use P/D Pull mode (`use_layerwise` unset or `false`, with `"transfer_backend": "memfabric"` on
both `MooncakeConnectorV2` configurations). Enable `--decode-context-parallel-size` greater than 1
only on Prefill (without HiSparse), following [Decode Context Parallel](context_parallel.md#dcp-usage)
for DCP sizing and `--cp-kv-cache-interleave-size`. Keep `PCP=1` and `DCP=1` on Decode, list
`HiSparseConnector` before `MooncakeConnectorV2` in `MultiConnector`, and set the same
`--block-size` on both endpoints so the Prefill and Decode blocks match the Decode Host Source
page size without block-size scaling.

1. Start the Prefill instance with DCP enabled and ordinary SFA KV cache. Add your model's
   `--kv-cache-dtype` and `--attention-config '{"indexer_kv_dtype": ...}'` options from
   [Usage Example](#usage-example); omit `--cp-kv-cache-interleave-size` to match `--block-size`
   automatically (or pass `128`):

   ```bash
   vllm serve "$MODEL_PATH" \
     --host 0.0.0.0 \
     --port 8001 \
     --tensor-parallel-size 2 \
     --decode-context-parallel-size 2 \
     --block-size 128 \
     --kv-transfer-config '{
       "kv_connector": "MooncakeConnectorV2",
       "kv_role": "kv_producer",
       "kv_port": 28000,
       "kv_connector_extra_config": {"transfer_backend": "memfabric"}
     }'
   ```

2. Start the Decode instance with HiSparse (`PCP=1`, `DCP=1`) and the same `--block-size`.
   Include the same `--kv-cache-dtype` option as Prefill, merge `"indexer_kv_dtype"` into
   `--attention-config` rather than passing the flag twice, and size `host_pool_gib` for your
   workload:

   ```bash
   vllm serve "$MODEL_PATH" \
     --host 0.0.0.0 \
     --port 8002 \
     --tensor-parallel-size 2 \
     --block-size 128 \
     --attention-config '{"hisparse_config": {"eager_host_mirror": true}}' \
     --kv-transfer-config '{
       "kv_connector": "MultiConnector",
       "kv_role": "kv_consumer",
       "kv_connector_extra_config": {
         "connectors": [
           {
             "kv_connector": "HiSparseConnector",
             "kv_role": "kv_consumer",
             "kv_connector_extra_config": {"host_pool_gib": 4}
           },
           {
             "kv_connector": "MooncakeConnectorV2",
             "kv_role": "kv_consumer",
             "kv_port": 28100,
             "kv_connector_extra_config": {"transfer_backend": "memfabric"}
           }
         ]
       }
     }'
   ```

3. Start the P/D pull proxy (see
   [Example Proxy for Deployment](../../tutorials/features/pd_disaggregation_mooncake_multi_node.md#7-example-proxy-for-deployment)):

   ```bash
   python examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
     --host 0.0.0.0 \
     --port 8000 \
     --prefiller-hosts "$PREFILL_HOST" \
     --prefiller-ports 8001 \
     --decoder-hosts "$DECODE_HOST" \
     --decoder-ports 8002
   ```

4. Send a completion request through the proxy and verify the transfer:

   ```bash
   curl -fsS http://127.0.0.1:8000/v1/completions \
     -H "Content-Type: application/json" \
     -d "{\"model\": \"$MODEL_PATH\", \"prompt\": \"Explain sparse attention.\", \"max_tokens\": 32}"
   ```

   The request returns HTTP 200 with generated text in `choices[0].text`, and the Decode worker
   logs `KV cache transfer for requests ... took ...` after MemFabric Pull completes from the
   Prefill DCP ranks. You can also query the Decode `/metrics` endpoint on port `8002` for
   `vllm:hisparse_cache_misses_total` as shown in [Verifying the Feature](#verifying-the-feature).

#### Combining HiSparse with AscendStore

AscendStore saves and restores Host Source and NPU Indexer pages. HiSparse
manages the Host Source, Resident, and Hot buffers.

##### MemCache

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

##### Experimental direct Mooncake Store transfers over HIXL

Follow the [Mooncake setup](kv_cache_pool_ascend_store.md#scenario-1-mooncake-backend)
to set `MOONCAKE_CONFIG_PATH` and use `protocol=ascend`. Disable SSD offload,
SSD prefetch and sleep mode. Leave `ASCEND_ENABLE_USE_FABRIC_MEM` unset.

**1. Configure HIXL on Ascend 950.** Run this command before starting the
scheduler and workers to enable both Device and Host endpoints.

```bash
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["ub_ctp:device","ub_ctp:host"]}'
```

**2. Configure HiSparse and Mooncake Store.** Keep the attention options from
the [basic example](#usage-example), enable prefix caching and pass the
following JSON to `--kv-transfer-config`.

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
        "kv_connector_extra_config": {"backend": "mooncake", "load_async": true}
      }
    ]
  }
}
```

Use an isolated DDR pool. A [timed-out PUT](https://github.com/kvcache-ai/Mooncake/issues/4491)
can overwrite another object. Stop using the affected pool and rebuild it
from trusted data before reuse.

#### Qualifying direct Mooncake Store transfers over MemFabric

The `mooncake_memfabric` backend registers the CPU address of HiSparse's
mapped Host Source and the device address of the NPU Indexer with the Store.
The Store reads and writes the tensors directly through its own TENT engine.
The private HiSparse mapping stays live through Store teardown. The pool
worker registers complete 2 MiB ranges only when they fit in the underlying
tensor storage. Transfers retain their original addresses and byte lengths.
The direct `mooncake_memfabric` backend remains disabled for colocated HiSparse serving.
The HIXL configuration above uses `mooncake`.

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

Use the [AscendStore configuration](#combining-hisparse-with-ascendstore)
and set `--prefill-context-parallel-size`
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
`vllm:external_prefix_cache_hits_total` to track external prefix hits and
`vllm:ascend_store_load_get_keys_total` to track keys read by AscendStore.
A request served from the local prefix cache may leave both counters unchanged.

To verify external reuse, send a request with a new prefix that spans several
complete blocks. After the prefix leaves the local cache, replay the request
while the external pool still holds the blocks. Check that external hit tokens
and GET keys increase while local hit tokens stay unchanged. Compare the output
with the first request using deterministic sampling. A successful response
alone can result from recomputation.

## Configuration Parameters

| Parameter | Description |
| --- | --- |
| `hisparse_config` | Enables Core HiSparse for the supported sparse Attention backend. |
| `eager_host_mirror` | Keep `true` for this foundation; Core maintains the Host KV mirror. |
| `host_pool_gib` | Host pool size in GiB. With PCP > 1, budget this amount per worker for the planned context lengths and concurrency. |
| `device_buffer_size` | Per-request Hot capacity in KV rows. It must hold the deduplicated union of rows selected during speculative verification and fit the resolver's on-chip UB budget. |
| `kv_cache_dtype` / `indexer_kv_dtype` | Select Main and Indexer KV formats independently from model-weight quantization. |
| `use_layerwise` (`MooncakeConnectorV2`) | Set in `kv_connector_extra_config` on both Prefill and Decode. With `false` (default), Decode pulls KV from Prefill. With `true`, Prefill pushes each layer's KV to Decode as it becomes ready. |

### AscendStore settings

For whole-block caching in a single Prefill/Decode instance, use the following settings.

| Parameter | Description |
| --- | --- |
| `kv_connector` / `kv_role` | In `--kv-transfer-config`, use `MultiConnector` with one `HiSparseConnector` and one `AscendStoreConnector`. Set `kv_role=kv_both` on the parent and both children. |
| `backend` / `load_async` | In the AscendStore child's `kv_connector_extra_config`, set `load_async=true` and choose `backend=memcache` or `backend=mooncake` (experimental HIXL `ub_ctp`). |
| `use_layerwise` / `discard_partial_chunks` | For whole-block caching, set `use_layerwise=false` and `discard_partial_chunks=true` on `AscendStoreConnector`. |
| `protocol` | Use `host_tcp` in the MemCache local configuration or `ascend` in the Mooncake Store configuration. |
| `hisparse_config.eager_host_mirror` | Set to `true` in `--attention-config`, including for Prefill-only saves. |
| `prefill_context_parallel_size` | Use `1`, or a larger size with the request-sharded decode configuration above. |

To fall back to local computation after an external load fails, set
`kv_load_failure_policy=recompute` in `--kv-transfer-config`.
