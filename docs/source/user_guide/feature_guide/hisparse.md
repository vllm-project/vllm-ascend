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
[combine HiSparse with AscendStore](#colocated-prefill-and-decode)
to reuse full KV blocks across requests with MemCache. Ascend 950 also
supports experimental [Mooncake Store transfers over HIXL](#experimental-direct-mooncake-store-transfers-over-hixl).

For disaggregated serving, [contribute spare Decode DRAM](#contributing-decode-dram-to-the-kv-pool)
for prefix reuse on Prefill with MemCache or Mooncake Store.

### Constraints and Limitations

| Category | Constraint |
| --- | --- |
| Hardware and software | A3 with the arch22 custom operators, or 950PR&950DT Products with a SIMT-capable CANN 9.2 toolchain. |
| A3 L1 switch | For both colocated and disaggregated serving over HCCS, HiSparse requires LingQu Computing Network 1.5.0 or later on the L1 switch. Version 1.5.1 is recommended. This requirement does not apply to RoCE. |
| Cache formats | A3: INT8 C8. 950PR&950DT Products: BF16 or native E4M3FN C8. C4 and TurboQuant are outside the current support scope. |
| Parallelism and transport | Single-instance serving supports PCP request sharding; DCP is unsupported on HiSparse instances. For P/D Pull, Decode requires PCP=1 and DCP=1, while Prefill may enable DCP. For layerwise P/D transfer, use eager Prefill, equal TP sizes and PP=PCP=DCP=1 on both endpoints. |
| Host storage | Use eager Host mirroring. With PCP > 1, each worker has a private Host pool. |
| Concurrent Host Pool Initialization | Initializing multiple HiSparse Host pools concurrently on the same host via MemFabric contends for contiguous host physical pages; `offload.initialize()` may fail even when total free host memory appears sufficient. |
| TopK | The existing SFA requirement of divisibility by 128 applies. |
| Feature mutual exclusion | HiSparse and `additional_config.sparse_kv_offload_config.enabled` cannot be enabled together. |

If HiSparse host pool initialization fails, check the MemFabric logs for
`Try HalMemCreate failed ret:6`.

On A3, if `free -h` shows little free host memory and a large `buff/cache`
value, you can release clean page cache and reclaimable filesystem metadata
before retrying. Run the following as root on the affected host during
troubleshooting only. Rebuilding caches can temporarily slow other workloads
on the same host.

```bash
echo 3 > /proc/sys/vm/drop_caches
```

Dropping caches does not compact fragmented memory. If free memory is
sufficient but allocation still fails, see [FAQ 26](../../faqs.md#faq-host-pinned-memory-207001)
to check for free 2 MiB blocks and compact memory if needed.

## Feature Usage

### Environment Preparation

**A3 BIOS setup for 1M-token contexts.** In both colocated and disaggregated
deployments, apply these settings to each A3 server running HiSparse with
1 TB or 2 TB of host DRAM. This includes the Decode servers in the
disaggregated examples below.

[Upgrade the BIOS through iBMC](https://gitcode.com/Ascend/memcache/wiki/MemCache%E6%89%A9%E5%A4%A7A3%E5%8F%AF%E7%94%A8%E5%86%85%E5%AD%98%E7%A9%BA%E9%97%B4.md#32-%E9%80%9A%E8%BF%87ibmc%E5%8D%87%E7%BA%A7bios%E8%A1%A5%E4%B8%81)
to version 32.85 or a later version supported by your server model.
Then enable `MSD Base Address Adjust` to make more host memory accessible
to HiSparse over HCCS.

**A3 with HDK 25.5.x.** MemFabric host-memory mapping requires the A3
AccOffload extension. If it is missing, source the CANN environment and run
`mfcli kernel install --soc-version A3`.

### Colocated Prefill and Decode

Set `MODEL_PATH` to a checkpoint that supports 1M tokens (1,048,576 tokens). The C8
examples use a 56 GiB host pool as a starting point.
Adjust `host_pool_gib` for your model, KV cache format, and concurrency.

=== "A3"

    Use a model that supports INT8 C8 for both KV caches.

    ```bash
    export VLLM_USE_V2_MODEL_RUNNER=1

    vllm serve "$MODEL_PATH" \
      --max-model-len 1048576 \
      --block-size 128 \
      --kv-cache-dtype int8 \
      --attention-config '{"indexer_kv_dtype":"int8","hisparse_config":{"eager_host_mirror":true}}' \
      --kv-transfer-config '{
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "host_pool_gib": 56,
          "transfer_backend": "memfabric"
        }
      }'
    ```

=== "A5"

    On A5 (950PR and 950DT), this example uses native FP8 C8 for both KV caches.

    ```bash
    export VLLM_USE_V2_MODEL_RUNNER=1

    vllm serve "$MODEL_PATH" \
      --max-model-len 1048576 \
      --block-size 128 \
      --kv-cache-dtype fp8 \
      --attention-config '{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true}}' \
      --kv-transfer-config '{
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "host_pool_gib": 56,
          "transfer_backend": "memfabric"
        }
      }'
    ```

    For a model using BF16 HiSparse, set `--kv-cache-dtype bfloat16` and
    `"indexer_kv_dtype": "bf16"`. Recalculate the host pool size for BF16.

Both commands use MemFabric for host-memory mapping. To reuse full KV
blocks across requests, first [set up MemCache](kv_cache_pool_ascend_store.md#scenario-2-memcache-backend).
Replace `--kv-transfer-config` in the command for your hardware with the JSON
below. AscendStore saves and restores complete blocks of Host Source and NPU
Indexer pages. See [AscendStore settings](#ascendstore-settings) for the
MemCache protocol and other requirements.

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "host_pool_gib": 56,
          "transfer_backend": "memfabric"
        }
      },
      {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "backend": "memcache",
          "load_async": true,
          "use_layerwise": false
        }
      }
    ]
  }
}
```

Omit `transfer_backend` from the HiSparse child to use native ACL registration
for a private pool.
See [Monitoring AscendStore prefix reuse](#monitoring-ascendstore-prefix-reuse)
for the metrics to check after startup.

#### Experimental direct Mooncake Store transfers over HIXL

On Ascend 950, enable prefix caching and use the colocated configuration
above with `backend=mooncake` and `load_async=true` on the AscendStore child.
Omit `transfer_backend` on the HiSparse child for native ACL registration.
Follow the [Mooncake setup](kv_cache_pool_ascend_store.md#scenario-1-mooncake-backend)
to set `MOONCAKE_CONFIG_PATH` and `protocol=ascend`. Disable SSD offload,
SSD prefetch and sleep mode. Leave `ASCEND_ENABLE_USE_FABRIC_MEM` unset.

Enable both HIXL endpoints before starting the scheduler and workers:

```bash
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["ub_ctp:device","ub_ctp:host"]}'
```

Use an isolated DDR pool. A [timed-out PUT](https://github.com/kvcache-ai/Mooncake/issues/4491)
can overwrite another object. Stop using the affected pool and rebuild it
from trusted data before reuse.

#### Request-sharded decode with AscendStore

Use the [colocated AscendStore configuration](#colocated-prefill-and-decode)
and set `--prefill-context-parallel-size`
greater than 1.
Run Prefill and Decode on the same node with DCP=1, PP=1, and KVPP disabled.
The `FULL` graph mode is unsupported.
Reuse existing external cache entries with PCP=1, and warm the cache after enabling PCP or changing TP or PCP size.

### Prefill and Decode Disaggregation

For SFA serving, start Prefill and Decode on separate hosts with the same
checkpoint and KV formats. These examples use layerwise Push with eager Prefill.
Use matching TP sizes and keep PP, PCP and DCP at 1 on both hosts. Set
`transfer_backend` and `memfabric_transfer_protocol` on **both**
`MooncakeConnectorV2` endpoints. On Decode, put `HiSparseConnector` first
in `MultiConnector` and set `host_pool_gib` there.

On A5, [reserve static huge pages](#reserve-static-huge-pages-on-a5-950pr-and-950dt)
before starting Decode.

=== "A3"

    These commands use SDMA over HCCS on both hosts.

    **Prefill**

    ```bash
    export VLLM_USE_V2_MODEL_RUNNER=1

    vllm serve "$MODEL_PATH" \
      --enforce-eager \
      --port 8001 \
      --max-model-len 1048576 \
      --block-size 128 \
      --kv-cache-dtype int8 \
      --attention-config '{"indexer_kv_dtype":"int8"}' \
      --kv-transfer-config '{
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_producer",
        "kv_port": 28000,
        "kv_connector_extra_config": {
          "transfer_backend": "memfabric",
          "memfabric_transfer_protocol": "sdma",
          "use_layerwise": true
        }
      }'
    ```

    **Decode**

    ```bash
    export VLLM_USE_V2_MODEL_RUNNER=1

    vllm serve "$MODEL_PATH" \
      --port 8002 \
      --max-model-len 1048576 \
      --block-size 128 \
      --kv-cache-dtype int8 \
      --attention-config '{"indexer_kv_dtype":"int8","hisparse_config":{"eager_host_mirror":true}}' \
      --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
          "connectors": [
            {
              "kv_connector": "HiSparseConnector",
              "kv_role": "kv_consumer",
              "kv_connector_extra_config": {"host_pool_gib": 56}
            },
            {
              "kv_connector": "MooncakeConnectorV2",
              "kv_role": "kv_consumer",
              "kv_port": 28100,
              "kv_connector_extra_config": {
                "transfer_backend": "memfabric",
                "memfabric_transfer_protocol": "sdma",
                "use_layerwise": true
              }
            }
          ]
        }
      }'
    ```

=== "A5"

    **Prefill**

    ```bash
    export VLLM_USE_V2_MODEL_RUNNER=1

    vllm serve "$MODEL_PATH" \
      --enforce-eager \
      --port 8001 \
      --max-model-len 1048576 \
      --block-size 128 \
      --kv-cache-dtype fp8 \
      --attention-config '{"indexer_kv_dtype":"fp8"}' \
      --kv-transfer-config '{
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_producer",
        "kv_port": 28000,
        "kv_connector_extra_config": {
          "transfer_backend": "memfabric",
          "memfabric_transfer_protocol": "device_urma",
          "use_layerwise": true
        }
      }'
    ```

    **Decode**

    ```bash
    export VLLM_USE_V2_MODEL_RUNNER=1

    vllm serve "$MODEL_PATH" \
      --port 8002 \
      --max-model-len 1048576 \
      --block-size 128 \
      --kv-cache-dtype fp8 \
      --attention-config '{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true}}' \
      --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
          "connectors": [
            {
              "kv_connector": "HiSparseConnector",
              "kv_role": "kv_consumer",
              "kv_connector_extra_config": {"host_pool_gib": 56}
            },
            {
              "kv_connector": "MooncakeConnectorV2",
              "kv_role": "kv_consumer",
              "kv_port": 28100,
              "kv_connector_extra_config": {
                "transfer_backend": "memfabric",
                "memfabric_transfer_protocol": "device_urma",
                "use_layerwise": true
              }
            }
          ]
        }
      }'
    ```

After both services are ready, route requests through the
[D-first proxy](layerwise_and_sparse_kv_cache_offloading.md#4-start-the-pd-proxy).

#### Reserve static huge pages on A5 (950PR and 950DT)

Before starting workers on each host that allocates a shared HiSparse host
pool through MemFabric, reserve static HugeTLB pages on the host. If the
huge page mapping fails, MemFabric can fall back to a file in `/dev/shm`.
Independent TP groups can then contend for the same file and fail to start.

Check the default page size and current reservation on the host.

```bash
grep -E '^(Hugepagesize|HugePages_(Total|Free|Rsvd)):' /proc/meminfo
```

For example, with 2 MiB pages (`Hugepagesize: 2048 kB`), the following
command sets a host-wide target of 255,000 pages (about 498 GiB).
Adjust the target for all pools and other HugeTLB users on the host,
then run the command as root.

```bash
echo 255000 > /proc/sys/vm/nr_hugepages
```

Recheck `/proc/meminfo` before startup. Verify that
`HugePages_Free - HugePages_Rsvd` covers all independent pools.
For example, eight 56 GiB pools on one Decode host require 448 GiB
(229,376 free 2 MiB pages).

#### Contributing Decode DRAM to the KV pool

With disaggregated SFA serving, Prefill can reuse prefixes stored in spare Decode
DRAM while HiSparse maintains its own Host mirror. Budget pool capacity
separately from HiSparse's `host_pool_gib` on each worker.

On non-A5 devices, including A3, Decode pooling with `AscendStoreConnector`
requires HDK 26.1.0 or later. The A3 setup instructions for HDK 25.5.x
apply only when Decode pooling is disabled.

Use the same [AscendStore backend](kv_cache_pool_ascend_store.md) on both endpoints.

- **MemCache** — Set `backend=memcache` as in the example below. Configure the
  MetaService and LocalServices. In standalone mode, the LocalService provides
  capacity and the worker must contribute zero DRAM and HBM.
- **Mooncake Store** — Set `backend=mooncake` (the AscendStore default). Point
  both clients at the same Mooncake master. Set `protocol=ascend` and configure
  the per-worker `global_segment_size` in the file selected by `MOONCAKE_CONFIG_PATH`.
  For example, use `"0"` on Prefill and `"8GB"` on Decode for a 32 GiB pool with
  four Decode workers. Check for a `MOONCAKE_GLOBAL_SEGMENT_SIZE` override.

On Prefill, use a `kv_producer` MultiConnector with `MooncakeConnectorV2`
(`transfer_backend=memfabric`, `use_layerwise=false`) and `AscendStoreConnector`
(`enable_lookup=true`). Keep HiSparse on Decode only. Changing the pool backend
does not change the MemFabric P/D transport.
Use the same block size and MemFabric protocol on both endpoints. The example
uses Pull. For Push, set Mooncake's `use_layerwise` to `true` on both endpoints,
use eager Prefill and matching TP sizes, and set `PP=PCP=DCP=1` on both endpoints.
Keep the Decode AscendStore connector's `use_layerwise` disabled.

On Decode, disable local prefix caching with `--no-enable-prefix-caching`.
Enable `eager_host_mirror` and set `PP=PCP=DCP=1` on Decode.
Choose a speculative decoding method supported by the model and the selected
HiSparse transport. For Qwen3.8-Flash-Next, set the same method
and `num_speculative_tokens` on Prefill and Decode. With different settings,
both services can start but KV transfer can fail on the first request due to
missing draft layers or incompatible KV block sizes.

Use the following built-in connectors in this order with
`--kv-transfer-config`. Choose the Host pool size for your workload.

```json
{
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
        "kv_connector_extra_config": {"transfer_backend": "memfabric", "use_layerwise": false}
      },
      {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
          "backend": "memcache",
          "enable_lookup": false,
          "save_decode_cache": false,
          "use_layerwise": false
        }
      }
    ]
  }
}
```

The Decode Store contributes capacity without looking up prefixes, saving
generated KV or registering model buffers. Leave `load_async` disabled and
omit `store_tp_size`. MooncakeConnectorV2 handles the request transfer.

To verify reuse, set the Prefill contribution to zero and use only the Decode
node as a capacity provider. Confirm the expected capacity on the Mooncake
master or MemCache MetaService. Clear the local Prefill prefix cache between
two identical requests and check the Prefill
[pool counters](#monitoring-ascendstore-prefix-reuse). Decode external hits
can include P/D transfers and do not establish a pool hit.

#### Prefill DCP with HiSparse on Decode

For SFA with [Prefill DCP](context_parallel.md#dcp-usage) greater than 1,
adapt the [P/D commands](#prefill-and-decode-disaggregation) as follows.
Layerwise Push to HiSparse requires DCP=1 on both hosts.

- **Both hosts** — Use MemFabric Pull (`"use_layerwise": false` on both `MooncakeConnectorV2` endpoints) and the [Pull proxy](../../tutorials/features/pd_disaggregation_mooncake_multi_node.md#7-example-proxy-for-deployment). For this example, set `--tensor-parallel-size 2 --block-size 128` on both hosts.
- **Prefill** — Add `--decode-context-parallel-size 2 --cp-kv-cache-interleave-size 128` and leave HiSparse disabled.
- **Decode** — Keep PCP=1 and DCP=1, with `HiSparseConnector` before `MooncakeConnectorV2`. Both hosts' kernel block sizes must match the Decode Host Source page size.

### Verifying the Feature

Send a request and check the server's metrics endpoint for the HiSparse miss
counter. The counter can stay at zero when selected rows are already on the NPU.

```bash
curl -fsS http://127.0.0.1:8000/metrics | grep '^vllm:hisparse_cache_misses_total'
```

#### Monitoring AscendStore prefix reuse

Check the server's `/metrics` endpoint for `vllm:external_prefix_cache_hits_total`
and `vllm:ascend_store_load_get_keys_total`. Replay a multi-block prefix after
it leaves the local cache but while the external pool still holds it. Both
counters should increase without additional local hits. Compare outputs
using deterministic sampling to rule out incorrect reuse.

### Optional TENT Environment Setup

These settings apply only to a standalone Mooncake Store using MemFabric.
HiSparse serving does not support the `mooncake_memfabric` backend.
The HIXL and P/D examples above do not require TENT.

Set the following variables on both the Store client and the remote holder.
Use the same `MF_STORE_PROTOCOL` on both hosts: `device_rdma` for RDMA or
`device_urma` for URMA.

```bash
export MC_USE_TENT=1
export MF_STORE_PROTOCOL=device_rdma
export MC_STORE_MEMCPY=0
unset MC_FORCE_TCP
export MC_TENT_CONF='{"transports":{"memfabric":{"enable":true}},"policy":[{"name":"default_memory","segment_type":"memory","transports":["memfabric"]}]}'
```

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
