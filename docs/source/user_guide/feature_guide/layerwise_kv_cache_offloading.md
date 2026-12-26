# Layerwise KV Cache Offloading Guide

In a disaggregated Prefill/Decode (PD) deployment, layerwise Prefill offload
reuses NPU KV buffers across layers on Prefill. Ordinary SFA Decode keeps its
active KV cache on the NPU. [HiSparse](hisparse.md) has its own Host pool.

For the underlying architecture and implementation details, see
[Layerwise KV Cache Offloading Design](../../developer_guide/Design_Documents/layerwise_kv_cache_offloading.md).

## Choosing a deployment

| Deployment | Support and requirements |
| :--- | :--- |
| Layerwise Prefill with ordinary Decode | Supported for the models below. Pair AscendStore with V2 Push on Prefill. Decode needs V2 Push and enough NPU memory for the active KV cache. |
| HiSparse Decode without shared Prefill buffers | Use `HiSparseConnector` with `MooncakeConnectorV2` on Decode and select MemFabric on both V2 endpoints. Pull is the default. Prefill can run without AscendStore. |
| Shared Prefill buffers with HiSparse Decode | Use AscendStore on Prefill and V2 MemFabric Push on both endpoints. Use eager Prefill, equal TP sizes and PP=PCP=DCP=1. Pull cannot release a shared slot safely. |
| HiSparse with AscendStore on the same instance | Use the [single-node pooling setup](hisparse.md#combining-hisparse-with-ascendstore) with both children in `kv_both` mode. Adding a PD connector to that pair is unsupported. |

## Migrating from sparse KV offload {: #migrate-sparse-kv-offload }

Remove `sparse_kv_offload_config` from `--additional-config` even if it was
disabled. The key now causes a startup error. For standalone SFA Decode,
reserve NPU memory for the full active KV cache. Reduce concurrency or the
context limit if necessary. The old Host offload and DSpark draft-prefix
transfer have no direct replacement.

If you also used `SfaRemoteD2HConnector` with shared Prefill buffers, follow the
[two endpoint examples](#layerwise-pd-transfer) and start the
[D-first proxy](#3-start-the-pd-proxy). Set `use_layerwise: true` on both
`MooncakeConnectorV2` endpoints. Renaming the connector alone selects Pull
and fails the buffer reuse check.

V2 uses the Mooncake transport by default. To use MemFabric, set
`transfer_backend: "memfabric"` on both V2 endpoints. Its default
`memfabric_transfer_protocol` is `device_urma`. Select a protocol supported
by both peers. The AscendStore backend is a separate choice.

## Supported Models

The shared-buffer planner selects a reuse policy based on the text model's
`model_type`. The table lists the Store backends for the documented model
configurations.

| Model | Text config type | AscendStore backend |
| :--- | :--- | :--- |
| [GLM-5.2 and GLM-5.3](../../tutorials/models/GLM5.2.md) | `glm_moe_dsa` | MemCache or Mooncake Store |
| [GLM-5.3-Flash](../../tutorials/models/GLM5.3-Flash.md) | `glm5_next_text` | MemCache or Mooncake Store |
| [GLM-5.4 (Experimental)](../../tutorials/models/GLM5.4.md) | `glm_loop_text` | MemCache with the [GLM-5.4 images](../../tutorials/models/GLM5.4.md#4-installation) |
| [DeepSeek-V4-Flash](../../tutorials/models/DeepSeek-V4-Flash.md) | `deepseek_v4` | MemCache or Mooncake Store. For Mooncake Store, use PP=PCP=1. |
| [DeepSeek-V4-Pro](../../tutorials/models/DeepSeek-V4-Pro.md) | `deepseek_v4` | MemCache |
| [Qwen3.8-Flash-Next](../../tutorials/models/Qwen3.8-Flash-Next.md) (Qwen4Exp) | `qwen4_exp` or `qwen4_exp_text` | MemCache or Mooncake Store |

## 1. Preparation

### Prefill Nodes {: #prefill-nodes }

For Mooncake Store, follow the setup in
[Mooncake Layerwise KV Cache Pooling](mooncake_layerwise_adaptation_and_optimization.md).
For models with multiple cache groups, see
[Mooncake Layerwise Hybrid Attention](mooncake_hybrid_attention.md) for
cache layout and deployment requirements.
For MemCache, follow the [MemCache setup](kv_cache_pool_ascend_store.md#scenario-2-memcache-backend)
for your hardware. This example uses Device UB on 950PR and 950DT Products.

=== "950PR and 950DT Products (Device UB)"

    Configure `mmc-meta.conf`:

    ```ini
    ock.mmc.meta_service_url = tcp://<META_HOST>:5000
    ock.mmc.meta_service.config_store_url = tcp://<CONFIG_STORE_HOST>:6000
    ock.mmc.meta.lease_ttl_ms = 30000
    ock.mmc.log_level = error
    ```

    Configure `mmc-local.conf` on every Prefill node:

    ```ini
    ock.mmc.meta_service_url = tcp://<META_HOST>:5000
    ock.mmc.local_service.config_store_url = tcp://<CONFIG_STORE_HOST>:6000
    ock.mmc.log_level = error
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_urma
    ock.mmc.local_service.dram.size = 10GB
    ```

    Start MetaService in a separate process:

    ```bash
    export MMC_META_CONFIG_PATH=/path/to/config/mmc-meta.conf
    python -c "from memcache_hybrid import MetaService; MetaService.main()"
    ```

    Prepare every Prefill node before starting vLLM:

    ```bash
    export MMC_LOCAL_CONFIG_PATH=/path/to/config/mmc-local.conf
    ```

For MemCache deployments on A3, follow the
[separated deployment guide](kv_cache_pool_ascend_store.md#Memcache-and-vLLM-Separated-Deployment).
Start the standalone provider and verify that it registers capacity before
starting vLLM. For each vLLM worker, set both
`ock.mmc.local_service.dram.size` and `ock.mmc.local_service.hbm.size` to
`0GB`, and set `ock.mmc.local_service.storage.enabled` to `false`.

## 2. Layerwise KV Cache Offload on Prefill

Requirements and limitations:

- On Prefill, set the top-level `kv_role` to `kv_producer` and use
  `MultiConnector` to pair `AscendStoreConnector` with a PD transfer connector.
  PD transfer must run in layerwise mode. With `MooncakeConnectorV2`, set
  `use_layerwise: true` on both endpoints.
- On the AscendStore child, set `use_layerwise: true` and explicitly configure
  `layerwise_num_shared_buffers`. Select the Store backend for your model.
- When graph execution is enabled with `use_layerwise: true` on
  `AscendStoreConnector`, use `PIECEWISE` graph mode.

### Configure Layerwise PD Transfer (MooncakeConnectorV2) {: #layerwise-pd-transfer }

Use `MooncakeConnectorV2` with `use_layerwise: true` on both endpoints to
push each layer's KV from Prefill to Decode. The example uses MemCache for
AscendStore on Prefill. Keep the model and parallelism options from your PD
deployment. Add these options to the Prefill launch command.

```bash
--kv-transfer-config '{
    "kv_connector": "MultiConnector",
    "kv_role": "kv_producer",
    "kv_connector_extra_config": {
        "connectors": [
            {
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_producer",
                "kv_port": 27300,
                "kv_connector_extra_config": {"use_layerwise": true}
            },
            {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_producer",
                "kv_connector_extra_config": {
                    "backend": "memcache",
                    "use_layerwise": true,
                    "layerwise_num_shared_buffers": 4,
                    "layerwise_prefetch_layers": 4,
                    "layerwise_independent_layers": [0]
                }
            }
        ]
    }
}'
```

Configure the layerwise PD connector on Decode as follows.

```bash
--kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_consumer",
    "kv_port": 27400,
    "kv_connector_extra_config": {"use_layerwise": true}
}'
```

### Optional Decode KV Cache Pooling

To connect Decode to the KV cache pool, add `AscendStoreConnector` beside
`MooncakeConnectorV2` in `MultiConnector`. Prepare the MemCache local
configuration on Decode with the same MetaService and ConfigStore as Prefill,
and set `MMC_LOCAL_CONFIG_PATH` to that file. Use compatible KV cache layouts
on both endpoints. On A3, follow the same
[standalone provider and worker requirements](#prefill-nodes) for Decode workers
that use MemCache.

The following Decode configuration registers the pool client with reads and
writes disabled. Use the
[AscendStore consumer options](kv_cache_pool_ascend_store.md#kv-transfer-config-common-parameters)
to enable Decode pool access.

```bash
--kv-transfer-config '{
    "kv_connector": "MultiConnector",
    "kv_role": "kv_consumer",
    "kv_load_failure_policy": "fail",
    "kv_connector_extra_config": {
        "connectors": [
            {
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_consumer",
                "kv_port": 27400,
                "kv_connector_extra_config": {"use_layerwise": true}
            },
            {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_consumer",
                "kv_connector_extra_config": {"backend": "memcache"}
            }
        ]
    }
}'
```

In this example, only Prefill saves and restores prefixes. Decode keeps its active KV cache on the NPU.

### Prefill Buffer and Prefetch Options (AscendStoreConnector)

| Parameter | Description |
| :--- | :--- |
| `layerwise_num_shared_buffers` | Set an explicit count such as `4` to reuse buffers across eligible layers. The count must be small enough for eligible cache entries to share a slot. Omit the option for regular layerwise pooling. Independent layers keep dedicated buffers. |
| `layerwise_prefetch_layers` | Positive integer that sets how many layers ahead AscendStore submits KV loads. For shared-buffer Prefill offload, the default is `min(layerwise_num_shared_buffers, 8)`. |
| `layerwise_independent_layers` | Model layer indices that keep dedicated buffers. Defaults to `[0]`. Set to `"all"` to give each layer a dedicated buffer. |

For Qwen3.8-Flash-Next, eligible caches include QSA main K/V, GDN convolution
and recurrent state, and compressed indexer K/V. The uncompressed indexer,
PLE, hidden-state, independent-layer, and draft model caches remain in NPU
memory. Recurrent-state reuse requires `--enable-prefix-caching` and zero
Prefill checkpoint blocks.

The following log confirms that buffer reuse is enabled:

```output
Layerwise reuse uses one ...-byte device backing; independent layers=...
```

## 3. Start the PD Proxy {: #3-start-the-pd-proxy }

Start Prefill and Decode with the matching connector configurations for your
deployment. After both nodes are ready, start the layerwise proxy. It sends
the request to Decode first and limits Prefill to one output token.

```bash
python examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py \
    --host 127.0.0.1 \
    --port 9000 \
    --prefiller-hosts 127.0.0.1 \
    --prefiller-ports 8100 \
    --decoder-hosts 127.0.0.1 \
    --decoder-ports 8200
```

For a multi-node deployment, pass reachable Prefill and Decode addresses
in `--prefiller-hosts` and `--decoder-hosts`. Send inference requests to the
proxy's listening port (`9000` in this example).
