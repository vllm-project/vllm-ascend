# Layerwise and Sparse KV Cache Offloading Guide

In a disaggregated Prefill/Decode (PD) deployment, layerwise Prefill offload
reuses NPU KV buffers across layers on Prefill. Sparse Decode offload keeps the
full main KV cache in Decode host memory and loads selected entries into NPU
memory. Enable either feature according to the model and deployment.

For the underlying architecture and implementation details, see
[Layerwise and Sparse KV Cache Offloading Design](../../developer_guide/Design_Documents/layerwise_and_sparse_kv_cache_offloading.md).

## Supported Models

### Layerwise Prefill Offload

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

### Sparse Decode Offload

Examples of models for the SFA Remote D2H path on A3 include
[GLM-5.2](../../tutorials/models/GLM5.2.md), and
[DeepSeek-V3.2](../../tutorials/models/DeepSeek-V3.2.md).
Use an SFA model with `index_topk`, no `compress_ratios`, and a BF16 main KV
cache. DeepSeek-V3.2 can use sparse Decode offload with resident Prefill KV
buffers. To enable both features, use a model that meets the requirements
for both, such as GLM-5.2 with BF16 main KV.

## 1. Preparation

### Prefill Nodes

For Mooncake Store, follow the setup in
[Mooncake Layerwise KV Cache Pooling](mooncake_layerwise_adaptation_and_optimization.md).
For models with multiple cache groups, see
[Mooncake Layerwise Hybrid Attention](mooncake_hybrid_attention.md) for
cache layout and deployment requirements.
For MemCache, follow the [MemCache setup](kv_cache_pool_ascend_store.md#scenario-2-memcache-backend)
for your hardware. This example uses Device UB on 950PR and 950DT Products.
If you combine layerwise Prefill offload with sparse Decode offload on A3 as described
in section 3, use the A3 MemCache settings from that guide.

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

### Decode Nodes

When using sparse Decode offload, reserve host memory and control ports on
Decode as described in [section 3](#3-sparse-kv-cache-offload-on-decode).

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

### Configure Layerwise PD Transfer (MooncakeConnectorV2)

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

Leave sparse Decode offload disabled on both endpoints. Configure the
layerwise PD connector on Decode as follows.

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

Decode keeps its active KV cache in NPU memory.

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

## 3. Sparse KV Cache Offload on Decode {: #3-sparse-kv-cache-offload-on-decode }

<span id="3-decodekv"></span>

Requirements and limitations:

- Sparse Decode offload requires A3 series nodes.
- Use a disaggregated PD deployment and enable sparse offload on Decode.
- Use BF16 for the main SFA KV cache. You can enable INT8 indexer KV separately
  with `--attention_config.indexer_kv_dtype int8`.
- Decode supports DP and TP. Set PP, PCP, and DCP to 1.
- Sparse Decode offload and `PreemptOffloadConnector` are mutually exclusive,
  including when the connector is configured inside `MultiConnector`.

Use `SfaRemoteD2HConnector` on both endpoints for the Remote D2H path.
Prefill TP must be a multiple of Decode TP. Pass the following object to
`--kv-transfer-config` on Prefill when enabling sparse Decode offload alone.
To also enable Prefill offload on an eligible model, use the Prefill
`MultiConnector` example from section 2 and replace its Mooncake PD child
with this object. Keep the `AscendStoreConnector` child configured for MemCache.

```json
{"kv_connector": "SfaRemoteD2HConnector", "kv_role": "kv_producer"}
```

Decode uses its own host memory pool. Merge the sparse settings into
`--additional-config` and use the following Decode transfer configuration.

```bash
--additional-config '{
    "sparse_kv_offload_config": {
        "enabled": true,
        "dram_size_per_dp_GB": 110
    }
}' \
--kv-transfer-config '{
    "kv_connector": "SfaRemoteD2HConnector",
    "kv_role": "kv_consumer",
    "kv_port": 20050
}'
```

On Decode, reserve
`decode_data_parallel_size * decode_tensor_parallel_size` consecutive ports
starting from `kv_port`.

The following `sparse_kv_offload_config` options are supported:

| Parameter | Description |
| :--- | :--- |
| `offload_shared_indexer_only` | Supported on both the fused Copy-SFA path (the default) and `use_fused_overlap=true`. Keep the KV cache of full (indexer-owner) layers resident in NPU paged caches and offload only the shared-indexer layers (the MTP draft layer stays device-resident as well). See the [shared-indexer-only tutorial](../../tutorials/features/sparse_kv_offload_shared_indexer_only.md) for details. |
| `miss_onboard_mode` | Requires `offload_shared_indexer_only=true`. `"inline"` (default) resolves misses inside the fused attention kernel; `"side_stream"` pre-copies the group's landed prefix misses on a side stream during the owner's forward (via the `npu_lim_copy_descriptors` / `npu_lim_copy_descriptors_linear` operators), encoding them as hits so the fused operators never re-copy — the speculative suffix stays inline. Falls back to `inline` when the operators are unavailable. |
| `topk_buffer_size` | NPU hot-buffer capacity in tokens. The default `-1` resolves to `(1 + num_speculative_tokens) * 2048` (2048 with speculative decoding disabled). The resolved capacity must meet the model's `index_topk`. For the default Copy-SFA path, use a multiple of 256 from `(1 + num_speculative_tokens) * 2048` through 32512. |
| `dram_size_per_dp_GB` | Host memory budget in GiB per DP group. The default is `110`. TP ranks within a DP group share a pool that must hold the full main KV cache. The total budget in GiB is approximately `dram_size_per_dp_GB * data_parallel_size`. |
| `keep_device_kv_cache` | Defaults to `false`. Enable for debugging to retain the full KV cache in NPU memory. |
| `store_port_base` | Defaults to `8500`. Base TCP port of the MemFabric shared offload store. The data parallel group `i` binds `store_port_base + i`. Independent services that share a network namespace must use distinct bases, otherwise they contend for the same endpoint. |

If `offload.initialize failed` appears, check that MemFabric has enough
contiguous host memory. See the prerequisite checks in the
[MemCache backend guide](kv_cache_pool_ascend_store.md#scenario-2-memcache-backend).
Reducing Decode DP or the host pool size per DP group lowers total host memory
demand. Keep the pool large enough for the full main KV cache.

For sparse Decode offload using Mooncake V2 in pull mode, see
[Mooncake V2 with SFA KV Offload](mooncake_sfa_v2.md).

## 4. Start the PD Proxy {: #4-start-the-pd-proxy }

<span id="4-pd"></span>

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
