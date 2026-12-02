# Layerwise and Sparse KV Cache Offloading Guide

Layerwise and sparse KV cache offloading are supported only in disaggregated
Prefill/Decode (PD) deployments. Colocated Prefill/Decode serving is not supported.

This guide explains how to configure:

- Layerwise KV cache offloading during the Prefill phase
- Sparse KV cache offloading during the Decode phase
- Combining both features in a disaggregated Prefill/Decode deployment

For the underlying architecture and implementation details, see
[Layerwise and Sparse KV Cache Offloading Design](../../developer_guide/Design_Documents/layerwise_and_sparse_kv_cache_offloading.md).

## Supported Models

The combined deployment currently supports the following sparse-attention
model families:

- [GLM-5.1](../../tutorials/models/GLM5.md)
- [GLM-5.2](../../tutorials/models/GLM5.2.md)
- [DeepSeek-V3.2](../../tutorials/models/DeepSeek-V3.2.md)

Other sparse-attention models have not been validated.

## 1. Preparation

### Prefill Nodes

=== "A3 series"

    The combined deployment example below uses MemCache on Prefill. Configure `mmc-meta.conf`:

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
    ock.mmc.local_service.protocol = device_sdma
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

### Decode Nodes

There is no extra work to do on decode nodes.

## 2. Layerwise KV Cache Offload on Prefill

Requirements and limitations:

- Shared-buffer Layerwise Prefill Offload requires a top-level `kv_role` of
  `kv_producer`. The combined example below uses MemCache; backend support
  for Prefill offload depends on the model.
- When graph execution is enabled with `use_layerwise: true` on
  `AscendStoreConnector`, use `PIECEWISE` graph mode.
- Use `SfaRemoteD2HConnector` when combining prefill offload with sparse decode offload.

For a combined deployment, Prefill TP must be greater than or equal to Decode
TP and divisible by it.

For the combined example, add the following options to the Prefill launch
command, including `--enforce-eager`. `MultiConnector` lets
`AscendStoreConnector` offload layer buffers to Memcache while
`SfaRemoteD2HConnector` exposes the same buffers to Decode:

```bash
--enforce-eager \
--kv-transfer-config '{
    "kv_connector": "MultiConnector",
    "kv_role": "kv_producer",
    "kv_connector_extra_config": {
        "connectors": [
            {
                "kv_connector": "SfaRemoteD2HConnector",
                "kv_role": "kv_producer"
            },
            {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_producer",
                "kv_connector_extra_config": {
                    "backend": "memcache",
                    "use_layerwise": true,
                    "layerwise_num_shared_buffers": 3,
                    "layerwise_independent_layers": [0]
                }
            }
        ]
    }
}'
```

Do not set `sparse_kv_offload_config` on Prefill. The
`AscendStoreConnector` entry uses the following buffer options:

| Parameter | Description |
| :--- | :--- |
| `layerwise_num_shared_buffers` | Defaults to the number of cache-bearing layers, so omitting it does not enable cross-layer buffer reuse. Explicitly set a smaller count, such as `3`, to enable reuse. Independent layers keep dedicated buffers in addition to this shared-buffer budget; unused slots are not allocated. |
| `layerwise_independent_layers` | Layers that keep dedicated buffers. The default is `[0]`; `"all"` disables cross-layer reuse. |

For Qwen3.8-Flash-Next (Qwen4Exp) Prefill, set `backend` to `mooncake` or
`memcache` in the `AscendStoreConnector` extra config, enable
`use_layerwise`, and set `layerwise_num_shared_buffers` below the number of
eligible layers to enable cross-layer buffer reuse. For Mooncake Store setup,
see [AscendStore KV Cache Pool](kv_cache_pool_ascend_store.md). This support
does not extend to sparse Decode offload.

The shared model-rule planner enables reuse for QSA main K/V, GDN conv/recurrent state, and
compressed indexer K/V. Raw indexer, PLE, hidden-state, independent-layer, and
draft caches retain resident regions. GDN reuse requires `mamba_cache_mode=align`
with no prefill checkpoint blocks. The shared planner packs eligible caches
within each block-stride bucket and waits for all predecessor saves before
overwriting a reused region.

The following log confirms that buffer reuse is enabled:

```output
Layerwise reuse uses one ...-byte device backing; independent layers=...
```

### GLM DSA Prefill with Mooncake Store

On a GLM DSA Prefill producer, set the following options on
`AscendStoreConnector` to rotate Main KV through shared device buffers.
Indexer KV and draft caches keep dedicated device storage. Prefix hits come
from committed Store objects because shared Main KV may have been overwritten
in HBM. When using P/D disaggregation, pair the Store with
`MooncakePushConnector` through `MultiConnector` so outstanding transfers
release their source slots before reuse.

```json
{
    "backend": "mooncake",
    "use_layerwise": true,
    "layerwise_num_shared_buffers": 5,
    "layerwise_prefill_put_writers": 1,
    "layerwise_get_max_transfer_blocks": 0
}
```

- `layerwise_prefill_put_writers` defaults to `1`. Set it up to the Prefill
  TP size to distribute block PUTs across ranks holding identical copies
  of the cache. Multiple writers require fully replicated GLM DSA KV with
  PP, PCP, DCP, and KVPP disabled.
- `layerwise_get_max_transfer_blocks` limits the number of blocks per range
  GET batch for shared-buffer Prefill. The default of `0` sends all blocks
  in one batch.
- MTP with one speculative token uses public keys qualified by the next
  block hash when native lookahead hashing is unavailable. A running request
  can restore its own partial or unqualified blocks from private snapshots.
- A chunked Prefill request retains ownership of its Store GET sessions across
  chunks. Each chunk renews the sessions it needs before starting PUTs. The
  final Prefill load, cancellation, or preemption releases ownership. If
  required shared KV cannot be restored, the worker stops the affected step.

## 3. Sparse KV Cache Offload on Decode

Requirements and limitations:

- Sparse Decode Offload is currently not supported on 950PR&950DT Products. We are actively working on it to support it in the near future.
- Use disaggregated Prefill/Decode deployment and enable sparse offload only on Decode.
- The main SFA KV cache must use BF16. Packed main KV caches (C8 or TQ4) are
  not supported. INT8 indexer KV is supported separately through
  `--attention_config.indexer_kv_dtype int8`; it does not enable main-cache C8.
- Sparse Decode Offload supports DP and TP on Decode; CP are not supported.
- Sparse Decode Offload and `PreemptOffloadConnector` are mutually exclusive,
  including when the connector is configured inside `MultiConnector`. Use only
  one of these offload mechanisms on a Decode node.

The current decode offload use a different host pool compared to prefill. So the configuration on decode node is slightly different. Add the following options to the Decode launch command:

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
| `topk_buffer_size` | Device hot-buffer size. Defaults to `-1`, which resolves to `(1 + num_speculative_tokens) * 2048` (2048 without speculation). Explicit values are unchanged. For the default Copy-SFA path, use a multiple of 256, at least `(1 + num_speculative_tokens) * 2048` and at most 32512. |
| `dram_size_per_dp_GB` | Defaults to `110` GB of host memory per DP rank. It must hold the full KV cache. TP ranks share this pool while different DP ranks use different pool. The whole required host memory is around `dram_size_per_dp_GB * data_parallel_size`. |
| `keep_device_kv_cache` | Defaults to `false`. Debug-only option that retains the full device KV cache when enabled. |
| `store_port_base` | Defaults to `8500`. Base TCP port of the MemFabric shared offload store. The data parallel group `i` binds `store_port_base + i`. Independent services that share a network namespace must use distinct bases, otherwise they contend for the same endpoint. |

Note that users might encounter an error like "Sparse KV offload offload.initialize failed.". This is mainly because the contiguous host memory required by memfabric is not enough to allocate. Please refer to [memfabric-prerequisite-checks](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/kv_cache_pool_ascend_store.html#step-1-prerequisite-checks) for preparing the host memory. Or you can consider to use lower DP size to reduce the required host memory.

## 4. Start the P/D Proxy

Start Prefill and Decode with the configurations above. After both nodes are
ready, start the layerwise proxy:

```bash
python examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py \
    --host 127.0.0.1 \
    --port 9000 \
    --prefiller-hosts 127.0.0.1 \
    --prefiller-ports 8100 \
    --decoder-hosts 127.0.0.1 \
    --decoder-ports 8200
```

For multi-node deployment, advertise reachable addresses instead of
`0.0.0.0`. Send inference requests to the proxy port (`9000` in this example).
