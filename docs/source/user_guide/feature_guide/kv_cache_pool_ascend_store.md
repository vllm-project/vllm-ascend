# KV Cache Pool (Ascend Store)

## Feature Introduction

KV Cache Pool (Ascend Store) is a cross-node KV Cache pooling storage feature provided by vLLM-Ascend. It writes KV Cache to external storage backends (Mooncake / Memcache / Yuanrong) via `AscendStoreConnector`, and works with the PD (Prefill/Decode) disaggregation architecture to share and reuse KV Cache across multiple vLLM instances, avoiding redundant recomputation of identical prefixes.

Key benefits include: memory decoupling between Prefill and Decode nodes in PD disaggregation deployments with independent scaling; cross-request/cross-node KV reuse reducing redundant Prefill computation; SSD Offload support for extended KV capacity; and transfer QoS priority control.

Supported since vLLM-Ascend v0.23.0 (using the latest version is recommended).

### Usage Scenarios

KV Cache supports the following three external storage backends, choose the storage backend according to your workload requirements:

| Backend | Selection Guidance |
| :--- | :--- |
| Mooncake | Default backend. Mooncake is Moonshot AI's open-source distributed KV cache system for LLM inference, supporting multiple hardware platforms including GPUs and NPUs. Choose it when flexible deployment or multi-tenant quota management is needed. |
| Memcache | Memcache is built on MemFabric and deeply integrated with the Ascend ecosystem. Choose it when you need the high-speed HCCS interconnect on Ascend A3 to reduce KV cache transfer latency. |
| Yuanrong | Yuanrong is based on openYuanrong Datasystem. Choose it when multi-node deployment, Remote H2D transfer, or integration with the openEuler ecosystem is needed. |

### Constraints and Limitations

**Common**

- For GQA transfers that split KV heads across different TP sizes, the larger TP size must be an integer multiple of the smaller one. Set `decode_tp_size` on the producer and `prefill_tp_size` on the consumer to the actual peer sizes. With 12 KV heads, TP2 and TP6 can share six shards. TP4 and TP6 cannot, even though both divide 12.

| Category | Constraints |
| :--- | :--- |
| Hardware | Supported hardware A2/A3/950PR&950DT Products. |
| Software Dependencies | For HDK/CANN requirements of each series, see the [HDK and CANN Version Compatibility Reference](#hdk-and-cann-version-compatibility-reference). |
| Model | `kv_load_failure_policy=recompute` does not yet support hybrid attention models (e.g., DeepSeek-V4, Qwen 3.5). |
| Feature Dependencies | On Mooncake and Memcache, *saving* KV on Decode with `use_layerwise` requires `save_decode_cache=true`, and *loading* on Decode requires `enable_lookup=true`, because `kv_consumer` defaults that option to `false`. See the [layerwise support matrix](#layerwise-support-matrix). |

**Backend-specific**

=== "Mooncake backend"

    | Category | Constraints |
    | :--- | :--- |
    | Software Dependencies | • Mooncake >= 0.3.14.post1.<br>• Mooncake wheel requires glibc >= 2.35. |
    | Deployment | Supports both the PD Disaggregation and PD-Mixed scenarios, Store/PD traffic separation applies to A3 and 950PR&950DT Products. |

=== "Memcache backend"

    | Category | Constraints |
    | :--- | :--- |
    | Software Dependencies | • Requires `memfabric-hybrid >= 1.3.0` and `memcache-hybrid >= 1.3.0`.<br>• On A3, using `device_sdma` protocol requires LingQu Computing Network >= 1.5. |
    | Deployment | Supports PD Disaggregation and PD-Mixed deployments. In the default embedded mode, vLLM workers initialize Memcache LocalServices and can contribute pool capacity. **On A3, both scenarios require [standalone mode](#Memcache-and-vLLM-Separated-Deployment).** |

=== "Yuanrong backend"

    | Category | Constraints |
    | :--- | :--- |
    | Software Dependencies | Requires `openyuanrong-datasystem`. |
    | Transport | Configure Ascend transfers on the Datasystem Worker. Use a matching SDK that receives the settings at registration. |

### Upgrading Pools with Strided MLA Caches

Bulk and layerwise pooling transfer MLA components in separate physical-block segments when a scheduler block contains multiple kernel blocks with gaps between their payloads. The components must be contiguous inside each physical block. Partial layerwise transfers copy only the token interval covered by each segment. Dense cache layouts retain their existing packed representation.

Pool objects written by the older contiguous-range implementation are incompatible with the corrected representation for affected layouts, even though their total byte size is unchanged. Upgrade all writers and readers together, and invalidate the affected pool entries or use a fresh cache namespace. For request-level isolation, use a new `cache_salt` consistently for requests that should share cached prefixes. Restarting vLLM workers alone does not invalidate persisted pool objects.

For non-layerwise whole-block transfers, adjacent MLA components sharing one backing storage are coalesced into one descriptor per physical page, or one descriptor per logical block when the pages have no gaps. Padding is never copied. Layerwise transfers, partial-chunk configurations, align-state groups, decode-cache saving, TP mismatch, DCP and KVPP retain the component-segment fallback. Registration logs report each coalesced layer and its descriptor count.

This bulk fast path uses physical-page-major object contents instead of the previous component-major segmented contents. A fresh namespace is required even when upgrading from the earlier segmented version of this fix. Writers and readers must agree on transfer mode and cache layout; do not share these objects with layerwise readers or workers using a different component layout.

### Prefix Cache Retention

Configure retention with the upstream vLLM argument `--prefix-cache-retention-interval`.
The Ascend hybrid HBM coordinator and AscendStore scheduler/worker use the parsed
configuration. The former `VLLM_PREFIX_CACHE_RETENTION_INTERVAL` environment variable
was removed from vLLM and no longer configures retention.

| Value | Sliding-window / Mamba checkpoint retention |
| :--- | :--- |
| `0` (upstream default) | Retain checkpoints required for prompt replay, without periodic checkpoints. |
| Positive integer, e.g. `4096` | Also retain periodic checkpoints; the interval must be a multiple of the scheduler block size. |
| `None` | Retain all reachable checkpoints densely. |

Full-attention groups retain their dense prefix-cache behavior. The setting controls
checkpoint retention, not the configured HBM or external pool capacity. To preserve
dense retention when upgrading from the stale environment-variable reader, explicitly
pass `--prefix-cache-retention-interval None`; omitting the argument selects `0`.
To migrate an intended interval of `4096`, pass `--prefix-cache-retention-interval 4096`
on the same instances that previously exported the environment variable.

## Scenario 1: Mooncake Backend

With whole-block Mooncake pooling (`use_layerwise: false`), MTP can reuse HBM blocks whose cache hashes include the draft model's lookahead tokens. The pool can restore the remaining prefix on an HBM miss. In PD deployments, use matching hash and drafter settings on both sides. Existing pool entries written with legacy MTP hashes miss and are repopulated as requests run.

### Choose a transport for Mooncake

Keep `"protocol": "ascend"` in the Mooncake Store configuration. HIXL can discover endpoints automatically. To select a specific link, set `comm_resource_config.protocol_desc` in `ASCEND_GLOBAL_RESOURCE_CONFIG` before starting the transfer engine.

| Hardware and network | HIXL setting | When to use it |
| --- | --- | --- |
| A2 or A3 with device RoCE | `roce:device` | Set `HCCL_INTRA_ROCE_ENABLE=1` on all participating nodes. |
| A3 within a SuperPoD | `ASCEND_ENABLE_USE_FABRIC_MEM=1` | Use FabricMem for pooled host DRAM over HCCS. The `hccs:device` descriptor alone does not enable FabricMem. |
| A5 (950PR/950DT) with UB | `ub_ctp:device` | For native device and host UB endpoints, specify both `ub_ctp:device` and `ub_ctp:host`. |
| A5 (950PR/950DT) with UBoE | `uboe:device` | Use the device bond IP on a UBoE network. |
| A5 (950PR/950DT) with UB-RTP | `ub_rtp:device` | Requires CANN 9.2.0 or later and HDK 25.6.rc1 or later. |
| A5 (950PR/950DT) with host RoCE | `roce:host` | With CANN 9.3.0 or later, set `"roce_config.hixl_backend": true` alongside `"comm_resource_config.protocol_desc": ["roce:host"]` to generate endpoints automatically. Earlier versions require a manual `endpoint_list` on both sides. |

For example, to select UBoE explicitly on both ends of the transfer:

```bash
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'
```

If Prefill-to-Decode transfers and pool traffic use different links, see [ASCEND_GLOBAL_RESOURCE_CONFIG](#ascend_global_resource_config) for the Store override. For endpoint discovery and hardware requirements, see the [HIXL user guide, Section 3.1](https://gitcode.com/cann/hixl/wiki/HIXL%E4%BD%BF%E7%94%A8%E6%8C%87%E5%8D%97(%E6%9E%84%E5%BB%BA%E4%B8%AD).md) and the [Mooncake deployment guide](https://gitcode.com/cann/hixl/wiki/Mooncake%E4%BD%BF%E7%94%A8%E6%8C%87%E5%8D%97.md).

### Configuration Examples

#### Environment Preparation

You can optionally use [kvpool_envcheck](https://github.com/vllm-project/vllm-ascend/tree/main/examples/kvpool_envcheck) to validate the environment before deployment.

1. Verify that `hccn.conf` exists in the environment. When using Docker, mount it into the container:

    ```bash
    cat /etc/hccn.conf
    ```

    950PR&950DT Products requires extra device and config mounts: `/dev/ummu`, `/dev/uburma`, `/usr/bin/urma_admin`, `/lib/route.conf`, `/etc/hccl_rootinfo.json`.

2. Synchronize `PYTHONHASHSEED` across all nodes:

    ```bash
    export PYTHONHASHSEED=0
    ```

#### Step 1: Software Installation

1. Check the Mooncake wheel dependency (for the glibc version requirement, see Software Dependencies in Constraints and Limitations):

    ```shell
    ldd --version
    ```

2. The vllm-ascend Docker images install Mooncake. Verify the installation:

    ```shell
    python3 -m pip show mooncake-transfer-engine-npu
    ```

#### Step 2: Configure mooncake.json and Start mooncake_master

> The following Mooncake guides are optional in-depth references; you can complete the deployment in this document without reading them:
>
> - [Mooncake Store Deployment Guide](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/deployment/mooncake-store-deployment-guide.md): in-depth reference on Mooncake Store deployment architecture and operations, useful when customizing the deployment topology or troubleshooting the Store layer
> - [SSD Offload](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/deployment/ssd/ssd-offload.md): advanced configuration reference for SSD Offload capacity planning and eviction policies

For multi-node deployments, we recommend a low-latency host network with a link speed **greater than 50 Gbit/s** for communication with Mooncake Master. Slower links can still work, but high latency during frequent cache lookups can delay scheduling.

Set `master_server_address` to the IP address and port of the master on the high-speed network. If you set `MOONCAKE_MASTER`, it overrides `master_server_address`. Verify that each client reaches the master over the intended interface and compare lookup latency and inference throughput under the same workload.

1. Configure `mooncake.json` and point `MOONCAKE_CONFIG_PATH` to its full path:

    ```json
    {
        "metadata_server": "P2PHANDSHAKE",
        "protocol": "ascend",
        "device_name": "",
        "master_server_address": "<master_ip>:50088",
        "global_segment_size": "30GB",
        "preferred_segment": false,
        "prefer_alloc_in_same_node": true,
        "enable_ssd_offload": false,
        "ssd_offload_path": "/nvme/mooncake_offload",
        "tenant_id": "default"
    }
    ```

    <details markdown="1">
    <summary>mooncake.json Parameters</summary>

    | Parameter | Type | Default | Required | Value Range | Description |
    | :--- | :--- | :--- | :--- | :--- | :--- |
    | `metadata_server` | str | No default | Yes | P2PHANDSHAKE | Configured as P2PHANDSHAKE. |
    | `protocol` | str | No default | Yes | ascend | Must be set to `ascend` on NPU. |
    | `device_name` | str | "" (empty string) | No | Empty string | The ascend protocol does not use device names; leave empty. |
    | `master_server_address` | str | No default | Yes | <ip>:<port> | Master service IP and port. Can be overridden by the `MOONCAKE_MASTER` environment variable (takes precedence, useful for injecting the master address through Kubernetes). |
    | `global_segment_size` | str or int | 1073741824 bytes | No | `"0"`, or a positive size aligned to 1GB (1024MB / 1048576KB / 1073741824B) | Registered KV pool DRAM per worker. Use `"0"` with standalone holders. Check `printenv MOONCAKE_GLOBAL_SEGMENT_SIZE`. Valid values (e.g., `1GB` or `0`) override JSON. Empty or invalid values (e.g., `1GiB`) raise `ValueError` without falling back to JSON. Unset the variable to use JSON. |
    | `preferred_segment` | bool | false | No | true / false | Whether to prefer storing KV on the local segment. |
    | `prefer_alloc_in_same_node` | bool | true | No | true / false | Whether to prefer allocating KV on the same node. |
    | `enable_ssd_offload` | bool | false | No | true / false | Enable local SSD offload in vLLM workers. Keep false when standalone clients own the SSD tier. Environment variables are not supported. |
    | `ssd_offload_path` | str | No default | Required when SSD offload enabled | Absolute path | Absolute path for SSD offload data storage (for example, /nvme/mooncake_offload). The directory must exist and be writable by the vLLM process; create it before startup (`mkdir -p <path>`). Relative paths, symlinks, and paths containing `..` are rejected. For same-host P/D, see [Step 5](#step-5-mooncakestore-ssd-offload-embedded-real-client-mode). |
    | `enable_ssd_prefetch` | bool | false | No | true / false | Enable SSD-to-DRAM prefetch on exist queries, including clients with no local SSD or contributed DRAM segment. Requires local Mooncake `ExistOptions` and config-dict `setup()`; if either API is missing, prefetch is disabled with a warning. Ascend standalone deployments also require [Mooncake PR 5598](https://github.com/kvcache-ai/Mooncake/pull/5598) and [PR 5938](https://github.com/kvcache-ai/Mooncake/pull/5938). |
    | `ssd_prefetch_cooldown_sec` | int | omitted | No | Non-negative integer seconds; 0 disables | DRAM-pressure backoff after `NO_AVAILABLE_HANDLE`. Forwarded only when explicitly set for a worker owning local SSD offload. Query-only clients retain the Mooncake default of 5 seconds; configure standalone holders separately. |
    | `ssd_prefetch_dedup_ttl_sec` | int | omitted | No | Non-negative integer seconds; 0 disables | Per-client key deduplication window. Forwarded only when explicitly set for a worker owning local SSD offload. Query-only clients retain the Mooncake default of 30 seconds; configure standalone holders separately. |
    | `tenant_id` | str | default | No | String | Mooncake tenant namespace. Missing, `null`, empty, or whitespace-only values use `default`; surrounding whitespace is removed. All Prefill, Decode, scheduler, and replica instances that share KV entries must use the same tenant ID. |

    </details>

    SSD offload and SSD prefetch are separate. Set `enable_ssd_prefetch=true` in `mooncake.json` for the processes that issue existence probes. The requesting Mooncake RealClient initializes its own prefetch runtime to query replica metadata and delegate SSD-only objects to their holders. It can do this without contributing a DRAM segment or owning local SSD storage. See [Mooncake SSD prefetch](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/store/ssd-prefetch.md) ([Mooncake PR 4272](https://github.com/kvcache-ai/Mooncake/pull/4272)).

    Enabling prefetch uses the config-dict form of `MooncakeDistributedStore.setup()`, even when no throttle override is set. This overload cannot take an engine, so the store creates its own TransferEngine instead of sharing the global one. Both `ExistOptions` and this setup overload are required; if either is unavailable, the connector logs a warning and leaves prefetch disabled.

    These startup checks inspect only the local Python SDK interfaces. They cannot verify that a standalone holder includes PR 5598 or that the Ascend transport includes PR 5938. A build can pass both API checks and still fail during asynchronous prefetch; these missing changes do not trigger automatic disabling. Deploy Mooncake builds with both required changes.

    For standalone storage, keep the existing connection and transport settings and use these fields in the vLLM `mooncake.json`:

    ```json
    {
        "global_segment_size": "0",
        "enable_ssd_offload": false,
        "enable_ssd_prefetch": true
    }
    ```

    Whole-block mode sends the scheduler lookup to the rank-0 worker, which calls Mooncake. Layerwise mode queries Mooncake directly from the scheduler. The client that calls Mooncake must receive `enable_ssd_prefetch=true` during setup and pass `ExistOptions(prefetch_to_memory=True)` during the probe. Queries return their existence results without waiting for promotion to complete.

    Standalone holders need a Mooncake build containing [PR 5598](https://github.com/kvcache-ai/Mooncake/pull/5598), which adds the prefetch CLI options and the delegated RPC entry points. Ascend deployments also need [PR 5938](https://github.com/kvcache-ai/Mooncake/pull/5938), which routes transfers by registered memory so background prefetch threads can select the correct transfer engine without a current ACL context. Set `MOONCAKE_OFFLOAD_FILE_STORAGE_PATH` to each holder's SSD directory and add these flags to its `mooncake_client` launch command:

    ```text
    --enable_offload=true
    --enable_ssd_prefetch=true
    --ssd_prefetch_cooldown_sec=5
    --ssd_prefetch_dedup_ttl_sec=30
    ```

    With `--start_offload_rpc_server=true` (the default), delegated requests use the dedicated offload RPC listener. With it set to false, PR 5598 serves disk reads and prefetch requests on the main client RPC listener. Enable prefetch on each SSD holder whose objects should be prefetched; a holder with prefetch disabled continues serving normal reads but rejects prefetch requests.

    Requesting clients and holders maintain independent throttle state. vLLM forwards `ssd_prefetch_cooldown_sec` and `ssd_prefetch_dedup_ttl_sec` from `mooncake.json` only to workers owning local SSD offload. Query-only clients use Mooncake's defaults (5 seconds and 30 seconds), while standalone holders use their own CLI settings. Configuring a holder's TTL does not change the requesting client's deduplication window.

2. Start `mooncake_master` (only needs to run on one node):

    ```shell
    mooncake_master \
        --port 50088 \
        --eviction_high_watermark_ratio 0.9 \
        --eviction_ratio 0.1 \
        --default_kv_lease_ttl 11000 \
        --enable_offload=false \
        --client_ttl=120
    ```

    <details markdown="1">
    <summary>mooncake_master Parameters</summary>

    | `Parameter` | Type | Default | Required | Value Range | Description |
    | :--- | :--- | :--- | :--- | :--- | :--- |
    | `port` | int | No default | Yes | Port number, must match the port in `master_server_address` in mooncake.json | Master service listening port. |
    | `eviction_high_watermark_ratio` | float | No default | No | Ratio, [0, 1] | Watermark where Mooncake Store performs eviction. |
    | `eviction_ratio` | float | No default | No | Ratio, [0, 1] | Portion of stored objects to evict. |
    | `default_kv_lease_ttl` | int | No default | No | Milliseconds; must be larger than `ASCEND_CONNECT_TIMEOUT` and `ASCEND_TRANSFER_TIMEOUT` | Default lease TTL for KV objects (milliseconds). |
    | `enable_offload` | bool | false | Required when SSD offload enabled | true / false | Set to true to enable SSD offload in master. |
    | `client_ttl` | int | 10 | No | Integer (seconds) | Seconds a client stays alive after the last Ping. See "FAQ - Issue 2: SEGMENT_NOT_FOUND (SSD Offload)". |
    | `enable_multi_tenants` | bool | false | No | true / false | Enable strict multi-tenant mode. |
    | `tenant_quota_connector_type` | str | No default | Required when multi-tenant enabled | file / etcd | Tenant quota connector type. |
    | `tenant_quota_connector_uri` | str | No default | Required when multi-tenant enabled | Quota file path or etcd endpoints | Tenant quota file path or etcd endpoints. |

    </details>

    For layerwise pooling, a large `--max-num-batched-tokens` can lengthen a
    prefill step. If the Mooncake Store read lease expires before all KV block
    reads finish, those reads can fail. Increase `--default_kv_lease_ttl` (in
    milliseconds) on `mooncake_master` to cover the time from opening the read
    session through the last layerwise read. Verify the setting under
    representative load.

#### Step 3: (Optional) Multi-Tenant Configuration

1. To enable strict multi-tenant isolation, start with:

    ```shell
    mooncake_master \
        --port 50088 \
        --enable_multi_tenants=true \
        --tenant_quota_connector_type=file \
        --tenant_quota_connector_uri=/etc/mooncake/tenant_quotas.yaml
    ```

    Example tenant quota file (`/etc/mooncake/tenant_quotas.yaml`):

    ```yaml
    version: 1

    tenants:
      - name: tenant-a
        quota: 200GB
      - name: tenant-b
        quota: 200GB
      - name: default
        quota: 100GB
    ```

    Notes on multi-tenant mode:

    - While strict multi-tenant mode is disabled, tenant IDs are ignored for object placement and objects remain in the `default` namespace.
    - Strict mode rejects writes for unregistered tenants, including `default`, so every tenant used by vLLM-Ascend must appear in the policy.
    - The file connector can be replaced with `etcd` when Mooncake is built with `STORE_USE_ETCD=ON`; in that case, set `tenant_quota_connector_uri` to the etcd endpoints.
    - `tenant_id` is an instance-level namespace and quota identity, not an authentication mechanism. A client that can access Mooncake can still declare a tenant ID. Keep incompatible models, model versions, quantization formats, and KV layouts in separate model or release namespaces even when tenant isolation is enabled.

2. Mooncake exposes tenant quota snapshots through the master metrics HTTP port (default `9003`):

    ```shell
    curl -s http://<master_host>:9003/api/v1/tenant_quotas
    curl -s "http://<master_host>:9003/api/v1/tenant_quotas?tenant_id=tenant-a"
    ```

#### Optional: Run Mooncake Store with Standalone Capacity

In embedded mode, vLLM workers contribute DRAM. In standalone mode, start a `mooncake_client` (holder) after the master in Step 2 and before vLLM in Step 4. Replace the example addresses and match `master_server_address`, `metadata_server` and `protocol` in `mooncake.json`.

```bash
mooncake_client --host=192.0.2.11 --port=50052 \
    --master_server_address=192.0.2.10:50088 --metadata_server=P2PHANDSHAKE \
    --protocol=ascend --global_segment_size=16GB --enable_offload=false
```

- For each [standalone client](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/deployment/mooncake-store-deployment-guide.md), set a positive segment size. Use unique RPC and HIXL ports on a shared host. For SSD offload, set `--enable_offload=true` on the master and holder and point `MOONCAKE_OFFLOAD_FILE_STORAGE_PATH` to a dedicated writable directory per holder. See Step 2 for optional SSD prefetch.
- Keep the holder running. Before launching vLLM, verify the 16 GiB increase in another shell with `curl -fsS http://192.0.2.10:9003/metrics | grep '^master_total_capacity_bytes'`.
- In all standalone deployments, set `"global_segment_size": "0"` and `"enable_ssd_offload": false` in vLLM's `mooncake.json`. Unset `MOONCAKE_GLOBAL_SEGMENT_SIZE` in each vLLM launcher so it does not override the JSON value.
- Prefill and Decode can share holders connected to the same master.

#### Step 4: Start vLLM inference service

=== "PD Disaggregation Scenario"

    Use `MultiConnector` to combine `MooncakeConnectorV1` for P-to-D KV transfer with `AscendStoreConnector` for external prefix caching.

    1. For A3 and 950PR&950DT Products Store/PD traffic separation, set `ASCEND_GLOBAL_RESOURCE_CONFIG` on both the prefill and decode nodes. The top-level resource configuration controls `MooncakeConnectorV1` PD traffic, and the `store` section controls `AscendStoreConnector` Mooncake Store traffic, so the two traffic classes do not compete on the same physical link.

        ##### run_prefill.sh / run_decode.sh

        ```shell
        #!/bin/bash

        # prefill / decode
        ROLE="prefill"
        # A2 (800I/800T A2) or A3 (800I/800T A3) or 950PR&950DT Products
        HARDWARE_SERIES="A2"
        # Link type: ROCE or HCCS in A3 series.
        LINK_TYPE="ROCE"
        LOCAL_IP="<local_ip>"
        NIC_NAME="<nic_name>"

        MODEL_PATH="<model_path>/Qwen3-32B"
        SERVED_MODEL_NAME="qwen3"
        DATA_PARALLEL_SIZE=1
        TENSOR_PARALLEL_SIZE=8
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

        # parameters required for kv pool and Mooncake
        export PYTHONHASHSEED=0
        export MOONCAKE_CONFIG_PATH="<config_dir>/mooncake.json"

        if [ "$ROLE" == "prefill" ]; then
            KV_ROLE="kv_producer"
            KV_PORT="20001"
            LOOKUP_RPC_PORT="0"
            API_PORT="8100"
        else
            KV_ROLE="kv_consumer"
            KV_PORT="20002"
            LOOKUP_RPC_PORT="1"
            API_PORT="8200"
        fi

        echo "Starting vLLM on Series: $HARDWARE_SERIES, Role: $ROLE"

        rm -rf /root/ascend/log/*
        rm -rf ./connector.log

        # See Configuration Parameters section for detailed parameter descriptions
        if [ "$HARDWARE_SERIES" == "A2" ] || { [ "$HARDWARE_SERIES" == "A3" ] && [ "$LINK_TYPE" == "ROCE" ]; }; then
            echo 200000 > /proc/sys/vm/nr_hugepages
            export MC_STORE_USE_HUGEPAGE=1
            export HCCL_IF_IP=$LOCAL_IP
            export GLOO_SOCKET_IFNAME=$NIC_NAME
            export TP_SOCKET_IFNAME=$NIC_NAME
            export HCCL_SOCKET_IFNAME=$NIC_NAME
            export HCCL_INTRA_ROCE_ENABLE=1

        elif [ "$HARDWARE_SERIES" == "A3" ] && [ "$LINK_TYPE" == "HCCS" ]; then
            export ACL_OP_INIT_MODE=1
            export ASCEND_ENABLE_USE_FABRIC_MEM=1
        elif [ "$HARDWARE_SERIES" == "A5" ]; then
            # HIXL auto-discovery. To force UBoE instead, use the commented export.
            export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
            # export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'
        else
            echo "Error: Invalid HARDWARE_SERIES. Set to 'A2', 'A3', or 'A5'."
            exit 1
        fi

        source /usr/local/Ascend/ascend-toolkit/set_env.sh
        source /usr/local/Ascend/nnal/atb/set_env.sh

        KV_CONFIG='{
          "kv_connector": "MultiConnector",
          "kv_role": "'$KV_ROLE'",
          "kv_connector_extra_config": {
            "connectors": [
              {
                "kv_connector": "MooncakeConnectorV1",
                "kv_role": "'$KV_ROLE'",
                "kv_port": "'$KV_PORT'",
                "kv_connector_extra_config": {
                  "prefill": {
                    "dp_size": '$DATA_PARALLEL_SIZE',
                    "tp_size": '$TENSOR_PARALLEL_SIZE'
                  },
                  "decode": {
                    "dp_size": '$DATA_PARALLEL_SIZE',
                    "tp_size": '$TENSOR_PARALLEL_SIZE'
                  }
                }
              },
              {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "'$KV_ROLE'",
                "kv_connector_extra_config": {
                  "backend": "mooncake",
                  "lookup_rpc_port": "'$LOOKUP_RPC_PORT'"
                }
              }
            ]
          }
        }'

        CMD_ARGS=(
          --model "$MODEL_PATH"
          --served-model-name "$SERVED_MODEL_NAME"
          --trust-remote-code
          --enforce-eager
          --data-parallel-size "$DATA_PARALLEL_SIZE"
          --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
          --port "$API_PORT"
          --max-num-seqs 20
          --max-model-len 32768
          --max-num-batched-tokens 16384
          --gpu-memory-utilization 0.9
          --kv-transfer-config "$KV_CONFIG"
        )

        python -m vllm.entrypoints.openai.api_server "${CMD_ARGS[@]}" > log_${ROLE}.log 2>&1

        echo "vLLM started. Log file: log_${ROLE}.log"
        ```

    2. Start the proxy_server (connecting Prefill and Decode nodes), replace localhost with the actual IP address:

        ```shell
        python vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
            --host localhost \
            --prefiller-hosts localhost \
            --prefiller-ports 8100 \
            --decoder-hosts localhost \
            --decoder-ports 8200
        ```
  
    3. To save complete Decode KV blocks from the Decode node, set `save_decode_cache: true` on `AscendStoreConnector`. KV received from Prefill is not saved during the Prefill phase. On the first Decode save, missing Prefill ancestor blocks are filled so the new Decode blocks form a reusable prefix. If Prefill enables PP, also set `prefill_pp_size` or `prefill_pp_layer_partition`:

        ```json
        {
            "kv_connector": "AscendStoreConnector",
            "kv_role": "kv_consumer",
            "kv_load_failure_policy": "recompute",
            "kv_connector_extra_config": {
                "lookup_rpc_port": "'$LOOKUP_RPC_PORT'",
                "backend": "mooncake",
                "save_decode_cache": true,
                "prefill_pp_size": 2,
                "prefill_pp_layer_partition": "30,31"
            }
        }
        ```

        Later saves resume from the last successful offset; failed ranges are checked again at the next completed-block boundary. `save_decode_cache` supports blockwise and layerwise transfer. It writes KV to the Store for reuse and does not free the active request's NPU KV.

=== "PD-Mixed Scenario"

    ##### pd_mix.sh

    ```shell
    #!/bin/bash

    # A2 (800I/800T A2) or A3 (800I/800T A3) or 950PR&950DT Products
    HARDWARE_SERIES="A2"
    # Link type: ROCE or HCCS in A3 series.
    LINK_TYPE="ROCE"
    LOCAL_IP="<local_ip>"
    NIC_NAME="<nic_name>"

    MODEL_PATH="<model_path>/Qwen3-32B"
    SERVED_MODEL_NAME="qwen3"
    DATA_PARALLEL_SIZE=1
    TENSOR_PARALLEL_SIZE=8
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

    # parameters required for kv pool and Mooncake
    export PYTHONHASHSEED=0
    export MOONCAKE_CONFIG_PATH="<config_dir>/mooncake.json"

    echo "Starting vLLM on Series: $HARDWARE_SERIES"

    rm -rf /root/ascend/log/*
    rm -rf ./connector.log

    # See Configuration Parameters section for detailed parameter descriptions
    if [ "$HARDWARE_SERIES" == "A2" ] || { [ "$HARDWARE_SERIES" == "A3" ] && [ "$LINK_TYPE" == "ROCE" ]; }; then
        echo 200000 > /proc/sys/vm/nr_hugepages
        export MC_STORE_USE_HUGEPAGE=1
        export HCCL_IF_IP=$LOCAL_IP
        export GLOO_SOCKET_IFNAME=$NIC_NAME
        export TP_SOCKET_IFNAME=$NIC_NAME
        export HCCL_SOCKET_IFNAME=$NIC_NAME
        export HCCL_INTRA_ROCE_ENABLE=1

    elif [ "$HARDWARE_SERIES" == "A3" ] && [ "$LINK_TYPE" == "HCCS" ]; then
        export ACL_OP_INIT_MODE=1
        export ASCEND_ENABLE_USE_FABRIC_MEM=1
    elif [ "$HARDWARE_SERIES" == "A5" ]; then
        # HIXL auto-discovery. To force UBoE instead, use the commented export.
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        # export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'
    else
        echo "Error: Invalid HARDWARE_SERIES. Set to 'A2', 'A3', or 'A5'."
        exit 1
    fi

    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    source /usr/local/Ascend/nnal/atb/set_env.sh

    KV_CONFIG='{
      "kv_connector": "AscendStoreConnector",
      "kv_role": "kv_both",
      "kv_connector_extra_config": {
        "backend": "mooncake",
        "lookup_rpc_port": "0"
        }
    }'

    CMD_ARGS=(
      --model "$MODEL_PATH"
      --served-model-name "$SERVED_MODEL_NAME"
      --trust-remote-code
      --enforce-eager
      --data-parallel-size "$DATA_PARALLEL_SIZE"
      --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
      --port 8100
      --max-num-seqs 20
      --max-model-len 32768
      --max-num-batched-tokens 16384
      --gpu-memory-utilization 0.9
      --kv-transfer-config "$KV_CONFIG"
    )

    python -m vllm.entrypoints.openai.api_server "${CMD_ARGS[@]}" > log_mix.log 2>&1

    echo "vLLM started. Log file: log_mix.log"
    ```

    **Note:** For Mooncake Store with `ASCEND_BUFFER_POOL` enabled, it is recommended to perform a warm-up phase before running actual performance benchmarks. Because HCCS one-sided communication connections are created lazily after instance launch, full-mesh connections require a one-time overhead (4MB device memory per connection). Warm-up recommendation: input sequence length 8k, output sequence length 1, total requests 2-3x the number of devices.

    ```shell
    # Example warm-up request
    curl -s http://localhost:8100/v1/completions -H "Content-Type: application/json" -d '{ "model": "qwen3", "prompt": "Hello.", "max_completion_tokens": 1, "temperature":0.0 }'
    ```
    
The `kv_connector_extra_config` fields used in the scripts above are documented in [kv-transfer-config Common Parameters](#kv-transfer-config-common-parameters).

#### Step 5: Mooncake Store SSD Offload (Embedded Real Client Mode) {: #step-5-mooncakestore-ssd-offload-embedded-real-client-mode}

In Embedded Real Client mode, Mooncake is embedded in vLLM. When vLLM starts, `AscendStoreConnector`/`MooncakeBackend` automatically calls `MooncakeDistributedStore.setup()` using the settings in `mooncake.json`, with no standalone `mooncake_client` process required.

**Low eviction watermark:** With a 100GB DRAM pool, `eviction_high_watermark_ratio=0.5` triggers eviction at 50GB. If the warm-up working set exceeds this threshold, data can be evicted before asynchronous SSD writes finish, leaving the benchmark with a cold cache and a lower initial hit rate.

To preserve warmup data under memory pressure, set `enable_ssd_offload=true` in `mooncake.json` and enable offload-on-evict on the master:

```shell
mooncake_master \
    --port 50088 \
    --eviction_high_watermark_ratio 0.5 \
    --eviction_ratio 0.1 \
    --default_kv_lease_ttl 11000 \
    --enable_offload=true \
    --offload_on_evict=true \
    --offload_force_evict=false \
    --client_ttl=120
```

`offload_on_evict` defaults to `false`. When enabled, eviction queues objects without a `LOCAL_DISK` replica for offload and pins one memory replica while offload is pending. Keep `offload_force_evict=false` to defer eviction when offload cannot be queued. On Mooncake builds that expose `offloading_queue_limit`, increase the pending-object limit per local disk segment as needed (for example, `--offloading_queue_limit=200000`), and leave DRAM headroom for pending writes.

Only worker clients own local SSD storage. Each worker uses `ssd_offload_path/rank_<global_rank>/`, where the global rank includes the DP offset and TP/PP/CP ranks. Scheduler clients do not enable local SSD offload. In a single-node DP=2 deployment, both replicas can use the same `mooncake.json`: their workers use distinct rank subdirectories and their schedulers do not claim the shared root directory. Separate vLLM services whose global ranks overlap must use different `ssd_offload_path` roots.

If startup reports `storage_path already held by another live client`, another client holds the local directory lock. This message comes from Mooncake's client-side bucket backend. Check the Mooncake package and native libraries loaded by vLLM and the live clients using the reported directory; the `mooncake_master` version alone does not identify the client's locking implementation. The `Mooncake SSD offload enabled` log reports the actual worker subdirectory. See the [Mooncake SSD ownership contract](https://kvcache-ai.github.io/Mooncake/design/store/ssd-offload.html#bucketstoragebackend-default).

SSD disk usage control environment variables:

```shell
# 800GB total disk, 8 TP ranks, ~100GB per rank
export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=$((100 * 1024 * 1024 * 1024))
export MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=$((100 * 1024 * 1024 * 1024))
export MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=1073741824   # 1GB
```

`MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` risk: If not aligned to 1GB (A3 + FabricMem scenario), it may cause `adxl MallocMem` failures or `FileStorage init` segfaults. Always set to a multiple of 1GB.

Note: `--max-num-batched-tokens` only chunks prefill compute; it does not reduce the memory required by `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES`.

<details markdown="1">
<summary>Mooncake SSD Environment Variables</summary>

| `Parameter` | Type | Default | Required | Value Range | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` | int (Byte) | 1342177280 (1.25GB) | No | Must align to 1GB when A3 + `ASCEND_ENABLE_USE_FABRIC_MEM=1` | Per-rank SSD read/write buffer size (bytes). Not configurable in mooncake.json. Increase when `BUFFER_OVERFLOW` occurs. |
| `MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE` | int (bytes) | 0 | No | Byte; 0 means 90% of physical disk capacity | Eviction threshold (bytes). Set an explicit value to control disk usage precisely. |
| `MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY` | str | none | No | none / fifo / lru | SSD eviction policy: `none` (writes fail when full), `fifo`, or `lru`. |
| `MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES` | int (bytes) | 2199023255552 (2TB) | Strongly recommended to set explicitly | Must match actual disk capacity | Per-rank maximum disk usage reported to Mooncake master, aggregated by master across clients (roughly 2TB x rank count). Default far exceeds real disk capacity; must be overridden. |

</details>

### Verification

=== "PD Disaggregation Scenario"

    Short question:

    ```shell
    curl -s http://localhost:8000/v1/completions -H "Content-Type: application/json" -d '{ "model": "qwen3", "prompt": "Hello. I have a question. The president of the United States is", "max_completion_tokens": 200, "temperature":0.0 }'
    ```

    Long question:

    ```shell
    curl -s http://localhost:8000/v1/completions -H "Content-Type: application/json" -d '{ "model": "qwen3", "prompt": "Given the accelerating impacts of climate change\u2014including rising sea levels, increasing frequency of extreme weather events, loss of biodiversity, and adverse effects on agriculture and human health\u2014there is an urgent need for a robust, globally coordinated response. However, international efforts are complicated by a range of factors: economic disparities between high-income and low-income countries, differing levels of industrialization, varying access to clean energy technologies, and divergent political systems that influence climate policy implementation. In this context, how can global agreements like the Paris Accord be redesigned or strengthened to not only encourage but effectively enforce emission reduction targets? Furthermore, what mechanisms can be introduced to promote fair and transparent technology transfer, provide adequate financial support for climate adaptation in vulnerable regions, and hold nations accountable without exacerbating existing geopolitical tensions or disproportionately burdening those with historically lower emissions?", "max_completion_tokens": 256, "temperature":0.0 }'
    ```

    Expected output: Returns a JSON response conforming to the OpenAI Completions API specification, containing `id`, `choices` (with `text` and `finish_reason`), `usage`, and other fields.

=== "PD-Mixed Scenario"

    Short question:

    ```shell
    curl -s http://localhost:8100/v1/completions -H "Content-Type: application/json" -d '{ "model": "qwen3", "prompt": "Hello. I have a question. The president of the United States is", "max_completion_tokens": 200, "temperature":0.0 }'
    ```

    Long question:

    ```shell
    curl -s http://localhost:8100/v1/completions -H "Content-Type: application/json" -d '{ "model": "qwen3", "prompt": "Given the accelerating impacts of climate change\u2014including rising sea levels, increasing frequency of extreme weather events, loss of biodiversity, and adverse effects on agriculture and human health\u2014there is an urgent need for a robust, globally coordinated response. However, international efforts are complicated by a range of factors: economic disparities between high-income and low-income countries, differing levels of industrialization, varying access to clean energy technologies, and divergent political systems that influence climate policy implementation. In this context, how can global agreements like the Paris Accord be redesigned or strengthened to not only encourage but effectively enforce emission reduction targets? Furthermore, what mechanisms can be introduced to promote fair and transparent technology transfer, provide adequate financial support for climate adaptation in vulnerable regions, and hold nations accountable without exacerbating existing geopolitical tensions or disproportionately burdening those with historically lower emissions?", "max_completion_tokens": 256, "temperature":0.0 }'
    ```

    Expected output: Returns a JSON response in OpenAI Completions API format.

### Tuning

#### Mooncake Host Segment Registration with Huge Pages (MC_STORE_USE_HUGEPAGE)

> On A2 (910B) and on A3 over RoCE links — the same series/link combinations where the example launch scripts reserve huge pages (`if [ "$HARDWARE_SERIES" == "A2" ] || { [ "$HARDWARE_SERIES" == "A3" ] && [ "$LINK_TYPE" == "ROCE" ]; }`) — **reserve** 2MB huge pages and set `MC_STORE_USE_HUGEPAGE=1` so Mooncake can use them. Otherwise, RDMA registration of large host segments may fail intermittently. A3 over HCCS takes the FabricMem path (`ASCEND_ENABLE_USE_FABRIC_MEM=1`) and does not use this mechanism. 950PR&950DT does not need it — its host segments already take an mmap/THP allocation path, and residual huge pages hurt A5 performance — so it is not recommended on these products.

**Q: What does `MC_STORE_USE_HUGEPAGE` do?**

A: It is an environment variable consumed by the Mooncake **store** (`libmooncake_store.so`, Ascend path), not the transfer engine. Host segment memory is allocated via `aclrtMallocHost` by default, or via hugepage-backed `mmap(MAP_HUGETLB)` (`allocate_buffer_mmap_memory()`) when the variable is set; the segment is then registered with the HCCL RoCE layer (`HcommMemReg` / `hrtRaRegGlobalMr`). The switch is enabled by **presence**, not by value — `HugepageConfig::IsEnabledFromEnvironment()` checks `has_value()`, so even `MC_STORE_USE_HUGEPAGE=0` turns it on. Disable it with `unset MC_STORE_USE_HUGEPAGE`.

**Q: When is it needed?**

A: MR registration pressure scales with the number of pages, not bytes. A 25GB segment spans ~6.5M pages at 4KB versus ~12.8K pages at 2MB — a 512x reduction. Field reports on A2 (e.g. [issue #21406](https://github.com/vllm-project/vllm-ascend/issues/21406), 8-node 1P1D, 25GB segments) show that without huge pages, single-card 25GB registration is **unstable** — it may succeed or fail intermittently with `Failed to mount segment: INVALID_PARAMS` (underlying errors: `RaHdcTypicalMrReg ret(-13)` / `hrtRaRegGlobalMr` 128102 / `ret=-600`). With 2MB huge pages enabled, 25GB segments register reliably.

**Q: How to enable it?**

1. Reserve huge pages **on the host** (or from a privileged container): writing `/proc/sys/vm/nr_hugepages` requires host root; a non-privileged container fails with `Permission denied` (visible unless output is redirected):

   ```shell
   # Host: the reservation is PER HOST, and with the switch on the pages
   # also back the Mooncake client buffer. Reserve at least
   # (ranks on this host x (global_segment_size + local_buffer_size)) / 2MB
   # (+ headroom). e.g. 8 ranks x 25GB segments = 102400 pages; 200000 (~400GB)
   # is the generic default used by the Mooncake launch scripts above and
   # covers a typical 8-rank A2 node with headroom.
   echo 200000 > /proc/sys/vm/nr_hugepages

   # Verify: HugePages_Total x Hugepagesize must cover the total segment budget
   grep -E "HugePages_Total|Hugepagesize|HugePages_Free" /proc/meminfo
   ```

   Note: on memory-fragmented hosts the reservation may only partially succeed (writing 200000 may yield fewer); check `HugePages_Total` after the write.

2. Enable the Mooncake switch in every process that contributes a host segment — vLLM workers and standalone holders / `mooncake_client` clients alike (see the standalone holder guidance above):

   ```shell
   export MC_STORE_USE_HUGEPAGE=1
   ```

   **Note:** the two Mooncake-scenario launch scripts above reserve pages with `echo 200000 > /proc/sys/vm/nr_hugepages` **and** export `MC_STORE_USE_HUGEPAGE=1` in their A2 / A3-RoCE branch. Both steps are required: reserving pages alone is not enough — without `MC_STORE_USE_HUGEPAGE=1` Mooncake still allocates segments from regular 4KB pages and the reserved pages go unused. The scripts' `echo` line runs inside the container, so it assumes a privileged container (or host execution); without privileges it fails with `Permission denied` and no pages are reserved — and with the switch set but no reserved pool, segment allocation fails at startup (the store does not fall back to 4KB pages), so complete the host reservation first. The Memcache-scenario scripts below reserve pages for Memcache and intentionally do not set this Mooncake-only switch.

   **Caveats:**

   - This whole mechanism requires a Mooncake build with hugepage store support (upstream `v0.3.14` or later; `2MB` / `512MB` / `1GB` page sizes are all available there). Earlier upstream releases do not recognize `MC_STORE_USE_HUGEPAGE` at all: the variable is silently ignored, segments stay on 4KB pages, and the reserved pages go unused — the #21406-style registration instability returns.
   - The SSD offload staging buffer does **not** consume reserved huge pages under the `ascend` protocol this guide requires: `MOONCAKE_OFFLOAD_STAGING_USE_HUGEPAGE` is ignored for protocol-allocated buffers (the store logs a warning in `CreateStagingBufferAllocator`) and the staging buffer is allocated via `aclrtMallocHost`. Do not size the reservation for the staging buffer; that variable only matters for non-Ascend protocols (Mooncake [PR #5816](https://github.com/kvcache-ai/Mooncake/pull/5816)).
   - `kvpool_envcheck` (A2 `MEM-001`) only verifies free 2MB huge pages, not whether `MC_STORE_USE_HUGEPAGE` is set — a passing envcheck does not guarantee huge pages are actually used.
   - The store also honors `MC_STORE_HUGEPAGE_SIZE` (2MB / 512MB / 1GB page sizes).
   - THP (`enabled=always`) does not substitute for this switch: the host segment reports `THPeligible: 0` (observed in Mooncake [issue #6257](https://github.com/kvcache-ai/Mooncake/issues/6257)).

3. If registration still fails, reduce `global_segment_size` (e.g. to `1GB`, or via `MOONCAKE_GLOBAL_SEGMENT_SIZE`) as a bisecting step to confirm the failure is segment-size/pressure related.

#### Mooncake SSD Offload Parameter Tuning

- Increase `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` when `BUFFER_OVERFLOW` occurs, but do not exceed the `Available KV cache memory` value in vLLM Worker logs. Use byte literals only (e.g., `10737418240`); `10G`/`10GB` is not supported.
- On A3 with `ASCEND_ENABLE_USE_FABRIC_MEM=1`, `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` must be aligned to 1GB (multiple of 1073741824); avoid unaligned values such as `1280MB`, `512MB`, or `1.5GB`. `local_buffer_size` in `mooncake.json` is not used under fabric mem mode.
- Fabric mem budget formula (per rank):
  
  ```text
  fabric_memory.max_capacity >= global_segment_size + MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES (+ headroom)
  ```

  If quota is insufficient, some ranks may fail with `Memory_Allocation_Failure(EL0004)` after `global_segment_size` succeeds but `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` allocation fails.
- `MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES` defaults to 2TB which far exceeds real disk capacity. Always set it to the actual per-rank budget. For example, with 800GB disk and 8 TP ranks:

  ```shell
  export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=$((100 * 1024 * 1024 * 1024))
  export MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=$((100 * 1024 * 1024 * 1024))
  export MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru
  export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=1073741824   # 1GB
  ```

- Use the following host memory estimate for embedded workers. With standalone capacity, count each holder's DRAM and active buffers once.

  ```text
  host_memory_for_mooncake ~ TP x (global_segment_size + MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES + local_buffer_size)
  ```

- Verify after tuning: each rank prints `AlignedClientBufferAllocator: allocated <N> bytes` at startup; no `BUFFER_OVERFLOW` / `Failed to get ... keys out of ... error_codes=[-10]` under load. If failures persist with a large buffer, check overlapping loads (`load_async`).

#### Mooncake Store Warm-up

For MooncakeStore with `ASCEND_BUFFER_POOL` enabled, perform a warm-up phase before running actual performance benchmarks. Since HCCS one-sided communication connections are created lazily after instance launch, full-mesh connections incur a one-time overhead (4MB device memory per connection). Warm-up recommendation: input sequence length 8k, output sequence length 1, total requests 2-3x number of devices.

## Scenario 2: Memcache Backend {: #scenario-2-memcache-backend }

With whole-block Memcache pooling (`use_layerwise: false`), MTP can reuse HBM blocks whose cache hashes include the draft model's lookahead tokens. The pool can restore the remaining prefix on an HBM miss. In PD deployments, use matching hash and drafter settings on both sides. Existing pool entries written with legacy MTP hashes miss and are repopulated as requests run.

### Choose a transport for Memcache

Set `ock.mmc.local_service.protocol` in `mmc.conf` (or a custom `mmc-local.conf`). Use the same value for all clients and any standalone providers in the pool. HIXL settings for Mooncake transfers do not select the Memcache transport.

| Hardware and network | Memcache protocol | Requirements |
| --- | --- | --- |
| A2 with RoCE | `device_rdma` | Use the device RoCE network. |
| A3 with HCCS | `device_sdma` | Use LingQu Computing Network 1.5.0 or later. Stay within one SuperPoD or one directly connected Atlas 800I A3 server pair. |
| A3 with RoCE | `device_rdma` | All participating NPUs need RoCE connectivity. |
| A5 with UB, including Atlas 950 SuperPoD | `device_urma` | Verify UB connectivity within the SuperPoD. |
| A5 with UBoE on Atlas 850(E) or 650(E) | `device_uboe` or `device_urma` | In the MemFabric 1.3 series, use `device_uboe` starting with 1.3.1. For 1.5.0 or later, use `device_urma` and export `MF_DEVICE_URMA_ENABLE_UBOE=1` before starting each LocalService. |
| Atlas 850(E), Atlas 650(E) or A5 UBX with 1825 RoCE | `device_rdma` | Verify the 1825 RoCE network on each host. On MemFabric 1.5.0 or later, export `MF_HYBM_RDMA_USE_HCOMM=1`. |

For host transports, use `host_rdma` with a CX NIC, `host_tcp` over TCP/IP or `host_shm` for a single host. On MemCache 1.5.0 or later, colon-separated layered protocols such as `device_sdma:device_rdma` can combine intra-node and inter-node transports. Check the [MemFabric hardware support table](https://memfabric-hybrid.readthedocs.io/zh-cn/latest/wiki/user_guide/basic_configuration/hardware_support/#a5) for the exact server model, driver and network requirements.

### Configuration Examples

#### Environment Preparation

You can optionally use [kvpool_envcheck](https://github.com/vllm-project/vllm-ascend/tree/main/examples/kvpool_envcheck) to validate the environment before deployment.

1. Verify that `hccn.conf` exists in the environment. When using Docker, mount it into the container:

    ```bash
    cat /etc/hccn.conf
    ```

    950PR&950DT Products requires extra device and config mounts: `/dev/ummu`, `/dev/uburma`, `/usr/bin/urma_admin`, `/lib/route.conf`, `/etc/hccl_rootinfo.json`.

2. Synchronize `PYTHONHASHSEED` across all nodes:

    ```bash
    export PYTHONHASHSEED=0
    ```

#### Step 1: Prerequisite Checks

1. **Check memory:**

    ```shell
    free -h
    ```

    If `free -h` shows that excessive cache usage affects the available KV cache pool size, you can optionally run the following commands to release the cache and compact memory fragments:

    ```shell
    # Release pagecache/dentry/inode to free contiguous physical memory
    echo 3 > /proc/sys/vm/drop_caches
    # Trigger memory compaction to reduce fragmentation
    echo 1 > /proc/sys/vm/compact_memory
    ```

2. **A3 only: scan available memory:**

    ```shell
    python3 mem_scan.py                   # 1GB specification scan
    python3 mem_scan.py -m 2              # 2MB huge page scan
    ```

    Script location: [mem_scan.py](https://gitcode.com/Ascend/memfabric_hybrid/blob/develop/src/smem/python/memfabric_hybrid/memfabric_hybrid/mem_scan.py)

3. **950PR&950DT Products only (disable signature verification + mount key paths + install kernel package):**

    ```shell
    # Step 1: Disable HDK signature verification (only needs to be executed once per machine)
    for i in {0..7}; do npu-smi set -t custom-op-secverify-enable -i $i -d 1; done;
    for i in {0..7}; do npu-smi set -t custom-op-secverify-mode -i $i -d 0; done;
    ```

    `/lib/route.conf` maps host and NPU endpoint IDs for Host UB. If required, prepare it on the host before starting Docker using the [A5 LocalCommRes configuration guide](https://gitcode.com/cann/hixl/wiki/A5%20LocalCommRes%E9%85%8D%E7%BD%AE%E6%8C%87%E5%8D%97.md) for your CANN and driver versions. Skip this mount if HIXL gets routes from the driver. Mount any required files (`/lib/route.conf`, `/etc/hccl_rootinfo.json`) read-only.

    Docker containers need to mount key paths. For SSD caching on any platform, prepare the devices on the host first (see item 4 below). Add one `--device` option to `docker run` for each SSD, partition or loop device in `ubsio.disk.path` (e.g., `--device=/dev/nvme1n1` or `--device=/dev/loop2`). In standalone mode, only the SSD provider's container needs these devices.

    Example command (the command needs [Ascend Docker Runtime](../../getting_started/installation.md#installation-ascend-docker-runtime) on the host and selects the NPUs with `ASCEND_VISIBLE_DEVICES`):

    ```shell
    docker run -u root -it -d --name ${NAME} --net=host \
        -e ASCEND_VISIBLE_DEVICES=0-7 \
        -v /usr/bin/urma_admin:/usr/bin/urma_admin \
        -v /lib/route.conf:/lib/route.conf:ro \
        -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
        -v /usr/local/sbin:/usr/local/sbin \
        -v /usr/local/dcmi:/usr/local/dcmi \
        -v /var/log/npu/:/usr/slog \
        -v /etc/hccn.conf:/etc/hccn.conf \
        -v /etc/hixlep:/etc/hixlep \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
        -w /home \
        ${IMAGES_ID} \
        bash
    ```

4. **Check disk status before enabling SSD:**

    ```shell
    lsblk /dev/nvme1n1                    # No partitions expected
    mount | grep nvme1n1                  # No mount points expected
    blkid /dev/nvme1n1                    # No filesystem signature expected
    ```

    For functional tests without a spare SSD, a loop device exposes a host file as a block device. Performance differs from a physical SSD. Check free space and adjust `count` (640 GiB here). Run `dd` only once, using a new file to avoid overwriting existing data. The mapping is temporary. After a reboot, rerun `losetup`. If the device path changes, update `ubsio.disk.path` and recreate the container with the new `--device` path.

    ```shell
    dd if=/dev/zero of=/data/boostio_disk.img bs=1G count=640 status=progress
    LOOP_DEV=$(losetup --find --show --direct-io=on /data/boostio_disk.img)
    echo "${LOOP_DEV}"
    ```

#### Step 2: Software Installation

The Memcache backend requires both `memcache-hybrid >= 1.3.0` and `memfabric-hybrid >= 1.3.0`.

```shell
pip install "memfabric-hybrid>=1.3.0"
pip install "memcache-hybrid>=1.3.0"
```

#### Step 3: Configure Memcache Config File

Find the installation path:

```shell
pip show memcache_hybrid
```

Replace `{INSTALL_PATH}` in the launchers with the `Location` from `pip show`. MemCache 1.5+ ships a unified `mmc.conf` template in `{INSTALL_PATH}/memcache_hybrid/config/mmc.conf` (replacing the separate `mmc-meta.conf` and `mmc-local.conf` templates shipped in 1.3.x); custom separated configuration files remain supported.

For standalone deployments or a custom configuration directory, copy the packaged template (or create separate `mmc-meta.conf` and `mmc-local.conf` files directly from the examples below), edit the keys, and export the appropriate path before starting each process. If you copy from unified `mmc.conf` on MemCache 1.5+, make sure `ock.mmc.meta_service.config_store_url` and `ock.mmc.local_service.config_store_url` stay identical because MemCache 1.5 prefers the MetaService key when both are present.

```bash
cfg=/opt/kvpool/conf
mkdir -p "$cfg"
# MemCache 1.5+ ships unified mmc.conf; MemCache 1.3.x ships mmc-meta.conf and mmc-local.conf.
src=/opt/venv/lib/python3.12/site-packages/memcache_hybrid/config
if [ -f "$src/mmc.conf" ]; then
    cp -n "$src/mmc.conf" "$cfg/mmc-meta.conf"
    cp -n "$src/mmc.conf" "$cfg/mmc-local.conf"
else
    cp -n "$src/mmc-meta.conf" "$src/mmc-local.conf" "$cfg/"
fi
export MMC_META_CONFIG_PATH="$cfg/mmc-meta.conf"    # MetaService
export MMC_LOCAL_CONFIG_PATH="$cfg/mmc-local.conf"  # vLLM
```

Use `mmc-local-standalone.conf` for the provider in Step 6. Restart the affected process after changing paths or memory allocations.

##### mmc-meta.conf

For multi-node deployments, we recommend a low-latency host network with a link speed **greater than 50 Gbit/s** on each node. This is a performance recommendation. Slower links can still work, but delays in frequent metadata lookups can reduce inference throughput.

Run `ip -br addr` in the MetaService container to identify the IP address of the high-speed interface. Set `ock.mmc.meta_service_url` in `mmc-meta.conf` and every node's `mmc-local.conf` to the same TCP endpoint. Verify that all nodes can reach it over the intended network. The `ock.mmc.local_service.protocol` setting controls KV data transfers separately.

On each host, run `ethtool <physical-interface>` (replace `<physical-interface>` with the interface name). For a VLAN, check the parent interface. For example, `Speed: 100000Mb/s` indicates a 100 Gbit/s link. Compare lookup latency and inference throughput under the same workload when changing interfaces.

```ini
ock.mmc.meta_service_url = tcp://<meta_service_ip>:5000
ock.mmc.meta_service.config_store_url = tcp://<meta_service_ip>:6000
ock.mmc.meta_service.metrics_url = http://<meta_service_ip>:8000
ock.mmc.log_level = info
# Tune the following parameters when SSD is enabled to improve SSD cache hit rate
ock.mmc.evict_threshold_high = 70
ock.mmc.evict_threshold_low = 60
```

<details markdown="1">
<summary>mmc-meta.conf Parameters</summary>

| `Parameter` | Type | Default | Required | Value Range | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ock.mmc.meta_service_url` | str | tcp://127.0.0.1:5000 | Yes | tcp://<host>:<port>, port [1025, 65535] | MetaService address. P and D nodes must use the same endpoint. Host supports IP and domain. |
| `ock.mmc.meta_service.config_store_url` | str | tcp://127.0.0.1:6000 | Yes | tcp://<host>:<port>, port [1025, 65535] | Config store URL. |
| `ock.mmc.meta_service.metrics_url` | str | `http://127.0.0.1:8000` | Yes | http(s)://<host>:<port>, port [1025, 65535] | Metrics URL. |
| `ock.mmc.log_level` | str | info | Yes | debug / info / warn / error | Log level; shared by MetaService and LocalService. |
| `ock.mmc.log_output_target` | str | both | No | file / screen / both | Log output destination; shared by MetaService and LocalService. Defaults to `both` in MemCache 1.5 (was `file` in 1.3); set `file` to keep file-only logging. |
| `ock.mmc.local_service.world_size` | int | 256 | No | [1, 1024] | Maximum number of LocalServices supported by MetaService. Clusters exceeding 256 ranks must set this on MetaService as well. |
| `ock.mmc.evict_threshold_high` | int | 90 | No | [1, 99] (percentage) | Eviction starts only when L2 memory usage exceeds this percentage. With SSD enabled, 70 is recommended to improve the SSD cache hit rate. |
| `ock.mmc.evict_threshold_low` | int | 80 | No | [1, 98] (percentage) | Low watermark of the secondary (L2) pool; eviction stops at this watermark. When SSD is enabled, 60 is recommended. |

These watermarks apply only to the Memcache DRAM pool (L2). As described in the [Memcache guide](https://gitcode.com/Ascend/memcache/blob/a06ba62f6a43cb0c53f246ed47b7534ecd23e08d/docs/zh/user_guide/feature_guide/DRAM%2BSSD%E5%A4%9A%E7%BA%A7%E6%B1%A0%E5%8C%96/%E9%85%8D%E7%BD%AE%E6%8C%87%E5%8D%97.md#L104-L107), UBS IO manages a separate write cache in host DRAM (L2.5) and a local SSD cache (L3). For L2.5 and L3 watermarks, see [Step 7](#step-7-enable-memcache-ssd-cache).

</details>

##### mmc-local.conf

```ini
ock.mmc.meta_service_url = tcp://<meta_service_ip>:5000
ock.mmc.local_service.config_store_url = tcp://<meta_service_ip>:6000
ock.mmc.log_level = info
ock.mmc.local_service.world_size = 256
ock.mmc.local_service.protocol = device_sdma
ock.mmc.local_service.dram.size = 1GB
ock.mmc.local_service.max.dram.size = 1TB
# SSD feature related parameters below
ock.mmc.local_service.storage.enabled = false
ubsio.disk.path = /dev/nvmexn1:/dev/nvmexn2p1:/dev/loopX
ubsio.mem.size_in_gb = 10
ubsio.standalone.device_count = 8
ubsio.standalone.force_new_disk = true
```

For standalone mode, adapt this template as shown in [Step 6](#Memcache-and-vLLM-Separated-Deployment).

<details markdown="1">
<summary>mmc-local.conf Parameters</summary>

| `Parameter` | Type | Default | Required | Value Range | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ock.mmc.meta_service_url` | str | tcp://127.0.0.1:5000 | No | tcp://<host>:<port>, port [1025, 65535] | Must match mmc-meta.conf (host is cluster-ip or domain in HA deployments). |
| `ock.mmc.local_service.config_store_url` | str | tcp://127.0.0.1:6000 | No | tcp://<host>:<port>, port [1025, 65535] | Must match `ock.mmc.meta_service.config_store_url`. When both keys appear in the same config file (such as unified `mmc.conf`), `meta_service.config_store_url` takes precedence. |
| `ock.mmc.local_service.world_size` | int | 256 | No | [1, 1024] | Maximum number of LocalServices supported (including future additions). Clusters exceeding 256 ranks must configure the same value on MetaService as well. Once ranks are connected, no further modifications are allowed — a meta restart is required. |
| `ock.mmc.local_service.protocol` | str | host_rdma | Yes | host_rdma / host_urma / host_tcp / host_shm / device_sdma / device_rdma / device_urma (or layered, e.g. `device_sdma:device_rdma`); `device_uboe` on MemFabric 1.3.x only | Use the same protocol across the pool. |
| `ock.mmc.local_service.dram.size` | size | 1GB | Yes | 0 to `max.dram.size`, auto-aligned to 2MB (`host_*`) or 1GB (`device_*`) | Per-worker DRAM contribution in embedded mode. Set `0GB` for vLLM workers in standalone mode. |
| `ock.mmc.local_service.hbm.size` | size | 0 | No | 0 to `max.hbm.size` | Optional per-worker HBM contribution in embedded mode. Keep `0GB` for vLLM workers in standalone mode. |
| `ock.mmc.local_service.max.dram.size` | size | Local `dram.size` in Memcache 1.3.0 and 1.3.1 | Set for unequal contributions | `dram.size` to 16TB in the configuration parser | Common upper bound per LocalService. |
| `ock.mmc.local_service.max.hbm.size` | size | Local `hbm.size` | Set for unequal contributions | `hbm.size` to 1TB | Common upper bound per LocalService. |
| `ock.mmc.local_service.storage.enabled` | bool | false | No | true / false | Enable SSD caching for this LocalService. |
| `ubsio.disk.path` | str | No default | Required when SSD enabled | Absolute paths, multiple paths separated by `:` | SSD block device, partition, or loop device paths. Devices must be dedicated with no mount points or filesystem signatures. `/dev/sd*` not recommended. In embedded mode, Prefill and Decode workers on the same host can share devices if they use the same cache pool and UBS IO slot table (e.g., in one container). |
| `ubsio.mem.size_in_gb` | int | 50 | No | Integer [0, 3072]; SSD cache requires >= 5 | DRAM requested by UBS IO per LocalService, in GB. Data flows from HBM through pooled DRAM (L2) and the write cache (L2.5) to SSD (L3). The [total allocation](#step-7-enable-memcache-ssd-cache) must not exceed the node memory available after reserving memory for the operating system, vLLM, and the Memcache DRAM pool. |
| `ubsio.standalone.device_count` | int | 1 | Set when SSD enabled | [1, 16] | Number of DRAM-enabled LocalServices sharing the devices on this host (e.g., `8` workers or `1` provider). |
| `ubsio.standalone.force_new_disk` | bool | false | No | true / false | Set this to `true` for SSD caching because the current Memcache release does not support fault recovery. This reinitializes the SSD cache on each startup, invalidating existing cache data. |
| `ubsio.wcache.evict_water_level` | int | 0 | No | [0, 100] (%) | L2.5 write cache watermark. With SSD enabled, `0` moves data to SSD promptly. |
| `ubsio.wcache.disk_evict_water_level` | int | 90 | No | [0, 100] (%) | L3 watermark for SSD eviction. |

`dram.size` accepts bytes or a size with a unit (e.g., `134217728`, `2048KB`, `200MB`, `2.5GB`, or `1TB`).

In both deployment modes, all LocalServices in a pool must agree on `max.dram.size` and `max.hbm.size`. Memcache checks each LocalService's DRAM and HBM contributions against the respective limits after alignment.

- **Standalone providers can have different `dram.size` values.** Memcache rejects a provider's configuration if its aligned contribution exceeds `max.dram.size`.
- **Total DRAM across nodes can exceed `max.dram.size`.** With a `1TB` (`1024GB`) limit, two providers contributing `600GB` and `500GB` both pass the size check even though their total is `1100GB`.
- **Setting `max.dram.size=0` overrides the default.** Memcache rejects any positive `dram.size`. With `dram.size=0GB`, the DRAM check passes, but MemFabric initialization fails if `max.hbm.size` is also zero. In Memcache 1.3.0 and 1.3.1, omitting `max.dram.size` when `dram.size=0GB` also leaves the limit at zero.

The `ubsio.*` defaults above follow [UBS IO release/1.3](https://gitcode.com/openeuler/ubs-io/blob/4f34d2af4d51d0b3b8b6a95c2434245aa2619c82/ubsio-boostio/src/config/bio_config_instance.h#L63-L75). Check the version bundled with your package.

- `host_rdma` uses host RDMA NICs for low-latency transfers across hosts. `host_urma` uses host UB on URMA-capable systems such as Kunpeng K5. `host_tcp` works over TCP/IP without RDMA hardware. All three require HCOM, whose port must satisfy `1025 <= port` and `port + world_size - 1 <= 65535`.
- `host_shm` uses shared memory on one host without HCOM. It requires DRAM > 0 and HBM = 0.
- For device protocols and version-specific UBoE settings, see [Choose a transport for Memcache](#choose-a-transport-for-memcache).

</details>

#### Step 4: Run MetaService

```shell
# MemCache 1.5+ packages unified mmc.conf (on 1.3.x, use mmc-meta.conf instead).
export MMC_META_CONFIG_PATH=${MMC_META_CONFIG_PATH:-"{INSTALL_PATH}/memcache_hybrid/config/mmc.conf"}

python -c "from memcache_hybrid import MetaService; MetaService.main()"
```

Expected output: MetaService starts successfully with no errors.

#### Step 5: Start vLLM inference service

Point `MMC_LOCAL_CONFIG_PATH` at the worker's `mmc-local.conf` in the launcher for your deployment.

In standalone mode, [start the providers](#Memcache-and-vLLM-Separated-Deployment) and wait for them to register capacity before launching vLLM.

=== "PD Disaggregation Scenario"

    ##### run_prefill.sh / run_decode.sh

    ```shell
    #!/bin/bash

    # prefill / decode
    ROLE="prefill"
    # A2 (800I/800T A2) or A3 (800I/800T A3) or 950PR&950DT Products
    HARDWARE_SERIES="A2"
    # Link type: ROCE or HCCS in A3 series.
    LINK_TYPE="ROCE"
    LOCAL_IP="<local_ip>"
    NIC_NAME="<nic_name>"

    MODEL_PATH="<model_path>/Qwen3-32B"
    SERVED_MODEL_NAME="qwen3"
    DATA_PARALLEL_SIZE=1
    TENSOR_PARALLEL_SIZE=8
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

    # parameters required for kv pool and memcache
    export PYTHONHASHSEED=0
    # MemCache 1.5+ packages unified mmc.conf (on 1.3.x, use mmc-local.conf instead).
    export MMC_LOCAL_CONFIG_PATH=${MMC_LOCAL_CONFIG_PATH:-"{INSTALL_PATH}/memcache_hybrid/config/mmc.conf"}
    export LD_LIBRARY_PATH={INSTALL_PATH}/memcache_hybrid/lib:${PYTHON_LIB_DIR}:${LD_LIBRARY_PATH}

    if [ "$ROLE" == "prefill" ]; then
        KV_ROLE="kv_producer"
        KV_PORT="20001"
        LOOKUP_RPC_PORT="0"
        API_PORT="8100"
    else
        KV_ROLE="kv_consumer"
        KV_PORT="20002"
        LOOKUP_RPC_PORT="1"
        API_PORT="8200"
    fi

    echo "Starting vLLM on Series: $HARDWARE_SERIES, Role: $ROLE"

    rm -rf /root/ascend/log/*
    rm -rf ./connector.log

    # See Configuration Parameters section for detailed parameter descriptions
    if [ "$HARDWARE_SERIES" == "A2" ] || { [ "$HARDWARE_SERIES" == "A3" ] && [ "$LINK_TYPE" == "ROCE" ]; }; then
        echo 200000 > /proc/sys/vm/nr_hugepages
        export HCCL_IF_IP=$LOCAL_IP
        export GLOO_SOCKET_IFNAME=$NIC_NAME
        export TP_SOCKET_IFNAME=$NIC_NAME
        export HCCL_SOCKET_IFNAME=$NIC_NAME
        export HCCL_INTRA_ROCE_ENABLE=1

    elif [ "$HARDWARE_SERIES" == "A3" ] && [ "$LINK_TYPE" == "HCCS" ]; then
        export ACL_OP_INIT_MODE=1
        export ASCEND_ENABLE_USE_FABRIC_MEM=1
    elif [ "$HARDWARE_SERIES" == "A5" ]; then
        # HIXL controls only Mooncake transfers between Prefill and Decode.
        # Select the Memcache pool transport separately in mmc-local.conf.
        # For explicit UBoE, replace the auto-discovery export with the commented line.
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        # export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'
    else
        echo "Error: Invalid HARDWARE_SERIES. Set to 'A2', 'A3', or 'A5'."
        exit 1
    fi

    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    source /usr/local/Ascend/nnal/atb/set_env.sh

    KV_CONFIG='{
      "kv_connector": "MultiConnector",
      "kv_role": "'$KV_ROLE'",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV1",
            "kv_role": "'$KV_ROLE'",
            "kv_port": "'$KV_PORT'",
            "kv_connector_extra_config": {
              "prefill": {
                "dp_size": '$DATA_PARALLEL_SIZE',
                "tp_size": '$TENSOR_PARALLEL_SIZE'
              },
              "decode": {
                "dp_size": '$DATA_PARALLEL_SIZE',
                "tp_size": '$TENSOR_PARALLEL_SIZE'
              }
            }
          },
          {
            "kv_connector": "AscendStoreConnector",
            "kv_role": "'$KV_ROLE'",
            "kv_connector_extra_config": {
              "backend": "memcache",
              "lookup_rpc_port": "'$LOOKUP_RPC_PORT'",
              "use_layerwise": false
            }
          }
        ]
      }
    }'

    CMD_ARGS=(
      --model "$MODEL_PATH"
      --served-model-name "$SERVED_MODEL_NAME"
      --trust-remote-code
      --enforce-eager
      --data-parallel-size "$DATA_PARALLEL_SIZE"
      --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
      --port "$API_PORT"
      --max-num-seqs 20
      --max-model-len 32768
      --max-num-batched-tokens 16384
      --gpu-memory-utilization 0.9
      --kv-transfer-config "$KV_CONFIG"
    )

    python -m vllm.entrypoints.openai.api_server "${CMD_ARGS[@]}" > log_${ROLE}.log 2>&1

    echo "vLLM started. Log file: log_${ROLE}.log"
    ```

    `use_layerwise` can be set to `true` to enable per-layer KV access; see the [layerwise support matrix](#layerwise-support-matrix) for the supported backends and combinations. Decode nodes can use it with `save_decode_cache` to save generated KV. Set `enable_lookup: true` separately if Decode should load from the pool.

    To start proxy_server and run inference, refer to the corresponding sub-steps in "PD Disaggregation Scenario" of [Scenario 1: Mooncake Backend](#scenario-1-mooncake-backend).

    Expected output: Same as Mooncake scenario, returns OpenAI Completions API JSON response.

=== "PD-Mixed Scenario"

    ##### pd_mix.sh

    ```shell
    #!/bin/bash

    # A2 (800I/800T A2) or A3 (800I/800T A3) or 950PR&950DT Products
    HARDWARE_SERIES="A2"
    # Link type: ROCE or HCCS in A3 series.
    LINK_TYPE="ROCE"
    LOCAL_IP="<local_ip>"
    NIC_NAME="<nic_name>"

    MODEL_PATH="<model_path>/Qwen3-32B"
    SERVED_MODEL_NAME="qwen3"
    DATA_PARALLEL_SIZE=1
    TENSOR_PARALLEL_SIZE=8
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

    # parameters required for kv pool and memcache
    export PYTHONHASHSEED=0
    # MemCache 1.5+ packages unified mmc.conf (on 1.3.x, use mmc-local.conf instead).
    export MMC_LOCAL_CONFIG_PATH=${MMC_LOCAL_CONFIG_PATH:-"{INSTALL_PATH}/memcache_hybrid/config/mmc.conf"}
    export LD_LIBRARY_PATH={INSTALL_PATH}/memcache_hybrid/lib:${PYTHON_LIB_DIR}:${LD_LIBRARY_PATH}

    echo "Starting vLLM on Series: $HARDWARE_SERIES"

    rm -rf /root/ascend/log/*
    rm -rf ./connector.log

    # See Configuration Parameters section for detailed parameter descriptions
    if [ "$HARDWARE_SERIES" == "A2" ] || { [ "$HARDWARE_SERIES" == "A3" ] && [ "$LINK_TYPE" == "ROCE" ]; }; then
        echo 200000 > /proc/sys/vm/nr_hugepages
        export HCCL_IF_IP=$LOCAL_IP
        export GLOO_SOCKET_IFNAME=$NIC_NAME
        export TP_SOCKET_IFNAME=$NIC_NAME
        export HCCL_SOCKET_IFNAME=$NIC_NAME
        export HCCL_INTRA_ROCE_ENABLE=1

    elif [ "$HARDWARE_SERIES" == "A3" ] && [ "$LINK_TYPE" == "HCCS" ]; then
        export ACL_OP_INIT_MODE=1
        export ASCEND_ENABLE_USE_FABRIC_MEM=1
    elif [ "$HARDWARE_SERIES" == "A5" ]; then
        # Set ock.mmc.local_service.protocol in mmc-local.conf.
        # UB: use device_urma.
        # UBoE on supported systems: use device_uboe for MemFabric 1.3.x
        # starting at 1.3.1. For 1.5.0 or later, use device_urma and
        # uncomment the following export before starting vLLM.
        # export MF_DEVICE_URMA_ENABLE_UBOE=1
        :
    else
        echo "Error: Invalid HARDWARE_SERIES. Set to 'A2', 'A3', or 'A5'."
        exit 1
    fi

    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    source /usr/local/Ascend/nnal/atb/set_env.sh

    KV_CONFIG='{
      "kv_connector": "AscendStoreConnector",
      "kv_role": "kv_both",
      "kv_connector_extra_config": {
        "backend": "memcache",
        "lookup_rpc_port": "0",
        "use_layerwise": false
      }
    }'

    CMD_ARGS=(
      --model "$MODEL_PATH"
      --served-model-name "$SERVED_MODEL_NAME"
      --trust-remote-code
      --enforce-eager
      --data-parallel-size "$DATA_PARALLEL_SIZE"
      --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
      --port 8100
      --max-num-seqs 20
      --max-model-len 32768
      --max-num-batched-tokens 16384
      --gpu-memory-utilization 0.9
      --kv-transfer-config "$KV_CONFIG"
    )

    python -m vllm.entrypoints.openai.api_server "${CMD_ARGS[@]}" > log_mix.log 2>&1

    echo "vLLM started. Log file: log_mix.log"
    ```

    For inference commands, refer to "PD-Mixed Scenario" of [Scenario 1: Mooncake Backend](#scenario-1-mooncake-backend).

The `kv_connector_extra_config` fields used in the scripts above are documented in [kv-transfer-config Common Parameters](#kv-transfer-config-common-parameters).

#### Step 6: Run Memcache in Standalone Mode {: #Memcache-and-vLLM-Separated-Deployment }

Start the standalone LocalService before vLLM so it can reserve pool memory before model weights are loaded.

On each node, copy `mmc-local.conf` to `mmc-local-standalone.conf`. The table omits the `ock.mmc.local_service.` prefix for LocalService parameters.

| Parameter | vLLM worker<br>`mmc-local.conf` | Standalone provider<br>`mmc-local-standalone.conf` |
| :--- | :--- | :--- |
| Connection settings | Use `ock.mmc.meta_service_url`, `config_store_url`, and `protocol` from [Step 3](#mmc-localconf). | Same as `mmc-local.conf`. |
| `world_size` | Include all providers and vLLM workers in the pool. | Same as `mmc-local.conf`. |
| `max.dram.size` | Set the common limit explicitly even when `dram.size=0GB`. | Same as `mmc-local.conf`. |
| `max.hbm.size` | Omit if no LocalService contributes HBM. Otherwise, set the common limit explicitly. | Same as `mmc-local.conf`. |
| `dram.size` | Explicitly set `0GB`. | Set the amount of DRAM to contribute. |
| `hbm.size` | Omit or set `0GB`. | Omit if the provider contributes no HBM. |
| `storage.enabled` | Omit or set `false`. | Set `true` to enable SSD caching. |
| `ubsio.*` | Omit. | For SSD caching, follow [Step 7](#step-7-enable-memcache-ssd-cache). Set `ubsio.standalone.device_count=1` for one provider on the host. |

1. Start MetaService as described in Step 4.
2. Configure the provider in `mmc-local-standalone.conf`.

    ```ini
    ock.mmc.local_service.dram.size = 600GB
    ock.mmc.local_service.max.dram.size = 1TB
    ```

    On each node, save the following as `memcache_standalone.py` in the
    same configuration directory as `mmc-local-standalone.conf`.
    The `0` in `store.init(0)` is the NPU device ID visible to the
    provider process.

    ```python
    import time

    from memcache_hybrid import DistributedObjectStore


    store = DistributedObjectStore()
    result = store.init(0)
    if result != 0:
        raise RuntimeError(f"Failed to initialize Memcache: {result}")
    print("Successfully initialized Memcache", flush=True)

    while True:
        time.sleep(1)
    ```

    After MetaService is ready, run the script in a separate terminal on
    each node and leave it running. Replace `<config_dir>` with the absolute
    path to the configuration directory.

    ```shell
    export MMC_LOCAL_CONFIG_PATH="<config_dir>/mmc-local-standalone.conf"
    python3 "<config_dir>/memcache_standalone.py"
    ```

3. Wait for `Successfully initialized Memcache` on every node. If the installed SDK exposes the MetaService segment API, check `/get_all_segments` and `/query_segment` for the providers' nonzero registered DRAM capacity.
4. Apply the settings below to the worker's `mmc-local.conf`. Point `MMC_LOCAL_CONFIG_PATH` at this file and start vLLM. On platforms that require standalone mode, vLLM reports a startup error if `dram.size` is omitted, either `dram.size` or `hbm.size` is nonzero, or `storage.enabled` is `true`.

    ```ini
    ock.mmc.local_service.dram.size = 0GB
    ock.mmc.local_service.max.dram.size = 1TB
    ock.mmc.local_service.hbm.size = 0GB
    ock.mmc.local_service.storage.enabled = false
    ```

The startup check only validates the worker's capacity and local SSD settings; it does not verify that the standalone provider is running.

Startup script reference: [Memcache + vLLM + A3 Standalone Deployment Case](https://gitcode.com/Ascend/memcache/wiki/MemCache+vLLM+A3%E7%8B%AC%E7%AB%8B%E9%83%A8%E7%BD%B2%E6%A1%88%E4%BE%8B.md)

#### Step 7: Enable Memcache SSD Cache

- In embedded mode, set `ock.mmc.local_service.storage.enabled=true` and `ubsio.disk.path` in `mmc-local.conf` for each worker that contributes DRAM. For `ubsio.standalone.device_count`, count all such workers sharing the devices on this host, including both Prefill and Decode workers.
- In standalone mode, set `ubsio.disk.path` only in the SSD provider's `mmc-local-standalone.conf`, whether Prefill and Decode share a provider or use separate ones.

Give each independent pool a separate device, non-overlapping partition or loop backing file.

##### mmc-local.conf (used by the vLLM process, contributing no DRAM)

```ini
ock.mmc.meta_service_url = tcp://<meta_service_ip>:5000
ock.mmc.local_service.config_store_url = tcp://<meta_service_ip>:6000
ock.mmc.log_level = info
ock.mmc.local_service.world_size = 256
ock.mmc.local_service.protocol = device_sdma
ock.mmc.local_service.dram.size = 0GB
ock.mmc.local_service.max.dram.size = 1TB
ock.mmc.local_service.hbm.size = 0GB
ock.mmc.local_service.storage.enabled = false
```

##### mmc-local-standalone.conf (used by the standalone Memcache process)

```ini
ock.mmc.meta_service_url = tcp://<meta_service_ip>:5000
ock.mmc.local_service.config_store_url = tcp://<meta_service_ip>:6000
ock.mmc.log_level = info
ock.mmc.local_service.world_size = 256
ock.mmc.local_service.protocol = device_sdma
ock.mmc.local_service.dram.size = 600GB
ock.mmc.local_service.max.dram.size = 1TB
# SSD feature related parameters below
ock.mmc.local_service.storage.enabled = true
ubsio.disk.path = /dev/nvmexn1:/dev/nvmexn2p1:/dev/loopX
ubsio.mem.size_in_gb = 50
ubsio.standalone.device_count = 1
ubsio.standalone.force_new_disk = true
# L2.5 (DRAM) watermark for flushing data from the write cache to SSD (%)
ubsio.wcache.evict_water_level = 0
# L3 (SSD) watermark for evicting cached data from disk (%)
ubsio.wcache.disk_evict_water_level = 90
```

When adjusting `ubsio.mem.size_in_gb`, calculate the maximum permitted per-process value by dividing the node memory available to UBS IO by the number of DRAM-enabled local services, rounding down, and capping the result at `3072`:

```text
maximum ubsio.mem.size_in_gb = min(3072, floor(available node memory for UBS IO (GB) / number of DRAM-enabled local services))
```

For example, if `200` GB is available to UBS IO and four local services have DRAM enabled, the upper limit is `50` GB per process. If the calculated upper limit is less than `5`, free more node memory or reduce the number of DRAM-enabled local services.

The recommended value per process is `50` GB in standalone mode and `10` GB in embedded mode. If you want to use the L2.5 memory caching capability, increase `ubsio.mem.size_in_gb` within the limits above and adjust [ubsio.wcache.evict_water_level](https://gitcode.com/Ascend/memcache/wiki/DRAM%20+%20SSD%20%E5%A4%9A%E7%BA%A7%E6%B1%A0%E5%8C%96%E9%85%8D%E7%BD%AE%E6%8C%87%E5%8D%97.md#ubsiowcacheevict_water_level) accordingly.

For disk config, eviction watermarks, and other UBS IO parameters, see the [DRAM + SSD Multi-level Pooling Configuration Guide](https://gitcode.com/Ascend/memcache/wiki/DRAM%20+%20SSD%20%E5%A4%9A%E7%BA%A7%E6%B1%A0%E5%8C%96%E9%85%8D%E7%BD%AE%E6%8C%87%E5%8D%97.md).

### Verification

=== "PD Disaggregation Scenario"

    Short question:

    ```shell
    curl -s http://localhost:8000/v1/completions -H "Content-Type: application/json" -d '{ "model": "qwen3", "prompt": "Hello. I have a question. The president of the United States is", "max_completion_tokens": 200, "temperature":0.0 }'
    ```

    Long question:

    ```shell
    curl -s http://localhost:8000/v1/completions -H "Content-Type: application/json" -d '{ "model": "qwen3", "prompt": "Given the accelerating impacts of climate change\u2014including rising sea levels, increasing frequency of extreme weather events, loss of biodiversity, and adverse effects on agriculture and human health\u2014there is an urgent need for a robust, globally coordinated response. However, international efforts are complicated by a range of factors: economic disparities between high-income and low-income countries, differing levels of industrialization, varying access to clean energy technologies, and divergent political systems that influence climate policy implementation. In this context, how can global agreements like the Paris Accord be redesigned or strengthened to not only encourage but effectively enforce emission reduction targets? Furthermore, what mechanisms can be introduced to promote fair and transparent technology transfer, provide adequate financial support for climate adaptation in vulnerable regions, and hold nations accountable without exacerbating existing geopolitical tensions or disproportionately burdening those with historically lower emissions?", "max_completion_tokens": 256, "temperature":0.0 }'
    ```

    Expected output: Returns a JSON response conforming to the OpenAI Completions API specification, containing `id`, `choices` (with `text` and `finish_reason`), `usage`, and other fields.

=== "PD-Mixed Scenario"

    Short question:

    ```shell
    curl -s http://localhost:8100/v1/completions -H "Content-Type: application/json" -d '{ "model": "qwen3", "prompt": "Hello. I have a question. The president of the United States is", "max_completion_tokens": 200, "temperature":0.0 }'
    ```

    Long question:

    ```shell
    curl -s http://localhost:8100/v1/completions -H "Content-Type: application/json" -d '{ "model": "qwen3", "prompt": "Given the accelerating impacts of climate change\u2014including rising sea levels, increasing frequency of extreme weather events, loss of biodiversity, and adverse effects on agriculture and human health\u2014there is an urgent need for a robust, globally coordinated response. However, international efforts are complicated by a range of factors: economic disparities between high-income and low-income countries, differing levels of industrialization, varying access to clean energy technologies, and divergent political systems that influence climate policy implementation. In this context, how can global agreements like the Paris Accord be redesigned or strengthened to not only encourage but effectively enforce emission reduction targets? Furthermore, what mechanisms can be introduced to promote fair and transparent technology transfer, provide adequate financial support for climate adaptation in vulnerable regions, and hold nations accountable without exacerbating existing geopolitical tensions or disproportionately burdening those with historically lower emissions?", "max_completion_tokens": 256, "temperature":0.0 }'
    ```

    Expected output: Returns a JSON response in OpenAI Completions API format.

### Tuning

#### Memcache UBS IO Memory Pool Tuning

- `ubsio.mem.size_in_gb` upper limit formula:

  ```text
  maximum ubsio.mem.size_in_gb = min(3072, floor(available node memory for UBS IO (GB) / number of DRAM-enabled local services))
  ```

- For each process, we recommend `50` GB in standalone mode and `10` GB in embedded mode.
- To use L2.5 memory caching, increase `ubsio.mem.size_in_gb` within the limit and adjust [ubsio.wcache.evict_water_level](https://gitcode.com/Ascend/memcache/wiki/DRAM%20+%20SSD%20%E5%A4%9A%E7%BA%A7%E6%B1%A0%E5%8C%96%E9%85%8D%E7%BD%AE%E6%8C%87%E5%8D%97.md#ubsiowcacheevict_water_level).

## Scenario 3: Yuanrong Backend

### Configuration Examples

#### Environment Preparation

You can optionally use [kvpool_envcheck](https://github.com/vllm-project/vllm-ascend/tree/main/examples/kvpool_envcheck) to validate the environment before deployment.

1. Verify that `hccn.conf` exists in the environment. When using Docker, mount it into the container:

    ```bash
    cat /etc/hccn.conf
    ```

    950PR&950DT Products requires extra device and config mounts: `/dev/ummu`, `/dev/uburma`, `/usr/bin/urma_admin`, `/lib/route.conf`, `/etc/hccl_rootinfo.json`.

2. Synchronize `PYTHONHASHSEED` across all nodes:

    ```bash
    export PYTHONHASHSEED=0
    ```

#### Step 1: Install Yuanrong Datasystem

```bash
pip install openyuanrong-datasystem
python -c "import yr.datasystem; print('Yuanrong Datasystem is ready')"
dscli --version
```

Expected output:

- `Yuanrong Datasystem is ready`.
- Version number displayed by `dscli`.

Use a matching SDK and Worker build that supports Worker-provided Ascend transfer settings, Coordinator, `DataPlacementPolicy` and multi-buffer transfers. If a compatible wheel is unavailable, build [Yuanrong Datasystem](https://atomgit.com/openeuler/yuanrong-datasystem) from source. The import check alone does not verify Worker compatibility.

#### Step 2: Start Coordinator

Set `--ascend_device_ids` and `--ascend_transfer_type` on each Datasystem Worker, including single-node deployments. If you omit both options, the Worker does not support the `mget_h2d_from_multi_buffers` and `mset_d2h_from_multi_buffers` operations that Yuanrong KV Pool uses for reads and writes. The examples below use `ROCE` and NPU `0`; adjust them for your deployment.

For a multi-node deployment, install Yuanrong Datasystem on each node and point all Workers at the same Coordinator.

```bash
# Run once on the Coordinator node.
dscli start -c \
  --coordinator_address "192.168.1.10:31511"
```

Expected output (the process ID varies):

```output
[  OK  ] Start coordinator service @ 192.168.1.10:31511 success, PID: <pid>
```

For a single-node deployment, start the Coordinator and Worker together instead and skip Step 3. Before running this example, reserve at least 2,048 2 MiB huge pages for the Worker's 4 GiB of shared memory:

```bash
dscli start -a \
  --coordinator_address "127.0.0.1:31511" \
  --worker_address "127.0.0.1:31501" \
  --shared_memory_size_mb 4096 \
  --enable_huge_tlb true \
  --enable_fallocate false \
  --ascend_device_ids "0" \
  --ascend_transfer_type ROCE
```

Expected output:

```output
[  OK  ] Start coordinator service @ 127.0.0.1:31511 success, PID: <coordinator_pid>
[  OK  ] Start worker service @ 127.0.0.1:31501 success, PID: <worker_pid>
```

- Do not use `127.0.0.1` or `0.0.0.0` as a Worker address in a multi-node deployment. Other Workers must be able to connect to the advertised IP.
- Allow network access to the Coordinator port (`31511`) and every Worker port (`31501` in these examples).
- On each node, set `worker_addr` in `yuanrong.json` to that node's local `WORKER_IP:31501`. The configuration file therefore differs by node.

For production control-plane high availability, deploy multiple Coordinators with static Raft peers, a unique `coordinator_address` and `coordinator_raft_data_dir` for each Coordinator, and the same `coordinator_raft_initial_peers` list. See the [Yuanrong Datasystem dscli documentation](https://atomgit.com/openeuler/yuanrong-datasystem/blob/master/docs/source_zh_cn/deployment/dscli.md#coordinator-%E5%A4%9A%E8%8A%82%E7%82%B9%E9%83%A8%E7%BD%B2).

#### Step 3: Start Datasystem Worker

This example enables HugeTLB for 40 GiB of shared memory. Before starting each Worker, reserve at least 20,480 2 MiB huge pages on its host.

```bash
COORDINATOR_ADDRESS="<coordinator_ip>:31511"
WORKER_IP="<worker_ip>"
WORKER_LOG_DIR="/var/log/yuanrong/worker"
sudo mkdir -p "${WORKER_LOG_DIR}"
sudo chown "$(id -u):$(id -g)" "${WORKER_LOG_DIR}"

dscli start -w \
  --worker_address "${WORKER_IP}:31501" \
  --coordinator_address "${COORDINATOR_ADDRESS}" \
  --log_dir "${WORKER_LOG_DIR}" \
  --shared_memory_size_mb 40960 \
  --arena_per_tenant 1 \
  --enable_huge_tlb true \
  --enable_fallocate false \
  --ascend_device_ids "0" \
  --ascend_transfer_type ROCE \
  --oc_thread_num 64 \
  --sc_regular_socket_num 0 \
  --sc_stream_socket_num 0
```

Expected output: Worker starts successfully with no errors. Worker logs, including files whose base name is normally `datasystem_worker`, are written under the `--log_dir` directory. Use an absolute path so the log location does not depend on the worker process's current directory.

Stop Coordinator only after all Workers have stopped:

```bash
dscli stop --worker_address "${WORKER_IP}:31501"
dscli stop --coordinator_address "${COORDINATOR_ADDRESS}"
```

<details markdown="1">
<summary>Yuanrong dscli Worker Parameters</summary>

| `Parameter` | Type | Default | Required | Value Range | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `worker_address` | str | No default | Yes | `<host>:<port>` | Worker address, must match `yuanrong.json` `worker_addr`. |
| `coordinator_address` | str | No default | Yes | `<ip>:31511` | Coordinator address. |
| `log_dir` | str | No default | No | Absolute path | Worker log directory, use absolute path. Create the directory and grant the worker process write permission before startup. |
| `shared_memory_size_mb` | int | No default | Yes | Positive integer (MB) | Shared memory size (MB). Example: 40960 (40GB). |
| `arena_per_tenant` | int | No default | No | Positive integer | Shared memory arena count per tenant. Conservative starting point: 1. |
| `enable_huge_tlb` | bool | false | No | true / false | Use HugeTLB pages for shared memory. Reserve enough 2 MiB huge pages before starting the Worker. |
| `enable_fallocate` | bool | false | No | true / false | Preallocate the shared memory file with `fallocate`. |
| `oc_thread_num` | int | No default | No | Positive integer | Object Cache business thread pool size. |
| `sc_regular_socket_num` | int | 0 | No | >= 0 | Stream Cache regular socket count. Keep at 0 when KV Pool does not use Stream Cache. |
| `sc_stream_socket_num` | int | 0 | No | >= 0 | Stream Cache stream socket count. Keep at 0 when KV Pool does not use Stream Cache. |
| `ascend_device_ids` | str | empty | For KV Pool | Comma-separated NPU IDs | Specify the logical NPU IDs used for KV cache transfers. |
| `ascend_transfer_type` | str | ROCE | For KV Pool | ROCE / HccsBufferPool / HccsFabricMem | Set the transfer type on the Worker. Values are case-sensitive. |
| `ascend_hccs_buffer_pool` | str | `0:0` | For HccsBufferPool | Empty, `0:0` or `<count>:<size>` | Empty and `0:0` mean no pool. `HccsBufferPool` requires two positive integers, e.g. `4:8`. Other modes ignore this option. |
| `hixl_fabric_mem_enable_aicpu_unfold` | bool | true | No | true / false | Worker-provided AI CPU setting for FabricMem. |

</details>

#### Step 4: Configure Environment Variables and yuanrong.json

```bash
export PYTHONHASHSEED=0
export DATASYSTEM_CLIENT_LOG_DIR="/var/log/yuanrong/client"
export YR_CONFIG_PATH="<config_dir>/yuanrong.json"

sudo mkdir -p "${DATASYSTEM_CLIENT_LOG_DIR}"
sudo chown "$(id -u):$(id -g)" "${DATASYSTEM_CLIENT_LOG_DIR}"
```

Set `DATASYSTEM_CLIENT_LOG_DIR` before starting vLLM to keep client SDK logs (normally `ds_client`) separate from Worker logs. The default directory is `~/.datasystem/logs`.

Point `YR_CONFIG_PATH` to a trusted `yuanrong.json` file. Set `worker_addr` to the local Datasystem Worker address. For HCCS, we recommend setting `data_placement_policy` to `PREFERRED_META_OWNER` so reads and writes are routed by metadata owner.

On **A3**, we recommend setting `enable_local_cache` to `false`, as shown below. If you use `ROCE` with Datasystem v0.10.1, omit this field instead: that SDK requires local caching for remote H2D reads. When the field is omitted, the backend uses the SDK default (`true` in v0.10.1).

```json
{
    "worker_addr": "<worker_ip>:31501",
    "connect_timeout_ms": 9000,
    "req_timeout_ms": 0,
    "enable_local_cache": false,
    "data_placement_policy": "PREFERRED_META_OWNER"
}
```

<details markdown="1">
<summary>yuanrong.json Fields</summary>

| `Field` | Type | Default | Required | Value Range | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `worker_addr` | str | No default | Yes | `<host>:<port>` | Datasystem Worker address, must match `dscli start --worker_address`. |
| `connect_timeout_ms` | int | 9000 | No | Integer >= 500 | Connection establishment timeout (ms). |
| `req_timeout_ms` | int | 0 | No | 0 or positive integer (ms) | Request timeout (ms). `0` preserves the Yuanrong SDK behavior of using `connect_timeout_ms` as the request timeout; set a positive value to control request timeout independently. |
| `enable_local_cache` | bool | SDK default (`true` in v0.10.1) | No | true / false | Prefer the bound Worker for ordinary object operations. For A3, see the recommendation and `ROCE` exception above. |
| `data_placement_policy` | str | PREFERRED_SAME_NODE | No | PREFERRED_META_OWNER / PREFERRED_SAME_NODE / REQUIRED_SAME_NODE | **Recommended: `PREFERRED_META_OWNER`**. For HCCS, it routes reads to each key's metadata owner and prefers that Worker for writes. The other policies send reads to the bound Worker and prefer or require local writes, respectively. |

</details>

Put additional `HeteroClient` options, such as `tenant_id`, at the top level of `yuanrong.json` using the SDK's keyword names.

Configure transfers on the Datasystem Worker. The vLLM worker submits KV buffer addresses to the SDK, which decides whether to register them. The scheduler does not create a client.

##### Remote H2D Requirements and Verification

For remote transfers, set `--ascend_device_ids` and `--ascend_transfer_type` on the Datasystem Worker. Use the following `HccsBufferPool` command instead of the Worker command in Step 3. Before starting the Worker, make sure the host has at least 20,480 available 2 MiB huge pages for this 40 GiB HugeTLB configuration.

```bash
dscli start -w \
  --worker_address "${WORKER_IP}:31501" \
  --coordinator_address "${COORDINATOR_ADDRESS}" \
  --log_dir "/var/log/yuanrong/worker" \
  --shared_memory_size_mb 40960 \
  --arena_per_tenant 1 \
  --enable_huge_tlb true \
  --enable_fallocate false \
  --ascend_device_ids "0,1,2,3,4,5,6,7" \
  --ascend_transfer_type HccsBufferPool \
  --ascend_hccs_buffer_pool "4:8"
```

The SDK receives the transfer type, buffer pool specification and FabricMem AI CPU setting from the Worker at registration. Do not duplicate them in the client environment. For `ROCE` or `HccsFabricMem`, set `--ascend_transfer_type` on the Worker and omit `--ascend_hccs_buffer_pool`. FabricMem requires `shared_memory_size_mb` to be a positive multiple of the Worker device count times 1024 MiB.

- Make sure the NPU driver, firmware, and CANN toolkit required by Yuanrong Remote H2D are installed and visible to the worker process. In containers, mount the Ascend driver path, `npu-smi`, `hccn_tool`, `/etc/hccn.conf`, `/etc/ascend_install.info`, and the required `/dev/davinci*` devices.
- Verify the NPU environment and, for RoCE, the network links:

```bash
# Check that Hugepagesize is 2048 kB and HugePages_Free - HugePages_Rsvd >= 20480.
grep -E "HugePages_Total|HugePages_Free|HugePages_Rsvd|Hugepagesize" /proc/meminfo

# Optional: check 2 MiB HugeTLB pages on each NUMA node.
for node in /sys/devices/system/node/node*/hugepages/hugepages-2048kB; do
  echo "$node total=$(cat "$node/nr_hugepages") free=$(cat "$node/free_hugepages")"
done

# Check that NPU devices and the driver are visible to the worker environment.
npu-smi info

# Check that the NPU topology is visible.
npu-smi info -t topo

# Check optical module detection on the selected local NPU.
hccn_tool -i <local_npu_id> -optical -g

# Check RoCE physical link status. The expected link status is UP.
for i in {0..7}; do hccn_tool -i $i -link -g; done

# Check the selected NPU IP address and reachability to the remote NPU.
hccn_tool -i <local_npu_id> -ip -g
hccn_tool -i <local_npu_id> -ping -g address <remote_npu_ip>
```

#### Step 5: Run AscendStoreConnector (Yuanrong Backend)

```bash
python3 -m vllm.entrypoints.openai.api_server \
    --model /xxxxx/Qwen2.5-7B-Instruct \
    --port 8100 \
    --trust-remote-code \
    --enforce-eager \
    --no-enable-prefix-caching \
    --tensor-parallel-size 1 \
    --data-parallel-size 1 \
    --max-model-len 10000 \
    --block-size 128 \
    --max-num-batched-tokens 4096 \
    --kv-transfer-config \
    '{
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_load_failure_policy": "recompute",
    "kv_connector_extra_config": {
        "lookup_rpc_port": "1",
        "backend": "yuanrong",
        "use_layerwise": false
    }
}'
```

`lookup_rpc_port` identifies the local IPC endpoint used between the pooling scheduler process and the worker process. DP replicas within one vLLM service use separate IPC endpoints automatically. Independently launched services sharing the same RPC base directory must use different `lookup_rpc_port` values.

**Note:** The backend passes KV keys unchanged to Datasystem. Keys must satisfy the SDK's key restrictions.

The `kv_connector_extra_config` fields used in the script above are documented in [kv-transfer-config Common Parameters](#kv-transfer-config-common-parameters).

Expected output: vLLM starts successfully, OpenAI API service is ready.

### Verification

Refer to the verification operations in Steps 1-5 of Configuration Examples.

### Tuning

#### Yuanrong Worker Parameter Tuning

- Adjust `oc_thread_num` according to available CPU cores and measured request throughput.
- With `--enable_huge_tlb true` and `--shared_memory_size_mb 40960`, verify that `Hugepagesize` is `2048 kB` and `HugePages_Free - HugePages_Rsvd` is at least 20,480 before startup:
  
  ```bash
  grep -E "HugePages_Total|HugePages_Free|HugePages_Rsvd|Hugepagesize" /proc/meminfo
  ```

- Worker `-w` consumes subsequent command-line arguments. All `dscli start` options (e.g., `--timeout`) must be placed before `-w`.

## Reference

### Layerwise Support Matrix {: #layerwise-support-matrix }

Layerwise KV pooling (`use_layerwise=true`) on `AscendStoreConnector` supports the combinations below. Most rejected combinations fail during connector initialization and the error names the conflicting option. In a worker that rejection is raised before the backend client and the transfer threads exist. In the scheduler process only the unsupported-backend rejection precedes the scheduler's store client; the Mooncake TP-mismatch, DCP and PP group checks run after it. Buffer reuse is the exception: its checks run earlier, during KV cache planning, before any connector object exists. Per-model availability is in the [supported models matrix](../support_matrix/supported_models.md).

**Backend**

| Backend | Layerwise data plane | `use_layerwise=true` |
| :--- | :--- | :--- |
| `memcache` | GVA | Supported |
| `mooncake` | block-key | Supported |
| `yuanrong` | None | Rejected at initialization |
| `mooncake_memfabric` | None | Rejected at initialization |

**KV role** (on both supported backends)

| KV role | Layerwise load | Layerwise save |
| :--- | :--- | :--- |
| `kv_producer` | Supported (`enable_lookup` defaults to `true`) | Supported |
| `kv_consumer` | Supported (`enable_lookup` defaults to `false`) | Needs `save_decode_cache=true`, otherwise load-only |
| `kv_both` | Supported | Supported |

**Attention backend**

| Attention backend | Layerwise |
| :--- | :--- |
| `mla_v1`, including its context-parallel variants | Supported |
| `sfa_v1` | Supported |
| DSA (`dsa_v1`, `dsa_v41`, `dsa_v41_flashmla`) | Supported |
| GDN / QSA / KDA hybrid-model hooks | Supported for the models in [Layerwise and Sparse KV Cache Offloading](layerwise_and_sparse_kv_cache_offloading.md) |
| `attention_v1`, `attention_int8_gqa` (plain GQA/MHA) | Supported |

Plain GQA and MHA backends carry no save or load hook calls of their own; their per-layer hooks come from vLLM's `unified_attention_with_output` wrapper. Every other backend in this table calls `wait_for_kv_layer_from_connector` and `maybe_save_kv_layer_to_connector` directly: MLA in `attention/mla_v1.py`, SFA in `attention/sfa_v1.py`, DSA in `attention/dsa_v1.py`, `attention/dsa_v41.py` and `attention/dsa_v41_flashmla.py`, GDN in `attention/gdn.py`, KDA in `ops/kimi_kda.py` and `models/glm5next/kda.py`, and QSA in `models/qwen4_exp/qsa.py`. The MLA path does not go through vLLM's decorated `unified_mla_attention_with_output`; vllm-ascend routes it through its own `mla_forward` op, so the hooks fire once per layer, not twice.

End-to-end coverage for the rows that need a full checkpoint lives in the four-card suite: `tests/e2e/pull_request/four_card/test_deepseek_v4.py` exercises DSA with `use_layerwise` on the Mooncake plane, and `tests/e2e/pull_request/four_card/test_glm5_3_flash.py` exercises the KDA family with `use_layerwise` on Memcache.

**Cache layout**

| Cache layout | Layerwise |
| :--- | :--- |
| Single KV cache group | Supported |
| Hybrid / multiple cache groups | Supported |
| MTP draft caches | Supported |
| Sparse / non-`AttentionSpec` caches | Supported where the model reuse policy allows them |
| Buffer reuse (`layerwise_num_shared_buffers`) | Supported on `kv_producer` with a registered model reuse policy |

- Mooncake block-key hybrid layouts follow [Mooncake Layerwise Hybrid Attention](mooncake_hybrid_attention.md). Memcache/GVA shares buffers per the model reuse policy.
- MTP draft caches are dedicated resident layers and never share a buffer.
- SFA indexer caches are a reusable sparse spec. Other specs keep native buffers. HiSparse needs `use_layerwise=false`.
- Buffer reuse on any other role trips an `assert` in the cache planner, so `python -O` drops that check. The shared-pool refusal is a `ValueError` and fires whenever `store_tp_size` is set and `layerwise_num_shared_buffers` or `layerwise_prefetch_layers` is present at all, `0` included.
- The reuse-policy lookup runs after that role check, so a non-producer role is refused even for a model with no policy. On `kv_producer` without a registered policy the layout is skipped instead: Mooncake block-key then falls back to a prefetch default of `1`, while Memcache/GVA keeps deriving its default from `layerwise_num_shared_buffers`.
- On the shared pool, `use_layerwise` takes effect only together with `enforce_eager`. Full graph replay does not run the Python layer callbacks, so without eager mode the pool falls back to step-boundary I/O and logs nothing.

**Parallelism**

| Parallel configuration | Layerwise |
| :--- | :--- |
| Matching TP between pool peers | Supported |
| TP mismatch between Prefill and Decode | Rejected for head-sharded KV caches |
| PCP or DCP alone, with matching sizes across P/D | Supported |
| PCP and DCP enabled together | Rejected unless the model is MLA and DCP spans PCP or PCP x TP; an accepted geometry then pools nothing |
| PCP / DCP mismatch across P/D | Rejected at initialization |
| PP, including uneven layer partitions | Supported |
| KVPP | Experimental, see [KVPP](kvpp.md) |

- The TP check fires when the declared peer TP differs from the local TP and the model's KV heads divide evenly across the larger of the two. Models with `use_mla=true`, which covers MLA, SFA and DSA, are not head-sharded, so a differing `prefill_tp_size` or `decode_tp_size` is accepted and changes nothing. Hybrid models are exempt from the scheduler's Mooncake check, but not from the worker's, which refuses a TP mismatch on either data plane.
- Under DCP, Mooncake block-key also validates cache-group shapes and rejects sliding-window and align-state groups.
- Stacking PCP and DCP has its own validation and its own key namespace on the block-key plane. It is rejected unless
  the model sets `use_mla=true` and `decode_context_parallel_size` equals either `prefill_context_parallel_size` or
  `prefill_context_parallel_size` x `tensor_parallel_size`; both errors name the sizes. A geometry that clears those two
  checks is not rejected, and it also does not pool: the layerwise run credits no external prefix cache hits while the
  same geometry with `use_layerwise=false` credits them, with nothing raised and nothing logged. The stacked namespace
  hashes the model config, and that hash is not stable across processes, so the scheduler and the workers derive
  different namespaces and the all-present hit check matches nothing. DeepSeek V4.1 escapes this because it pins a
  stable hash on the model object; no other model does. Each of PCP and DCP on its own transfers normally. Prefer
  `use_layerwise=false` if you need both until that pin is generic.
- Under PP, Mooncake block-key also rejects a cache group with no layers and no recorded owner stage. Memcache GVA does no PP group validation.
- KVPP covers non-hybrid MLA/SFA models with `load_async=false`. Mooncake layerwise DCP cannot be combined with `enable_kvpp`.

### kv-transfer-config Common Parameters {: #kv-transfer-config-common-parameters }

| `Parameter` | Type | Default | Required | Value Range | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `kv_load_failure_policy` | str | fail | No | recompute / fail | Behavior when KV loading fails: `recompute` rolls back and recomputes (does not yet support hybrid attention models like DeepSeek-V4, Qwen 3.5), `fail` terminates the request. When using MultiConnector, configure on the top-level `kv-transfer-config`. |
| `lookup_rpc_port` | str | No default | Yes | Distinct service identifier (e.g., "0", "1") | Local IPC identifier between pooling scheduler and worker processes. DP replicas within a service are isolated automatically; independently launched services sharing the RPC base directory need unique values. The legacy name `mooncake_rpc_port` is deprecated; use `lookup_rpc_port`. |
| `load_async` | bool | false | No | true / false | Whether to enable asynchronous loading. |
| `backend` | str | mooncake | No | mooncake / memcache / yuanrong / mooncake_memfabric | KV Pool storage backend. |
| `save_decode_cache` | bool | false | No | true / false | Save complete Decode KV blocks on a consumer. Prefill writes are skipped until Decode saving starts, when missing Prefill ancestors can be filled. Supports blockwise and layerwise transfer. |
| `enable_lookup` | bool | true on `kv_producer` and `kv_both`; false on `kv_consumer` | No | true / false | Whether this node queries KV Pool for reusable KV. |
| `use_layerwise` | bool | false | No | true / false | Layer-by-layer KV save/load. Decode saving needs `save_decode_cache=true`. See the [layerwise support matrix](#layerwise-support-matrix). |
| `layerwise_prefetch_layers` | int | `min(stage layer count, 8)` on Memcache/GVA, `1` on Mooncake block-key. `min(layerwise_num_shared_buffers, 8)` whenever that option is set, on either plane with a reuse layout and on Memcache/GVA even without one | No | Positive integer, or a string of ASCII digits naming a positive integer | How many layers ahead layerwise loading submits KV fetches. Load merging is bounded by this value, so `kv_pool_get_merge_layers` does nothing while it is `1`. |
| `discard_partial_chunks` | bool | true | No | true / false | Whether trailing tokens shorter than the cache granularity are dropped from pool writes. Applies in both normal and layerwise modes. |
| `use_scheduler_lookup`{: #use-scheduler-lookup } | bool | false | No | true / false | Scheduler-side KV lookup reduces worker preparation before the forward pass. Requires `backend=memcache`, `use_layerwise=true`, the `mp` executor, and synchronized clocks across hosts. |
| `prefill_pp_size` | int | 1 | Required when Prefill PP + consumer writes | Positive integer | Prefill PP size. |
| `prefill_pp_layer_partition` | str | No default | No | Comma-separated layer numbers, e.g., "30,31" | Prefill PP layer partition. If not configured, layers are evenly divided by `prefill_pp_size`. |
| `qos_priority` | int | 4 | No | [0, 7] (integer, larger = higher priority) | KV Pool transfer QoS priority. |

`AscendStoreConnector` does not read `bidirectional_kv_xfer`. To look up and store KV blocks in the same pool, set `kv_role` to `"kv_both"` in `--kv-transfer-config`. To save complete Decode blocks on a `kv_consumer`, set `"save_decode_cache": true` in `kv_connector_extra_config`. This writes blocks to the pool, not directly back to the Prefill node.

Existing configurations must replace `consumer_is_to_load` with `enable_lookup` and `consumer_is_to_put` with `save_decode_cache`. The latter saves complete Decode KV blocks and fills missing Prefill ancestors when Decode saving starts; it does not save transferred Prefill KV during Prefill. The old options raise an error at startup.

**NOTE:** When using `AscendStoreConnector` together with `MooncakeConnector` (V1) or `MooncakeConnectorV2`, the current TCP port allocations may still overlap ports reserved by other workers or components. This includes V1 worker handshake ports and V2 scheduler control ports. Distinct DP indices do not guarantee disjoint TCP port ranges; check these allocations against worker and component port reservations before deployment. `lookup_rpc_port` only identifies the local IPC endpoint and does not resolve these TCP port conflicts.

### ASCEND_GLOBAL_RESOURCE_CONFIG

`ASCEND_GLOBAL_RESOURCE_CONFIG` is a JSON string passed to HIXL. Common fields are:

| Field | Type | Default | Required | Value Range | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `comm_resource_config.protocol_desc` | Array of strings | No default | No | e.g., `["hccs:device"]`, `["roce:device"]`, `["uboe:device"]` | Protocol descriptor for the top-level Mooncake transfer engine. In PD disaggregation, this controls the `MooncakeConnectorV1` PD transfer path. |
| `store.comm_resource_config.protocol_desc` | Array of strings | No default | No | e.g., `["roce:device"]` | Protocol descriptor for Mooncake Store traffic used by `AscendStoreConnector`. On A3, this can be set to `["roce:device"]` while PD transfer uses HCCS. |
| `roce_config.hixl_backend` | bool | Unspecified | For automatic host RoCE endpoint generation | `true` | Enable the HIXL backend for `roce:host` on CANN 9.3.0 or later. See the [Mooncake deployment guide](https://gitcode.com/cann/hixl/wiki/Mooncake%E4%BD%BF%E7%94%A8%E6%8C%87%E5%8D%97.md) for manual endpoint configuration. |
| `comm_resource_config.listen_port` | int | 16666 | No | Port number | One-sided communication listen port. Use a different port for standalone `mooncake_client` processes to avoid conflicts with embedded clients. |
| `fabric_memory.max_capacity` | int | No default | Only when fabric mem budget is insufficient | Integer (GB per process) | Fabric memory quota. |

### HDK and CANN Version Compatibility Reference {: #hdk-and-cann-version-compatibility-reference }

| Hardware Series | HDK Requirement | CANN Requirement | Other Dependencies |
| :--- | :--- | :--- | :--- |
| 950PR&950DT Products | >= 25.6 (with Mooncake >= v0.3.11) | >= 9.1.0 | Requires UBoE/UB device and config mounts |
| 800I/800T A3 | >= 26.0 or >= 25.5 (with Mooncake >= v0.3.11) | >= 9.1.0 | LingQu Computing Network >= 1.5 (required for both Mooncake FabricMem and Memcache `device_sdma`); recommended `ASCEND_ENABLE_USE_FABRIC_MEM=1` |
| 800I/800T A2 | >= 25.5 recommended | >= 9.1.0 | `HCCL_INTRA_ROCE_ENABLE=1` direct transfer |

### QoS Configuration

Both the Mooncake and Memcache backends support configuring the transfer QoS. The valid range is **0-7 (integers only)**. Higher values mean higher priority. If you omit `qos_priority`, the worker uses the backend environment setting if present and defaults to **4** otherwise. Values **5-7** emit a warning to verify that the transfer backend and switch are configured for that priority. Invalid values (non-integer or out of range) cause startup to fail with a validation error.

To set the priority explicitly, specify `qos_priority` in `kv_connector_extra_config`. The following example sets the default priority of 4:

```json
{
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "qos_priority": 4,
        "lookup_rpc_port": "1",
        "backend": "mooncake",
        "use_layerwise": false
    }
}
```

| Parameter | Type | Default | Required | Value Range | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `qos_priority` | int | 4 | No | [0, 7] (integer, larger = higher priority) | Supported by both Mooncake and Memcache backends. Invalid values (non-integer, out of range) cause fast startup failure. |

An explicit `qos_priority` overrides a different backend value and logs a warning. The worker applies the priority as follows:

- **Mooncake** uses the literal key `comm_resource_config.qos` inside the `store` object of `ASCEND_GLOBAL_RESOURCE_CONFIG`. The worker creates the object if needed and preserves the top-level P/D priority and other settings.
- **Memcache** uses `MF_DEVICE_UB_QOS`.

## FAQ

For fault isolation, log sources, error codes, and performance checks across Memcache and Mooncake stacks, see [KV Cache Pool Troubleshooting](../../developer_guide/performance_and_debug/kv_cache_pool_troubleshooting.md).

For common environment, installation, and general parameter issues, see the [Public FAQ](../../faqs.md). This chapter only covers issues specific to this feature.

Public FAQ references:

- [Mooncake Store Deployment Guide](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/deployment/mooncake-store-deployment-guide.md)
- [SSD Offload](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/deployment/ssd/ssd-offload.md)
- [HIXL Common Issue Localization Guide](https://gitcode.com/cann/hixl/wiki/HIXL%E5%B8%B8%E8%A7%81%E9%97%AE%E9%A2%98%E5%AE%9A%E4%BD%8D%E6%89%8B%E5%86%8C.md)
- [Memcache FAQ](https://gitcode.com/Ascend/memcache/wiki/FAQ.md)

### Issue 1: failed to put/get key

**Problem Description:** vLLM reports failed `put` or `get` operations.

**Root Cause Analysis:** First determine whether the error is reported by Mooncake itself:

- `put` failure: Mooncake log shows `NO_AVAILABLE_HANDLE` or `BatchPut failed ... due to insufficient space`. This usually means the remaining space after eviction is not enough for one `BatchPut` request.
- `get` failure: Mooncake log shows `lease_expired_before_data_transfer_completed key=...` or returns `LEASE_EXPIRED`. The KV object lease expired before data transfer completed.

**Resolution Steps:**

1. Identify the error source. If Mooncake-reported `put` failure, ensure eviction policy remaining space (e.g., `--eviction_ratio`) can hold one batch put, or increase capacity, increase eviction headroom, or reduce batch size.
2. If `get` failure, increase `mooncake_master` `--default_kv_lease_ttl` and keep it larger than `ASCEND_CONNECT_TIMEOUT` and `ASCEND_TRANSFER_TIMEOUT`.
3. If not Mooncake-reported, it is likely an HIXL (ascend_direct) transfer-layer issue. Collect plog files under `/root/ascend/log/debug/plog` for investigation.

### Issue 2: SEGMENT_NOT_FOUND (SSD Offload)

**Problem Description:** Client logs show `OffloadObjectHeartbeat failed, error code is SEGMENT_NOT_FOUND`. The rank's SSD Offload stops until the segment is registered again.

**Root Cause Analysis:** Master has unmounted the rank's `LOCAL_DISK` segment (typically after `client_expired` when Ping stops refreshing TTL). Common trigger when `enable_cpu_binding=true`: Mooncake starts Ping during init, then vLLM-Ascend `bind_cpus()` runs `migratepages`/IRQ binding; the Ping thread is not pinned and misses beats under default `client_ttl=10`.

**Resolution Steps:**

1. Temporary: raise Master TTL, e.g., `mooncake_master ... --client_ttl=120`. Tune to your init/warmup window (60-120 is often enough).
2. Recovery: upgrade Mooncake to > v0.3.11 (main branch) which can remount `LOCAL_DISK` and rescan metadata.
3. Root fix: pin the storage Ping thread to a release/isolated CPU (Mooncake-side change).
4. When debugging restarts, restart Master together with vLLM to avoid stale `segment_already_exists` state.

### Issue 3: Fabric Memory Misalignment Causing Allocation Failure

**Problem Description:** `adxl MallocMem` / `aclrtMapMem` reports `Invalid_Argument`. With SSD offload enabled, `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` allocation failure may cause `FileStorage init` segfault and abort vLLM startup.

**Root Cause Analysis:** On A3 with `ASCEND_ENABLE_USE_FABRIC_MEM=1`, each fabric mem allocation must be an integer multiple of 1GB. Mooncake does not round sizes up, and the default 1.25GB is not aligned.

**Resolution Steps:** For buffer alignment and fabric memory quota configuration, see "Tuning - Mooncake SSD Offload Parameter Tuning".

### Issue 4: MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES Too Small (BUFFER_OVERFLOW)

**Problem Description:** SSD reads fail with `BUFFER_OVERFLOW` (`error_code=-10`) during `FileStorage::AllocateBatch`, and vLLM may fail when `kv_load_failure_policy=fail`.

**Root Cause Analysis:** With `enable_ssd_offload=true`, Mooncake allocates a separate per-rank SSD read/write buffer. This buffer is independent of `global_segment_size` in `mooncake.json` — increasing the segment does not fix `BUFFER_OVERFLOW`.

**Resolution Steps:** For how to increase the buffer and how to verify after tuning, see "Tuning - Mooncake SSD Offload Parameter Tuning".

### Issue 5: Memcache Related Issues

Pre-operation checks (memory inspection, A3 available memory scanning, 950PR&950DT Products signature verification disabling and container mounts, SSD disk status checks) are described in "Step 1: Prerequisite Checks" of [Scenario 2: Memcache Backend](#scenario-2-memcache-backend). For Memcache troubleshooting, refer to the [Memcache FAQ](https://gitcode.com/Ascend/memcache/wiki/FAQ.md).

### Issue 6: DSv4 Deployment Notes

Note the following when enabling KV Pool for DSv4. Other historical known issues have been fixed (see [vllm-ascend issue #9975](https://github.com/vllm-project/vllm-ascend/issues/9975) for details):

- You must add `--no-disable-hybrid-kv-cache-manager` at startup; otherwise the service runs into an OOM problem during startup.
- DSv4 stores the states of all compression ratio families in full, and fully storing a sequence of 1M tokens takes about 300GB of space. This is expected and is the same behavior as upstream vLLM; further optimization depends on the vLLM community.

### Issue 7: AscendStore KV Pool Known Issues (v0.23.0)

For the v0.23.0 AscendStore KV Pool known issues, see [vllm-ascend issue #12390](https://github.com/vllm-project/vllm-ascend/issues/12390).

### Issue 8: Lazy Init for KV Pool with Fabric Memory and Specific Models

On HDK versions earlier than 26.1, when fabric memory is enabled (`ASCEND_ENABLE_USE_FABRIC_MEM=1`) and running one of the affected model families below, the vLLM service hangs during startup with the KV Pool enabled. Lazy store initialization defers the store setup so the service starts normally.

When lazy init is enabled, the store is not created during backend construction. Instead, it is set up on the first `put()` call and guarded by a lock, so later `put()` calls reuse the same store. Before the first `put()`, `exists()` treats keys as missing so the first store request can reach `put()`; pool lookups that happen before initialization therefore report a miss and the affected requests fall back to recompute once — a safe degradation, not an error.

Lazy initialization is requested automatically — no configuration is needed — for the following model families when the Mooncake/Memcache backend runs under fabric memory:

| Model family | When lazy init is requested |
| :--- | :--- |
| DeepSeek-V4 compressed models (checkpoint carries `compress_ratios`) | `ASCEND_ENABLE_USE_FABRIC_MEM=1` (fabric memory enabled) |
| GLM-5.x sparse-indexer (SFA) models with an int8 or fp8 KV cache | `ASCEND_ENABLE_USE_FABRIC_MEM=1` + packed C8 KV cache path active. On v0.26-based releases this path is enabled by `c8_enable_reshape_optim`; on newer releases it is the native default for int8/fp8 KV cache dtype and the switch no longer exists. |

All other models — dense models, and sparse-indexer models with other KV cache dtypes — keep the previous eager store setup unchanged.

### Issue 9: "No device metadata submission is in flight" with Layerwise KV Pool and FULL_DECODE_ONLY Graph Mode

**Problem Description:** In the PD-Mixed scenario with a layerwise-enabled KV pool (`use_layerwise`) and `cudagraph_mode=FULL_DECODE_ONLY`, the service fails during startup. The connector first overrides the graph mode — this override is expected, because layerwise async transfers cannot be captured as full graphs — and the subsequent PIECEWISE graph capture aborts on all ranks (observed with DeepSeek-V4.1):

```output
WARNING: KV connector AscendStoreConnector requires PIECEWISE CUDA graph mode due to layerwise async operations that cannot be captured in CUDA graphs. Overriding cudagraph_mode from FULL_DECODE_ONLY to PIECEWISE.
Capturing CUDA graphs (PIECEWISE):   0%|          | 0/44 [00:57<?, ?it/s]
RuntimeError: No device metadata submission is in flight
```

**Root Cause Analysis:** After the override, graph capture runs through the default torch.compile PIECEWISE path with breakable CUDA graphs disabled. On this path, the device-metadata event waits required by the DeepSeek-V4.1 attention layers execute inside the capture pass, where the preceding warmup has already retired the in-flight submission; `wait_for_device_metadata` therefore finds no submission in flight and raises. The breakable CUDA graph path executes these waits on eager steps outside the captured graph and is the supported configuration for this scenario combination (fixed by [vllm-ascend PR #24914](https://github.com/vllm-project/vllm-ascend/pull/24914)).

**Resolution Steps:**

1. Enable breakable CUDA graphs before starting every vLLM instance of the deployment (add it to the launch or test scripts of the mixed instance):

    ```shell
    export VLLM_USE_BREAKABLE_CUDAGRAPH=1
    ```

    For how this environment variable and the `CompilationConfig.use_breakable_cudagraph` field are resolved at startup, see the upstream [CompilationConfig.use_breakable_cudagraph](https://docs.vllm.ai/en/v0.34.0/api/vllm/config/compilation/#vllm.config.compilation.CompilationConfig.use_breakable_cudagraph) documentation.

2. Verify after restart: PIECEWISE graph capture reaches 100%, and the service becomes ready without the `RuntimeError` above.

### Issue 10: Why does the KV pool miss part of a shared prefix with DCP?

If a shared prefix ends inside a Decode Context Parallelism (DCP) block, the KV pool may reuse only the preceding full blocks. Layerwise transfers do not yet support fine-grained prefix cache hits within the final DCP block, so vLLM may recompute the matching tokens in that block.

For DCP deployments, we recommend setting `"use_layerwise": false` in `kv_connector_extra_config` and enabling local prefix caching with `--enable-prefix-caching`. See [RFC #27253](https://github.com/vllm-project/vllm-ascend/issues/27253) for progress on fine-grained matching.
