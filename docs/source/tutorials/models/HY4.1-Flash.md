# Hy4.1-Flash

## 1 Introduction

The disaggregated deployment in this guide targets 950DT products. For single-node eager serving on Atlas A3, see [Section 11](#11-single-node-serving-on-atlas-a3).

Hy4.1-Flash is a Mixture-of-Experts model with sliding-window attention, IndexPool sparse attention, iHC, and Engram conditional memory. The checkpoint has 42 language-model layers and an embedded five-layer Fuse012 DFly draft with anchor-based sampling and logit correction for speculative decoding.

This document covers environment and model preparation, PD disaggregation, functional verification, accuracy and performance evaluation, and performance tuning on 950DT products.

## 2 Supported Features

Refer to the [Supported Models](../../user_guide/support_matrix/supported_models.md) page for the support matrix and the [Feature Guide](../../user_guide/feature_guide/index.md) for feature configuration.

The deployment configuration targets 950DT products. The examples in Section 5 use W4A4 weights with BF16 Engram for Prefill, W4A8 weights with group-size-16 INT8 Engram for Decode, BF16 computation, FP8 KV cache, Model Runner V2, and expert parallelism (EP).

DFly 5 uses the checkpoint's embedded five-layer Fuse012 draft model with anchor-based sampling and logit correction to propose up to five tokens per decode step. Set `--speculative-config '{"method":"dfly","num_speculative_tokens":5}'` on the Decode service. The Prefill service does not run DFly.

The following table summarizes the deployment configuration. In the 4P8D configuration, MindIE Motor routes requests to four Prefill ranks and eight Decode ranks across two hosts.

| Feature | 4P8D Prefill | 4P8D Decode |
| --- | --- | --- |
| Parallelism  | TP1, DP4, EP | TP1, DP8, EP |
| Execution  | Eager | `FULL_DECODE_ONLY` |
| Speculative decoding  | Disabled | DFly 5 |
| Prefix caching | Enabled | Enabled |
| Hybrid KV cache management  | Enabled | Enabled |
| Async scheduling  | Runtime default | Runtime default |
| Engram tables  | CPU offload, shared across Prefill ranks | CPU offload, shared across Decode ranks |
| KV transfer | MultiConnector (MooncakeConnectorV2 + AscendStoreConnector) | MultiConnector (MooncakeConnectorV2 + AscendStoreConnector) |

## 3 Prerequisites

### 3.1 Model Weight

Prepare the role-specific Ascend-quantized Hy4.1-Flash checkpoints, including their tokenizers, model configurations, Engram tables and embedded five-layer Fuse012 DFly weights.

| Weight Version | Deployment | Download Links |
| --- | --- | --- |
| Hy4.1-Flash W4A4, BF16 Engram | Prefill (DP4) | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Hy4.1-flash-w4a4c8-mxfp4 ) |
| Hy4.1-Flash W4A8, INT8 Engram (group size 16) | Decode (DP8) | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Hy4.1-flash-w4a8c8-mxfp) |

Both checkpoints use the same 42-layer language-model architecture. Use `--quantization ascend`, BF16 computation, FP8 KV cache and FP8 indexer cache on both roles. The Decode checkpoint supplies the DFly draft weights.

### 3.2 Verify Multi-node Communication

Prepare the NPU interconnect by following [Verify inter-node connectivity](../features/pd_disaggregation_mooncake_multi_node.md#2-network-preparation-and-verification).

For PD disaggregation, use HIXL 9.1.0 or later so that UB endpoints are discovered automatically. Set `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'` in both role scripts; automatic discovery is supported. If using explicit UB endpoint files, configure `ascend_local_comm_res_path` in each role's connector configuration.

## 4 Installation

### 4.1 Docker Image Installation

The following container configuration applies to 950DT products.

Choose a Hy4.1-Flash runtime image for your container environment. Check the [vLLM Ascend image tags](https://quay.io/repository/ascend/vllm-ascend?tab=tags) for availability.

| Image Variant | Image |
| --- | --- |
| Ubuntu | [quay.io/ascend/vllm-ascend:hy4.1-flash-a5](https://quay.io/repository/ascend/vllm-ascend?tab=tags&tag=hy4.1-flash-a5) |

On each host, set `MODEL_DIR` to the local checkpoint directory for that role. Both containers mount their own weights at `/models/Hy4.1-Flash`. Set `ROLE=prefill` on host P and `ROLE=decode` on host D.

=== "950DT products"

    ```bash
    export IMAGE="<HY41_RUNTIME_IMAGE>"  # Replace with the compatible image for your container environment.
    export ROLE=prefill  # Use decode on host D.
    export CONTAINER_NAME="hy41_${ROLE}"
    export MODEL_DIR="<HY41_FLASH_PATH>"
    export MODEL_MOUNT="/models/Hy4.1-Flash"
    export WORK_DIR="<DEPLOYMENT_DIRECTORY>"
    mkdir -p "$WORK_DIR"

    docker run \
        -it \
        --name "$CONTAINER_NAME" \
        --network host \
        --ipc host \
        --shm-size=100g \
        --device /dev/davinci_manager \
        --device /dev/hisi_hdc \
        --device /dev/ummu \
        --device /dev/uburma \
        --device /dev/davinci0 \
        --device /dev/davinci1 \
        --device /dev/davinci2 \
        --device /dev/davinci3 \
        --device /dev/davinci4 \
        --device /dev/davinci5 \
        --device /dev/davinci6 \
        --device /dev/davinci7 \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
        -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
        -v /usr/local/sbin:/usr/local/sbin:ro \
        -v /etc/hccn.conf:/etc/hccn.conf:ro \
        -v /usr/local/dcmi:/usr/local/dcmi:ro \
        -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
        -v /etc/hixlep:/etc/hixlep:ro \
        -v "$MODEL_DIR":"$MODEL_MOUNT":ro \
        -v "$WORK_DIR":/workspace \
        -w /workspace \
        "$IMAGE" \
        bash
    ```

Run the serving commands in Section 5 inside the container. For the remaining environment requirements, refer to [Installation](../../getting_started/installation.md).

## 5 Online Service Deployment

For standard arguments, see [Serving Arguments](https://docs.vllm.ai/en/latest/cli/serve/#arguments). For Ascend options, see [Additional Configuration](../../user_guide/configuration/additional_config.md) and [Environment Variables](../../user_guide/configuration/env_vars.md).

### 5.1 Prefill-Decode Disaggregation with KV Cache Pool (4P8D)

Select the hardware tab and follow the steps in order. Run the commands inside the containers prepared in Section 4.1. Both roles accept text and up to one image per request. Video input is disabled. Use checkpoints that include the vision encoder and processor configuration.

=== "950DT products"

    #### Topology and Prerequisites

    Use two 950DT hosts: host P runs four Prefill ranks and the MemCache services; host D runs eight Decode ranks and the coordinator. Both roles use TP1 and EP. Prefill runs eagerly; Decode uses `FULL_DECODE_ONLY` graphs and five-token Fuse012 DFly.

    | Role | Host / NPUs | TP / DP | API Ports | DP RPC Port | KV Port |
    | --- | --- | --- | --- | ---: | ---: |
    | Prefill | P / 0–3 | 1 / 4 | 19100–19103 | 25644 | 32000–32003 |
    | Decode | D / 0–7 | 1 / 8 | 19200–19207 | 25645 | 32100–32107 |
    | Coordinator | D | — | 18085 | — | — |

    On both hosts, use the container and role-specific checkpoint mount from [Section 4.1](#41-docker-image-installation). The runtime must include vLLM Ascend, `memcache_hybrid`, MemFabric, and device URMA support. Set `PREFILL_HOST_IP` and `DECODE_HOST_IP` to reachable data-network addresses in each terminal. Allow the ports above, MemCache ports `50381`–`50383`, and the MemFabric configuration store range `42000`–`43000` between hosts.

    #### Prepare MemCache

    Host P runs the MemCache metadata service and a 32 GiB DRAM provider. Prefill looks up and saves KV blocks layer by layer. Decode receives KV directly from Prefill through MooncakeConnectorV2 over MemFabric. Decode-side pool lookup and write-back are disabled.

    On host P, save these files in the launcher directory. Replace `<PREFILL_HOST_IP>` with the data IP of host P.

    The KV port ranges above include the handshake port for each DP rank. Keep the base ports in the launch scripts. For this DRAM-only pool, the eviction thresholds use the MemCache defaults of 90% and 80%.

    **`mmc-meta.conf`**

    ```ini
    ock.mmc.meta_service_url = tcp://<PREFILL_HOST_IP>:50381
    ock.mmc.meta_service.config_store_url = tcp://<PREFILL_HOST_IP>:50382
    ock.mmc.meta_service.metrics_url = http://<PREFILL_HOST_IP>:50383
    ock.mmc.log_level = info
    ock.mmc.log_output_target = screen
    ock.mmc.evict_threshold_high = 90
    ock.mmc.evict_threshold_low = 80
    ```

    Use `device_urma` for device-side UB on 950DT. For a UBoE parameter network, keep `device_urma` and set `MF_DEVICE_URMA_ENABLE_UBOE=1` as shown in the launch scripts below. Use the same protocol for the provider and all workers.

    **`mmc-provider.conf`**

    ```ini
    ock.mmc.meta_service_url = tcp://<PREFILL_HOST_IP>:50381
    ock.mmc.local_service.config_store_url = tcp://<PREFILL_HOST_IP>:50382
    ock.mmc.log_level = info
    ock.mmc.log_output_target = screen
    ock.mmc.local_service.protocol = device_urma
    ock.mmc.local_service.world_size = 64
    ock.mmc.local_service.max.dram.size = 512GB
    ock.mmc.local_service.hbm.size = 0GB
    ock.mmc.local_service.dram.size = 32GB
    ock.mmc.local_service.storage.enabled = false
    ```

    For `mmc-worker.conf`, copy `mmc-provider.conf` and change `ock.mmc.local_service.dram.size` to `0GB`. Place this worker file in the launcher directory on both hosts. Only the provider allocates pool capacity.

    **`provider.py`**

    ```python
    import signal

    from memcache_hybrid import DistributedObjectStore


    store = DistributedObjectStore()
    result = store.init(0)
    if result != 0:
        raise RuntimeError(f"MemCache LocalService init failed: {result}")
    print("MemCache LocalService READY", flush=True)
    while True:
        signal.pause()
    ```

    Start the metadata service first, then the provider in a separate terminal on host P. Keep both running.

    ```bash
    MMC_META_CONFIG_PATH="$PWD/mmc-meta.conf" python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'
    ```

    ```bash
    export ASCEND_RT_VISIBLE_DEVICES=0
    export ASCEND_ENABLE_USE_FABRIC_MEM=1 ACL_OP_INIT_MODE=2
    export MF_CONFIG_STORE_PORT_START=42000 MF_CONFIG_STORE_PORT_END=43000
    export MF_DEVICE_URMA_ENABLE_UBOE=1
    MMC_LOCAL_CONFIG_PATH="$PWD/mmc-provider.conf" python3 -u provider.py
    ```

    Wait for `MemCache LocalService READY` before starting the model workers.

    #### Prepare the Scripts

    Use [`launch_online_dp.py`](https://github.com/vllm-project/vllm-ascend/blob/main/examples/external_online_dp/launch_online_dp.py) from `examples/external_online_dp`. Work from that directory, or copy the launcher into the same working directory on both hosts. Save `mmc-worker.conf` and the following scripts beside it.

    **1. Common environment — both hosts**

    Save `env.sh` on both hosts. Each role script sets the local IP and visible devices before sourcing it. On multi-NIC hosts, set `HCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` to the local data interface.

    ```bash
    export MMC_LOCAL_CONFIG_PATH="$PWD/mmc-worker.conf"
    export ASCEND_ENABLE_USE_FABRIC_MEM=1
    export MF_CONFIG_STORE_PORT_START=42000 MF_CONFIG_STORE_PORT_END=43000
    export MF_DEVICE_URMA_ENABLE_UBOE=1
    export HCCL_IF_IP="$VLLM_HOST_IP"
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=180
    export HCCL_OP_EXPANSION_MODE=CCU_MS HCCL_USE_NET_LAYER=0
    export ACL_OP_INIT_MODE=2
    export VLLM_USE_FASTOKENS=1
    export PYTHONHASHSEED=0
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    ```

    **2. Prefill template — host P**

    Save `run_prefill.sh` on host P:

    ```bash
    #!/usr/bin/env bash
    set -euo pipefail

    MODEL_PATH="/models/Hy4.1-Flash"
    export VLLM_HOST_IP="${PREFILL_HOST_IP}"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
    export HCCL_IF_BASE_PORT=$((48600 + 100 * $4))
    source ./env.sh

    exec vllm serve "$MODEL_PATH" \
        --host "$VLLM_HOST_IP" \
        --port "$2" \
        --tensor-parallel-size "$7" \
        --prefill-context-parallel-size "$8" \
        --pipeline-parallel-size "$9" \
        --data-parallel-size "$3" \
        --data-parallel-size-local 1 \
        --data-parallel-external-lb \
        --data-parallel-rank "$4" \
        --data-parallel-address "$5" \
        --data-parallel-rpc-port "$6" \
        --api-server-count 1 \
        --device-ids "$1" \
        --served-model-name hy4.1-flash \
        --tool-call-parser hy_v4 \
        --reasoning-parser hy_v4 \
        --enable-auto-tool-choice \
        --engram-config '{
            "cpu_offload": true,
            "dp_shared_memory": true
        }' \
        --max-num-seqs 128 \
        --max-model-len 1048576 \
        --max-num-batched-tokens 4096 \
        --enable-expert-parallel \
        --trust-remote-code \
        --limit-mm-per-prompt '{"image":1,"video":0}' \
        --quantization ascend \
        --dtype bfloat16 \
        --kv-cache-dtype fp8 \
        --attention_config.indexer_kv_dtype fp8 \
        --gpu-memory-utilization 0.85 \
        --enable-prefix-caching \
        --no-disable-hybrid-kv-cache-manager \
        --enforce-eager \
        --compilation-config '{"mode":0,"cudagraph_mode":"NONE"}' \
        --seed 1024 \
        --kv-transfer-config '{
          "kv_connector": "MultiConnector",
          "kv_role": "kv_producer",
          "engine_id": "hy41-prefill",
          "kv_load_failure_policy": "fail",
          "kv_connector_extra_config": {
            "connectors": [
              {
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_producer",
                "kv_port": 32000,
                "kv_connector_extra_config": {
                  "prefill": {"tp_size": 1, "dp_size": 4, "pp_size": 1, "pcp_size": 1, "dcp_size": 1},
                  "decode": {"tp_size": 1, "dp_size": 8, "pcp_size": 1, "dcp_size": 1},
                  "transfer_backend": "memfabric",
                  "memfabric_transfer_protocol": "device_urma"
                },
                "kv_buffer_device": "npu"
              },
              {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_producer",
                "kv_connector_extra_config": {
                  "backend": "memcache",
                  "use_layerwise": true,
                  "enable_lookup": true,
                  "save_decode_cache": false
                }
              }
            ]
          }
        }' \
        --additional-config '{
            "enable_mlapo": false,
            "enable_fused_mc2": 0,
            "multistream_overlap_shared_expert": true,
            "enable_flashcomm1": false,
            "ascend_compilation_config": {"enable_npugraph_ex": false},
            "enable_shared_expert_dp": true
        }'
    ```

    **3. Decode template — host D**

    Save `run_decode.sh` on host D:

    ```bash
    #!/usr/bin/env bash
    set -euo pipefail

    MODEL_PATH="/models/Hy4.1-Flash"
    export VLLM_HOST_IP="${DECODE_HOST_IP}"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export HCCL_IF_BASE_PORT=$((47600 + 100 * $4))
    source ./env.sh

    exec vllm serve "$MODEL_PATH" \
        --host "$VLLM_HOST_IP" \
        --port "$2" \
        --tensor-parallel-size "$7" \
        --prefill-context-parallel-size "$8" \
        --pipeline-parallel-size "$9" \
        --data-parallel-size "$3" \
        --data-parallel-size-local 1 \
        --data-parallel-external-lb \
        --data-parallel-rank "$4" \
        --data-parallel-address "$5" \
        --data-parallel-rpc-port "$6" \
        --api-server-count 1 \
        --device-ids "$1" \
        --served-model-name hy4.1-flash \
        --tool-call-parser hy_v4 \
        --reasoning-parser hy_v4 \
        --enable-auto-tool-choice \
        --engram-config '{
            "cpu_offload": true,
            "dp_shared_memory": true
        }' \
        --max-num-seqs 128 \
        --max-model-len 1048576 \
        --max-num-batched-tokens 4096 \
        --enable-expert-parallel \
        --trust-remote-code \
        --limit-mm-per-prompt '{"image":1,"video":0}' \
        --quantization ascend \
        --dtype bfloat16 \
        --kv-cache-dtype fp8 \
        --attention_config.indexer_kv_dtype fp8 \
        --gpu-memory-utilization 0.85 \
        --enable-prefix-caching \
        --no-disable-hybrid-kv-cache-manager \
        --seed 1024 \
        --cudagraph-metrics \
        --compilation-config '{
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": [1,2,3,4,5,6,7,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,112,128],
            "max_decode_cudagraph_capture_tokens": 768
        }' \
        --speculative-config '{
            "method": "dfly",
            "num_speculative_tokens": 5
        }' \
        --kv-transfer-config '{
          "kv_connector": "MultiConnector",
          "kv_role": "kv_consumer",
          "engine_id": "hy41-decode",
          "kv_load_failure_policy": "fail",
          "kv_connector_extra_config": {
            "connectors": [
              {
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_consumer",
                "kv_port": 32100,
                "kv_connector_extra_config": {
                  "prefill": {"tp_size": 1, "dp_size": 4, "pp_size": 1, "pcp_size": 1, "dcp_size": 1},
                  "decode": {"tp_size": 1, "dp_size": 8, "pcp_size": 1, "dcp_size": 1},
                  "transfer_backend": "memfabric",
                  "memfabric_transfer_protocol": "device_urma"
                },
                "kv_buffer_device": "npu"
              },
              {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_consumer",
                "kv_connector_extra_config": {
                  "backend": "memcache",
                  "use_layerwise": false,
                  "enable_lookup": false,
                  "save_decode_cache": false
                }
              }
            ]
          }
        }' \
        --additional-config '{
            "enable_mlapo": false,
            "enable_fused_mc2": 0,
            "enable_flashcomm1": false,
            "multistream_overlap_shared_expert": true,
            "ascend_compilation_config": {
                "enable_npugraph_ex": false
            },
            "scheduler_config": {
                "recompute_scheduler_enable": true
            }
        }'
    ```

    With five draft tokens, a full verification batch of 128 requests per Decode rank requires 128 × 6 = 768 tokens. Intermediate graph sizes reduce padding but increase capture time and HBM use. Check the captured shapes and available KV capacity at startup. For smaller batches, lower the largest request size and token cap together.

    #### Start the Engines

    Run the launcher from the directory containing the scripts. Each host forms its own DP group through `127.0.0.1`.

    On the Prefill host, start the Prefill group (NPUs 0–3, API ports 19100–19103):

    ```bash
    export PREFILL_HOST_IP="<PREFILL_HOST_IP>"
    python3 ./launch_online_dp.py --template ./run_prefill.sh \
        --dp-size 4 --dp-size-local 4 --dp-rank-start 0 \
        --dp-address 127.0.0.1 --dp-rpc-port 25644 --vllm-start-port 19100 \
        --tp-size 1 --pcp-size 1 --pp-size 1
    ```

    On the Decode host, start the Decode group (NPUs 0–7, API ports 19200–19207):

    ```bash
    export DECODE_HOST_IP="<DECODE_HOST_IP>"
    python3 ./launch_online_dp.py --template ./run_decode.sh \
        --dp-size 8 --dp-size-local 8 --dp-rank-start 0 \
        --dp-address 127.0.0.1 --dp-rpc-port 25645 --vllm-start-port 19200 \
        --tp-size 1 --pcp-size 1 --pp-size 1
    ```

    Wait for all four Prefill and eight Decode endpoints to report `Application startup complete` and return HTTP 200 from `/health` before starting the coordinator.

    #### Start the Coordinator

    Run the MindIE Motor coordinator on host D after all workers are healthy. Verify that `python3 -m coord --help` works in the container; see [Deploy vLLM Ascend with MindIE Motor](../../user_guide/deployment_guide/using_mindie_motor.md). Clients connect to `http://<DECODE_HOST_IP>:18085`.

    Save the port configuration as `coord-ports.json` on host D.

    ```json
    {
      "api_config": {
        "coordinator_api_mgmt_port": 18081,
        "coordinator_obs_port": 18082
      },
      "inference_workers_config": {
        "worker_metaserver_base_port": 18090
      }
    }
    ```

    Save the following as `run_coordinator.sh`:

    ```bash
    #!/usr/bin/env bash
    set -euo pipefail

    exec python3 -m coord --config "$PWD/coord-ports.json" --startup-timeout 1500 \
        --host "${DECODE_HOST_IP}" \
        --port 18085 \
        --prefill "${PREFILL_HOST_IP}:19100,19101,19102,19103" \
        --decode "${DECODE_HOST_IP}:19200,19201,19202,19203,19204,19205,19206,19207"
    ```

    Start the coordinator after all twelve engine endpoints report `Application startup complete` and pass their `/health` checks:

    ```bash
    export PREFILL_HOST_IP="<PREFILL_HOST_IP>"
    export DECODE_HOST_IP="<DECODE_HOST_IP>"
    bash run_coordinator.sh
    ```

    #### Key Parameter Descriptions

    | Parameter | Purpose |
    | --- | --- |
    | `--no-disable-hybrid-kv-cache-manager`, `--enable-prefix-caching` | Enable hybrid KV cache management and prefix reuse on both roles. |
    | `--kv-cache-dtype fp8`, `--attention_config.indexer_kv_dtype fp8` | Use FP8 KV and indexer caches. Keep the cache formats and topology declarations consistent across roles. |
    | `--engram-config` | Offload Engram tables to CPU memory and share them across local DP ranks. |
    | `MultiConnector` | Combine direct Prefill-to-Decode transfer through `MooncakeConnectorV2` with the MemCache pool through `AscendStoreConnector`. |
    | `use_layerwise` | Prefill loads and saves pool KV layer by layer. Decode-side pool lookup and write-back are disabled. |
    | `--speculative-config` | Enable five-token Fuse012 DFly on Decode. Prefill does not run DFly. |
    | `--compilation-config` | Use eager execution on Prefill and `FULL_DECODE_ONLY` on Decode. Check the resolved capture sizes and token cap in the startup log; five draft tokens can require six verification rows per request. |
    | `--additional-config` | Disable fused MC2 and FlashComm1; enable shared expert DP on Prefill and recompute scheduling on Decode. Optional KeyPool/PKI dispatch depends on the runtime. |

    Both roles use CCU_MS communication and `PYTHONHASHSEED=0`. Confirm that the runtime accepts the arguments before launching all ranks. After startup, follow [Section 6](#6-functional-verification) to check the workers and send a request through the coordinator.

## 6 Functional Verification

Set `PREFILL_HOST_IP` and `DECODE_HOST_IP` in the client terminal as in Section 5.1. Check all twelve workers and the model name advertised by the coordinator.

```bash
export BASE_URL="http://${DECODE_HOST_IP}:18085"
for port in {19100..19103}; do
    curl -fsS -o /dev/null -w "Prefill $port: %{http_code}\n" "http://${PREFILL_HOST_IP}:$port/health"
done
for port in {19200..19207}; do
    curl -fsS -o /dev/null -w "Decode $port: %{http_code}\n" "http://${DECODE_HOST_IP}:$port/health"
done
curl -fsS "$BASE_URL/v1/models"
```

Each worker should return HTTP 200. The model list should include `hy4.1-flash`. To check the DRAM pool capacity, run:

```bash
curl -fsS "http://${PREFILL_HOST_IP}:50383/metrics" | grep '^memcache_segment_capacity_bytes'
```

To verify pool reuse, send a fresh prefix spanning several complete KV blocks to one Prefill rank. After the write completes, repeat the prefix on a different Prefill rank with a cold local cache. Check routing in the worker logs. Compare the second rank’s `vllm:external_prefix_cache_hits_total` and the metadata service’s successful GET counters before and after the second request. Capacity and lookup hits alone do not confirm a KV read.

### 6.1 Text

Send requests to the PD coordinator on port `18085`:

```bash
curl -fsS "http://${DECODE_HOST_IP}:18085/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{
        "model":"hy4.1-flash",
        "messages":[{"role":"user","content":"爱因斯坦的生日是？"}],
        "temperature":0.0,
        "max_tokens":1024,
        "stream":false
    }'
```

Example response from the 4P8D coordinator:

```json
{
  "model": "hy4.1-flash",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "阿尔伯特·爱因斯坦（Albert Einstein）的生日是 **1879年3月14日**，出生于德国的乌尔姆（Ulm）。\n\n顺带一提，他于 1955年4月18日 在美国普林斯顿逝世。另外，3月14日也是“圆周率日（π Day）”，所以每逢爱因斯坦生日，常有人把这两者联系在一起打趣 😊。"
      },
      "finish_reason": "stop"
    }
  ]
}
```

Use the request ID in the full response to locate the KV transfer from host P in the Decode worker logs.

### 6.2 Single Image

Use the 4P8D coordinator from Section 5.1. Set `IMAGE_PATH` to a local PNG or JPEG of a single color. The client encodes the image as a data URL, so the model workers do not need access to the file.

```bash
export BASE_URL="http://${DECODE_HOST_IP}:18085"
export MODEL=hy4.1-flash
export IMAGE_PATH=/path/to/image.png

test -r "$IMAGE_PATH" || exit 1
python3 - <<'PY' | curl -fsS "$BASE_URL/v1/chat/completions" \
    -H 'Content-Type: application/json' --data-binary @-
import base64
import json
import os
from pathlib import Path

path = Path(os.environ["IMAGE_PATH"])
mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}[path.suffix.lower()]
encoded = base64.b64encode(path.read_bytes()).decode("ascii")
print(json.dumps({
    "model": os.environ["MODEL"],
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "Which single color fills the image? Reply with just the English color name."},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
        ],
    }],
    "temperature": 0,
    "max_tokens": 1024,
    "stream": False,
}))
PY
```

With a solid red PNG, the coordinator returned the following response excerpt. A solid blue PNG with the same prompt returned `Blue`.

```json
{
  "choices": [
    {
      "message": {"role": "assistant", "content": "Red"},
      "finish_reason": "stop"
    }
  ]
}
```

## 7 Accuracy Evaluation

### 7.1 Using AISBench

We use AISBench to evaluate the following datasets:

| Dataset | Evaluation Method |
| --- | --- |
| GPQA-Diamond | Run all 198 questions with zero-shot chain-of-thought prompts. Remove reasoning content, extract the final answer choice, and calculate accuracy against the reference answers. |
| MMMU-Pro (Vision Only) | Use the `MMMU_Pro_V.tsv` vision-only split with a visual-capable service. Score the generated answers against the reference answers. |
| DeepSWE-mini | Use AISBench agent mode with Harbor and `mini-swe-agent` in Docker. Run all 22 tasks once and report the proportion that pass their task verifiers. |

The evaluation settings and results are listed in Section 7.2. For DeepSWE-mini, the output token limit applies to each model call; a task may require multiple calls.

### 7.2 Accuracy Results

The accuracy results are shown in the table below.

| Dataset | Hardware | Score (%) | max-model-len | max-num-seqs | max_out_len | batch_size | generation_kwargs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| GPQA-Diamond | 950DT | 90.91 | 1048576 | 128 | 131072 | 64 | temperature=0.9, top_p=1.0 |
| MMMU-Pro (Vision Only) | 950DT | 76.06 | 1048576 | 128 | 100000 | 64 | temperature=0.9, top_p=1.0 |
| DeepSWE-mini | 950DT | 72.73 | 1048576 | 128 | 65536 | 22 | temperature=0.9, top_p=1.0 |

For DeepSWE-mini, `batch_size` denotes the number of concurrent agent trials, and `max_out_len` applies to each model call.

## 8 Performance Evaluation

### 8.1 Using vLLM Bench

Send requests to the coordinator on host D. Set `COORDINATOR_IP` to its data-network address and `SERVED_MODEL_NAME` to the ID returned by `/v1/models`. The client reads the tokenizer from the local checkpoint mounted in Section 4.1.

```bash
export COORDINATOR_IP="<COORDINATOR_IP>"
export SERVED_MODEL_NAME=hy4.1-flash
export MODEL_PATH="/models/Hy4.1-Flash"
mkdir -p /workspace/hy41flash-benchmarks
vllm bench serve \
    --backend openai \
    --base-url "http://${COORDINATOR_IP}:18085" \
    --endpoint /v1/completions \
    --model "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --trust-remote-code \
    --dataset-name random \
    --random-input-len 4096 \
    --random-output-len 200 \
    --random-range-ratio 0.0 \
    --num-prompts 32 \
    --max-concurrency 8 \
    --request-rate inf \
    --ignore-eos \
    --save-result \
    --result-dir /workspace/hy41flash-benchmarks
```

## 9 Performance Tuning

### 9.1 Reference Configuration

These reference settings apply to the 1M deployment in [Section 5](#5-online-service-deployment). They are not globally optimal. Use [Section 9.2](#92-tuning-guidelines) to tune them for your hardware and workload.

| Configuration | Prefill | Decode |
| --- | --- | --- |
| TP / DP | 1 / 4 | 1 / 8 |
| max-model-len | 1048576 | 1048576 |
| max-num-seqs | 128 | 128 |
| max-num-batched-tokens | 4096 | 4096 |
| gpu-memory-utilization | 0.85 | 0.85 |
| Prefix caching | Enabled | Enabled |
| Hybrid KV cache manager | Enabled | Enabled |
| Execution mode | Eager | FULL_DECODE_ONLY |
| KV transfer | MooncakeConnectorV2 producer | MooncakeConnectorV2 consumer |
| AscendStoreConnector (MemCache) | Layerwise, lookup enabled | Non-layerwise, lookup disabled |
| Save Decode cache to pool | Disabled | Disabled |
| DFly speculative tokens | Disabled | 5 |
| Engram CPU offload / DP shared memory | Enabled / Enabled | Enabled / Enabled |

The 32 GiB DRAM pool runs on host P. The MindIE Motor coordinator on host D listens on port `18085` and routes requests to four Prefill endpoints (`19100`–`19103`) and eight Decode endpoints (`19200`–`19207`).

### 9.2 Tuning Guidelines

Keep the Prefill and Decode topology declarations consistent in both roles' `--kv-transfer-config` (DP4 and DP8 respectively). Keep the FP8 cache formats and hybrid cache configuration compatible across roles. Check resolved Decode graph capture sizes and the actual running batch size when tuning concurrency and TPOT. The five-token DFly draft can require six target verification rows per request.

For general tuning methods, refer to [Optimization and Tuning](../../developer_guide/performance_and_debug/optimization_and_tuning.md).

## 10 FAQ

For common environment and installation issues, refer to the [Public FAQs](../../faqs.md).

### 10.1 Why does host memory usage increase during startup?

Both roles offload Engram tables to host memory. Set `"cpu_offload": true` and `"dp_shared_memory": true` in `--engram-config` so local ranks share the tables. The 32 GiB MemCache provider on the Prefill host reserves additional DRAM for KV blocks.

### 10.2 Why is the coordinator still waiting for workers?

Prefill loads the Engram tables and Decode captures graphs during startup. Check the worker logs and run the [Section 6 health checks](#6-functional-verification) from the Decode host. All four Prefill and eight Decode endpoints should return HTTP 200.

### 10.3 What should I check if KV cache transfer fails?

Check that the two hosts can reach each other on the configured KV transfer ports. For pool errors, verify that the metadata service and provider are running on host P and that both hosts use the same metadata address in `mmc-worker.conf`.

## 11 Single-node serving on Atlas A3

The A3 configuration uses TP8 with expert parallelism, eager execution, BF16 KV cache, and CPU offload for Engram. It has been verified on eight Ascend 910C devices with short text, long text that enters IndexPool sparse attention, and single-image requests.

Prepare a Hy4.1-Flash checkpoint in the standard block-FP8 format, with E4M3 weights, FP32 inverse scales for 128 × 128 blocks, and `weight_block_size: [128, 128]` in its `quantization_config`. Keep Engram in BF16. With `fp8_mode` set to `w8a8`, the loader converts eligible weights to INT8 and uses dynamic INT8 activation quantization. IndexPool emulates its E4M3 rounding in FP32.

```bash
vllm serve /path/to/Hy4.1-Flash-FP8 \
    --dtype bfloat16 \
    --kv-cache-dtype auto \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --enforce-eager \
    --max-model-len 16384 \
    --max-num-seqs 8 \
    --limit-mm-per-prompt '{"image":3,"video":0}' \
    --engram-config '{"cpu_offload":true}' \
    --additional-config '{"enable_fused_mc2":0,"fp8_mode":"w8a8"}' \
    --reasoning-parser hy_v4
```
