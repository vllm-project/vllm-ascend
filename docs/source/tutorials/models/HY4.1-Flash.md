# Hy4.1-Flash (Experimental)

!!! warning "Draft deployment guide: validation pending"

    The examples below describe a proposed 950DT two-host 4P8D configuration. Public role-specific checkpoints, a runtime image, exact compatible vLLM/vLLM-Ascend revisions, and end-to-end validation results are not yet available. Do not treat this draft as a verified deployment recipe or a production support commitment.

## 1 Introduction

!!! note

    The "PD Separation Deployment" mentioned in this document is provided only as an example/reference design to demonstrate the basic process of deploying Prefill and Decode in separated mode. It is not recommended for use in the production environment.

    For the production deployment architecture, refer to [Deploy vLLM Ascend with MindIE Motor](../../user_guide/deployment_guide/using_mindie_motor.md).

This draft targets 950DT products. Validation on 950DT, A2, and A3 is pending; no hardware support claim is made by this guide.

Hy4.1-Flash is a Mixture-of-Experts model with sliding-window attention, IndexPool sparse attention, iHC, and Engram conditional memory. The checkpoint has 42 language-model layers and an embedded five-layer Fuse012 DFly draft with anchor-based sampling and logit correction for speculative decoding.

This document covers environment and model preparation, PD disaggregation, functional verification, accuracy and performance evaluation, and performance tuning on 950DT products.

## 2 Supported Features

Refer to the [Supported Models](../../user_guide/support_matrix/supported_models.md) page for the support matrix and the [Feature Guide](../../user_guide/feature_guide/index.md) for feature configuration.

The intended target is 950DT products; the feature combinations below still require runtime validation. The examples in Section 5 use W4A4 weights with BF16 Engram for Prefill, W4A8 weights with group-size-16 INT8 Engram for Decode, BF16 computation, FP8 KV cache, Model Runner V2, and expert parallelism (EP).

DFly 5 uses the checkpoint's embedded five-layer Fuse012 draft model with anchor-based sampling and logit correction to propose up to five tokens per decode step. Set `--speculative-config '{"method":"dfly","num_speculative_tokens":5}'` on the Decode service. The Prefill service does not run DFly.

The following table describes the proposed configuration, rather than a verified support matrix. In the 4P8D configuration, MindIE Motor routes requests to four Prefill ranks and eight Decode ranks across two hosts.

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

Prepare each complete checkpoint on the respective host. Mount the Prefill checkpoint at `/mnt/share/weight/Hy4.1-flash-bf16-w4a4-prefill-ceilx-engram-bf16` and the Decode checkpoint at `/mnt/share/weight/Hy4.1-flash-bf16-w4a8-decode-ceilx-engram-int8g16` as shown in Section 4.1. Verify that the model configuration, tokenizer and all referenced checkpoint shards are present.

### 3.2 Verify Multi-node Communication

Prepare the NPU interconnect by following [Verify inter-node connectivity](../features/pd_disaggregation_mooncake_multi_node.md#2-network-preparation-and-verification).

For PD disaggregation, use HIXL 9.1.0 or later so that UB endpoints are discovered automatically. Set `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'` in both role scripts; automatic discovery is supported. If using explicit UB endpoint files, configure `ascend_local_comm_res_path` in each role's connector configuration.

### 3.3 Validation Checklist

Before promoting this guide from draft, supply public Prefill and Decode checkpoint URLs, a reproducible image, and the exact compatible vLLM/vLLM-Ascend commit pair. Validate the role-specific quantization and Engram formats, Fuse012 DFly, twelve healthy rank endpoints, end-to-end PD KV transfer, text generation, and multimodal forwarding separately. Record accuracy and performance results only after those checks pass.

## 4 Installation

### 4.1 Docker Image Installation

The proposed environment uses an openEuler A5 base image. The exact runtime image, CANN version, and compatible vLLM/vLLM-Ascend commit pair must be supplied and validated before this guide is ready. The repository installation guide describes general installation requirements; it does not establish compatibility with these unpublished checkpoints.

| Image Variant | Image |
| --- | --- |
| openEuler A5 | Pending publication and validation |

Run the following on each 950DT host. Use a prepared runtime image and set `ROLE=prefill` on the Prefill host or `ROLE=decode` on the Decode host.

```bash
export IMAGE="<HY41_RUNTIME_IMAGE>"  # Replace with the validated image when published.
export ROLE=prefill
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

For standard `vllm serve` arguments, refer to [Serving Arguments](https://docs.vllm.ai/en/latest/cli/serve/#arguments). For Ascend-specific options, refer to [Additional Configuration](../../user_guide/configuration/additional_config.md) and [Environment Variables](../../user_guide/configuration/env_vars.md).

Both role commands explicitly enable hybrid KV cache management with `--no-disable-hybrid-kv-cache-manager` and prefix reuse with `--enable-prefix-caching`. They set both `--kv-cache-dtype fp8` and `--attention_config.indexer_kv_dtype fp8`, as in the existing [Hy4-Flash tutorial](HY4-Flash.md). Confirm that the selected runtime accepts these arguments before launching all ranks. This guide does not enable optional FlashInfer operators through additional configuration: the corresponding integration and package API must be checked against the selected revision.

### 5.1 Prefill-Decode Disaggregation with KV Cache Pool (4P8D)

**Applicable hardware: 950DT products.**

Set `MODEL_PATH`, `VLLM_PATH`, and `VLLM_ASCEND_PATH` for each serving environment. Set `PREFILL_HOST_IP` and `DECODE_HOST_IP` to the reachable IP addresses of the two hosts.

The following two-host configuration uses four NPUs for Prefill and eight NPUs for Decode (TP1 with EP on both sides). Prefill uses eager execution and Decode uses FULL decode graphs with five-token Fuse012 DFly. Both roles use shared Engram tables. MooncakeConnectorV2 transfers the FP8 KV cache, and the MindIE Motor coordinator serves the OpenAI-compatible endpoint on port `18085`. Verify end-to-end KV transfer and service readiness before sending requests.

Use the separate W4A4/BF16 Engram and W4A8/INT8g16 Engram checkpoints from Section 3.1. The role templates use the model alias `hy4.1-flash` and text-only settings for the default deployment.

| Role | NPUs | TP | DP | API Ports | DP RPC Port | KV Port |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Prefill (host P) | 0–3 | 1 | 4 | 19100–19103 | 25644 | 32000 |
| Decode (host D) | 0–7 | 1 | 8 | 19200–19207 | 25645 | 32100 |
| Coordinator | — | — | — | 18085 | — | — |

The examples use the shared launcher [`examples/external_online_dp/launch_online_dp.py`](https://github.com/vllm-project/vllm-ascend/blob/main/examples/external_online_dp/launch_online_dp.py). It starts one `vllm serve` process per local DP rank and passes the rank-specific device, API port, DP rank, and parallelism values to the role template. Copy the launcher to the working directory, or run the commands below from `examples/external_online_dp`, and save both role templates in that directory.

#### Set up the KV cache pool

Host P runs the MemCache metadata service and a 32 GiB DRAM provider. Prefill looks up and saves KV blocks layer by layer. Decode receives KV directly from Prefill through MooncakeConnectorV2 over MemFabric. Decode-side pool lookup and write-back are disabled.

Use an image with `memcache_hybrid`, MemFabric and device URMA support on both hosts. Set `PREFILL_HOST_IP` and `DECODE_HOST_IP` in each terminal to routable data-network addresses. Allow the API and KV ports in the table, the pool ports 50381–50383 and the MemFabric configuration store range 42000–43000 between hosts.

On host P, create the following files in the launcher directory. Copy the generated `mmc-worker.conf` to the same launcher directory on host D.

```bash
: "${PREFILL_HOST_IP:?Set the Prefill host IP}"
cat > mmc-meta.conf <<EOF
ock.mmc.meta_service_url = tcp://${PREFILL_HOST_IP}:50381
ock.mmc.meta_service.config_store_url = tcp://${PREFILL_HOST_IP}:50382
ock.mmc.meta_service.metrics_url = http://${PREFILL_HOST_IP}:50383
ock.mmc.log_level = info
ock.mmc.log_output_target = screen
ock.mmc.evict_threshold_high = 40
ock.mmc.evict_threshold_low = 25
EOF
cat > mmc-provider.conf <<EOF
ock.mmc.meta_service_url = tcp://${PREFILL_HOST_IP}:50381
ock.mmc.local_service.config_store_url = tcp://${PREFILL_HOST_IP}:50382
ock.mmc.log_level = info
ock.mmc.log_output_target = screen
ock.mmc.local_service.protocol = device_sdma
ock.mmc.local_service.world_size = 64
ock.mmc.local_service.max.dram.size = 512GB
ock.mmc.local_service.hbm.size = 0GB
ock.mmc.local_service.dram.size = 32GB
ock.mmc.local_service.storage.enabled = false
EOF
sed 's/^ock[.]mmc[.]local_service[.]dram[.]size = 32GB$/ock.mmc.local_service.dram.size = 0GB/' mmc-provider.conf > mmc-worker.conf
cat > provider.py <<'PY'
import signal

from memcache_hybrid import DistributedObjectStore


store = DistributedObjectStore()
result = store.init(0)
if result != 0:
    raise RuntimeError(f"MemCache LocalService init failed: {result}")
print("MemCache LocalService READY", flush=True)
while True:
    signal.pause()
PY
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

Wait for `MemCache LocalService READY`. Verify the provider capacity before starting the model workers.

```bash
curl -fsS "http://${PREFILL_HOST_IP}:50383/metrics" | grep '^memcache_segment_capacity_bytes'
```

#### Prefill Node (P)

Save the following as `run_prefill.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

# Set these paths for the serving environment.
MODEL_PATH="/mnt/share/weight/Hy4.1-flash-bf16-w4a4-prefill-ceilx-engram-bf16"
VLLM_PATH="<VLLM_SOURCE_DIRECTORY>"
VLLM_ASCEND_PATH="<VLLM_ASCEND_SOURCE_DIRECTORY>"

export PYTHONPATH="${VLLM_ASCEND_PATH}:${VLLM_PATH}${PYTHONPATH:+:${PYTHONPATH}}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
: "${PREFILL_HOST_IP:?Set the reachable IP address}"
export VLLM_HOST_IP="${PREFILL_HOST_IP}"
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
export VLLM_RPC_BASE_PATH=/dev/shm/hy41-pd
mkdir -p "$VLLM_RPC_BASE_PATH"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export HCCL_IF_BASE_PORT=$((48600 + ${4:-0} * 100))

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
    --limit-mm-per-prompt '{"image":0,"video":0}' \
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
        "engine_id": "hy41-4p8d-pool1224-prefill",
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_producer",
                    "kv_port": 32000,
                    "kv_connector_extra_config": {
                        "prefill": {
                            "tp_size": 1,
                            "dp_size": 4,
                            "pp_size": 1,
                            "pcp_size": 1,
                            "dcp_size": 1
                        },
                        "decode": {
                            "tp_size": 1,
                            "dp_size": 8,
                            "pcp_size": 1,
                            "dcp_size": 1
                        },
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

#### Decode Node (D)

Save the following as `run_decode.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

# Set these paths for the serving environment.
MODEL_PATH="/mnt/share/weight/Hy4.1-flash-bf16-w4a8-decode-ceilx-engram-int8g16"
VLLM_PATH="<VLLM_SOURCE_DIRECTORY>"
VLLM_ASCEND_PATH="<VLLM_ASCEND_SOURCE_DIRECTORY>"

export PYTHONPATH="${VLLM_ASCEND_PATH}:${VLLM_PATH}${PYTHONPATH:+:${PYTHONPATH}}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
: "${DECODE_HOST_IP:?Set the reachable IP address}"
export VLLM_HOST_IP="${DECODE_HOST_IP}"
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
export VLLM_RPC_BASE_PATH=/dev/shm/hy41-pd
mkdir -p "$VLLM_RPC_BASE_PATH"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export HCCL_IF_BASE_PORT=$((47600 + ${4:-0} * 100))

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
    --limit-mm-per-prompt '{"image":0,"video":0}' \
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
        "decode_cudagraph_capture_request_sizes": [1,2,3,4,5,6,7,8,10,12,14,16,18,20,32,64,128],
        "max_decode_cudagraph_capture_tokens": 512
    }' \
    --speculative-config '{
        "method": "dfly",
        "num_speculative_tokens": 5
    }' \
    --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_consumer",
        "engine_id": "hy41-4p8d-pool1224-decode",
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_consumer",
                    "kv_port": 32100,
                    "kv_connector_extra_config": {
                        "prefill": {
                            "tp_size": 1,
                            "dp_size": 4,
                            "pp_size": 1,
                            "pcp_size": 1,
                            "dcp_size": 1
                        },
                        "decode": {
                            "tp_size": 1,
                            "dp_size": 8,
                            "pcp_size": 1,
                            "dcp_size": 1
                        },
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

Check the resolved graph sizes in the engine startup log. With five DFly draft tokens, a full decode step can use six tokens per request. Check the resolved request sizes under the configured token cap.

#### KV transfer and tuning

- `MooncakeConnectorV2` supports hybrid KV cache management. Keep the cache dtypes, hybrid cache settings and topology declarations consistent across Prefill and Decode.
- Both role templates disable fused MC2 and FlashComm1 and use CCU_MS communication. Optional KeyPool and PKI dispatch depends on the selected runtime and is not asserted by this draft. Prefill additionally enables shared expert DP; its effect depends on runtime parallelism support.
- Decode uses recompute scheduling and `PYTHONHASHSEED=0`. Keep ordinary DFly sampling enabled for both PD inference and accuracy evaluation.

#### Start the services

Run the following in separate terminals from the directory containing `launch_online_dp.py` and the two role templates. Each DP group rendezvous locally via `127.0.0.1` on its own host. The role API and KV-transfer endpoints must be reachable between hosts.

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

#### Coordinator

Run the coordinator on host D. Use its data-network address for all subsequent client requests.

PD disaggregation uses the MindIE Motor coordinator to route requests across the Prefill and Decode DP groups. The `mindie-motor-coord` package, which provides `python3 -m coord`, is installed as a vllm-ascend dependency; verify it with `python3 -m coord --help`. See [Deploy vLLM Ascend with MindIE Motor](../../user_guide/deployment_guide/using_mindie_motor.md) for the deployment overview. Save the following as `run_coordinator.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

: "${PREFILL_HOST_IP:?Set the Prefill host IP}"
: "${DECODE_HOST_IP:?Set the Decode host IP}"

printf '%s\n' '{"api_config":{"coordinator_api_mgmt_port":18081,"coordinator_obs_port":18082},"inference_workers_config":{"worker_metaserver_base_port":18090}}' > coord-ports.json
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

Send requests to the coordinator on port `18085`.

Check readiness:

```bash
for port in 19100 19101 19102 19103; do
    curl --fail "http://${PREFILL_HOST_IP}:${port}/health"
done
for port in 19200 19201 19202 19203 19204 19205 19206 19207; do
    curl --fail "http://${DECODE_HOST_IP}:${port}/health"
done
curl --fail "http://${DECODE_HOST_IP}:18085/v1/models"
```

#### Verify KV transfer and pool activity

Send the same text request twice through the coordinator, using the example in Section 6.1. Check the Decode worker logs for the request ID and KV transfer from host P. On host P, compare these counters before and after the requests:

```bash
curl -fsS "http://${PREFILL_HOST_IP}:50383/metrics" | grep -E '^memcache_(stored_keys|segment_allocated_bytes|query_hit_keys_total)'
```

An increase in stored keys confirms pool writes. A local Prefill cache hit can satisfy a repeated request without reading from the pool.

## 6 Functional Verification

### 6.1 Text

The serving commands enable the `hy_v4` reasoning and tool call parsers and automatic tool choice.

Send requests to the PD coordinator on port `18085`:

```bash
curl "http://${DECODE_HOST_IP}:18085/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{
        "model":"hy4.1-flash",
        "messages":[{"role":"user","content":"爱因斯坦的生日是？"}],
        "temperature":0.0,
        "max_tokens":1024,
        "stream":false
    }'
```

A successful request returns HTTP 200 and a JSON response containing a non-empty `choices[0].message.content`. No response from a validated Hy4.1-Flash deployment is available yet; record the actual output when validating this guide.

### 6.2 Single Image

The role templates in Section 5.1 disable image and video inputs for the default text-only workload. Before running the single-image example or MMMU-Pro, enable image inputs in both role templates (adjust `--limit-mm-per-prompt`), restart the visual-capable service, and verify image request forwarding through the coordinator. Multimodal PD verification is pending.

```bash
export IMAGE_PATH=/path/to/image.png
export BASE_URL=http://${DECODE_HOST_IP}:18085
python - <<'PY'
import base64
import mimetypes
import os
from pathlib import Path

from openai import OpenAI

path = Path(os.environ["IMAGE_PATH"])
mime = mimetypes.guess_type(path.name)[0] or "image/png"
encoded = base64.b64encode(path.read_bytes()).decode("ascii")
client = OpenAI(base_url=os.environ["BASE_URL"] + "/v1", api_key="EMPTY")
response = client.chat.completions.create(
    model="hy4.1-flash",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe the main objects in this image."},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
        ],
    }],
    temperature=0,
    max_tokens=1024,
)
print(response.choices[0].message.content)
PY
```

## 7 Accuracy Evaluation

### 7.1 Using EvalScope

Install EvalScope in the evaluation client environment:

```bash
python -m pip install 'evalscope==1.15.0'
```

Prepare the GPQA-Diamond and MMMU-Pro datasets and set their local paths. Use concurrency 16 and genuine DFly sampling. MMMU-Pro requires a visual-capable service as described in Section 6.2. Use the checkpoint's `<think>` and `</think>` reasoning markers to extract the final answer for scoring.

```bash
export API_URL=http://${DECODE_HOST_IP}:18085/v1
export GPQA_DATA_PATH=/datasets/gpqa_diamond
export MMMU_PRO_DATA_PATH=/datasets/mmmu_pro
export EVAL_DIR=/workspace/hy41flash-evaluation

for dataset in gpqa_diamond mmmu_pro; do
    if [ "$dataset" = gpqa_diamond ]; then
        data_path="$GPQA_DATA_PATH"
    else
        data_path="$MMMU_PRO_DATA_PATH"
    fi
    dataset_args=$(python - "$dataset" "$data_path" <<'PY'
import json
import sys

print(json.dumps({sys.argv[1]: {"local_path": sys.argv[2]}}))
PY
)
    evalscope eval \
        --model hy4.1-flash \
        --api-url "$API_URL" \
        --api-key EMPTY \
        --eval-type openai_api \
        --datasets "$dataset" \
        --dataset-hub modelscope \
        --dataset-args "$dataset_args" \
        --eval-batch-size 16 \
        --generation-config '{
            "temperature": 0.9,
            "top_p": 1,
            "top_k": -1,
            "seed": 1024,
            "max_tokens": 131072,
            "stream": false,
            "timeout": 1800
        }' \
        --work-dir "$EVAL_DIR/$dataset" \
        --no-timestamp
done
```

### 7.2 Accuracy Results

No accuracy evaluation has been run for this guide. Results must include the exact checkpoint and runtime revisions, dataset split and sample count, evaluation settings, and comparison baseline before publication.

| Dataset | Target Hardware | Result | max-model-len| max-num-seqs | max_out_len| batch_size |generation_kwargs|
| --- | --- | --- | --- |--- |--- |--- |--- |
| GPQA-Diamond | 950DT | 90.91 | 1048576 | 128 | 131072 |16|temperature=0.9,top_p=1.0|
| MMMU_Pro_V| 950DT | 76.06| 1048576 | 128 | 100000 |16|temperature=0.9,top_p=1.0|
| mini DeepSWE | 950DT | 72.73 | 1048576 | 128 | 65536 |16|temperature=0.9,top_p=1.0|

## 8 Performance Evaluation

### 8.1 Using vLLM Bench

Run the following benchmark against the 4P8D coordinator on port `18085`. Set `MODEL_PATH` to a local copy of the checkpoint tokenizer and configuration.

```bash
export COORDINATOR_IP="<COORDINATOR_IP>"
export MODEL_PATH="/mnt/share/weight/Hy4.1-flash-bf16-w4a4-prefill-ceilx-engram-bf16"
mkdir -p /workspace/hy41flash-benchmarks
vllm bench serve \
    --backend openai \
    --base-url "http://${COORDINATOR_IP}:18085" \
    --endpoint /v1/completions \
    --model "$MODEL_PATH" \
    --served-model-name hy4.1-flash \
    --trust-remote-code \
    --dataset-name random \
    --random-input-len 131072 \
    --random-output-len 600 \
    --random-range-ratio 0.0 \
    --num-prompts 320 \
    --max-concurrency 64 \
    --request-rate inf \
    --ignore-eos \
    --save-result \
    --result-dir /workspace/hy41flash-benchmarks
```

## 9 Performance Tuning

### 9.1 Proposed Configuration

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

If evaluating optional FlashInfer-Ascend operators, first verify that the selected runtime includes the matching adapter, package APIs, and required custom operators. See the proposed [KeyPool/PKI integration](https://github.com/vllm-project/vllm-ascend/pull/27484) for its scope and current status. Do not assume that installing a package alone enables this integration. Operator dispatch and Decode FP8 IndexPool graph replay remain validation items for this guide.

For general tuning methods, refer to [Optimization and Tuning](../../developer_guide/performance_and_debug/optimization_and_tuning.md).

## 10 FAQ

For common environment and installation issues, refer to the [Public FAQs](../../faqs.md).

### 10.1 Why does host memory usage increase during startup?

Both roles offload Engram tables to host memory. Set `"cpu_offload": true` and `"dp_shared_memory": true` in `--engram-config` so local ranks share the tables. The 32 GiB MemCache provider on the Prefill host reserves additional DRAM for KV blocks.

### 10.2 Why is the coordinator still waiting for workers?

Prefill loads the Engram tables and Decode captures graphs during startup. Check the worker logs and run the [Section 5.1 health checks](#51-prefill-decode-disaggregation-with-kv-cache-pool-4p8d) from the Decode host. All four Prefill and eight Decode endpoints should return HTTP 200.

### 10.3 What should I check if KV cache transfer fails?

Check that the two hosts can reach each other on the configured KV transfer ports. For pool errors, verify that the metadata service and provider are running on host P and that both hosts use the same metadata address in `mmc-worker.conf`.
