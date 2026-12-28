# Hy4-Flash

## 1 Introduction

!!! note

    The "PD Separation Deployment" mentioned in this document is provided only as an example/reference design to demonstrate the basic process of deploying Prefill and Decode in separated mode. It is not recommended for use in the production environment.

    **For the production environment on the customer side, [MindIE Motor](https://www.hiascend.com/document/detail/en/mindie/latest/quickstart/docs/en/user_guide/quick_start.md) + vLLM Ascend is recommended.**

This release has been validated only on 950DT products. A2 and A3 have not yet been validated; support is planned for future releases.

Hy4-Flash is a Mixture-of-Experts model with sliding-window attention, IndexPool sparse attention, iHC, and Engram conditional memory. The checkpoint has 42 language-model layers and an embedded five-layer DFly draft for speculative decoding.

This document covers environment and model preparation, single-node PD aggregation, PD disaggregation, functional verification, accuracy and performance evaluation, and performance tuning on 950DT products.

## 2 Supported Features

Refer to the [Supported Models](../../user_guide/support_matrix/supported_models.md) page for the support matrix and the [Feature Guide](../../user_guide/feature_guide/index.md) for feature configuration.

Hy4-Flash is supported on 950DT products. Prefill-decode (PD) disaggregation remains experimental (🔵). The examples in Section 5 use native FP8 weights, BF16 computation, FP8 KV cache, Model Runner V2, and expert parallelism (EP).

DFly 5 uses the checkpoint's embedded draft model to propose up to five tokens per decode step. Set `--speculative-config '{"method":"dfly","num_speculative_tokens":5}'` on the single-node service or the separate Decode service. The Prefill service does not run DFly.

The following table compares the feature combinations in the deployment examples. The 1P1D setup uses one Prefill instance with DP4 and one Decode instance with DP8 across two hosts. MindIE Motor routes requests to their four Prefill and eight Decode rank endpoints.

| Feature | Single-node PD aggregation | 1P1D Prefill | 1P1D Decode |
| --- | --- | --- | --- |
| Parallelism | TP8, DP1, EP | TP1, DP4, EP | TP1, DP8, EP |
| Execution | `FULL_DECODE_ONLY` | Eager | `FULL_DECODE_ONLY` |
| Speculative decoding | DFly 5 | Disabled | DFly 5 |
| Prefix caching | Enabled | Enabled | Enabled |
| Hybrid KV cache management | Enabled | Enabled | Enabled |
| Async scheduling | Explicitly enabled | Runtime default | Runtime default |
| Engram tables | CPU offload | CPU offload, shared across Prefill ranks | CPU offload, shared across Decode ranks |
| KV transfer | No transfer | `MooncakeConnectorV2` producer | `MooncakeConnectorV2` consumer |

## 3 Prerequisites

### 3.1 Model Weight

Prepare the Hy4-Flash FP8 checkpoint, including its tokenizer, model configuration, Engram tables, and embedded DFly weights.

| Weight Version | Deployment | Download Links |
| --- | --- | --- |
| Hy4-Flash FP8 | 950DT products | [ModelScope](https://modelscope.cn/models/Tencent-Hunyuan/Hy4-flash-FP8) |

Download the complete checkpoint to a local directory on each deployment host. In Section 4.1, replace `<HY4_FLASH_FP8_PATH>` with that host directory. The container mounts it at `/models/Hy4-Flash-FP8`, which is the model path used by the serving and benchmark commands below.

The validation reported here covers the FP8 checkpoint on the dedicated `hy4-flash-a5-openeuler` image. Use the images in [Section 4.1](#41-docker-image-installation) for the FP8 examples.

The [quantized Hy4-Flash recipe](https://github.com/vllm-project/vllm-ascend/blob/f5fed6b293ca7dc8a61757d1165f67f4152228fa/recipes/overlays/tencent/Hy4-flash.yaml) uses `nightly-main-a5` for single-host W4A8 (DP8) or two-host W4A4 Prefill (DP4) and W4A8 Decode (DP8) in a 1P1D deployment. The FP8 examples below do not validate that image or those quantized checkpoints.

### 3.2 Verify Multi-node Communication

Prepare the NPU interconnect by following [Verify inter-node connectivity](../features/pd_disaggregation_mooncake_multi_node.md#2-network-preparation-and-verification).

For PD disaggregation, use HIXL 9.1.0 or later so that UB endpoints are discovered automatically. Set `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'` in both role scripts; no per-NPU endpoint directory is required.

## 4 Installation

### 4.1 Docker Image Installation

Choose the Hy4-Flash image for your container environment:

| Image Variant | Image |
| --- | --- |
| Ubuntu | [quay.io/ascend/vllm-ascend:hy4-flash-a5](https://quay.io/repository/ascend/vllm-ascend?tab=tags&tag=hy4-flash-a5) |
| openEuler | [quay.io/ascend/vllm-ascend:hy4-flash-a5-openeuler](https://quay.io/repository/ascend/vllm-ascend?tab=tags&tag=hy4-flash-a5-openeuler) |

Run the following on each 950DT products host. Set the model path to the FP8 checkpoint. The example uses the openEuler image; set `IMAGE` to `quay.io/ascend/vllm-ascend:hy4-flash-a5` for the Ubuntu image.

```bash
export IMAGE="quay.io/ascend/vllm-ascend:hy4-flash-a5-openeuler"
export CONTAINER_NAME=hy4_flash
export MODEL_DIR="<HY4_FLASH_FP8_PATH>"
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
    -v "$MODEL_DIR":/models/Hy4-Flash-FP8:ro \
    -v "$WORK_DIR":/workspace \
    -w /workspace \
    "$IMAGE" \
    bash
```

Run the serving commands in Section 5 inside the container. For the remaining environment requirements, refer to [Installation](../../getting_started/installation.md).

## 5 Online Service Deployment

For standard `vllm serve` arguments, refer to [Serving Arguments](https://docs.vllm.ai/en/latest/cli/serve/#arguments). For Ascend-specific options, refer to [Additional Configuration](../../user_guide/configuration/additional_config.md) and [Environment Variables](../../user_guide/configuration/env_vars.md).

All three commands explicitly enable hybrid KV cache management with `--no-disable-hybrid-kv-cache-manager` and prefix reuse with `--enable-prefix-caching`. The indexer cache dtype defaults to `auto` independently of `--kv-cache-dtype`. To request FP8 on builds with a configurable indexer cache, each command sets `--attention_config.indexer_kv_dtype fp8`.

### 5.1 Single-Node Deployment (PD Aggregation)

=== "950DT products"

    Use eight NPUs for TP8 with expert parallelism. In this mode one engine processes both Prefill and Decode, so the two phases share one scheduler and one KV cache. No `--kv-transfer-config` is required, unlike the PD disaggregation deployment in [Section 5.2](#52-pd-disaggregation-1p1d).

    ```bash
    export MODEL_PATH="/models/Hy4-Flash-FP8"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export VLLM_USE_V2_MODEL_RUNNER=1
    export PYTHONHASHSEED=0
    export HCCL_BUFFSIZE=1024
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 8000 \
        --served-model-name hy4-flash \
        --tool-call-parser hy_v4 \
        --reasoning-parser hy_v4 \
        --enable-auto-tool-choice \
        --trust-remote-code \
        --dtype bfloat16 \
        --tensor-parallel-size 8 \
        --data-parallel-size 1 \
        --enable-expert-parallel \
        --max-model-len 1048576 \
        --max-num-seqs 32 \
        --max-num-batched-tokens 4096 \
        --gpu-memory-utilization 0.85 \
        --kv-cache-dtype fp8 \
        --attention_config.indexer_kv_dtype fp8 \
        --engram-config '{
            "cpu_offload": true,
            "dp_shared_memory": false
        }' \
        --speculative-config '{
            "method": "dfly",
            "num_speculative_tokens": 5
        }' \
        --compilation-config '{
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY"
        }' \
        --additional-config '{
            "enable_mlapo": false,
            "enable_fused_mc2": 0,
            "enable_flashcomm1": false,
            "multistream_overlap_shared_expert": true,
            "ascend_compilation_config": {
                "enable_npugraph_ex": false
            }
        }' \
        --enable-prefix-caching \
        --no-disable-hybrid-kv-cache-manager \
        --async-scheduling \
        --seed 1024
    ```

    The single-node and PD Decode commands use `FULL_DECODE_ONLY` and let vLLM select the capture sizes and token limit.

### 5.2 PD Disaggregation (1P1D)

=== "950DT products"

    Use two 950DT hosts for one Prefill instance and one Decode instance (1P1D). Prefill runs DP4 on host P (NPUs 0–3), and Decode runs DP8 on host D (NPUs 0–7). Both roles use TP1 and EP, with one API endpoint per DP rank. The numbers four and eight refer to DP ranks, not separate Prefill or Decode instances.

    The scripts align with the [Hy4.1-Flash deployment](HY4.1-Flash.md#51-prefill-decode-disaggregation-with-kv-cache-pool-1p1d), with the KV cache pool settings omitted: Prefill runs eagerly; Decode uses shared Engram tables, `FULL_DECODE_ONLY` graphs, and five-token DFly. `MooncakeConnectorV2` transfers KV cache directly between the roles. This example does not require MemCache services or `AscendStoreConnector`.

    Both roles use the native FP8 checkpoint mounted at `/models/Hy4-Flash-FP8` in [Section 4.1](#41-docker-image-installation), so the scripts let vLLM detect quantization from `config.json`. For role-specific Ascend-quantized weights, mount the W4A4 Prefill and W4A8 Decode checkpoints at separate paths, set each script's `MODEL_PATH` and add `--quantization ascend` to both commands. Verify the image, checkpoints, memory capacity and KV transfer on the target hosts before serving traffic.

    Set `PREFILL_HOST_IP` and `DECODE_HOST_IP` to reachable data-network addresses in each terminal. The runtime must include MemFabric and device URMA support for direct KV transfer. Allow the API, DP RPC and per-rank KV ports below, plus the MemFabric configuration store range `42000`–`43000`, between hosts. HIXL 9.1.0 or later discovers UB endpoints automatically with `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`.

    | Role | Host / NPUs | TP / DP | API Ports | DP RPC Port | KV Port |
    | --- | --- | --- | --- | ---: | ---: |
    | Prefill | P / 0–3 | 1 / 4 | 19100–19103 | 25644 | 32000–32003 |
    | Decode | D / 0–7 | 1 / 8 | 19200–19207 | 25645 | 32100–32107 |
    | Coordinator | D | — | 18085 | — | — |

    Use [`launch_online_dp.py`](https://github.com/vllm-project/vllm-ascend/blob/main/examples/external_online_dp/launch_online_dp.py) from `examples/external_online_dp`. Work from that directory, or copy the launcher into the same working directory on both hosts. Save `env.sh` and each role's script beside the launcher.

    **1. Common environment — both hosts**

    Save `env.sh` on both hosts. Each role script sets the local IP and visible devices before sourcing it. On multi-NIC hosts, set `HCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` to the local data interface.

    ```bash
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

    MODEL_PATH="/models/Hy4-Flash-FP8"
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
        --served-model-name hy4-flash \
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
          "kv_buffer_device": "npu",
          "engine_id": "hy4-flash-prefill",
          "kv_load_failure_policy": "fail"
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

    MODEL_PATH="/models/Hy4-Flash-FP8"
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
        --served-model-name hy4-flash \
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
          "kv_buffer_device": "npu",
          "engine_id": "hy4-flash-decode",
          "kv_load_failure_policy": "fail"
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
    | `MooncakeConnectorV2` | Transfer KV cache directly from Prefill to Decode over MemFabric with `device_urma`, without a KV cache pool. |
    | `--speculative-config` | Enable five-token DFly on Decode. Prefill does not run DFly. |
    | `--compilation-config` | Use eager execution on Prefill and `FULL_DECODE_ONLY` on Decode. Check the resolved capture sizes and token cap in the startup log; five draft tokens can require six verification rows per request. |
    | `--additional-config` | Disable fused MC2 and FlashComm1; enable shared expert DP on Prefill and recompute scheduling on Decode. |

    Both roles use CCU_MS communication and `PYTHONHASHSEED=0`. Confirm that the runtime accepts the arguments before launching all ranks. After startup, check all workers and the coordinator:

    ```bash
    for port in {19100..19103}; do
        curl --fail "http://${PREFILL_HOST_IP}:${port}/health"
    done
    for port in {19200..19207}; do
        curl --fail "http://${DECODE_HOST_IP}:${port}/health"
    done
    curl --fail "http://${DECODE_HOST_IP}:18085/v1/models"
    ```

    Follow [Section 6](#6-functional-verification) to send a request through the coordinator.

## 6 Functional Verification

### 6.1 Text

The serving commands enable the `hy_v4` reasoning and tool call parsers and automatic tool choice.

For the single-node service, set `BASE_URL=http://127.0.0.1:8000`. For PD disaggregation, set `BASE_URL="http://${DECODE_HOST_IP}:18085"` in the client terminal and send requests to the coordinator:

```bash
curl "$BASE_URL/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{
        "model":"hy4-flash",
        "messages":[{"role":"user","content":"爱因斯坦的生日是？"}],
        "temperature":0.0,
        "max_tokens":1024,
        "stream":false
    }'
```

Example response excerpt (reasoning text and unrelated fields omitted):

```json
{
  "model": "hy4-flash",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "阿尔伯特·爱因斯坦（Albert Einstein）的生日是 **1879年3月14日**（他于1955年4月18日去世）。"
      },
      "finish_reason": "stop"
    }
  ]
}
```

### 6.2 Single Image

Use the single-node visual service from [Section 5.1](#51-single-node-deployment-pd-aggregation):

```bash
export IMAGE_PATH=/path/to/image.png
export BASE_URL=http://127.0.0.1:8000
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
    model="hy4-flash",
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

Prepare the AIME2026 and GPQA-Diamond datasets and set their local paths. For PD disaggregation, set `API_URL="http://${DECODE_HOST_IP}:18085/v1"` instead of the single-node URL below. Run each dataset once with concurrency 16:

```bash
export API_URL=http://127.0.0.1:8000/v1
export AIME_DATA_PATH=/datasets/aime26
export GPQA_DATA_PATH=/datasets/gpqa_diamond
export EVAL_DIR=/workspace/hy4flash-evaluation

for dataset in aime26 gpqa_diamond; do
    if [ "$dataset" = aime26 ]; then
        data_path="$AIME_DATA_PATH"
    else
        data_path="$GPQA_DATA_PATH"
    fi
    dataset_args=$(python - "$dataset" "$data_path" <<'PY'
import json
import sys

print(json.dumps({sys.argv[1]: {"local_path": sys.argv[2]}}))
PY
)
    evalscope eval \
        --model hy4-flash \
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
            "max_tokens": 131072,
            "stream": true,
            "timeout": 1800
        }' \
        --work-dir "$EVAL_DIR/$dataset" \
        --no-timestamp
done
```

### 7.2 Text Evaluation

The following results use the TP8 + EP service with FP8 weights, BF16 computation, FP8 KV, and DFly 5, with prefix caching and asynchronous scheduling enabled. They were collected with `max-model-len 131072`; the deployment examples now use `1048576`, so raise the limit for longer-context evaluation.

| Dataset | Hardware | Score | max-model-len | max-num-seqs | max_out_len | batch_size | generation_kwargs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AIME2026 | Ascend 950DT | 29/30 (96.67%) | 131072 | 32 | 131072 | 16 | temperature=0.9, top_p=1.0, top_k=-1 |
| GPQA-Diamond | Ascend 950DT | 182/198 (91.92%) | 131072 | 32 | 131072 | 16 | temperature=0.9, top_p=1.0, top_k=-1 |

## 8 Performance Evaluation

### 8.1 Using vLLM Bench

Run the following benchmark against the single-node service on port `8000`. For PD disaggregation, replace `--base-url` with `"http://${DECODE_HOST_IP}:18085"`:

```bash
export MODEL_PATH="/models/Hy4-Flash-FP8"
mkdir -p /workspace/hy4flash-benchmarks
vllm bench serve \
    --backend openai \
    --base-url http://127.0.0.1:8000 \
    --endpoint /v1/completions \
    --model "$MODEL_PATH" \
    --served-model-name hy4-flash \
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
    --result-dir /workspace/hy4flash-benchmarks
```

## 9 Performance Tuning

### 9.1 Recommended Configurations

| Configuration | Single Node | Prefill | Decode |
| --- | --- | --- | --- |
| TP / DP | 8 / 1 | 1 / 4 | 1 / 8 |
| max-model-len | 1048576 | 1048576 | 1048576 |
| max-num-seqs | 32 | 128 | 128 |
| max-num-batched-tokens | 4096 | 4096 | 4096 |
| gpu-memory-utilization | 0.85 | 0.85 | 0.85 |
| KV cache | FP8 | FP8 | FP8 |
| Prefix caching | Enabled | Enabled | Enabled |
| Hybrid KV cache manager | Enabled | Enabled | Enabled |
| Graph mode | FULL_DECODE_ONLY | NONE | FULL_DECODE_ONLY |
| DFly speculative tokens | 5 | Disabled | 5 |
| Engram CPU offload | Enabled | Enabled | Enabled |

In the 1P1D configuration, the MindIE Motor Coordinator on host D listens on port `18085` and routes requests to the four Prefill rank endpoints (`19100`–`19103`) on host P and eight Decode rank endpoints (`19200`–`19207`) on host D.

### 9.2 Tuning Guidelines

Keep the `prefill` and `decode` topology declarations consistent in both roles' `--kv-transfer-config`; the declarations must match Prefill DP4 and Decode DP8. PD aggregation runs both phases in one engine and has no KV transfer to tune. For general tuning methods, refer to [Optimization and Tuning](../../developer_guide/performance_and_debug/optimization_and_tuning.md).

## 10 FAQ

For common environment and installation issues, refer to the [Public FAQs](../../faqs.md).

### 10.1 Engram Tables Are Replicated Across DP Ranks

**Symptom:** Host-memory use increases when starting Prefill DP4 or Decode DP8.

**Resolution:** Keep `"cpu_offload":true` and `"dp_shared_memory":true` in both roles' `--engram-config`. Prefill runs DP4 and Decode runs DP8, so both roles share the Engram tables across their local DP ranks, as shown in [Section 5.2](#52-pd-disaggregation-1p1d).

### 10.2 Model Loading Is Still in Progress or Startup Fails

Follow the Prefill and Decode launcher output while weights load and Decode graphs are captured. Start the Coordinator after all twelve engine endpoints report `Application startup complete` and their `/health` endpoints return `200`.

If a service exits, inspect its first error and check the model/source paths, visible NPUs, Engram configuration, and the HIXL settings in the corresponding role script. Automatic endpoint discovery requires HIXL 9.1.0 or later and `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`; `ascend_local_comm_res_path` applies only when you use manual endpoint files.
