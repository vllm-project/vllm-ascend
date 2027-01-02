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

Hy4-Flash is supported on 950DT products. Section 5 uses Ascend W4A8 weights for single-node serving and Decode, and W4A4 weights for Prefill. Both roles use BF16 computation and FP8 KV caches.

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

Download the complete checkpoint for each role, including the tokenizer, processor, quantization metadata, Engram tables and DFly weights.

| Checkpoint | Deployment | Download |
| --- | --- | --- |
| W4A8 | Single node (5.1) and Decode (5.2) | [Hy4-flash-w4a8c8-mxfp](https://modelscope.cn/models/Eco-Tech/Hy4-flash-w4a8c8-mxfp) |
| W4A4 | Prefill (5.2) | [Hy4-flash-w4a4c8-mxfp4](https://modelscope.cn/models/Eco-Tech/Hy4-flash-w4a4c8-mxfp4) |

Set `MODEL_DIR` in Section 4.1 to the directory containing `config.json` on each host. The container mounts that directory read-only at `/models/hy4-flash`. Use a separate container for each role.

### 3.2 Verify Multi-node Communication

Prepare the NPU interconnect by following [Verify inter-node connectivity](../features/pd_disaggregation_mooncake_multi_node.md#2-network-preparation-and-verification).

Section 5.2 uses HIXL 9.1.0 or later with `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'` on both hosts for automatic UB endpoint discovery. If your cluster provides endpoint files explicitly, mount their directory read-only and configure `ascend_local_comm_res_path` for each role.

## 4 Installation

### 4.1 Docker Image Installation

Choose the Hy4-Flash image for your container environment:

| Image Variant | Image |
| --- | --- |
| Ubuntu | [quay.io/ascend/vllm-ascend:hy4-flash-a5](https://quay.io/repository/ascend/vllm-ascend?tab=tags&tag=hy4.1-flash-a5) |
| openEuler | [quay.io/ascend/vllm-ascend:hy4-flash-a5-openeuler](https://quay.io/repository/ascend/vllm-ascend?tab=tags&tag=hy4.1-flash-a5-openeuler) |

Run the following on each host. Set `MODEL_DIR` to the W4A8 directory for single-node serving or Decode, or to the W4A4 directory for Prefill. Use a unique container name on each host.

```bash
export IMAGE="<IMAGE>"
export CONTAINER_NAME=hy4_flash
export MODEL_DIR="<LOCAL_CHECKPOINT_DIRECTORY>"
export WORK_DIR="<DEPLOYMENT_DIRECTORY>"
mkdir -p "$WORK_DIR"

docker run \
    -it \
    --name "$CONTAINER_NAME" \
    --network host \
    --ipc host \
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
    -v "$MODEL_DIR":/models/hy4-flash:ro \
    -v "$WORK_DIR":/workspace \
    -w /workspace \
    "$IMAGE" \
    bash
```

Run the serving commands in Section 5 inside the container. For the remaining environment requirements, refer to [Installation](../../getting_started/installation.md).

## 5 Online Service Deployment

For standard `vllm serve` arguments, refer to [Serving Arguments](https://docs.vllm.ai/en/latest/cli/serve/#arguments). For Ascend-specific options, refer to [Additional Configuration](../../user_guide/configuration/additional_config.md) and [Environment Variables](../../user_guide/configuration/env_vars.md).

All three commands explicitly enable hybrid KV cache management with `--no-disable-hybrid-kv-cache-manager` and prefix reuse with `--enable-prefix-caching`. The indexer cache dtype defaults to `auto` independently of `--kv-cache-dtype`. To request FP8 on builds with a configurable indexer cache, each command sets `--attention_config.indexer_kv_dtype fp8`.

The Prefill and Decode scripts in Section 5.2 set `HCCL_IF_IP` to the vLLM host address. If your cluster uses a separate HCCL interface, set `HCCL_IF_IP` in each role script to the local address on that interface. Both scripts use `HCCL_BUFFSIZE=1024` and a 180-second connection timeout (`HCCL_CONNECT_TIMEOUT=180`). Adjust these values to suit your cluster.

### 5.1 Single-Node Deployment (PD Aggregation)

=== "950DT products"

    Use eight NPUs for TP8 with expert parallelism. In this mode one engine processes both Prefill and Decode, so the two phases share one scheduler and one KV cache. No `--kv-transfer-config` is required, unlike the PD disaggregation deployment in [Section 5.2](#52-pd-disaggregation-1p1d).

    ```bash
    export HCCL_OP_EXPANSION_MODE=CCU_MS HCCL_USE_NET_LAYER=0
    export MODEL_PATH="/models/hy4-flash"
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
        --quantization ascend \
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

    The single-node command lets vLLM choose the capture sizes.

### 5.2 PD Disaggregation (1P1D)

=== "950DT products"

    Use the vLLM and vLLM Ascend code bundled in the image on both hosts. The role scripts use the same mount point with different checkpoints.

    The following configuration uses two hosts for 1P1D. Prefill runs four DP ranks on host P and Decode runs eight DP ranks on host D, both with TP1, so both roles expose one API endpoint per rank. Prefill runs in eager mode; Decode uses shared Engram tables, FULL decode graphs, and five-token DFly. KV cache is transferred from Prefill to Decode through `MooncakeConnectorV2` over MemFabric, and the MindIE Motor Coordinator serves the OpenAI-compatible endpoint on port `8000`. HIXL 9.1.0 or later discovers the UB endpoints automatically; `ASCEND_LOCAL_COMM_RES` in both scripts selects this mode.

    Mount W4A4 on P and W4A8 on D as described in Section 4.1. Both commands use `--quantization ascend`. Each host resolves `/models/hy4-flash` to its own checkpoint.

    | Role | Host / NPUs | TP | DP | API Ports | Local DP RPC Port | KV Base Port |
    | --- | --- | ---: | ---: | --- | ---: | ---: |
    | Prefill | P / 0–3 | 1 | 4 | 8100–8103 | 15644 | 30000 |
    | Decode | D / 0–7 | 1 | 8 | 8200–8207 | 15645 | 30100 |
    | Coordinator | D | — | — | 8000 | — | — |

    The table gives example port assignments. For this TP1 topology, Mooncake allocates one handshake port per DP rank starting at `kv_port`, followed by one scheduler port per rank. The resulting handshake and scheduler ranges are `30000–30003` and `30004–30007` on P, and `30100–30107` and `30108–30115` on D. When choosing different base ports, reserve the corresponding ranges for communication between the two hosts.

    Both role scripts select MemFabric ports from `42000` through `43000` and enable UBoE with `MF_DEVICE_URMA_ENABLE_UBOE=1`. Allow the selected range between hosts. If your cluster uses a different range, update `MF_CONFIG_STORE_PORT_START` and `MF_CONFIG_STORE_PORT_END` in the scripts. For a native UB network, omit the UBoE override.

    The role scripts assign each DP rank a separate HCCL port range. They set `HCCL_IF_BASE_PORT` to the role’s base port (48600 on P, 47600 on D) plus 100 times the DP rank (`$4`). Adjust the base and stride if those ranges are already in use on the host.

    The examples use the shared launcher [`examples/external_online_dp/launch_online_dp.py`](https://github.com/vllm-project/vllm-ascend/blob/main/examples/external_online_dp/launch_online_dp.py). It starts one `vllm serve` process per local DP rank and passes the rank-specific device, API port, DP rank, and parallelism values to the role template. Copy the launcher to the working directory, or run the commands below from `examples/external_online_dp`, and save both role templates in that directory.

    **Prefill Node (P)**

    Save the following as `run_prefill.sh`:

    ```bash
    #!/usr/bin/env bash
    set -euo pipefail

    MODEL_PATH="/models/hy4-flash"
    export VLLM_HOST_IP="${PREFILL_HOST_IP}"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
    export HCCL_IF_BASE_PORT=$((48600 + 100 * ${4:-0}))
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

    exec vllm serve "$MODEL_PATH" \
        --quantization ascend \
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
          "kv_port": 30000,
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

    **Decode Node (D)**

    Save the following as `run_decode.sh`:

    ```bash
    #!/usr/bin/env bash
    set -euo pipefail

    MODEL_PATH="/models/hy4-flash"
    export VLLM_HOST_IP="${DECODE_HOST_IP}"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export HCCL_IF_BASE_PORT=$((47600 + 100 * ${4:-0}))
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

    exec vllm serve "$MODEL_PATH" \
        --quantization ascend \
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
          "kv_port": 30100,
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

    Check the resolved graph sizes in the engine startup log. With five DFly draft tokens, a full decode step can use six tokens per request. Capturing 128 requests in one graph would require at least 768 tokens.

    **KV transfer and tuning**

    - `MooncakeConnectorV2` supports hybrid KV cache management. Keep the cache dtypes, hybrid cache settings and topology declarations consistent across Prefill and Decode.
    - Both roles disable fused MC2 and FlashComm1. Shared expert DP requires expert parallelism and TP greater than one, so `enable_shared_expert_dp` has no effect on these TP1 ranks.

    **Start the services**

    Run the launchers in separate terminals from the directory containing `launch_online_dp.py` and the role templates. Set `PREFILL_HOST_IP` and `DECODE_HOST_IP` to addresses reachable between the hosts. Each DP group uses its own host's loopback address for local RPC. The Coordinator needs access to all twelve rank APIs, and clients need access to the Coordinator on port `8000`. If you change the API ports, update the Coordinator endpoint lists and readiness checks to match.

    Start the Prefill group on host P (NPUs 0–3, API ports 8100–8103):

    ```bash
    export PREFILL_HOST_IP="<PREFILL_HOST_IP>"
    python3 ./launch_online_dp.py --template ./run_prefill.sh \
        --dp-size 4 --dp-size-local 4 --dp-rank-start 0 \
        --dp-address 127.0.0.1 --dp-rpc-port 15644 --vllm-start-port 8100 \
        --tp-size 1 --pcp-size 1 --pp-size 1
    ```

    Start the Decode group on host D (NPUs 0–7, API ports 8200–8207):

    ```bash
    export DECODE_HOST_IP="<DECODE_HOST_IP>"
    python3 ./launch_online_dp.py --template ./run_decode.sh \
        --dp-size 8 --dp-size-local 8 --dp-rank-start 0 \
        --dp-address 127.0.0.1 --dp-rpc-port 15645 --vllm-start-port 8200 \
        --tp-size 1 --pcp-size 1 --pp-size 1
    ```

    **Coordinator**

    PD disaggregation uses the MindIE Motor Coordinator to route requests across the Prefill and Decode DP groups. The `mindie-motor-coord` package, which provides `python3 -m coord`, is installed as a vllm-ascend dependency; verify it with `python3 -m coord --help`. See [Deploy vLLM Ascend with MindIE Motor](../../user_guide/deployment_guide/using_mindie_motor.md) for the deployment overview. On host D, save the following as `run_coordinator.sh`:

    ```bash
    #!/usr/bin/env bash
    set -euo pipefail

    exec python3 -m coord --startup-timeout 1500 \
        --host "${DECODE_HOST_IP}" \
        --port 8000 \
        --prefill "${PREFILL_HOST_IP}:8100,8101,8102,8103" \
        --decode "${DECODE_HOST_IP}:8200,8201,8202,8203,8204,8205,8206,8207"
    ```

    The Coordinator uses its default management, observability and worker metaserver ports; no JSON configuration file is required unless those ports must be overridden. Bind to `DECODE_HOST_IP` for clients on other hosts. Use `--host 127.0.0.1` only when all inference clients run in the same network namespace as the Coordinator.

    Start the Coordinator after all twelve engine endpoints report `Application startup complete`:

    ```bash
    export PREFILL_HOST_IP="<PREFILL_HOST_IP>"
    export DECODE_HOST_IP="<DECODE_HOST_IP>"
    bash run_coordinator.sh
    ```

    If MindIE Motor is installed as a package, `python3 -m motor.coord` is equivalent to `python3 -m coord`.

    Send requests to the Coordinator on port `8000`.

    Check readiness:

    ```bash
    for port in {8100..8103}; do
        curl --fail "http://${PREFILL_HOST_IP}:${port}/health"
    done
    for port in {8200..8207}; do
        curl --fail "http://${DECODE_HOST_IP}:${port}/health"
    done
    curl --fail "http://${DECODE_HOST_IP}:8000/v1/models"
    ```

## 6 Functional Verification

### 6.1 Text

The serving commands enable the `hy_v4` reasoning and tool call parsers and automatic tool choice.

For the single-node service, set `BASE_URL=http://127.0.0.1:8000`. For PD disaggregation, set `BASE_URL="http://${DECODE_HOST_IP}:8000"` in the client terminal and send requests to the Coordinator:

```bash
export BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
curl --fail --silent --show-error "$BASE_URL/v1/chat/completions" \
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

Set `BASE_URL` to the same endpoint as in Section 6.1. Run the client with the OpenAI Python package installed and a local PNG or JPEG file.

```bash
export IMAGE_PATH=/path/to/image.png
export BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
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

Prepare the AIME2026 and GPQA-Diamond datasets and set their local paths. For PD disaggregation, set `API_URL="http://${DECODE_HOST_IP}:8000/v1"` instead of the single-node URL below. Run each dataset once with concurrency 16:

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

The following table shows the evaluation results with `max-model-len 131072`.

| Dataset | Hardware | Score | max-model-len | max-num-seqs | max_out_len | batch_size | generation_kwargs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AIME2026 | Ascend 950DT | 29/30 (96.67%) | 131072 | 32 | 131072 | 16 | temperature=0.9, top_p=1.0, top_k=-1 |
| GPQA-Diamond | Ascend 950DT | 182/198 (91.92%) | 131072 | 32 | 131072 | 16 | temperature=0.9, top_p=1.0, top_k=-1 |

## 8 Performance Evaluation

### 8.1 Using vLLM Bench

Run the following benchmark against the single-node service on port `8000`. For PD disaggregation, replace `--base-url` with `"http://${DECODE_HOST_IP}:8000"`:

```bash
export MODEL_PATH="/models/hy4-flash"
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

In the 1P1D configuration, the MindIE Motor Coordinator on host D listens on port `8000` and routes requests to the four Prefill rank endpoints (`8100`–`8103`) on host P and eight Decode rank endpoints (`8200`–`8207`) on host D.

### 9.2 Tuning Guidelines

Keep the `prefill` and `decode` topology declarations consistent in both roles' `--kv-transfer-config`; the declarations must match Prefill DP4 and Decode DP8. PD aggregation runs both phases in one engine and has no KV transfer to tune. For general tuning methods, refer to [Optimization and Tuning](../../developer_guide/performance_and_debug/optimization_and_tuning.md).

## 10 FAQ

For common environment and installation issues, refer to the [Public FAQs](../../faqs.md).

### 10.1 Engram Tables Are Replicated Across DP Ranks

**Symptom:** Host-memory use increases when starting DP8.

**Resolution:** Keep `"cpu_offload":true` and `"dp_shared_memory":true` in both roles' `--engram-config`. Decode shares the Engram tables across its eight local DP ranks, as shown in [Section 5.2](#52-pd-disaggregation-1p1d).

### 10.2 Model Loading Is Still in Progress or Startup Fails

Follow the Prefill and Decode launcher output while weights load and Decode graphs are captured. Start the Coordinator after all twelve engine endpoints report `Application startup complete` and their `/health` endpoints return `200`.

If a service exits, inspect its first error and check the model/source paths, visible NPUs, Engram configuration, and the HIXL settings in the corresponding role script. Automatic endpoint discovery requires HIXL 9.1.0 or later and `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`; `ascend_local_comm_res_path` applies only when you use manual endpoint files.

## 11 Ascend 910B (Atlas A2)

On Atlas A2 (Ascend 910B2C), the HY4 Flash text route supports eager execution with:

- **Unquantized BF16** (`--dtype bfloat16 --kv-cache-dtype auto`) and **unquantized FP16** (`--dtype float16 --kv-cache-dtype auto`);
- **Symmetric dynamic W8A8 INT8** (`compressed-tensors`, `format="int-quantized"`, per-channel INT8 weights and per-token dynamic INT8 activations) with `--dtype bfloat16 --kv-cache-dtype auto`.

For long-context execution on A2 where native FP8 E4M3FN kernels are unavailable, `FlashIndexPool` applies the Hadamard transform and E4M3FN rounding in FP32, and absorbed MLA dequantizes processed W8A8 `kv_b_proj` weights using their per-output `weight_scale_fp32` scales.

Example eager text-only launch on 16 Ascend 910B2C devices (BF16 or W8A8 INT8):

```bash
vllm serve "$MODEL" --host 127.0.0.1 --served-model-name hy4 \
  --data-parallel-size 4 --tensor-parallel-size 4 --enable-expert-parallel \
  --dtype bfloat16 --max-model-len 32768 --max-num-seqs 32 \
  --max-num-batched-tokens 4096 --enforce-eager \
  --engram-config '{"cpu_offload":true}' --limit-mm-per-prompt '{"image":0,"video":0}' \
  --load-format safetensors
```
