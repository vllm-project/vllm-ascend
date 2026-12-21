# Hy4-Flash

## 1 Introduction

!!! note

    The "PD Separation Deployment" mentioned in this document is provided only as an example/reference design to demonstrate the basic process of deploying Prefill and Decode in separated mode. It is not recommended for use in the production environment.

    **For the production environment on the customer side, [MindIE Motor](https://www.hiascend.com/document/detail/en/mindie/latest/quickstart/docs/en/user_guide/quick_start.md) + vLLM-Ascend is recommended.**

This release has been validated only on 950DT products. A2 and A3 have not yet been validated; support is planned for future releases.

Hy4-Flash is a Mixture-of-Experts model with sliding-window attention, IndexPool sparse attention, iHC, and Engram conditional memory. The checkpoint has 42 language-model layers and an embedded five-layer DFly draft for speculative decoding.

This document covers environment and model preparation, single-node PD aggregation, PD disaggregation, functional verification, accuracy and performance evaluation, and performance tuning on 950DT products.

## 2 Supported Features

Refer to the [Supported Models](../../user_guide/support_matrix/supported_models.md) page for the support matrix and the [Feature Guide](../../user_guide/feature_guide/index.md) for feature configuration.

The deployment scripts use native FP8 weights, BF16 computation, FP8 KV cache, expert parallelism, and Model Runner V2. The Decode service enables five-token DFly speculative decoding. All serving examples enable prefix caching. The single-node example runs PD aggregation and enables asynchronous scheduling; the PD example runs Prefill and Decode as separate DP groups.

## 3 Prerequisites

### 3.1 Model Weight

Prepare the Hy4-Flash FP8 checkpoint, including its tokenizer, model configuration, Engram tables, and embedded DFly weights.

| Weight Version | Deployment | Download Links |
| --- | --- | --- |
| Hy4-Flash FP8 | 950DT products | [ModelScope](https://modelscope.cn/models/Tencent-Hunyuan/Hy4-flash-FP8) |

Download the complete checkpoint to a local directory on each deployment host. In Section 4.1, replace `<HY4_FLASH_FP8_PATH>` with that host directory. The container mounts it at `/models/Hy4-Flash-FP8`, which is the model path used by the serving and benchmark commands below.

The validation reported here covers the FP8 checkpoint on the dedicated `hy4-flash-a5-openeuler` image. Use the images in [Section 4.1](#41-docker-image-installation) for the FP8 examples.

The [quantized Hy4 Flash recipe](https://github.com/vllm-project/vllm-ascend/blob/f5fed6b293ca7dc8a61757d1165f67f4152228fa/recipes/overlays/tencent/Hy4-flash.yaml) uses `nightly-main-a5` for single-host W4A8 (DP8) or two-host W4A4 Prefill and W4A8 Decode (P4D8). This tutorial does not validate that image or those checkpoints on TP8 or single-host P4D4.

### 3.2 Verify Multi-node Communication

Prepare the NPU interconnect by following [Verify inter-node connectivity](../features/pd_disaggregation_mooncake_multi_node.md#verify-multi-node-communication-environment).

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

#### Experimental external prefix caching

To test whole-block reuse on the single-node service, configure a dedicated Mooncake Store, set `MOONCAKE_CONFIG_PATH` to its local configuration file and append the following argument to the command above.

```bash
--kv-transfer-config '{
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "mooncake",
        "use_layerwise": false,
        "discard_partial_chunks": true,
        "load_async": false
    }
}'
```

Keep the hybrid KV cache manager enabled. Transfer the complete packed rows, including IndexPool keys and position coordinates. For shared MemCache, change the backend to `memcache`, set `MMC_LOCAL_CONFIG_PATH` and include `store_tp_size` and an explicit `cache_prefix` in the connector options. Use a fresh prefix for each weight or layout revision. Shared reads must be synchronous. All full-attention pages and the live sliding window must be present at the same prefix boundary.

For a combined PD and Store deployment, use a `MultiConnector` with one pull-mode `MooncakeConnectorV2` and one `AscendStoreConnector`. Set the PD role on the Mooncake child. Layerwise transfer and publication of incomplete blocks are unsupported.

This path is experimental. Validate the target weights and backend before deployment. Concurrent greedy requests can produce different token IDs for the same input. The Ascend changes alone do not guarantee exact replay. The paired vLLM scheduler used for the single-request tests also limits short suffix hits and suppresses draft padding on one-token prompt tails. Mooncake and combined PD deployments have not been validated in these tests. In an isolated service, compare greedy output token IDs before and after clearing only the local prefix cache. Verify external hits and completed Store reads. A local cache hit alone does not exercise the transfer path.

### 5.2 PD Disaggregation (1P1D)

=== "950DT products"

    Set `MODEL_PATH`, `VLLM_PATH`, and `VLLM_ASCEND_PATH` for the serving environment.

    The following configuration uses eight NPUs on one host. Prefill and Decode each run four DP ranks with TP1, so both roles expose one API endpoint per rank. Prefill runs in eager mode; Decode uses shared Engram tables, FULL decode graphs, and five-token DFly. KV cache is transferred from Prefill to Decode through `MooncakeConnectorV2`, and the MindIE Motor coordinator serves the OpenAI-compatible endpoint on port `8000`. HIXL 9.1.0 or later discovers the UB endpoints automatically; `ASCEND_LOCAL_COMM_RES` in both scripts selects this mode.

    Both roles use the same FP8 checkpoint, which vLLM detects from `config.json`. To try Ascend-quantized weights, mount the W4A4 Prefill and W4A8 Decode checkpoints at separate paths, set each script's `MODEL_PATH` to its own checkpoint and add `--quantization ascend` to both commands. Verify image compatibility, memory capacity and KV transfer on the target host before serving traffic.

    | Role | NPUs | TP | DP | API Ports | DP RPC Port | KV Port |
    | --- | --- | ---: | ---: | --- | ---: | ---: |
    | Prefill | 0–3 | 1 | 4 | 8100–8103 | 15644 | 30000 |
    | Decode | 4–7 | 1 | 4 | 8200–8203 | 15645 | 30100 |
    | Coordinator | — | — | — | 8000 | — | — |

    The examples use the shared launcher [`examples/external_online_dp/launch_online_dp.py`](https://github.com/vllm-project/vllm-ascend/blob/main/examples/external_online_dp/launch_online_dp.py). It starts one `vllm serve` process per local DP rank and passes the rank-specific device, API port, DP rank, and parallelism values to the role template. Copy the launcher to the working directory, or run the commands below from `examples/external_online_dp`, and save both role templates in that directory.

    **Prefill Node (P)**

    Save the following as `run_prefill.sh`:

    ```bash
    #!/usr/bin/env bash
    set -euo pipefail

    # Set these paths for the serving environment.
    MODEL_PATH="/models/Hy4-Flash-FP8"
    VLLM_PATH="<VLLM_SOURCE_DIRECTORY>"
    VLLM_ASCEND_PATH="<VLLM_ASCEND_SOURCE_DIRECTORY>"

    export PYTHONPATH="${VLLM_PATH}:${VLLM_ASCEND_PATH}${PYTHONPATH:+:${PYTHONPATH}}"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
    export VLLM_HOST_IP=127.0.0.1
    export HCCL_BUFFSIZE=1024
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export VLLM_LOGGING_LEVEL=INFO
    export VLLM_USE_V2_MODEL_RUNNER=1
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export HCCL_IF_BASE_PORT=$((48600 + ${4:-0} * 100))

    exec vllm serve "$MODEL_PATH" \
        --host 127.0.0.1 \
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
            "engine_id": "hy4-flash-prefill",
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
                    "dp_size": 4,
                    "pp_size": 1,
                    "pcp_size": 1,
                    "dcp_size": 1
                }
            }
        }' \
        --additional-config '{
            "enable_mlapo": false,
            "enable_fused_mc2": 0,
            "multistream_overlap_shared_expert": true,
            "enable_flashcomm1": false,
            "ascend_compilation_config": {"enable_npugraph_ex": false}
        }'
    ```

    **Decode Node (D)**

    Save the following as `run_decode.sh`:

    ```bash
    #!/usr/bin/env bash
    set -euo pipefail

    # Set these paths for the serving environment.
    MODEL_PATH="/models/Hy4-Flash-FP8"
    VLLM_PATH="<VLLM_SOURCE_DIRECTORY>"
    VLLM_ASCEND_PATH="<VLLM_ASCEND_SOURCE_DIRECTORY>"

    export PYTHONPATH="${VLLM_PATH}:${VLLM_ASCEND_PATH}${PYTHONPATH:+:${PYTHONPATH}}"
    export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
    export VLLM_HOST_IP=127.0.0.1
    export HCCL_BUFFSIZE=1024
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export VLLM_LOGGING_LEVEL=INFO
    export VLLM_USE_V2_MODEL_RUNNER=1
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export HCCL_OP_EXPANSION_MODE=AIV
    export PYTHONHASHSEED=0
    export HCCL_IF_BASE_PORT=$((47600 + ${4:-0} * 100))

    exec vllm serve "$MODEL_PATH" \
        --host 127.0.0.1 \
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
            "cudagraph_mode": "FULL_DECODE_ONLY"
        }' \
        --speculative-config '{
            "method": "dfly",
            "num_speculative_tokens": 5
        }' \
        --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_consumer",
            "kv_port": 30100,
            "engine_id": "hy4-flash-decode",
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
                    "dp_size": 4,
                    "pp_size": 1,
                    "pcp_size": 1,
                    "dcp_size": 1
                }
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

    Check the resolved graph sizes in the engine startup log. With five DFly draft tokens, a full decode step can use six tokens per request. Capturing 128 requests in one graph would require at least 768 tokens.

    **KV transfer and tuning**

    - `MooncakeConnectorV2` supports hybrid KV cache management. Keep the cache dtypes, hybrid cache settings and topology declarations consistent across Prefill and Decode.
    - Both roles disable fused MC2 and FlashComm1. Shared expert DP requires expert parallelism and TP greater than one, so `enable_shared_expert_dp` has no effect on these TP1 ranks.
    - Decode uses `HCCL_OP_EXPANSION_MODE=AIV`, `PYTHONHASHSEED=0` and recompute scheduling as optional tuning settings. The image defaults have not been validated for W4A8 Decode on P4D4.

    **Start the services**

    Run the following in separate terminals from the directory containing `launch_online_dp.py` and the two role templates. The Prefill and Decode DP groups rendezvous through `127.0.0.1` on different RPC ports.

    Start the Prefill group (NPUs 0–3, API ports 8100–8103):

    ```bash
    python3 ./launch_online_dp.py --template ./run_prefill.sh \
        --dp-size 4 --dp-size-local 4 --dp-rank-start 0 \
        --dp-address 127.0.0.1 --dp-rpc-port 15644 --vllm-start-port 8100 \
        --tp-size 1 --pcp-size 1 --pp-size 1
    ```

    Start the Decode group (NPUs 4–7, API ports 8200–8203):

    ```bash
    python3 ./launch_online_dp.py --template ./run_decode.sh \
        --dp-size 4 --dp-size-local 4 --dp-rank-start 0 \
        --dp-address 127.0.0.1 --dp-rpc-port 15645 --vllm-start-port 8200 \
        --tp-size 1 --pcp-size 1 --pp-size 1
    ```

    **Coordinator**

    PD disaggregation uses the MindIE Motor coordinator to route requests across the Prefill and Decode DP groups. The `mindie-motor-coord` package, which provides `python3 -m coord`, is installed as a vllm-ascend dependency; verify it with `python3 -m coord --help`. See [Deploy vLLM Ascend with MindIE Motor](../../user_guide/deployment_guide/using_mindie_motor.md) for the deployment overview. Save the following as `run_coordinator.sh`:

    ```bash
    #!/usr/bin/env bash
    set -euo pipefail

    exec python3 -m coord \
        --host 127.0.0.1 \
        --port 8000 \
        --prefill 127.0.0.1:8100,8101,8102,8103 \
        --decode 127.0.0.1:8200,8201,8202,8203
    ```

    Start the coordinator after all eight engine endpoints report `Application startup complete`:

    ```bash
    bash run_coordinator.sh
    ```

    If MindIE Motor is installed as a package, `python3 -m motor.coord` is equivalent to `python3 -m coord`.

    Send requests to the coordinator on port `8000`.

    Check readiness:

    ```bash
    for port in 8100 8101 8102 8103 8200 8201 8202 8203; do
        curl --fail "http://127.0.0.1:${port}/health"
    done
    curl --fail http://127.0.0.1:8000/v1/models
    ```

## 6 Functional Verification

### 6.1 Text

The serving commands enable the `hy_v4` reasoning and tool call parsers and automatic tool choice.

Send requests to port `8000` for either the single-node service or the PD coordinator:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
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

Prepare the AIME2026 and GPQA-Diamond datasets and set their local paths. Run each dataset once with concurrency 16:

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

Run the following benchmark against the service on port `8000`:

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
| TP / DP | 8 / 1 | 1 / 4 | 1 / 4 |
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

In the PD configuration, the MindIE Motor coordinator listens on port `8000` and routes requests to the four Prefill endpoints (`8100`–`8103`) and four Decode endpoints (`8200`–`8203`).

### 9.2 Tuning Guidelines

Keep the `prefill` and `decode` topology declarations consistent in both roles' `--kv-transfer-config`; the declarations must match the four-rank DP layout on each side. PD aggregation runs both phases in one engine and has no KV transfer to tune. For general tuning methods, refer to [Optimization and Tuning](../../developer_guide/performance_and_debug/optimization_and_tuning.md).

## 10 FAQ

For common environment and installation issues, refer to the [Public FAQs](../../faqs.md).

### 10.1 Engram Tables Are Replicated Across DP Ranks

**Symptom:** Host-memory use increases when starting DP4 on either role.

**Resolution:** Keep `"cpu_offload":true` and `"dp_shared_memory":true` in both roles' `--engram-config`. Prefill and Decode both run DP4, so both roles share the Engram tables across their local DP ranks, as shown in [Section 5.2](#52-pd-disaggregation-1p1d).

### 10.2 Model Loading Is Still in Progress or Startup Fails

Follow the Prefill and Decode launcher output while weights load and Decode graphs are captured. Start the coordinator after all eight engine endpoints report `Application startup complete` and their `/health` endpoints return `200`.

If a service exits, inspect its first error and check the model/source paths, visible NPUs, Engram configuration, and the HIXL settings in the corresponding role script. Automatic endpoint discovery requires HIXL 9.1.0 or later and `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`; `ascend_local_comm_res_path` applies only when you use manual endpoint files.
