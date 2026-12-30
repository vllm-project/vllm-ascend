# Mistral Large 4 (Experimental)

## 1 Introduction

Mistral Large 4 combines Multi-Head Latent Attention (MLA) with DeepSeek Sparse Attention (DSA). It uses SSMax to scale queries by token position and LeRoPE to adjust rotary embedding frequencies using learned parameters. This multimodal mixture-of-experts model has about one trillion parameters and activates 52 billion parameters per token. It shares the KV cache across layers and includes a DSpark draft head for speculative decoding.

Support is **experimental** and limited to 950DT products. A2 and A3 series are not supported.

Mistral Large 4 is supported in **vLLM Ascend `main` branch, commit `d49e917a1`**, on December 22, 2026 and later.

This guide covers environment and model preparation, two-node Prefill-Decode (PD) colocation, four-node PD disaggregation, functional verification, accuracy and performance evaluation, and performance tuning.

## 2 Supported Features

Refer to [Supported Features List](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/support_matrix/supported_models.html) to get the model's supported feature matrix.

Refer to [Feature Guide](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/index.html) to get the feature's configuration.

## 3 Prerequisites

### 3.1 Model Weight

| Checkpoint | Hardware | Deployment | Download | Notes |
| --- | --- | --- | --- | --- |
| `Mistral-Large-4-1T-A52B-W8A8C8` (MXFP8) | 950DT products (96 GB × 8 per node) | 2 nodes for PD colocation or 4 nodes for PD disaggregation | Manually quantized | Download the native FP8 weights from [Hugging Face](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) or [ModelScope](https://modelscope.cn/models/mistralai/Mistral-Large-4-1T-A52B). Convert them to MXFP8 using msModelSlim with the [W8A8C8 configuration](https://gitcode.com/Ascend/msmodelslim/blob/master/lab_practice/mistral_large_4/mistral_large_4_w8a8c8.yaml). |

### 3.2 Verify Multi-node Communication

Before deployment, follow
[Verify Multi-node Communication](../../getting_started/installation.md#installation-multi-node-interconnect).
All servers must be able to communicate through the selected network
interfaces, and the service ports must not be blocked.

## 4 Installation

### 4.1 Docker Image Installation

=== "950DT products"

    Start a container on each node by running the following scripts. Set `MODEL_DIR` to the directory of the checkpoint.

    ```bash
    export IMAGE=quay.io/ascend/vllm-ascend:nightly-main-a5
    export MODEL_DIR="<MISTRAL_LARGE_4_PATH>"

    docker pull "$IMAGE"
    docker run -dit \
        --name mistral-large-4 \
        --net host \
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
        -v /usr/local/dcmi:/usr/local/dcmi:ro \
        -v /var/log/npu/:/usr/slog:ro \
        -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
        -v /etc/hixlep:/etc/hixlep:ro \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
        -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
        -v /etc/hccn.conf:/etc/hccn.conf:ro \
        -v "$MODEL_DIR:$MODEL_DIR" \
        "$IMAGE" \
        bash
    ```

    On each host, run the following command to verify that the container can access the NPUs.

    ```bash
    docker exec mistral-large-4 npu-smi info
    ```

    **Expected result**

    The output lists all eight NPUs (IDs `0` through `7`), each with a health status of `OK`.

    Run the serving commands in Section 5 inside the container. For the remaining environment requirements, refer to [Installation](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html).

### 4.2 Source Code Installation

To build from source, follow the
[software environment installation guide](../../getting_started/installation.md#installation-software-environment)
and check out the `main` branch of vLLM Ascend. Use the upstream vLLM
commit recorded in `.github/vllm-main-verified.commit` at the selected
vLLM Ascend revision.

## 5 Online Service Deployment {: #5-online-service-deployment }

### 5.1 PD Colocated Deployment {: #51-pd-colocated-deployment }

=== "950DT products"

    Use two nodes with eight NPUs each for DP2/TP8. Each node runs one DP rank and handles both Prefill and Decode. Node 0 serves the API on port `8000`, and Node 1 runs in headless mode.

    #### Node 0 (head node)

    On Node 0, save the following script as `run_colocated_0.sh`. Set `NODE0_IP` and `NIC_NAME` to the IP address and name of the high-speed network interface on Node 0. Set `MODEL_PATH` to the checkpoint directory from Section 3.1.

    ```bash
    #!/usr/bin/env bash

    NODE0_IP="<NODE0_IP>"
    LOCAL_IP="$NODE0_IP"
    NIC_NAME="<NETWORK_INTERFACE>"
    # Replace <YOUR_MODEL_PATH> with the directory from Section 3.1.
    MODEL_PATH="<YOUR_MODEL_PATH>"

    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export VLLM_HOST_IP="$LOCAL_IP"
    export VLLM_ENGINE_READY_TIMEOUT_S=18000
    export HCCL_EXEC_TIMEOUT=3600

    vllm serve "$MODEL_PATH" \
      --host "$LOCAL_IP" \
      --port 8000 \
      --api-server-count 1 \
      --data-parallel-address "$NODE0_IP" \
      --data-parallel-rpc-port 13389 \
      --data-parallel-size 2 \
      --data-parallel-size-local 1 \
      --quantization ascend \
      --served-model-name mistral-large-4 \
      --tensor-parallel-size 8 \
      --enable-expert-parallel \
      --enable-prefix-caching \
      --max-model-len 150000 \
      --max-num-seqs 8 \
      --max-num-batched-tokens 4096 \
      --gpu-memory-utilization 0.92 \
      --safetensors-load-strategy lazy \
      --config-format mistral \
      --load-format safetensors \
      --tokenizer-mode mistral \
      --reasoning-parser mistral \
      --tool-call-parser mistral \
      --enable-auto-tool-choice \
      --seed 1024 \
      --trust-remote-code \
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
      --speculative-config '{"method":"dspark","num_speculative_tokens":3,"enforce_eager":true}' \
      --kv-cache-dtype fp8 \
      --attention-config.indexer_kv_dtype fp8 \
      --additional-config '{"multistream_overlap_shared_expert":true}' \
      --hf-overrides '{"quantization_config":null,"text_config":{"quantization_config":null}}'
    ```

    #### Node 1 (worker node)

    On Node 1, save a copy of the Node 0 script as `run_colocated_1.sh` and make the following changes:

    1. Set `LOCAL_IP` and `NIC_NAME` to the IP address and name of the high-speed network interface on Node 1.
    2. Remove `--host "$LOCAL_IP"`, `--port 8000` and `--api-server-count 1`.
    3. Add `--headless`.
    4. Add `--data-parallel-start-rank 1`.

    Keep `NODE0_IP` set to Node 0's IP address on both nodes.

    Start both nodes in parallel. Run each command on the corresponding node.

    ```shell
    # Node 0
    bash run_colocated_0.sh
    ```

    ```shell
    # Node 1
    bash run_colocated_1.sh
    ```

### 5.2 PD Disaggregated Deployment {: #52-pd-disaggregated-deployment }

=== "950DT products"

    #### Topology and Prerequisites

    Use four nodes with eight NPUs each. Prefill uses DP2/PCP2/TP4 across two nodes, and Decode uses DP4/PCP1/TP4 across the other two nodes.

    P0 (DP rank 0) serves as the Prefill API endpoint on port `8000`, while P1 (DP rank 1) runs in headless mode. Each Decode DP rank runs its own API server. D0 runs ranks 0 and 1, and D1 runs ranks 2 and 3. Both nodes use ports `8000` and `8001` in rank order.

    The MindIE Motor Coordinator listens on port `1999` and schedules requests across one Prefill endpoint and four Decode endpoints. `MooncakeConnectorV2` transfers the KV cache directly from Prefill to Decode.

    Both Prefill and Decode set `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'` for [automatic UB endpoint discovery](../features/pd_disaggregation_mooncake_multi_node.md#950pr950dt-products-communication-configuration). This requires HIXL 9.1.0 or later.

    All nodes use the same Mistral Large 4 W8A8C8 (MXFP8) checkpoint and software build. Set the local IP, network interface and checkpoint path in each script.

    #### Prepare the DP Launcher {: #prepare-the-dp-launcher }

    Download [`launch_online_dp.py`](https://github.com/vllm-project/vllm-ascend/blob/main/examples/external_online_dp/launch_online_dp.py) on both Decode nodes (D0 and D1). The launcher starts one vLLM process per local DP rank. In this PD disaggregation example, each Decode node runs two DP ranks with four NPUs per rank.

    #### Start the Prefill Node

    ##### P0 (head node)

    On P0, save the following script as `run_prefill_0.sh`. Set `P0_IP`, `NIC_NAME` and `MODEL_PATH` according to your environment.

    ```bash
    #!/usr/bin/env bash

    P0_IP="<PREFILL_NODE0_IP>"
    LOCAL_IP="$P0_IP"
    NIC_NAME="<NETWORK_INTERFACE>"
    # Replace <YOUR_MODEL_PATH> with the directory from Section 3.1.
    MODEL_PATH="<YOUR_MODEL_PATH>"

    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export VLLM_HOST_IP="$LOCAL_IP"
    export VLLM_ENGINE_READY_TIMEOUT_S=18000
    export HCCL_EXEC_TIMEOUT=3600
    export HCCL_BUFFSIZE=600

    vllm serve "$MODEL_PATH" \
      --host "$LOCAL_IP" \
      --port 8000 \
      --data-parallel-address "$P0_IP" \
      --data-parallel-rpc-port 13389 \
      --data-parallel-size 2 \
      --data-parallel-size-local 1 \
      --prefill-context-parallel-size 2 \
      --tensor-parallel-size 4 \
      --served-model-name mistral-large-4 \
      --enable-expert-parallel \
      --enable-prefix-caching \
      --max-model-len 150000 \
      --max-num-seqs 16 \
      --max-num-batched-tokens 8300 \
      --gpu-memory-utilization 0.92 \
      --safetensors-load-strategy lazy \
      --config-format mistral \
      --load-format safetensors \
      --tokenizer-mode mistral \
      --reasoning-parser mistral \
      --tool-call-parser mistral \
      --enable-auto-tool-choice \
      --seed 1024 \
      --trust-remote-code \
      --enforce-eager \
      --speculative-config '{"method":"dspark","num_speculative_tokens":3,"enforce_eager":true}' \
      --kv-cache-dtype fp8 \
      --attention-config.indexer_kv_dtype fp8 \
      --hf-overrides '{"quantization_config":null,"text_config":{"quantization_config":null}}' \
      --quantization ascend \
      --additional-config '{"enable_flashcomm1":true, "multistream_overlap_shared_expert":true}' \
      --kv-transfer-config '{
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_producer",
        "kv_port": 30000
      }'
    ```

    ##### P1 (worker node)

    On P1, save a copy of the P0 script as `run_prefill_1.sh` and make the following changes:

    1. Set `LOCAL_IP` and `NIC_NAME` to P1's IP address and network interface.
    2. Remove `--host "$LOCAL_IP"` and `--port 8000`.
    3. Add `--headless`.
    4. Add `--data-parallel-start-rank 1`.

    Keep `P0_IP` set to P0's IP address on both nodes.

    Start P0 and P1 in parallel. Run each command on the corresponding node.

    ```shell
    # P0
    bash run_prefill_0.sh
    ```

    ```shell
    # P1
    bash run_prefill_1.sh
    ```

    #### Start the Decode Node

    On D0 and D1, save the following script as `run_dp_template.sh` in the same directory as `launch_online_dp.py`. Set `LOCAL_IP`, `NIC_NAME` and `MODEL_PATH` for each Decode server.

    ```bash
    #!/usr/bin/env bash

    LOCAL_IP="<LOCAL_IP>"
    NIC_NAME="<NETWORK_INTERFACE>"
    # Replace <YOUR_MODEL_PATH> with the directory from Section 3.1.
    MODEL_PATH="<YOUR_MODEL_PATH>"

    export ASCEND_RT_VISIBLE_DEVICES="$1"
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export VLLM_HOST_IP="$LOCAL_IP"
    export VLLM_ENGINE_READY_TIMEOUT_S=18000
    export HCCL_EXEC_TIMEOUT=3600

    vllm serve "$MODEL_PATH" \
      --host "$LOCAL_IP" \
      --port "$2" \
      --data-parallel-size "$3" \
      --data-parallel-size-local 1 \
      --data-parallel-rank "$4" \
      --data-parallel-address "$5" \
      --data-parallel-rpc-port "$6" \
      --tensor-parallel-size "$7" \
      --prefill-context-parallel-size "$8" \
      --pipeline-parallel-size "$9" \
      --served-model-name mistral-large-4 \
      --enable-expert-parallel \
      --enable-prefix-caching \
      --max-model-len 150000 \
      --max-num-seqs 64 \
      --max-num-batched-tokens 256 \
      --gpu-memory-utilization 0.92 \
      --safetensors-load-strategy lazy \
      --config-format mistral \
      --load-format safetensors \
      --tokenizer-mode mistral \
      --reasoning-parser mistral \
      --tool-call-parser mistral \
      --enable-auto-tool-choice \
      --seed 1024 \
      --trust-remote-code \
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
      --speculative-config '{"method":"dspark","num_speculative_tokens":3,"enforce_eager":true}' \
      --kv-cache-dtype fp8 \
      --attention-config.indexer_kv_dtype fp8 \
      --additional-config '{"scheduler_config": {"recompute_scheduler_enable":true}, "multistream_overlap_shared_expert":true}' \
      --hf-overrides '{"quantization_config":null,"text_config":{"quantization_config":null}}' \
      --quantization ascend \
      --kv-transfer-config '{
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_consumer",
        "kv_port": 30100
      }'
    ```

    Run each command on its respective node. Start D0 first, then D1.
    Use D0's IP address for `--dp-address` on both nodes.

    ```shell
    # D0
    python3 launch_online_dp.py \
        --dp-size 4 \
        --tp-size 4 \
        --pcp-size 1 \
        --dp-size-local 2 \
        --dp-rank-start 0 \
        --dp-address "<DECODE_NODE0_IP>" \
        --dp-rpc-port 13389 \
        --vllm-start-port 8000
    ```

    ```shell
    # D1
    python3 launch_online_dp.py \
        --dp-size 4 \
        --tp-size 4 \
        --pcp-size 1 \
        --dp-size-local 2 \
        --dp-rank-start 2 \
        --dp-address "<DECODE_NODE0_IP>" \
        --dp-rpc-port 13389 \
        --vllm-start-port 8000
    ```

    #### Start the MindIE Motor Coordinator

    Start the Coordinator after the Prefill and Decode endpoints are healthy.

    For deployment details, see [Deploy vLLM Ascend with MindIE Motor](../../user_guide/deployment_guide/using_mindie_motor.md).

    ```shell
    P0_IP="<PREFILL_NODE0_IP>"
    D0_IP="<DECODE_NODE0_IP>"
    D1_IP="<DECODE_NODE1_IP>"

    python3 -m coord \
        --host 0.0.0.0 \
        --port 1999 \
        --prefill "${P0_IP}:8000" \
        --decode "${D0_IP}:8000,8001;${D1_IP}:8000,8001"
    ```

If either deployment fails to start, check the logs on each node and refer to the [Public FAQs](../../faqs.md).

## 6 Functional Verification {: #6-functional-verification }

On the client, set `SERVICE_URL` for your deployment.

For [PD colocated deployment](#51-pd-colocated-deployment), use the API endpoint on Node 0.

```shell
export SERVICE_URL="http://<NODE0_IP>:8000"
```

For [PD disaggregated deployment](#52-pd-disaggregated-deployment), use the MindIE Motor Coordinator endpoint.

```shell
export SERVICE_URL="http://<COORDINATOR_IP>:1999"
```

### 6.1 Text Request {: #61-text-request }

```shell
curl "$SERVICE_URL/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{
        "model": "mistral-large-4",
        "messages": [
            {"role": "user", "content": "What is 1 + 1?"}
        ],
        "max_tokens": 1024
    }'
```

**Expected result**

The service returns `HTTP 200` with the answer `2` in `choices[0].message.content`.

### 6.2 Image Request

Set `IMAGE_URL` to an HTTP or HTTPS image URL accessible from all nodes that run Prefill.

```shell
export IMAGE_URL="<YOUR_IMAGE_URL>"

curl "$SERVICE_URL/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d @- <<EOF
    {
        "model": "mistral-large-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "$IMAGE_URL"}},
                    {"type": "text", "text": "Describe this image."}
                ]
            }
        ],
        "max_tokens": 1024
    }
EOF
```

**Expected result**

The service returns `HTTP 200`, and `choices[0].message.content` accurately describes the main objects or scene in the image.

## 7 Accuracy Evaluation

### 7.1 Using AISBench

Follow [Using AISBench](../../developer_guide/evaluation/using_ais_bench.md) to evaluate the deployed service. Set `model` to `mistral-large-4`. For `host_ip` and `host_port`, use the IP address and port from `SERVICE_URL` in [Section 6](#6-functional-verification).

### 7.2 Accuracy Results

The [original Ascend validation](https://github.com/vllm-project/vllm-ascend/pull/21014) reported the following results for the msModelSlim W8A8C8 checkpoint.

| Benchmark | Hardware | msModelSlim W8A8C8 (MXFP8) | generation_kwargs |
| --- | --- | ---: | --- |
| GPQA | 950DT products | 88.89% | `temperature=1, top_p=0.95, reasoning_effort=medium, max_tokens=96000` |
| MMMU-Pro (standard, 10 choices per question) | 950DT products | 77.34% | `temperature=1, top_p=0.95, reasoning_effort=medium, max_tokens=131072` |

## 8 Performance Evaluation

### 8.1 Using AISBench

Refer to [Using AISBench for performance evaluation](../../developer_guide/evaluation/using_ais_bench.md#execute-performance-evaluation) for details.

### 8.2 Using vLLM Benchmark

Follow the [vLLM Ascend performance benchmark guide](../../developer_guide/performance_and_debug/performance_benchmark.md) for setup and workload examples. The [upstream vLLM benchmark reference](https://docs.vllm.ai/en/latest/benchmarking/) documents the shared benchmark CLI.

## 9 Performance Tuning {: #9-performance-tuning }

### 9.1 Recommended Configurations

The table summarizes the launch settings for [PD colocation](#51-pd-colocated-deployment) and [PD disaggregation](#52-pd-disaggregated-deployment). The optimal settings depend on request lengths, concurrency and available NPU memory.

| Configuration | PD Colocated | Prefill | Decode |
| --- | --- | --- | --- |
| TP / DP | 8 / 2 | 4 / 2 | 4 / 4 |
| PCP | 1 | 2 | 1 |
| max-model-len | 150000 | 150000 | 150000 |
| max-num-seqs | 8 | 16 | 64 |
| max-num-batched-tokens | 4096 | 8300 | 256 |
| gpu-memory-utilization | 0.92 | 0.92 | 0.92 |
| KV cache | FP8 | FP8 | FP8 |
| Indexer KV cache | FP8 | FP8 | FP8 |
| Prefix caching | Enabled | Enabled | Enabled |
| Graph mode | FULL_DECODE_ONLY | NONE | FULL_DECODE_ONLY |
| DSpark speculative tokens | 3 | 3 | 3 |
| DSpark `enforce_eager` | `true` | `true` | `true` |
| FlashComm1 | Disabled | Enabled | Disabled |
| Shared-expert overlap | Enabled | Enabled | Enabled |

### 9.2 Tuning Guidelines

- Tune `--max-num-seqs` and `--max-num-batched-tokens` for your workload. For PD disaggregation, tune Prefill and Decode independently. Compare time to first token, time per output token and throughput using the same workload.
- Set `--max-model-len` to cover the combined input and output length of your longest request. Adjust `--gpu-memory-utilization` to the available NPU memory.

For more tuning methods, see [Optimization and Tuning](../../developer_guide/performance_and_debug/optimization_and_tuning.md).

## 10 FAQ {: #10-faq }

For common environment, installation, and general parameter issues, please refer to the [Public FAQs](../../faqs.md).
