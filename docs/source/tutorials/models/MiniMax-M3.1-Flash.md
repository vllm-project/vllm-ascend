# MiniMax-M3.1-Flash

## 1 Introduction

!!! note

    The "PD Separation Deployment" mentioned in this document is provided only as an example/reference design to demonstrate the basic process of deploying Prefill and Decode in separated mode. It is not recommended for use in the production environment.

    **For the production environment on the customer side, [MindIE Motor](https://www.hiascend.com/document/detail/en/mindie/latest/quickstart/docs/en/user_guide/quick_start.md) + vLLM Ascend is recommended.**

MiniMax-M3.1-Flash is a multimodal Mixture-of-Experts model with approximately 428 billion total parameters and 23 billion activated parameters per token. It uses sparse attention throughout the model.

This document covers supported features, environment and model preparation, single-node deployment, PD separation, functional verification, accuracy and performance evaluation, performance tuning, and troubleshooting.

MiniMax-M3.1-Flash was first supported in vLLM Ascend `v0.32.0`. This guide updates the PD disaggregation and KV cache pooling configurations for `v0.35.0rc1`. Use the deployment image for your hardware from [Section 4](#4-installation).

The features described below are those enabled by the deployment commands in this guide. Refer to [Supported Features](#2-supported-features) for the model support matrix.

## 2 Supported Features {: #2-supported-features }

Refer to the [Supported Models](../../user_guide/support_matrix/supported_models.md) page for the support matrix and the [Feature Guide](../../user_guide/feature_guide/index.md) for feature configuration.

## 3 Prerequisites

### 3.1 Model Weight

The official release of MiniMax-M3.1-Flash is available on [Hugging Face](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash). However, its routed MoE experts use the NVFP4 data format, which cannot run directly on Ascend hardware. The following quantized weights are adapted for Ascend:

| Weight Version | Deployment | Model Path |
| --- | --- | --- |
| MiniMax-M3.1-Flash-W4A8 | Atlas 800I A2, two-node PD colocation or six-host PD disaggregation (1P1D, Prefill spans two hosts, Decode spans four hosts) <br> Atlas 800I A3, single-node deployment or three-host PD disaggregation (1P1D, Decode spans two hosts) | [ModelScope](https://www.modelscope.cn/models/vllm-ascend/MiniMax-M3.1-Flash-W4A8) |
| MiniMax-M3.1-Flash-W4A4 | 950DT products, single-node deployment or three-host PD disaggregation (1P1D, Decode spans two hosts) | [ModelScope](https://www.modelscope.cn/models/vllm-ascend/MiniMax-M3.1-Flash-W4A4) |

Download the weight variant used by the serving commands to the same model directory on all participating nodes. It is recommended to place the model weight in a shared cache directory.

The Ascend-adapted weights above are available through the ModelScope links; the Hugging Face repository contains the original NVFP4 checkpoint, which cannot be loaded on Ascend.

Record the downloaded model directories, for example `/models/MiniMax-M3.1-Flash-W4A8` and `/models/MiniMax-M3.1-Flash-W4A4`, and ensure they are accessible inside the container. The commands in this guide use the placeholders `<MINIMAX_M31_FLASH_W4A8_PATH>` and `<MINIMAX_M31_FLASH_W4A4_PATH>` in Section 4.1, and the `MODEL_PATH` variable in Section 5. Replace them with the paths you recorded.

### 3.2 Verify Multi-node Communication {: #32-verify-multi-node-communication }

Prepare the business network and the NPU interconnect by following
[Verify inter-node connectivity](../../getting_started/installation.md#installation-multi-node-interconnect).

On each host, use `ip addr` or `ifconfig` to identify the host communication IP and the interface that owns it. Set `LOCAL_IP` to that IP and `NIC_NAME` to the interface name; for example, if the IP is assigned to `eth0`, set `NIC_NAME="eth0"`. The scripts use this interface for both `HCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME`. See [multi-node host configuration](../../developer_guide/contribution/multi_node_test.md#2-test-without-kubernetes) for selecting mutually reachable host IPs.

## 4 Installation {: #4-installation }

### 4.1 Docker Image Installation

{% include "getting_started/installation/ascend_docker_runtime.inc.md" %}

{% include "getting_started/installation/ascend_docker_runtime_glibc_warning.inc.md" %}

Choose the tab for your hardware and run the commands on each participating host.

Use the same image digest on all hosts of a distributed deployment. If your vLLM Ascend version differs, replace the tag with the one for your release; see [Using Docker](../../getting_started/installation.md#installation-prebuilt-image).

=== "A2 series (W4A8)"

    Run the following on each A2 host. Set the model path to the W4A8 checkpoint.

    ```bash
    export IMAGE="quay.io/ascend/vllm-ascend:minimax-m3.1-flash"
    export CONTAINER_NAME=minimax_m31_flash
    export MODEL_DIR="<MINIMAX_M31_FLASH_W4A8_PATH>"
    export WORK_DIR="<DEPLOYMENT_DIRECTORY>"
    mkdir -p "$WORK_DIR"

    docker run -it --name "$CONTAINER_NAME" \
        -e ASCEND_VISIBLE_DEVICES=0-7 \
        --network host --shm-size=100g \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
        -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
        -v /usr/local/sbin:/usr/local/sbin:ro \
        -v /etc/hccn.conf:/etc/hccn.conf:ro \
        -v "$MODEL_DIR":/models/MiniMax-M3.1-Flash-W4A8:ro \
        -v "$WORK_DIR":/workspace \
        -w /workspace "$IMAGE" bash
    ```

=== "A3 series (W4A8)"

    Set the model path to the W4A8 checkpoint on each A3 host. The nightly tag tracks the 0.35 release candidate branch.

    ```bash
    export IMAGE="quay.io/ascend/vllm-ascend:nightly-releases-v0.35.0rc-a3-openeuler"
    export CONTAINER_NAME=minimax_m31_flash
    export MODEL_DIR="<MINIMAX_M31_FLASH_W4A8_PATH>"
    export WORK_DIR="<DEPLOYMENT_DIRECTORY>"
    mkdir -p "$WORK_DIR"

    docker run -it --name "$CONTAINER_NAME" \
        -e ASCEND_VISIBLE_DEVICES=0-15 \
        --network host --shm-size=100g \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
        -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
        -v /usr/local/sbin:/usr/local/sbin:ro \
        -v /etc/hccn.conf:/etc/hccn.conf:ro \
        -v "$MODEL_DIR":/models/MiniMax-M3.1-Flash-W4A8:ro \
        -v "$WORK_DIR":/workspace \
        -w /workspace "$IMAGE" bash
    ```

=== "950DT products"

    Run the following on each 950DT products host. Set the model path to the W4A4 checkpoint.

    ```bash
    export IMAGE="quay.io/ascend/vllm-ascend:minimax-m3.1-flash-a5-openeuler"
    export CONTAINER_NAME=minimax_m31_flash
    export MODEL_DIR="<MINIMAX_M31_FLASH_W4A4_PATH>"
    export WORK_DIR="<DEPLOYMENT_DIRECTORY>"
    mkdir -p "$WORK_DIR"

    docker run -it --name "$CONTAINER_NAME" \
        -e ASCEND_VISIBLE_DEVICES=0-7 \
        --network host --ipc host --shm-size=100g \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
        -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
        -v /usr/local/sbin:/usr/local/sbin:ro \
        -v /etc/hccn.conf:/etc/hccn.conf:ro \
        -v /etc/hixlep:/etc/hixlep:ro \
        -v "$MODEL_DIR":/models/MiniMax-M3.1-Flash-W4A4:ro \
        -v "$WORK_DIR":/workspace \
        -w /workspace "$IMAGE" bash
    ```

After the container starts, check that it is running and that the expected NPUs are visible:

```bash
docker ps --filter name=minimax_m31_flash
docker exec minimax_m31_flash bash -lc 'npu-smi info'
```

Expected result: the container status is `Up`; `npu-smi info` lists 8 NPUs on A2 and 950DT products, and 16 NPUs on A3.

### 4.2 Source Code Installation

If you prefer not to use the Docker image, build both packages from source. MiniMax-M3.1-Flash support is available on the vLLM Ascend `main` branch, so install that branch rather than an older release.

1. Clone and install vLLM:

    ```bash
    git clone https://github.com/vllm-project/vllm.git
    cd vllm
    pip install -v -e .
    ```

2. Clone and install vLLM Ascend (`main` branch):

    ```bash
    git clone https://github.com/vllm-project/vllm-ascend.git
    cd vllm-ascend
    git checkout main
    pip install -v -e .
    ```

3. Verify the installation:

    ```bash
    pip show vllm vllm-ascend
    ```

    Expected result: both packages are listed with the expected versions.

When the service spans multiple nodes, install the same vLLM and vLLM Ascend revisions in every container so that the distributed group uses identical code.

When building from source, ensure that `cann_ops_transformer` is available in each container that uses MegaMoE (`enable_fused_mc2=2` or `3`). Without this package, the runtime falls back to `1` and the MiniMax M3 startup check fails.

On 950DT, the MXFP4 Indexer (`indexer_kv_dtype="mxfp4"`) requires `cann_ops_transformer.ops.msa_index_score` on both Prefill and Decode, even when MegaMoE is disabled. For Indexer decode context parallelism (`indexer_decode_cp=true`), `MsaIndexScore` must also support `return_choice=2`.

## 5 Online Service Deployment {: #5-online-service-deployment }

Use the container and model weights for your hardware from [Section 4](#4-installation).

For descriptions of the standard `vllm serve` arguments used in the deployment examples, refer to the [vLLM Serving Arguments documentation](https://docs.vllm.ai/en/latest/cli/serve/#arguments). For Ascend-specific options passed through `--additional-config`, refer to [Additional Configuration](../../user_guide/configuration/additional_config.md). For Ascend-specific environment variables, refer to [Environment Variables](../../user_guide/configuration/env_vars.md).

**Note**: In the scripts below, `max-num-seqs` represents the maximum number of sequences the scheduler can process in a single iteration. Adjust the `max-num-seqs` parameter dynamically based on actual business.

`MAX_MODEL_LEN` is a shell variable whose value is passed to the vLLM argument `--max-model-len`. The examples use the following context budgets:

| Deployment | MAX_MODEL_LEN |
| --- | --- |
| Single-node, A3 or 950DT products | 133000 |
| PD colocation, A2 | 133000 |
| PD disaggregation, A2 | 133000 |
| Three-host PD with or without KV cache pooling, A3 | 1048576 |
| Three-host PD with or without KV cache pooling, 950DT products | 1048576 |
| 1M PD disaggregation, A3 or 950DT products ([Section 5.5](#55-1m-token-context-deployment)) | 1048576 |

These values belong to different deployment profiles. Weights, communication buffers, parallelism, and KV caches share device memory, so a context budget that fits one profile may not fit another. Select a value that covers the prompt and generated tokens together, and check available KV cache capacity at the intended concurrency. The `1M` model limit in the support matrix does not mean every example configuration reserves enough memory for 1M-token requests. To use the `263000` setting reported in [Text Evaluation](#72-text-evaluation), update `MAX_MODEL_LEN` in the serving scripts, including both roles for PD deployment, and recheck memory capacity before evaluation.

For text-only deployment, `--limit-mm-per-prompt` can be omitted. For multimodal deployment, configure this parameter according to the actual request shape. For example, use `--limit-mm-per-prompt '{"image":2,"video":0}'` for two-image requests, and use `--limit-mm-per-prompt '{"image":0,"video":1}'` for one-video requests.

### 5.1 Single-Node Online Deployment

Single-node deployment runs Prefill and Decode on the same host. The A3 example uses W4A8 weights on all 16 NPUs, and the 950DT products example uses W4A4 weights on all eight NPUs. Both use [DSpark speculative decoding](../../user_guide/feature_guide/speculative_decoding.md#dspark), which generates draft tokens and verifies them with the target model.

The examples enable graph execution for the target model on both platforms. A3 also enables DSpark draft graphs; 950DT products keep the draft eager. See [DSpark and KV Cache Configuration](#921-dspark-and-kv-cache-configuration) for the platform-specific settings.

=== "A3 series (W4A8)"

    **Start the Service**

    Run the following inside the A3 container. It starts one API service with DP4 × TP4 / EP16 across all 16 NPUs, using W4A8 weights and DSpark speculative decoding with seven draft tokens.

    Set `MODEL_PATH` to your model weight directory; the following example uses the container mount path configured in [Section 4](#4-installation). Set `HCCL_IF_IP` to the communication IP of the current host, that is, the IP used as `LOCAL_IP` in [Section 3.2](#32-verify-multi-node-communication).

    ```bash
    export MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A8"
    export MAX_MODEL_LEN=133000
    export HCCL_IF_IP="<CURRENT_NODE_IP>"

    export VLLM_USE_V2_MODEL_RUNNER=1
    export HCCL_BUFFSIZE=1024
    export HCCL_IF_BASE_PORT=61000
    export HCCL_OP_EXPANSION_MODE=AIV
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    vllm serve "$MODEL_PATH" \
      --host 0.0.0.0 \
      --port 11223 \
      --served-model-name minimax-m3.1-flash \
      --trust-remote-code \
      --max-model-len "$MAX_MODEL_LEN" \
      --tensor-parallel-size 4 \
      --data-parallel-size 4 \
      --enable-expert-parallel \
      --max-num-seqs 32 \
      --disable-hybrid-kv-cache-manager \
      --gpu-memory-utilization 0.92 \
      --quantization ascend \
      --reasoning-parser minimax_m3 \
      --enable-auto-tool-choice \
      --tool-call-parser minimax_m3 \
      --limit-mm-per-prompt '{"image":1,"video":0}' \
      --enable-chunked-prefill \
      --enable-prefix-caching \
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
      --additional-config '{
          "enable_cpu_binding": true,
          "enable_flashcomm1": true,
          "multistream_overlap_shared_expert": true,
          "enable_shared_expert_dp":true,
          "weight_nz_mode": 1
      }' \
      --speculative-config '{
          "method":"dspark",
          "num_speculative_tokens":7,
          "enforce_eager":false,
          "kv_cache_dtype":"bfloat16"
      }' \
      --safetensors-load-strategy prefetch
    ```

    Wait for the following startup messages, then check the health endpoint from another terminal in the container:

    ```output
    INFO:     Started server process
    INFO:     Waiting for application startup.
    INFO:     Application startup complete.
    ```

    ```bash
    curl --noproxy '*' --fail --silent --show-error --output /dev/null \
        --write-out '%{http_code}\n' http://127.0.0.1:11223/health
    ```

    Expected result: `200`. Send requests to port `11223` with model name `minimax-m3.1-flash`. If startup is still in progress or fails, follow [Startup Troubleshooting](#102-model-loading-is-still-in-progress-or-startup-fails).

=== "950DT products"

    **Start the Service**

    Run the following inside the 950DT products container. It uses DP2 × TP4 / EP8 across all eight NPUs, W4A4 weights, and DSpark speculative decoding with seven draft tokens.

    Set `MODEL_PATH` to your model weight directory; the following example uses the container mount path configured in [Section 4](#4-installation).

    ```bash
    export MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A4"
    export MAX_MODEL_LEN=133000

    export VLLM_USE_V2_MODEL_RUNNER=1
    export HCCL_BUFFSIZE=1024
    export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    vllm serve "$MODEL_PATH" \
      --host 0.0.0.0 \
      --port 11223 \
      --served-model-name minimax-m3.1-flash \
      --trust-remote-code \
      --max-model-len "$MAX_MODEL_LEN" \
      --tensor-parallel-size 4 \
      --data-parallel-size 2 \
      --enable-expert-parallel \
      --max-num-seqs 32 \
      --disable-hybrid-kv-cache-manager \
      --gpu-memory-utilization 0.92 \
      --quantization ascend \
      --reasoning-parser minimax_m3 \
      --limit-mm-per-prompt '{"image":1,"video":0}' \
      --enable-chunked-prefill \
      --enable-prefix-caching \
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
      --additional-config '{
          "enable_cpu_binding": true,
          "enable_flashcomm1": true,
          "multistream_overlap_shared_expert": false,
          "enable_shared_expert_dp":true
      }' \
      --speculative-config '{
          "method":"dspark",
          "num_speculative_tokens":7,
          "enforce_eager":true,
          "kv_cache_dtype":"bfloat16"
      }' \
      --safetensors-load-strategy prefetch
    ```

    Wait for the following startup messages, then check the health endpoint from another terminal in the container:

    ```output
    INFO:     Started server process
    INFO:     Waiting for application startup.
    INFO:     Application startup complete.
    ```

    ```bash
    curl --noproxy '*' --fail --silent --show-error --output /dev/null \
        --write-out '%{http_code}\n' http://127.0.0.1:11223/health
    ```

    Expected result: `200`. Send requests to port `11223` with model name `minimax-m3.1-flash`. If startup is still in progress or fails, follow [Startup Troubleshooting](#102-model-loading-is-still-in-progress-or-startup-fails).

### 5.2 Multi-Node Deployment

Multi-node deployment spreads one data-parallel group across multiple hosts. Every host runs Prefill and Decode in the same engine instance (PD colocation), and the hosts join one distributed group. Both nodes use DSpark speculative decoding with seven draft tokens. Configure the host-specific values at the beginning of each node script before starting the service.

Monitor node log while weights load and graph capture completes. Startup duration depends on storage, hardware, and the selected configuration; use continuing log progress and `Application startup complete` to judge readiness. If logs stop progressing or report an error, follow [Startup Troubleshooting](#102-model-loading-is-still-in-progress-or-startup-fails).

There are two A2 nodes, DP4 × TP4 / EP16 in total. The following values match the configurations in the node scripts below and summarize the differences between the two nodes.

| Parameter | Node 0 | Node 1 |
| --- | --- | --- |
| Role | API server | Headless worker |
| DP × TP | 2 × 4 | 2 × 4 |
| Data-parallel rank | 0, 1 | 2, 3 |
| Tool-call parsing | Enabled | — |
| max-num-seqs | 32 | 32 |

=== "A2 series (W4A8)"

    **Node 0**

    Save the following as `run_node0.sh` on node 0.

    ```bash
    #!/usr/bin/env bash
    set -e

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A8"
    LOCAL_IP="<CURRENT_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    SERVICE_PORT=11223
    MAX_MODEL_LEN=133000
    MAX_NUM_SEQS=32
    MAX_NUM_BATCHED_TOKENS=4096
    GPU_MEMORY_UTILIZATION=0.92

    # Fixed runtime configuration.
    export VLLM_USE_V2_MODEL_RUNNER=1
    export HCCL_BUFFSIZE=1024
    export HCCL_OP_EXPANSION_MODE=AIV
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_IF_IP="$LOCAL_IP"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export VLLM_ENGINE_READY_TIMEOUT_S=3600
    export HCCL_CONNECT_TIMEOUT=600

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --quantization ascend \
        --max-model-len "$MAX_MODEL_LEN" \
        --tensor-parallel-size 4 \
        --enable-expert-parallel \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
        --distributed-executor-backend mp \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --reasoning-parser minimax_m3 \
        --limit-mm-per-prompt '{"image":1,"video":0}' \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --disable-hybrid-kv-cache-manager \
        --additional-config '{
            "enable_cpu_binding": true,
            "enable_flashcomm1": true,
            "multistream_overlap_shared_expert": true,
            "enable_shared_expert_dp": true,
            "weight_nz_mode": 1
        }' \
        --safetensors-load-strategy prefetch \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --enable-auto-tool-choice \
        --tool-call-parser minimax_m3 \
        --data-parallel-size 4 \
        --data-parallel-size-local 2 \
        --data-parallel-address "$LOCAL_IP" \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "enforce_eager":true
        }'
    ```

    Start the engine inside the node 0 container:

    ```bash
    nohup bash run_node0.sh > node0.log 2>&1 &
    ```

    **Node 1**

    Save the following as `run_node1.sh` on node 1. `HEAD_NODE_IP` is the business network IP of node 0.

    ```bash
    #!/usr/bin/env bash
    set -e

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A8"
    LOCAL_IP="<CURRENT_NODE_IP>"
    HEAD_NODE_IP="<NODE0_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    SERVICE_PORT=11223
    MAX_MODEL_LEN=133000
    MAX_NUM_SEQS=32
    MAX_NUM_BATCHED_TOKENS=4096
    GPU_MEMORY_UTILIZATION=0.92

    # Fixed runtime configuration.
    export VLLM_USE_V2_MODEL_RUNNER=1
    export HCCL_BUFFSIZE=1024
    export HCCL_OP_EXPANSION_MODE=AIV
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_IF_IP="$LOCAL_IP"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export VLLM_ENGINE_READY_TIMEOUT_S=3600
    export HCCL_CONNECT_TIMEOUT=600

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --quantization ascend \
        --max-model-len "$MAX_MODEL_LEN" \
        --tensor-parallel-size 4 \
        --enable-expert-parallel \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
        --distributed-executor-backend mp \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --reasoning-parser minimax_m3 \
        --limit-mm-per-prompt '{"image":1,"video":0}' \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --disable-hybrid-kv-cache-manager \
        --additional-config '{
            "enable_cpu_binding": true,
            "enable_flashcomm1": true,
            "multistream_overlap_shared_expert": true,
            "enable_shared_expert_dp": true,
            "weight_nz_mode": 1
        }' \
        --safetensors-load-strategy prefetch \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --headless \
        --data-parallel-size 4 \
        --data-parallel-size-local 2 \
        --data-parallel-start-rank 2 \
        --data-parallel-address "$HEAD_NODE_IP" \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "enforce_eager":true
        }'
    ```

    Start the engine inside the node 1 container:

    ```bash
    nohup bash run_node1.sh > node1.log 2>&1 &
    ```

    Node 1 is headless and does not open an HTTP server. After node 0 prints the following startup messages, check the health endpoint from another terminal in the node 0 container:

    ```output
    INFO:     Started server process
    INFO:     Waiting for application startup.
    INFO:     Application startup complete.
    ```

    ```bash
    curl --noproxy '*' --fail --silent --show-error --output /dev/null \
        --write-out '%{http_code}\n' http://127.0.0.1:11223/health
    ```

    Expected result: `200`. Send requests to port `11223` on node 0 with model name `minimax-m3.1-flash`.

### 5.3 PD Disaggregation (1P1D) {: #53-pd-disaggregation-1p1d }

Each 1P1D deployment has one Prefill service and one distributed Decode service. On A2, Prefill spans two hosts (P1 and P2) and Decode spans four hosts (D1–D4). On A3 and 950DT, Prefill runs on one host and Decode spans two hosts (D1 and D2). All Decode ranks share one data-parallel group, with one HTTP endpoint per rank. The proxy or, on 950DT, MindIE Motor Coordinator routes requests while [Mooncake](../features/pd_disaggregation_mooncake_multi_node.md) transfers the KV cache. Configure the IP addresses and network interfaces for each host before starting the services.

Both 950DT configurations use `MooncakeConnectorV2` for live KV transfer from Prefill to Decode. Choose the configuration that matches your caching needs.

| 950DT deployment | KV pool backend | Storage |
| --- | --- | --- |
| [Direct PD](#531-direct-pd-disaggregation) | None | NPU KV cache |
| [PD with Memcache and SSD caching](#54-prefill-decode-disaggregation-with-kv-cache-pool) | `AscendStoreConnector` with `backend=memcache` | NPU KV cache, pooled host memory and SSD |

#### 5.3.1 Direct PD Disaggregation {: #531-direct-pd-disaggregation }

All three configurations use DSpark with seven draft tokens. Prefill runs the target and draft models in eager mode. Decode uses `FULL_DECODE_ONLY` for the target model. The A2 draft runs eagerly, A3 enables draft graphs, and 950DT uses the default draft execution mode. See [DSpark and KV Cache Configuration](#921-dspark-and-kv-cache-configuration).

The A2 and A3 Decode scripts use the default graph capture limit of 512 tokens per DP engine. With seven draft tokens, that covers up to 64 uniform requests per engine per step (`64 × (1 + 7) = 512`). Each A2 Decode host runs two local DP engines. Size the graph for the batch on one engine. If a full batch of 128 requests needs graph coverage, set `max_cudagraph_capture_size` to `1024` on all four A2 Decode hosts or both A3 Decode hosts. For 950DT, follow the [input-specific Decode settings](#950dt-decode-settings).

Capturing larger decode shapes can increase HBM usage and reduce the memory available for KV cache. CPU dispatch tests verified graph selection at the two caps. The additional HBM cost and performance impact were not measured on A3, 950DT, or A2 hardware.

Start all Prefill and Decode hosts within a few seconds of each other. Waiting for one role to become ready before starting the next can cause the distributed rendezvous to time out. Start the proxy or, on 950DT, the Coordinator after every HTTP-serving instance prints `Application startup complete`.

Monitor the role logs while weights load and graph capture completes. Startup duration depends on storage, hardware, and the selected configuration; use continuing log progress to monitor initialization, and wait for `Application startup complete` on every HTTP-serving instance to judge readiness. If logs stop progressing or report an error, follow [Startup Troubleshooting](#102-model-loading-is-still-in-progress-or-startup-fails) before starting the proxy or Coordinator.

**A2 series (W4A8) deployment configuration**

Use two Prefill hosts and four Decode hosts (1P1D), each with all eight NPUs and the W4A8 weights. This example uses the same W4A8 checkpoint as the two-node PD colocation example in [Section 5.2](#52-multi-node-deployment) and the A2 container in [Section 4.1](#41-docker-image-installation). Mount the checkpoint at `/models/MiniMax-M3.1-Flash-W4A8` in every container.

Prefill uses DP1 × TP4 × PP4 as one engine across the two hosts. P1 is node rank 0, the rendezvous head, and the only host that starts the API server on port 8000; P2 is node rank 1 and adds `--headless`, so it joins the same distributed Prefill engine without opening an HTTP endpoint. The proxy therefore registers the P1 Prefill endpoint only. Both Prefill and Decode roles set `enable_fused_mc2=2`, so every Prefill and Decode container requires `cann_ops_transformer` ([Section 4.2](#42-source-code-installation)). Decode uses one global DP8 × TP4 × PP1 group across the four hosts: each host runs two DP ranks, each rank is one TP4 replica on four local NPUs, and D1 is the DP master. Every Decode rank exposes its own HTTP API, and the proxy registers all eight Decode endpoints.

The following values match the scripts below and summarize the host-specific settings.

| Parameter | Prefill | Decode |
| --- | --- | --- |
| Hosts | P1, P2 | D1–D4 |
| DP × TP × PP | 1 × 4 × 4 across two hosts | 8 × 4 × 1 across four hosts |
| Global DP ranks | 0 | D1: 0–1; D2: 2–3; D3: 4–5; D4: 6–7 |
| API port | 8000 on P1 only (`--headless` on P2) | 8000 and 8001 on every host |
| DP RPC port | — | 12321, D1 is the DP master |
| KV port | 24000 | 36200 |
| PP layer partition | 17,15,15,13 | — |
| max-num-seqs | 16 | 128 |
| max-num-batched-tokens | 32768 | 2048 |
| max-num-scheduled-tokens | 32768 | vLLM default |
| long-prefill-token-threshold | 32768 | vLLM default |
| gpu-memory-utilization | 0.86 | 0.92 |
| Execution mode | Eager (target and draft) | FULL_DECODE_ONLY; draft eager |
| HCCL_BUFFSIZE (MB) | 2048 | 1024 |
| Weight | W4A8 | W4A8 |
| KV connector | MooncakeConnectorV2 | MooncakeConnectorV2 |

**Prefill host values**

| Host | `PREFILL_NODE_RANK` | `PREFILL_HEAD_IP` | API port |
| --- | --- | --- | --- |
| P1 | 0 | P1 business IP | 8000 |
| P2 | 1 | P1 business IP | — (`--headless`) |

**Decode host values**

All Decode hosts use `DECODE_HEAD_IP` set to the D1 business IP and `DP_RPC_PORT=12321`. On each host, start one rank with `LOCAL_RANK=0` and one with `LOCAL_RANK=1`.

| Host | `HOST_INDEX` | Local ranks | Global DP ranks | API ports | Visible NPUs per rank |
| --- | --- | --- | --- | --- | --- |
| D1 | 0 | 0, 1 | 0, 1 | 8000, 8001 | 0–3 / 4–7 |
| D2 | 1 | 0, 1 | 2, 3 | 8000, 8001 | 0–3 / 4–7 |
| D3 | 2 | 0, 1 | 4, 5 | 8000, 8001 | 0–3 / 4–7 |
| D4 | 3 | 0, 1 | 6, 7 | 8000, 8001 | 0–3 / 4–7 |

**A3 series (W4A8) deployment configuration**

Use one Prefill host and two hosts for the distributed Decode service (1P1D), each with all 16 NPUs and the W4A8 weights. Prefill uses DP1 × TP4 × PP4. Decode uses one global DP8 × TP4 × PP1 group across the two hosts: D1 runs global DP ranks 0–3 and D2 runs ranks 4–7, and each rank starts one TP4 replica on four local NPUs. Every Decode rank exposes its own HTTP API, and the proxy registers all eight Decode endpoints. Use the same image and weights on all three hosts.

Use these defaults for direct PD and three-tier caching. For [4K Prefill](#a3-prefill-settings) and [128K Decode](#a3-decode-settings), apply the overrides on the indicated hosts before starting the services.

| Parameter | Prefill | Decode |
| --- | --- | --- |
| DP × TP × PP | 1 × 4 × 4 | 8 × 4 × 1 across two nodes |
| Global DP ranks | 0 | D1: 0–3; D2: 4–7 |
| API port | 19100 | D1: 19200–19203; D2: 19300–19303 |
| DP RPC port | Not set (DP size 1) | 16920, D1 is the DP master |
| KV port | 24000 | 25000 + rank × 32 (D1); 26000 + local rank × 32 (D2) |
| PP layer partition | 17,15,15,13 | — |
| max-num-seqs | 16 | 128 per replica |
| max-num-batched-tokens | 16384 | 1024 |
| max-num-scheduled-tokens | 16384 | vLLM default |
| long-prefill-token-threshold | 16384 | vLLM default |
| gpu-memory-utilization | 0.86 | 0.95 |
| Execution mode | Eager | FULL_DECODE_ONLY with the default 512-token capture cap |
| HCCL_BUFFSIZE (MB) | 512 | 256 |
| Target `--kv-cache-dtype` | `int8` | `int8` |
| DSpark draft `kv_cache_dtype` | `bfloat16` | `bfloat16` |
| Indexer DCP | Disabled | Enabled, interleave size `128` |
| Dynamic EPLB redundant experts | 4 | 32 |
| `enable_fused_mc2` | `3` | `3` |

Use the W4A8 checkpoint with `fa_v.scale` tensors for INT8 KV caching (C8). Keep layers `0 1 2 57 58 59` in BF16 on all three hosts. For Indexer DCP, the `cann_ops_transformer` package on each Decode host must support `return_choice=2` in both `msa_index_score` and `msa_index_score_v2`.

The A3 scripts use `M31_DRAFT_KV` and `M31_INDEXER_CP` as shell variables for `--speculative-config` and `--attention-config`. DSpark uses standard rejection sampling with seven draft tokens. Enable Indexer DCP only on D1 and D2, with the interleave size set to the KV block size of `128`.

**950DT products deployment configuration**

Use one Prefill host and two Decode hosts, each with eight NPUs and the W4A4 weights. Prefill runs one DP1 × TP4 × PP2 service. D1 and D2 form a single DP4 × TP4 × PP1 / EP16 Decode group. Start two `vllm serve` processes on each Decode host. Each process serves one global DP rank with `--data-parallel-size-local 1` and `--data-parallel-rank`. All four ranks use D1's IP as `DECODE_HEAD_IP` and share DP RPC port `6885`.

Pass the local index (`0` or `1`) to each Decode script. The script selects the global rank, four NPUs and the ports for that process. The proxy or Motor Coordinator routes requests directly to the four HTTP endpoints.

| Host | Local index | Global DP rank | NPU IDs | HTTP port | KV base port |
| --- | --- | --- | --- | --- | --- |
| D1 | 0 | 0 | 0–3 | 31060 | 25000 |
| D1 | 1 | 1 | 4–7 | 31061 | 25032 |
| D2 | 0 | 2 | 0–3 | 31060 | 25000 |
| D2 | 1 | 3 | 4–7 | 31061 | 25032 |

The 950DT scripts target low latency with 128K input tokens and 1K output tokens. For 16K input, see the [Decode settings after the scripts](#950dt-decode-settings). Both workloads use the same Prefill script.

| Parameter | Prefill | Decode (128K input) |
| --- | --- | --- |
| DP × TP × PP | 1 × 4 × 2 | 4 × 4 × 1 across two nodes |
| Global DP ranks | 0 | 0–1 on D1 and 2–3 on D2 |
| API port | 31050 | 31060 and 31061 on each host |
| DP RPC port | 6884 | 6885, D1 is the DP master |
| KV base port | 30000 | 25000 and 25032 on each host |
| PP layer partition | `31,29` | — |
| MAX_MODEL_LEN | 1048576 | 1048576 |
| max-num-seqs | 128 | 128 per DP engine |
| max-num-batched-tokens | 16384 | 8192 |
| long-prefill-token-threshold | 2048 | vLLM default |
| gpu-memory-utilization | 0.92 | 0.92 |
| HCCL_BUFFSIZE (MB) | 1024 | 1024 |
| Main-model execution | Eager | `FULL_DECODE_ONLY` with the default capture limit |
| Main model `--kv-cache-dtype` | `fp8` | `fp8` |
| Indexer `indexer_kv_dtype` | `mxfp4` | `mxfp4` |
| DSpark draft `kv_cache_dtype` | `bfloat16` | `bfloat16` |
| Indexer context parallelism | Disabled | Enabled, interleave size `128` |
| `enable_fused_mc2` | `3` (MegaMoE with shared-expert fusion) | `0` (MegaMoE disabled) |

Keep `--kv-cache-dtype fp8` on all three hosts. On 950DT, the runtime can use mixed C4 and FP8 storage for the main model's Decode KV cache. The `indexer_kv_dtype` setting controls the sparse attention indexer's K cache independently. Set the DSpark draft's KV cache dtype in `--speculative-config`.

Enable Indexer decode context parallelism (DCP) only for 128K input on D1 and D2. Set `--cp-kv-cache-interleave-size 128` to match the KV block size selected by the Ascend backend. Keep Indexer DCP disabled on Prefill and for 16K Decode.

The `1048576`-token limit on Prefill and Decode includes the formatted prompt and the generated tokens.

**Deployment scripts**

=== "A2 series (W4A8)"

    **Prefill Nodes (P1 and P2)**

    Save the following as `run_prefill.sh` on both Prefill hosts. Set `PREFILL_NODE_RANK=0` on P1 and `1` on P2; keep `PREFILL_HEAD_IP` set to the P1 business IP on both hosts. P2 runs with `--headless`, so only P1 exposes the Prefill API. Start both hosts within a few seconds of each other.

    ```bash
    #!/usr/bin/env bash
    set -e

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A8"
    LOCAL_IP="<CURRENT_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    PREFILL_HEAD_IP="<P1_IP>"
    PREFILL_NODE_RANK=0  # Set to 1 on P2.
    SERVICE_PORT=8000
    KV_PORT=24000
    MAX_NUM_SEQS=16
    MAX_MODEL_LEN=133000
    MAX_BATCHED_TOKENS=32768
    MAX_SCHEDULED_TOKENS=32768
    LONG_PREFILL_TOKEN_THRESHOLD=32768
    GPU_MEMORY_UTILIZATION=0.86

    # Fixed runtime configuration.
    export VLLM_PP_LAYER_PARTITION=17,15,15,13
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=2048
    export HCCL_IF_IP="$LOCAL_IP"
    unset HCCL_INTRA_ROCE_ENABLE
    export HCCL_OP_EXPANSION_MODE=AIV
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

    # P1 serves the API; P2 joins the same engine as a headless worker.
    if [ "$PREFILL_NODE_RANK" -eq 1 ]; then
        EXTRA_SERVE_ARGS=(--headless)
    else
        EXTRA_SERVE_ARGS=()
    fi

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --hf-overrides '{"architectures":["MiniMaxM3SparseForCausalLM"]}' \
        --language-model-only \
        --quantization ascend \
        --dtype bfloat16 \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 4 \
        --enable-expert-parallel \
        --data-parallel-size 1 \
        --nnodes 2 \
        --distributed-executor-backend mp \
        --master-port 29501 \
        --master-addr "$PREFILL_HEAD_IP" \
        --node-rank "$PREFILL_NODE_RANK" \
        "${EXTRA_SERVE_ARGS[@]}" \
        --seed 1024 \
        --max-model-len "$MAX_MODEL_LEN" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --max-num-scheduled-tokens "$MAX_SCHEDULED_TOKENS" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --block-size 128 \
        --long-prefill-token-threshold "$LONG_PREFILL_TOKEN_THRESHOLD" \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --disable-hybrid-kv-cache-manager \
        --enforce-eager \
        --kv-cache-dtype bfloat16 \
        --speculative-config '{"method":"dspark","num_speculative_tokens":7,"enforce_eager":true,"kv_cache_dtype":"bfloat16"}' \
        --reasoning-parser minimax_m3 \
        --additional-config '{
            "enable_cpu_binding":true,
            "multistream_overlap_shared_expert":false,
            "enable_shared_expert_dp":true,
            "weight_nz_mode":1,
            "enable_flashcomm1":true,
            "enable_fused_mc2":2
        }' \
        --kv-transfer-config '{
            "kv_connector":"MooncakeConnectorV2",
            "kv_role":"kv_producer",
            "kv_port":'"$KV_PORT"',
            "engine_id":"m31flash-p-dp0",
            "kv_connector_extra_config":{
                "use_ascend_direct":true,
                "prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"17,15,15,13"},
                "decode":{"dp_size":8,"tp_size":4,"pp_size":1}
            }
        }'
    ```

    Start the Prefill engine on P1 and P2:

    ```bash
    nohup bash run_prefill.sh > prefill.log 2>&1 &
    ```

    **Decode Nodes (D1–D4)**

    Save the following as `run_decode.sh` on all four Decode hosts. On each host, set `HOST_INDEX` to the value from the Decode host values table (`0` on D1, `1` on D2, `2` on D3, `3` on D4) and keep `DECODE_HEAD_IP` set to the D1 business IP.

    ```bash
    #!/usr/bin/env bash
    set -e

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A8"
    LOCAL_IP="<CURRENT_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    DECODE_HEAD_IP="<D1_IP>"
    HOST_INDEX=${HOST_INDEX:-0}  # D1=0, D2=1, D3=2, D4=3.
    LOCAL_RANK=${LOCAL_RANK:-0}  # Start twice per host with LOCAL_RANK=0 and 1.
    DP_RANK=$((HOST_INDEX * 2 + LOCAL_RANK))
    SERVICE_PORT=$((8000 + LOCAL_RANK))
    DP_RPC_PORT=12321
    KV_PORT=36200
    MAX_NUM_SEQS=128
    MAX_MODEL_LEN=133000
    MAX_BATCHED_TOKENS=2048
    GPU_MEMORY_UTILIZATION=0.92

    # Fixed runtime configuration.
    export VLLM_USE_V2_MODEL_RUNNER=1
    export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=1024
    export HCCL_IF_IP="$LOCAL_IP"
    unset HCCL_INTRA_ROCE_ENABLE
    export HCCL_OP_EXPANSION_MODE=AIV
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES="$((LOCAL_RANK*4)),$((LOCAL_RANK*4+1)),$((LOCAL_RANK*4+2)),$((LOCAL_RANK*4+3))"

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --hf-overrides '{"architectures":["MiniMaxM3SparseForCausalLM"]}' \
        --language-model-only \
        --quantization ascend \
        --dtype bfloat16 \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 1 \
        --enable-expert-parallel \
        --distributed-executor-backend mp \
        --seed 1024 \
        --max-model-len "$MAX_MODEL_LEN" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --block-size 128 \
        --kv-cache-dtype bfloat16 \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --disable-hybrid-kv-cache-manager \
        --speculative-config '{"method":"dspark","num_speculative_tokens":7,"enforce_eager":true,"kv_cache_dtype":"bfloat16"}' \
        --reasoning-parser minimax_m3 \
        --data-parallel-size 8 \
        --data-parallel-size-local 1 \
        --data-parallel-rank "$DP_RANK" \
        --data-parallel-address "$DECODE_HEAD_IP" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --additional-config '{
            "enable_cpu_binding":true,
            "multistream_overlap_shared_expert":false,
            "enable_shared_expert_dp":true,
            "enable_flashcomm1":true,
            "weight_nz_mode":1,
            "enable_fused_mc2":2
        }' \
        --kv-transfer-config '{
            "kv_connector":"MooncakeConnectorV2",
            "kv_role":"kv_consumer",
            "kv_port":'"$KV_PORT"',
            "engine_id":"m31flash-d-dp'"$DP_RANK"'",
            "kv_connector_extra_config":{
                "use_ascend_direct":true,
                "prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"17,15,15,13"},
                "decode":{"dp_size":8,"tp_size":4,"pp_size":1}
            }
        }'
    ```

    On each Decode host, start both local ranks:

    ```bash
    for local_rank in 0 1; do
        LOCAL_RANK=$local_rank nohup bash run_decode.sh > "decode-$local_rank.log" 2>&1 &
    done
    ```

    **Load-balance Proxy**

    Download [load_balance_proxy_server_example.py](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py) and save it as `/workspace/load_balance_proxy_server_example.py` on a node that can reach the P1 Prefill and all Decode API ports. Save the following block as `proxy_server.sh` on that node, then start it after P1 and all eight Decode ranks print `Application startup complete`:

    ```bash
    #!/usr/bin/env bash
    set -e

    export no_proxy="${no_proxy:+${no_proxy},}<P1_IP>,<D1_IP>,<D2_IP>,<D3_IP>,<D4_IP>"
    export NO_PROXY="$no_proxy"

    PREFILL1_IP="<P1_IP>"
    DECODE1_IP="<D1_IP>"
    DECODE2_IP="<D2_IP>"
    DECODE3_IP="<D3_IP>"
    DECODE4_IP="<D4_IP>"

    python3 /workspace/load_balance_proxy_server_example.py \
        --host 0.0.0.0 \
        --port 1999 \
        --prefiller-hosts "$PREFILL1_IP" \
        --prefiller-ports 8000 \
        --decoder-hosts \
            "$DECODE1_IP" "$DECODE1_IP" \
            "$DECODE2_IP" "$DECODE2_IP" \
            "$DECODE3_IP" "$DECODE3_IP" \
            "$DECODE4_IP" "$DECODE4_IP" \
        --decoder-ports \
            8000 8001 \
            8000 8001 \
            8000 8001 \
            8000 8001
    ```

    ```bash
    bash proxy_server.sh
    ```

    Alternatively, run MindIE-Motor Coordinator on the proxy host in place of `bash proxy_server.sh`.

    ```bash
    PREFILL1_IP="<P1_IP>"
    DECODE1_IP="<D1_IP>"
    DECODE2_IP="<D2_IP>"
    DECODE3_IP="<D3_IP>"
    DECODE4_IP="<D4_IP>"
    unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY ALL_PROXY all_proxy

    python3 -m coord \
        --host 0.0.0.0 --port 1999 \
        --prefill "${PREFILL1_IP}:8000" \
        --decode "${DECODE1_IP}:8000,8001;${DECODE2_IP}:8000,8001;${DECODE3_IP}:8000,8001;${DECODE4_IP}:8000,8001"
    ```

    Send requests to port `1999` with model name `minimax-m3.1-flash`.

=== "A3 series (W4A8)"

    Configure the scripts for your workload before starting P, D1 and D2. Each Decode script takes a local rank from `0` to `3`. The same local rank selects the same four NPU IDs on each host.

    **Prefill Node (P)**

    Save the following as `run_prefill.sh` on the Prefill node. The A3 Prefill and Decode scripts select CANN MegaMoE with shared-expert fusion (`enable_fused_mc2=3`) and require `cann_ops_transformer` in every Prefill and Decode container.

    ```bash
    #!/usr/bin/env bash
    set -e

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A8"
    LOCAL_IP="<CURRENT_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    SERVICE_PORT=19100
    KV_PORT=24000
    MAX_NUM_SEQS=16
    MAX_MODEL_LEN=1048576
    MAX_BATCHED_TOKENS=16384
    MAX_SCHEDULED_TOKENS=16384
    LONG_PREFILL_TOKEN_THRESHOLD=16384
    GPU_MEMORY_UTILIZATION=0.86

    M31_DRAFT_KV=bfloat16
    M31_INDEXER_CP=false

    # Fixed runtime configuration.
    export VLLM_HOST_IP="$LOCAL_IP"
    export PYTHONHASHSEED=0
    export VLLM_PP_LAYER_PARTITION=17,15,15,13
    export VLLM_USE_V2_MODEL_RUNNER=1
    export HCCL_BUFFSIZE=512
    export HCCL_IF_IP="$LOCAL_IP"
    unset HCCL_INTRA_ROCE_ENABLE
    export HCCL_OP_EXPANSION_MODE=AIV
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
    export VLLM_USE_FASTOKENS=1

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --limit-mm-per-prompt '{"image":8,"video":0}' \
        --enable-request-id-headers \
        --quantization ascend \
        --dtype bfloat16 \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 4 \
        --enable-expert-parallel \
        --enable-eplb \
        --eplb-config '{"num_redundant_experts":4,"window_size":200,"step_interval":200,"use_async":true}' \
        --distributed-executor-backend mp \
        --seed 1024 \
        --max-model-len "$MAX_MODEL_LEN" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --max-num-scheduled-tokens "$MAX_SCHEDULED_TOKENS" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --block-size 128 \
        --kv-cache-dtype int8 \
        --kv-cache-dtype-skip-layers 0 1 2 57 58 59 \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --disable-hybrid-kv-cache-manager \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "rejection_sample_method":"standard",
            "enforce_eager":true,
            "kv_cache_dtype":"'"$M31_DRAFT_KV"'"
        }' \
        --attention-config '{"indexer_decode_cp":'"$M31_INDEXER_CP"'}' \
        --reasoning-parser minimax_m3 \
        --data-parallel-size 1 \
        --enforce-eager \
        --long-prefill-token-threshold "$LONG_PREFILL_TOKEN_THRESHOLD" \
        --additional-config '{
            "eplb_config":{"mode":"dynamic","load_collection_phase":"all"},
            "enable_cpu_binding":true,
            "multistream_overlap_shared_expert":false,
            "enable_shared_expert_dp":true,
            "weight_nz_mode":1,
            "enable_flashcomm1":true,
            "enable_fused_mc2":3
        }' \
        --kv-transfer-config '{
            "kv_connector":"MooncakeConnectorV2",
            "kv_role":"kv_producer",
            "kv_port":'"$KV_PORT"',
            "engine_id":"m31flash-p-dp0",
            "kv_load_failure_policy":"fail",
            "kv_connector_extra_config":{
                "use_ascend_direct":true,
                "prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"17,15,15,13"},
                "decode":{"dp_size":8,"tp_size":4,"pp_size":1}
            }
        }'
    ```

    **A3 Prefill settings for 4K input**
    {: #a3-prefill-settings }

    !!! note "4K input on P"

        In `run_prefill.sh`, replace the three `16384` token limits with the following values. Keep `--enforce-eager` and leave both Decode scripts unchanged.

        ```bash
        MAX_BATCHED_TOKENS=4096
        MAX_SCHEDULED_TOKENS=4096
        LONG_PREFILL_TOKEN_THRESHOLD=4096
        ```

    Start the Prefill engine:

    ```bash
    nohup bash run_prefill.sh > prefill.log 2>&1 &
    ```

    **A3 Decode settings for 128K input**
    {: #a3-decode-settings }

    !!! note "128K input tokens and 1K output tokens on D1 and D2"

        In both `run_decode_d1.sh` and `run_decode_d2.sh`, replace the settings below before starting any Decode rank. Keep Prefill unchanged.

        | Decode setting | Default | 128K input |
        | --- | --- | --- |
        | `MAX_NUM_SEQS` per DP engine | `128` | `28` |
        | `MAX_BATCHED_TOKENS` | `1024` | `256` |
        | `GPU_MEMORY_UTILIZATION` | `0.95` | `0.97` |
        | `HCCL_BUFFSIZE` (MB) | `256` | `128` |

        Replace `COMPILATION_CONFIG` with the following assignment. The largest graph covers 28 requests per DP engine with seven draft tokens each (`28 × (1 + 7) = 224`). Check the available KV cache capacity before increasing concurrency.

        ```bash
        COMPILATION_CONFIG='{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[8,16,32,48,64,80,88,96,104,112,120,128,160,192,208,216,224]}'
        ```

    **Decode Node 1 (D1, DP ranks 0–3)**

    Save the following as `run_decode_d1.sh` on D1. Set `LOCAL_IP` and `NIC_NAME` for this host. The script also uses this IP as the Data Parallel master address of the global DP8 group, so D2 must point at the same IP. Keep the image, weights, global parallelism, and RPC port identical on both Decode nodes.

    ```bash
    #!/usr/bin/env bash
    set -e

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A8"
    LOCAL_IP="<CURRENT_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    LOCAL_RANK=${1:-}
    if [[ ! "$LOCAL_RANK" =~ ^[0-3]$ ]]; then
        echo "Usage: bash $0 <0|1|2|3>" >&2
        exit 2
    fi
    DP_RANK=$LOCAL_RANK
    SERVICE_PORT=$((19200 + DP_RANK))
    DP_RPC_PORT=16920
    KV_PORT=$((25000 + DP_RANK*32))
    MAX_NUM_SEQS=128
    MAX_MODEL_LEN=1048576
    MAX_BATCHED_TOKENS=1024
    GPU_MEMORY_UTILIZATION=0.95
    COMPILATION_CONFIG='{"cudagraph_mode":"FULL_DECODE_ONLY"}'

    M31_DRAFT_KV=bfloat16
    M31_INDEXER_CP=true

    # Fixed runtime configuration.
    export VLLM_HOST_IP="$LOCAL_IP"
    export PYTHONHASHSEED=0
    export VLLM_USE_V2_MODEL_RUNNER=1
    export HCCL_BUFFSIZE=256
    export HCCL_IF_IP="$LOCAL_IP"
    unset HCCL_INTRA_ROCE_ENABLE
    export HCCL_OP_EXPANSION_MODE=AIV
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES="$((DP_RANK*4)),$((DP_RANK*4+1)),$((DP_RANK*4+2)),$((DP_RANK*4+3))"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --limit-mm-per-prompt '{"image":8,"video":0}' \
        --enable-request-id-headers \
        --quantization ascend \
        --dtype bfloat16 \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 1 \
        --enable-expert-parallel \
        --enable-eplb \
        --eplb-config '{"num_redundant_experts":32,"window_size":200,"step_interval":200,"use_async":true}' \
        --distributed-executor-backend mp \
        --seed 1024 \
        --max-model-len "$MAX_MODEL_LEN" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --block-size 128 \
        --kv-cache-dtype int8 \
        --kv-cache-dtype-skip-layers 0 1 2 57 58 59 \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --disable-hybrid-kv-cache-manager \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "rejection_sample_method":"standard",
            "enforce_eager":false,
            "kv_cache_dtype":"'"$M31_DRAFT_KV"'"
        }' \
        --attention-config '{"indexer_decode_cp":'"$M31_INDEXER_CP"'}' \
        --reasoning-parser minimax_m3 \
        --data-parallel-size 8 \
        --data-parallel-size-local 1 \
        --data-parallel-rank "$DP_RANK" \
        --data-parallel-address "$LOCAL_IP" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --cp-kv-cache-interleave-size 128 \
        --no-enable-batch-sharded-sampling \
        --compilation-config "$COMPILATION_CONFIG" \
        --additional-config '{
            "eplb_config":{"mode":"dynamic","load_collection_phase":"all"},
            "enable_cpu_binding":true,
            "multistream_overlap_shared_expert":false,
            "enable_shared_expert_dp":true,
            "enable_flashcomm1":true,
            "weight_nz_mode":1,
            "enable_fused_mc2":3
        }' \
        --kv-transfer-config '{
            "kv_connector":"MooncakeConnectorV2",
            "kv_role":"kv_consumer",
            "kv_port":'"$KV_PORT"',
            "engine_id":"m31flash-d-dp'"$DP_RANK"'",
            "kv_load_failure_policy":"fail",
            "kv_connector_extra_config":{
                "use_ascend_direct":true,
                "prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"17,15,15,13"},
                "decode":{"dp_size":8,"tp_size":4,"pp_size":1}
            }
        }'
    ```

    Start all four D1 replicas; each replica serves one global DP rank:

    ```bash
    for rank in 0 1 2 3; do
        nohup bash run_decode_d1.sh "$rank" > "decode-$rank.log" 2>&1 &
    done
    ```

    **Decode Node 2 (D2, DP ranks 4–7)**

    Save the following as `run_decode_d2.sh` on D2. Set `LOCAL_IP` and `NIC_NAME` for this host, and set `DECODE_HEAD_IP` to the D1 IP used above. The argument is the local rank on this node; global DP ranks are offset by four.

    ```bash
    #!/usr/bin/env bash
    set -e

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A8"
    LOCAL_IP="<CURRENT_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    DECODE_HEAD_IP="<DECODE1_NODE_IP>"
    LOCAL_RANK=${1:-}
    if [[ ! "$LOCAL_RANK" =~ ^[0-3]$ ]]; then
        echo "Usage: bash $0 <0|1|2|3>" >&2
        exit 2
    fi
    DP_RANK=$((LOCAL_RANK + 4))
    SERVICE_PORT=$((19300 + LOCAL_RANK))
    DP_RPC_PORT=16920
    KV_PORT=$((26000 + LOCAL_RANK*32))
    MAX_NUM_SEQS=128
    MAX_MODEL_LEN=1048576
    MAX_BATCHED_TOKENS=1024
    GPU_MEMORY_UTILIZATION=0.95
    COMPILATION_CONFIG='{"cudagraph_mode":"FULL_DECODE_ONLY"}'

    M31_DRAFT_KV=bfloat16
    M31_INDEXER_CP=true

    # Fixed runtime configuration.
    export VLLM_HOST_IP="$LOCAL_IP"
    export PYTHONHASHSEED=0
    export VLLM_USE_V2_MODEL_RUNNER=1
    export HCCL_BUFFSIZE=256
    export HCCL_IF_IP="$LOCAL_IP"
    unset HCCL_INTRA_ROCE_ENABLE
    export HCCL_OP_EXPANSION_MODE=AIV
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES="$((LOCAL_RANK*4)),$((LOCAL_RANK*4+1)),$((LOCAL_RANK*4+2)),$((LOCAL_RANK*4+3))"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --limit-mm-per-prompt '{"image":8,"video":0}' \
        --enable-request-id-headers \
        --quantization ascend \
        --dtype bfloat16 \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 1 \
        --enable-expert-parallel \
        --enable-eplb \
        --eplb-config '{"num_redundant_experts":32,"window_size":200,"step_interval":200,"use_async":true}' \
        --distributed-executor-backend mp \
        --seed 1024 \
        --max-model-len "$MAX_MODEL_LEN" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --block-size 128 \
        --kv-cache-dtype int8 \
        --kv-cache-dtype-skip-layers 0 1 2 57 58 59 \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --disable-hybrid-kv-cache-manager \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "rejection_sample_method":"standard",
            "enforce_eager":false,
            "kv_cache_dtype":"'"$M31_DRAFT_KV"'"
        }' \
        --attention-config '{"indexer_decode_cp":'"$M31_INDEXER_CP"'}' \
        --reasoning-parser minimax_m3 \
        --data-parallel-size 8 \
        --data-parallel-size-local 1 \
        --data-parallel-rank "$DP_RANK" \
        --data-parallel-address "$DECODE_HEAD_IP" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --cp-kv-cache-interleave-size 128 \
        --no-enable-batch-sharded-sampling \
        --compilation-config "$COMPILATION_CONFIG" \
        --additional-config '{
            "eplb_config":{"mode":"dynamic","load_collection_phase":"all"},
            "enable_cpu_binding":true,
            "multistream_overlap_shared_expert":false,
            "enable_shared_expert_dp":true,
            "enable_flashcomm1":true,
            "weight_nz_mode":1,
            "enable_fused_mc2":3
        }' \
        --kv-transfer-config '{
            "kv_connector":"MooncakeConnectorV2",
            "kv_role":"kv_consumer",
            "kv_port":'"$KV_PORT"',
            "engine_id":"m31flash-d-dp'"$DP_RANK"'",
            "kv_load_failure_policy":"fail",
            "kv_connector_extra_config":{
                "use_ascend_direct":true,
                "prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"17,15,15,13"},
                "decode":{"dp_size":8,"tp_size":4,"pp_size":1}
            }
        }'
    ```

    Start all four D2 replicas:

    ```bash
    for rank in 0 1 2 3; do
        nohup bash run_decode_d2.sh "$rank" > "decode-$((rank+4)).log" 2>&1 &
    done
    ```

    **Load-balance Proxy**

    Download [load_balance_proxy_server_example.py](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py) from the official repository and save it as `/workspace/load_balance_proxy_server_example.py` on a node that can reach all Prefill and Decode API ports.

    Save the following as `proxy_server.sh` and start it after Prefill and all eight Decode replicas print `Application startup complete`:

    ```bash
    #!/usr/bin/env bash
    set -e

    export no_proxy="${no_proxy:+${no_proxy},}<PREFILL_NODE_IP>,<DECODE1_NODE_IP>,<DECODE2_NODE_IP>"
    export NO_PROXY="$no_proxy"

    PREFILL_IP="<PREFILL_NODE_IP>"
    DECODE1_IP="<DECODE1_NODE_IP>"
    DECODE2_IP="<DECODE2_NODE_IP>"

    python3 /workspace/load_balance_proxy_server_example.py \
        --host 0.0.0.0 \
        --port 19080 \
        --prefiller-hosts "$PREFILL_IP" \
        --prefiller-ports 19100 \
        --decoder-hosts \
            "$DECODE1_IP" "$DECODE1_IP" "$DECODE1_IP" "$DECODE1_IP" \
            "$DECODE2_IP" "$DECODE2_IP" "$DECODE2_IP" "$DECODE2_IP" \
        --decoder-ports \
            19200 19201 19202 19203 \
            19300 19301 19302 19303
    ```

    ```bash
    bash proxy_server.sh
    ```

    Alternatively, run MindIE-Motor Coordinator on the proxy host in place of `bash proxy_server.sh`.

    ```bash
    PREFILL_IP="<PREFILL_NODE_IP>"
    DECODE1_IP="<DECODE1_NODE_IP>"
    DECODE2_IP="<DECODE2_NODE_IP>"
    unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY ALL_PROXY all_proxy

    python3 -m coord \
        --host 0.0.0.0 --port 19080 \
        --prefill "${PREFILL_IP}:19100" \
        --decode "${DECODE1_IP}:19200,19201,19202,19203;${DECODE2_IP}:19300,19301,19302,19303"
    ```

    Send requests to port `19080` with model name `minimax-m3.1-flash`.

=== "950DT products"

    **Prefill Node (P)**

    Save the following as `run_prefill.sh` on the Prefill node.

    ```bash
    #!/usr/bin/env bash
    set -e

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A4"
    LOCAL_IP="<CURRENT_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    SERVICE_PORT=31050
    DP_RPC_PORT=6884
    KV_PORT=30000
    MAX_NUM_SEQS=128
    MAX_MODEL_LEN=1048576
    MAX_BATCHED_TOKENS=16384
    LONG_PREFILL_TOKEN_THRESHOLD=2048
    GPU_MEMORY_UTILIZATION=0.92

    # Fixed runtime configuration.
    export VLLM_PP_LAYER_PARTITION="31,29"
    export VLLM_USE_FASTOKENS=1
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=1800
    export HCCL_BUFFSIZE=1024
    export HCCL_IF_IP="$LOCAL_IP"
    export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --data-parallel-size 1 \
        --data-parallel-size-local 1 \
        --data-parallel-address "$LOCAL_IP" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 2 \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --long-prefill-token-threshold "$LONG_PREFILL_TOKEN_THRESHOLD" \
        --max-model-len "$MAX_MODEL_LEN" \
        --disable-hybrid-kv-cache-manager \
        --enable-expert-parallel \
        --quantization ascend \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --distributed-executor-backend mp \
        --kv-cache-dtype fp8 \
        --reasoning-parser minimax_m3 \
        --enable-auto-tool-choice \
        --tool-call-parser minimax_m3 \
        --language-model-only \
        --safetensors-load-strategy prefetch \
        --enforce-eager \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --attention-config '{"indexer_kv_dtype":"mxfp4"}' \
        --additional-config '{
            "enable_cpu_binding": true,
            "multistream_overlap_shared_expert": false,
            "enable_shared_expert_dp": true,
            "enable_flashcomm1": true,
            "enable_fused_mc2": 3
        }' \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "enforce_eager":true,
            "kv_cache_dtype":"bfloat16"
        }' \
        --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "kv_port": "'"$KV_PORT"'",
            "kv_connector_extra_config": {
                "use_ascend_direct": true,
                "prefill": {
                    "dp_size": 1,
                    "tp_size": 4,
                    "pp_size": 2
                },
                "decode": {
                    "dp_size": 4,
                    "tp_size": 4,
                    "pp_size": 1
                }
            }
        }'
    ```

    Start the Prefill engine:

    ```bash
    nohup bash run_prefill.sh > prefill.log 2>&1 &
    ```

    **Decode Head Node (D1, DP ranks 0–1)**

    Save the following as `run_decode_head.sh` on D1. Set `LOCAL_IP` and `NIC_NAME` for this host. Both processes use D1's IP as `DECODE_HEAD_IP`.

    ```bash
    #!/usr/bin/env bash
    set -e

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A4"
    LOCAL_IP="<CURRENT_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    # D1 is the DP master. Set DECODE_HEAD_IP to this address on D2.
    DECODE_HEAD_IP="$LOCAL_IP"
    DP_RPC_PORT=6885

    LOCAL_INDEX="${1:-}"
    if [[ "$LOCAL_INDEX" != 0 && "$LOCAL_INDEX" != 1 ]]; then
        echo "Usage: bash $0 <0|1>" >&2
        exit 2
    fi
    DP_RANK=$LOCAL_INDEX
    SERVICE_PORT=$((31060 + LOCAL_INDEX))
    KV_PORT=$((25000 + 32 * LOCAL_INDEX))
    NPU_BASE=$((4 * LOCAL_INDEX))
    HCCL_BASE=$((60000 + 200 * LOCAL_INDEX))

    MAX_NUM_SEQS=128
    MAX_MODEL_LEN=1048576
    MAX_BATCHED_TOKENS=8192
    GPU_MEMORY_UTILIZATION=0.92

    # Fixed runtime configuration.
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=1800
    export HCCL_BUFFSIZE=1024
    export HCCL_IF_IP="$LOCAL_IP"
    export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES="$NPU_BASE,$((NPU_BASE + 1)),$((NPU_BASE + 2)),$((NPU_BASE + 3))"
    export HCCL_NPU_SOCKET_PORT_RANGE="$HCCL_BASE-$((HCCL_BASE + 100))"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --data-parallel-size 4 \
        --data-parallel-size-local 1 \
        --data-parallel-rank "$DP_RANK" \
        --data-parallel-address "$DECODE_HEAD_IP" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 1 \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --max-model-len "$MAX_MODEL_LEN" \
        --disable-hybrid-kv-cache-manager \
        --enable-batch-sharded-sampling \
        --enable-expert-parallel \
        --quantization ascend \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --distributed-executor-backend mp \
        --kv-cache-dtype fp8 \
        --reasoning-parser minimax_m3 \
        --enable-auto-tool-choice \
        --tool-call-parser minimax_m3 \
        --language-model-only \
        --safetensors-load-strategy prefetch \
        --enable-prefix-caching \
        --seed 1024 \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --attention-config '{"indexer_kv_dtype":"mxfp4","indexer_decode_cp":true}' \
        --cp-kv-cache-interleave-size 128 \
        --additional-config '{
            "enable_cpu_binding": true,
            "ascend_compilation_config": {
                "fuse_qknorm_rope": false
            },
            "multistream_overlap_shared_expert": true,
            "enable_shared_expert_dp": true,
            "enable_flashcomm1": true,
            "enable_fused_mc2": 0
        }' \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "kv_cache_dtype":"bfloat16"
        }' \
        --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_consumer",
            "kv_port": '"$KV_PORT"',
            "kv_connector_extra_config": {
                "use_ascend_direct": true,
                "prefill": {
                    "dp_size": 1,
                    "tp_size": 4,
                    "pp_size": 2
                },
                "decode": {
                    "dp_size": 4,
                    "tp_size": 4,
                    "pp_size": 1
                }
            }
        }'
    ```

    Start ranks 0 and 1 on D1. Start D2 from a separate shell while D1 initializes.

    ```bash
    for i in 0 1; do
        nohup bash run_decode_head.sh "$i" > "decode-$i.log" 2>&1 &
    done
    ```

    **Decode Worker Node (D2, DP ranks 2–3)**

    Save the following as `run_decode_worker.sh` on D2. Set `LOCAL_IP` and `NIC_NAME` for D2 and `DECODE_HEAD_IP` to D1's IP. Local indices `0` and `1` map to global ranks `2` and `3`.

    ```bash
    #!/usr/bin/env bash
    set -e

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A4"
    LOCAL_IP="<CURRENT_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    # Use the same DP master address as D1.
    DECODE_HEAD_IP="<DECODE1_NODE_IP>"
    DP_RPC_PORT=6885

    LOCAL_INDEX="${1:-}"
    if [[ "$LOCAL_INDEX" != 0 && "$LOCAL_INDEX" != 1 ]]; then
        echo "Usage: bash $0 <0|1>" >&2
        exit 2
    fi
    DP_RANK=$((LOCAL_INDEX + 2))
    SERVICE_PORT=$((31060 + LOCAL_INDEX))
    KV_PORT=$((25000 + 32 * LOCAL_INDEX))
    NPU_BASE=$((4 * LOCAL_INDEX))
    HCCL_BASE=$((60000 + 200 * LOCAL_INDEX))

    MAX_NUM_SEQS=128
    MAX_MODEL_LEN=1048576
    MAX_BATCHED_TOKENS=8192
    GPU_MEMORY_UTILIZATION=0.92

    # Fixed runtime configuration.
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=1800
    export HCCL_BUFFSIZE=1024
    export HCCL_IF_IP="$LOCAL_IP"
    export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES="$NPU_BASE,$((NPU_BASE + 1)),$((NPU_BASE + 2)),$((NPU_BASE + 3))"
    export HCCL_NPU_SOCKET_PORT_RANGE="$HCCL_BASE-$((HCCL_BASE + 100))"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --data-parallel-size 4 \
        --data-parallel-size-local 1 \
        --data-parallel-rank "$DP_RANK" \
        --data-parallel-address "$DECODE_HEAD_IP" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 1 \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --max-model-len "$MAX_MODEL_LEN" \
        --disable-hybrid-kv-cache-manager \
        --enable-batch-sharded-sampling \
        --enable-expert-parallel \
        --quantization ascend \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --distributed-executor-backend mp \
        --kv-cache-dtype fp8 \
        --reasoning-parser minimax_m3 \
        --enable-auto-tool-choice \
        --tool-call-parser minimax_m3 \
        --language-model-only \
        --safetensors-load-strategy prefetch \
        --enable-prefix-caching \
        --seed 1024 \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --attention-config '{"indexer_kv_dtype":"mxfp4","indexer_decode_cp":true}' \
        --cp-kv-cache-interleave-size 128 \
        --additional-config '{
            "enable_cpu_binding": true,
            "ascend_compilation_config": {
                "fuse_qknorm_rope": false
            },
            "multistream_overlap_shared_expert": true,
            "enable_shared_expert_dp": true,
            "enable_flashcomm1": true,
            "enable_fused_mc2": 0
        }' \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "kv_cache_dtype":"bfloat16"
        }' \
        --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_consumer",
            "kv_port": '"$KV_PORT"',
            "kv_connector_extra_config": {
                "use_ascend_direct": true,
                "prefill": {
                    "dp_size": 1,
                    "tp_size": 4,
                    "pp_size": 2
                },
                "decode": {
                    "dp_size": 4,
                    "tp_size": 4,
                    "pp_size": 1
                }
            }
        }'
    ```

    Start ranks 2 and 3 on D2.

    ```bash
    for i in 0 1; do
        nohup bash run_decode_worker.sh "$i" > "decode-$((i + 2)).log" 2>&1 &
    done
    ```

    All four ranks must join before the distributed Decode group can become ready.

    **950DT Decode settings for 16K input**
    {: #950dt-decode-settings }

    !!! note "High concurrency with 16K input tokens and 1K output tokens"

        For 16K input, apply all six changes to **both D1 and D2** before starting the engines. These settings enable MegaMoE with shared-expert fusion and disable Indexer DCP. Keep the Prefill script unchanged.

        | Decode setting | 128K input (default) | 16K input |
        | --- | --- | --- |
        | `MAX_NUM_SEQS` per DP engine | `128` | `256` |
        | `--compilation-config` | `{"cudagraph_mode":"FULL_DECODE_ONLY"}` | `{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":2048}` |
        | `--attention-config` | `{"indexer_kv_dtype":"mxfp4","indexer_decode_cp":true}` | `{"indexer_kv_dtype":"mxfp4"}` |
        | `--cp-kv-cache-interleave-size` | `128` | Remove the option |
        | `enable_fused_mc2` in `--additional-config` | `0` | `3` |
        | `multistream_overlap_shared_expert` in `--additional-config` | `true` | `false` |

        For 128K input, omit `max_cudagraph_capture_size` to use the runtime default. For 16K input with seven draft tokens, a capture size of `2048` covers 256 uniform requests per DP engine (`256 × (1 + 7) = 2048`). Larger captures can reduce the memory available for KV cache.

    **Request routing**
    {: #950dt-request-routing }

    Wait for `Application startup complete` in `prefill.log` on P, `decode-0.log` and `decode-1.log` on D1, and `decode-2.log` and `decode-3.log` on D2. From the router host, check that all five endpoints return HTTP 200 from `/health`. Replace the IP placeholders with the addresses of the three hosts.

    ```bash
    PREFILL_IP="<PREFILL_NODE_IP>"
    DECODE1_IP="<DECODE1_NODE_IP>"
    DECODE2_IP="<DECODE2_NODE_IP>"

    for endpoint in "$PREFILL_IP:31050" "$DECODE1_IP:31060" "$DECODE1_IP:31061" \
                    "$DECODE2_IP:31060" "$DECODE2_IP:31061"; do
        curl --noproxy '*' -sS -o /dev/null -w "$endpoint %{http_code}\n" "http://$endpoint/health"
    done
    ```

    Start **one** of the following routers on port `19080`.

    === "Load-balance Proxy"

        Download [load_balance_proxy_server_example.py](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py) from the official repository and save it as `/workspace/load_balance_proxy_server_example.py`.

        Save the following as `proxy_server.sh`. Replace the three host IPs in both `no_proxy` and the endpoint variables. List each Decode IP twice so that the four host and port pairs follow global rank order.

        ```bash
        #!/usr/bin/env bash
        set -e

        export no_proxy="${no_proxy:+${no_proxy},}<PREFILL_NODE_IP>,<DECODE1_NODE_IP>,<DECODE2_NODE_IP>"
        export NO_PROXY="$no_proxy"

        PREFILL_IP="<PREFILL_NODE_IP>"
        DECODE1_IP="<DECODE1_NODE_IP>"
        DECODE2_IP="<DECODE2_NODE_IP>"

        python3 /workspace/load_balance_proxy_server_example.py \
            --host 0.0.0.0 \
            --port 19080 \
            --prefiller-hosts "$PREFILL_IP" \
            --prefiller-ports 31050 \
            --decoder-hosts "$DECODE1_IP" "$DECODE1_IP" "$DECODE2_IP" "$DECODE2_IP" \
            --decoder-ports 31060 31061 31060 31061 \
            --max-retries 0 \
            --workers 4
        ```

        ```bash
        bash proxy_server.sh
        ```

    === "MindIE Motor Coordinator"

        Install the standalone `mindie-motor-coord` package as described in [Coordinator deployment](https://mindie-motor.readthedocs.io/zh-cn/latest/user_guide/deployment/standalone/). Check that `python3 -m coord --help` lists `--prefill` and `--decode`. With the full MindIE Motor installation, you can also use `python3 -m motor.coord`.

        Save the following as `motor_server.sh`. Set `COORDINATOR_IP` to the local IPv4 address reachable by clients. List the four endpoints in global rank order, separated by semicolons, in **one quoted `--decode` argument** so that Motor registers a single Decode group.

        ```bash
        #!/usr/bin/env bash
        set -e

        COORDINATOR_IP="<COORDINATOR_IP>"
        PREFILL_IP="<PREFILL_NODE_IP>"
        DECODE1_IP="<DECODE1_NODE_IP>"
        DECODE2_IP="<DECODE2_NODE_IP>"

        export no_proxy="${no_proxy:+${no_proxy},}localhost,127.0.0.1,$COORDINATOR_IP,$PREFILL_IP,$DECODE1_IP,$DECODE2_IP"
        export NO_PROXY="$no_proxy"

        python3 -m coord \
            --host "$COORDINATOR_IP" \
            --port 19080 \
            --dispatch-mode cpcd \
            --startup-timeout 1800 \
            --prefill "$PREFILL_IP:31050" \
            --decode "$DECODE1_IP:31060;$DECODE1_IP:31061;$DECODE2_IP:31060;$DECODE2_IP:31061"
        ```

        ```bash
        bash motor_server.sh
        ```

    Send requests to the selected service on port `19080` with model name `minimax-m3.1-flash`. See [Section 6](#6-functional-verification) for an example.

### 5.4 PD Disaggregation with Three-Tier KV Caching {: #54-prefill-decode-disaggregation-with-kv-cache-pool }

This section adds pooled host memory and a local SSD tier to the NPU KV cache in [Section 5.3.1](#531-direct-pd-disaggregation). Keep the same three hosts and select the tab for your hardware in each step.

| Hardware | `AscendStoreConnector` backend | Start on Prefill (P) | Configure on P, D1 and D2 |
| --- | --- | --- | --- |
| Atlas 800I A3 | `mooncake` | Mooncake Master | `mooncake.json` and an SSD directory |
| 950DT products | `memcache` | Memcache MetaService | `mmc-local.conf` and a dedicated SSD block device |

On both platforms, `MultiConnector` combines two connectors. `MooncakeConnectorV2` transfers the current request's KV cache from Prefill to Decode. `AscendStoreConnector` lets Prefill store and reuse prefixes across requests. The 950DT deployment uses Mooncake only for P→D transfer, so it does not need Mooncake Master or `mooncake.json`.

#### 5.4.1 Prerequisites

=== "A3 series (W4A8)"

    Mount the host HCCN config into every A3 container that participates in pooling:

    ```bash
    -v /etc/hccn.conf:/etc/hccn.conf:ro
    ```

    Use a directory on each host's local SSD for Mooncake Store. The example mounts it at `/nvme/mooncake_offload` inside the container.

    On each host, first identify the local SSD and its mount point:

    ```bash
    lsblk -o NAME,TYPE,SIZE,ROTA,FSTYPE,MOUNTPOINTS,MODEL
    df -hT
    ```

    Use `MODEL` to identify the SSD and `MOUNTPOINTS` to find its mounted filesystem. `ROTA=0` indicates a non-rotational device; confirm the storage type with the machine's disk information, especially for RAID or virtual disks. Choose an existing local SSD filesystem with enough free space. A shared network filesystem is not the local SSD tier.

    For example, if the SSD is mounted at `/data/nvme`, create the offload directory there before starting the container. Replace `/data/nvme` below with the actual SSD mount point:

    ```bash
    mkdir -p /data/nvme/mooncake_offload
    findmnt -T /data/nvme/mooncake_offload
    df -hT /data/nvme/mooncake_offload
    ```

    Confirm that `findmnt` reports the selected SSD filesystem and that `df` shows enough available space. Creating a directory named `/nvme` alone does not mount an SSD or ensure that data is stored on one.

    Add this bind mount when creating each model container:

    ```bash
    -v /data/nvme/mooncake_offload:/nvme/mooncake_offload
    ```

    The left side is the directory on that host's SSD; the right side is the directory visible inside the container. With this mapping, keep `"ssd_offload_path": "/nvme/mooncake_offload"` in `mooncake.json`. If the container path changes, update `ssd_offload_path` to match. Use an absolute path that exists and is writable by the vLLM process; do not use a symlink. Repeat this setup on P and every D host: identical path strings refer to separate local SSD storage on each host. The backend creates per-rank subdirectories beneath it. The installed Mooncake package must support the `enable_ssd_offload` and `ssd_offload_path` arguments in `MooncakeDistributedStore.setup()`; use the dependencies in the [KV Cache Pool Deployment Guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md).

    Place `mooncake.json` next to the role scripts on every node (`run_prefill.sh` and the two Decode scripts). Use the same reachable Mooncake Master address and `tenant_id` across P and D. `global_segment_size` is allocated per worker rank, not per node; a non-zero value must be aligned to `1GB`. If `MOONCAKE_GLOBAL_SEGMENT_SIZE` is already exported, update it to the intended size or unset it before startup because it overrides the JSON value.

    Use the following `mooncake.json` on P, D1, and D2. Replace `<MOONCAKE_MASTER_IP>` with the actual Master IP.

    ```json
    {
      "metadata_server": "P2PHANDSHAKE",
      "protocol": "ascend",
      "device_name": "",
      "master_server_address": "<MOONCAKE_MASTER_IP>:50088",
      "global_segment_size": "4GB",
      "preferred_segment": false,
      "prefer_alloc_in_same_node": true,
      "enable_ssd_offload": true,
      "ssd_offload_path": "/nvme/mooncake_offload",
      "tenant_id": "default"
    }
    ```

    The A3 example uses `4GB` per worker rank on P and both D nodes. Adjust this value to each machine's available allocatable memory and fragmentation after reserving memory for vLLM and other processes. Allow additional space for the SSD I/O buffer and allocation headroom, and account for all contributing worker ranks on the node.

=== "950DT products"

    **Prepare the containers and SSDs**

    This example uses embedded Memcache with Device UB (`device_urma`). On P, D1 and D2, follow the [Memcache prerequisites and installation steps](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend) for 950DT. Keep the `/etc/hixlep/` mount from [Section 4.1](#41-docker-image-installation) and the Mooncake transfer dependencies from Section 5.3.1. Verify that each container has `memcache-hybrid>=1.3.0` and `memfabric-hybrid>=1.3.0`.

    !!! warning "Use a dedicated device for the SSD cache"

        UBS IO reinitializes the cache on startup with `ubsio.standalone.force_new_disk=true`. This invalidates previously cached data. Use an unused, unmounted SSD or partition with no filesystem signature. Never select a system disk, a device holding model weights or a device used by another pool.

    **Limit SSD capacity to 80 GiB per host**

    Budget **10 GiB per NPU worker**. With eight workers on each of P, D1 and D2, allocate `8 × 10 GiB = 80 GiB` per host (`240 GiB` in total). This example enforces the limit on the block device shared by all eight workers on a host.

    On each host, provision one dedicated **80 GiB** SSD partition. If the SSD is larger, expose only this partition to the container. Replace `/dev/<CACHE_DEVICE>` with the partition path on that host.

    ```bash
    free -h
    lsblk -o NAME,TYPE,SIZE,ROTA,FSTYPE,MOUNTPOINTS,MODEL
    SSD_DEVICE="/dev/<CACHE_DEVICE>"
    lsblk -o NAME,TYPE,SIZE,FSTYPE,MOUNTPOINTS "$SSD_DEVICE"
    blkid "$SSD_DEVICE"
    blockdev --getsize64 "$SSD_DEVICE"
    ```

    Verify that `blockdev` reports `85899345920` bytes (80 GiB), `lsblk` shows no mount points or child devices for the partition, and `blkid` reports no signatures. If any check fails, stop and verify the selected device before starting the container.

    For functional tests without a spare partition, follow the [Memcache disk preparation steps](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#step-1-prerequisite-checks) to create a loop device on each host. Check that the local SSD has enough free space. Replace `bs=1G count=640` in the example `dd` command with `bs=1M count=81920 conv=excl` to create a new 80 GiB backing file without overwriting an existing file. Set `SSD_DEVICE` to the path returned by `losetup` and repeat the device checks above.

    Add `--device="$SSD_DEVICE"` to `docker run` on each host. Set `ubsio.disk.path` in that host's `mmc-local.conf` to the same single device path, for example `/dev/nvme1n1p1`. Allow for UBS IO metadata when estimating usable KV capacity.

    **Configure MetaService on P**

    Save the following as `mmc-meta.conf` on P. Replace `<META_SERVICE_IP>` in both configuration files with the IP of P reachable from all three containers. The high and low watermarks control eviction from the DRAM pool.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:15000
    ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:16000
    ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:18000
    ock.mmc.log_level = info
    ock.mmc.evict_threshold_high = 70
    ock.mmc.evict_threshold_low = 60
    ```

    **Configure the local service on P, D1 and D2**

    Save `mmc-local.conf` beside the role script on each host. Use the same MetaService and configuration store addresses on all hosts. Set `ubsio.disk.path` separately for each host.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:15000
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:16000
    ock.mmc.log_level = info
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_urma
    ock.mmc.local_service.dram.size = 64GB
    ock.mmc.local_service.storage.enabled = true
    ubsio.disk.path = /dev/<CACHE_DEVICE>
    ubsio.mem.size_in_gb = 10
    ubsio.standalone.device_count = 8
    ubsio.standalone.force_new_disk = true
    ubsio.wcache.evict_water_level = 0
    ubsio.wcache.disk_evict_water_level = 90
    ```

    `ubsio.wcache.disk_evict_water_level=90` triggers SSD eviction at 90% usage. The device capacity sets the 80 GiB limit. See [Enable Memcache SSD Cache](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#step-7-enable-memcache-ssd-cache) for tuning details.

    Each worker contributes `64GB` to the DRAM pool and reserves `10GB` of host memory for the UBS IO write cache (`ubsio.mem.size_in_gb=10`). Budget `8 × (64 + 10) = 592GB` per host in addition to the memory needed by vLLM and other processes. Adjust both allocations to fit the host. Keep at least `5GB` per local service for UBS IO. Set `ubsio.standalone.device_count` to the number of local services sharing the device on that host (`8` here).

#### 5.4.2 Environment Variables

=== "A3 series (W4A8)"

    The A3 scripts in Section 5.4.3 include the following Mooncake Store settings and export `ASCEND_ENABLE_USE_FABRIC_MEM=1` for HCCS. For layerwise access on P, use a Mooncake client with session and range APIs. See the [KV Cache Pool Deployment Guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md) for software and hardware requirements.

    ```bash
    # Optional: only if Mooncake is installed in a non-standard path.
    if [ -n "${MOONCAKE_LIB_DIRS:-}" ]; then
        export LD_LIBRARY_PATH="${MOONCAKE_LIB_DIRS}:${LD_LIBRARY_PATH:-}"
    fi
    export MOONCAKE_CONFIG_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/mooncake.json"
    unset MOONCAKE_MASTER MOONCAKE_GLOBAL_SEGMENT_SIZE
    export PYTHONHASHSEED=0
    # SSD I/O buffer per worker: 1GB.
    export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=1073741824
    # SSD disk budget per NPU worker rank: 10 GiB.
    export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=$((10 * 1024 * 1024 * 1024))
    export MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=$((10 * 1024 * 1024 * 1024))
    export MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru
    ```

    The SSD I/O buffer is allocated separately from `global_segment_size`. The `1GB` value above is an aligned starting point; size it for the KV read/write batches and include it in the per-rank memory budget.

    For this three-tier (NPU, host memory, and SSD) example, the recommended starting SSD budget is **10 GiB per NPU worker rank** on every Prefill and Decode node. The two capacity limits describe the same SSD budget; they do not add up to 20 GiB:

    - `MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES` sets the per-worker SSD capacity reported to Mooncake Master. Its default is `2TiB` per worker; this is advertised capacity, not an immediate disk allocation.
    - `MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE` sets the local bucket size limit. Its default is `0`, meaning 90% of the physical disk capacity. Set it explicitly alongside the reported capacity.
    - `MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru` enables least-recently-used eviction, removing old SSD cache entries to make room for new writes within the configured bucket limit.

    Adjust both values to the workload and usable SSD space, allowing for all workers sharing that disk and leaving room for other data. Count TP and PP worker ranks, not just DP ranks or physical cards: an A3 node with 16 logical NPU workers has a combined budget of 160 GiB at 10 GiB per worker. These limits control SSD usage; they do not change the host-memory pool or SSD I/O buffer size. For details, see [Mooncake SSD Offload Parameter Tuning](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#mooncake-ssd-offload-parameter-tuning).

=== "950DT products"

    Save `memcache_env.sh` beside `mmc-local.conf` on each host. On P, also place `mmc-meta.conf` in this directory. The MetaService and role scripts source `memcache_env.sh` to use the same Python hash seed and Device UB settings.

    ```bash
    #!/usr/bin/env bash
    MMC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PY_LIB="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    export LD_LIBRARY_PATH="$PY_LIB/memfabric_hybrid/lib:$PY_LIB/memcache_hybrid/lib:${LD_LIBRARY_PATH:-}"
    export MMC_LOCAL_CONFIG_PATH="$MMC_DIR/mmc-local.conf"
    export PYTHONHASHSEED=0
    export ASCEND_LOCAL_COMM_RES_PATH=/etc/hixlep/
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    unset ASCEND_GLOBAL_RESOURCE_CONFIG
    ```

#### 5.4.3 Prefill / Decode Scripts

Use the pooled scripts below in place of the scripts in [Section 5.3.1](#531-direct-pd-disaggregation). Set `kv_role` on both child connectors as well as on `MultiConnector`. Use `kv_producer` on P and `kv_consumer` on D1 and D2.

| Child connector | Configuration |
| --- | --- |
| `MooncakeConnectorV2` | Keep the P→D transfer settings from Section 5.3.1. On 950DT, `kv_port` is `30000` on P. Local indices `0` and `1` use `25000` and `25032` on each Decode host. |
| `AscendStoreConnector` | Set `backend` to `mooncake` on A3 or `memcache` on 950DT. Set `lookup_rpc_port` to `37000` on P. Use `37100 + DP_RANK` on Decode. On 950DT, this gives `37100` and `37101` on D1 and `37102` and `37103` on D2. |

On A3 and 950DT, use the same `AscendStoreConnector` settings for each role. Prefill queries the pool for matching prefixes and reads or writes KV data layer by layer. Decode workers contribute host memory and SSD capacity to the pool. They receive each request's KV cache from Prefill through `MooncakeConnectorV2`.

| Pool setting | P | D1 and D2 |
| --- | --- | --- |
| `use_layerwise` | `true` | `false` |
| `enable_lookup` | `true` | `false` |
| `save_decode_cache` | `false` | `false` |

Keep these settings for all input lengths. Use a fresh pool when changing the Prefill KV cache layout.

=== "A3 series (W4A8)"

    The A3 configuration uses one `DP1 × TP4 × PP4` Prefill service and one `DP8 × TP4 × PP1` Decode service with four local DP ranks on each Decode host.

    **1. Prefill node**

    Save as `run_prefill.sh` alongside `mooncake.json`. The A3 Prefill and Decode pooling scripts select CANN MegaMoE with shared-expert fusion (`enable_fused_mc2=3`) and require `cann_ops_transformer` in every Prefill and Decode container. For 4K inputs, apply the [A3 Prefill settings](#a3-prefill-settings) to this script.

    ```bash
    #!/usr/bin/env bash
    set -e

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A8"
    LOCAL_IP="<CURRENT_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    SERVICE_PORT=19100
    KV_PORT=24000
    MAX_NUM_SEQS=16
    MAX_MODEL_LEN=1048576
    MAX_BATCHED_TOKENS=16384
    MAX_SCHEDULED_TOKENS=16384
    LONG_PREFILL_TOKEN_THRESHOLD=16384
    GPU_MEMORY_UTILIZATION=0.86

    M31_DRAFT_KV=bfloat16
    M31_INDEXER_CP=false

    # Fixed runtime configuration.
    export VLLM_HOST_IP="$LOCAL_IP"
    export VLLM_PP_LAYER_PARTITION=17,15,15,13
    export VLLM_USE_V2_MODEL_RUNNER=1
    export HCCL_BUFFSIZE=512
    export HCCL_IF_IP="$LOCAL_IP"
    unset HCCL_INTRA_ROCE_ENABLE
    export HCCL_OP_EXPANSION_MODE=AIV
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
    export VLLM_USE_FASTOKENS=1

    # Optional: only if Mooncake is installed in a non-standard path.
    if [ -n "${MOONCAKE_LIB_DIRS:-}" ]; then
        export LD_LIBRARY_PATH="${MOONCAKE_LIB_DIRS}:${LD_LIBRARY_PATH:-}"
    fi
    export MOONCAKE_CONFIG_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/mooncake.json"
    unset MOONCAKE_MASTER MOONCAKE_GLOBAL_SEGMENT_SIZE
    export ASCEND_ENABLE_USE_FABRIC_MEM=1
    export PYTHONHASHSEED=0
    # SSD I/O buffer per worker: 1GB, aligned for A3 fabric memory.
    export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=1073741824
    # SSD disk budget per NPU worker rank: 10 GiB.
    export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=$((10 * 1024 * 1024 * 1024))
    export MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=$((10 * 1024 * 1024 * 1024))
    export MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru
    KV_ROLE=kv_producer
    LOOKUP_RPC_PORT=37000

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --limit-mm-per-prompt '{"image":8,"video":0}' \
        --enable-request-id-headers \
        --quantization ascend \
        --dtype bfloat16 \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 4 \
        --enable-expert-parallel \
        --enable-eplb \
        --eplb-config '{"num_redundant_experts":4,"window_size":200,"step_interval":200,"use_async":true}' \
        --distributed-executor-backend mp \
        --seed 1024 \
        --max-model-len "$MAX_MODEL_LEN" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --max-num-scheduled-tokens "$MAX_SCHEDULED_TOKENS" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --block-size 128 \
        --kv-cache-dtype int8 \
        --kv-cache-dtype-skip-layers 0 1 2 57 58 59 \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --disable-hybrid-kv-cache-manager \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "rejection_sample_method":"standard",
            "enforce_eager":true,
            "kv_cache_dtype":"'"$M31_DRAFT_KV"'"
        }' \
        --attention-config '{"indexer_decode_cp":'"$M31_INDEXER_CP"'}' \
        --reasoning-parser minimax_m3 \
        --data-parallel-size 1 \
        --enforce-eager \
        --long-prefill-token-threshold "$LONG_PREFILL_TOKEN_THRESHOLD" \
        --additional-config '{
            "eplb_config":{"mode":"dynamic","load_collection_phase":"all"},
            "enable_cpu_binding":true,
            "multistream_overlap_shared_expert":false,
            "enable_shared_expert_dp":true,
            "weight_nz_mode":1,
            "enable_flashcomm1":true,
            "enable_fused_mc2":3
        }' \
        --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "'"$KV_ROLE"'",
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_buffer_device": "npu",
                        "kv_role": "'"$KV_ROLE"'",
                        "kv_port": '"$KV_PORT"',
                        "kv_connector_extra_config": {
                            "use_ascend_direct": true,
                            "prefill": {"dp_size": 1, "tp_size": 4, "pp_size": 4, "pp_layer_partition": "17,15,15,13"},
                            "decode": {"dp_size": 8, "tp_size": 4, "pp_size": 1}
                        }
                    },
                    {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": "'"$KV_ROLE"'",
                        "kv_connector_extra_config": {
                            "backend": "mooncake",
                            "lookup_rpc_port": '"$LOOKUP_RPC_PORT"',
                            "use_layerwise": true,
                            "enable_lookup": true,
                            "save_decode_cache": false
                        }
                    }
                ]
            }
        }'
    ```

    **2. First Decode node**

    Save as `run_decode_d1.sh` alongside `mooncake.json`. For 128K inputs, apply the [A3 Decode settings](#a3-decode-settings) to both `run_decode_d1.sh` and `run_decode_d2.sh`. Keep the Mooncake Store configuration unchanged.

    ```bash
    #!/usr/bin/env bash
    set -e

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A8"
    LOCAL_IP="<CURRENT_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    LOCAL_RANK=${1:-}
    if [[ ! "$LOCAL_RANK" =~ ^[0-3]$ ]]; then
        echo "Usage: bash $0 <0|1|2|3>" >&2
        exit 2
    fi
    DP_RANK=$LOCAL_RANK
    SERVICE_PORT=$((19200 + DP_RANK))
    DP_RPC_PORT=16920
    KV_PORT=$((25000 + DP_RANK*32))
    MAX_NUM_SEQS=128
    MAX_MODEL_LEN=1048576
    MAX_BATCHED_TOKENS=1024
    GPU_MEMORY_UTILIZATION=0.95
    COMPILATION_CONFIG='{"cudagraph_mode":"FULL_DECODE_ONLY"}'

    M31_DRAFT_KV=bfloat16
    M31_INDEXER_CP=true

    # Fixed runtime configuration.
    export VLLM_HOST_IP="$LOCAL_IP"
    export VLLM_USE_V2_MODEL_RUNNER=1
    export HCCL_BUFFSIZE=256
    export HCCL_IF_IP="$LOCAL_IP"
    unset HCCL_INTRA_ROCE_ENABLE
    export HCCL_OP_EXPANSION_MODE=AIV
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES="$((DP_RANK*4)),$((DP_RANK*4+1)),$((DP_RANK*4+2)),$((DP_RANK*4+3))"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'

    # Optional: only if Mooncake is installed in a non-standard path.
    if [ -n "${MOONCAKE_LIB_DIRS:-}" ]; then
        export LD_LIBRARY_PATH="${MOONCAKE_LIB_DIRS}:${LD_LIBRARY_PATH:-}"
    fi
    export MOONCAKE_CONFIG_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/mooncake.json"
    unset MOONCAKE_MASTER MOONCAKE_GLOBAL_SEGMENT_SIZE
    export ASCEND_ENABLE_USE_FABRIC_MEM=1
    export PYTHONHASHSEED=0
    # SSD I/O buffer per worker: 1GB, aligned for A3 fabric memory.
    export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=1073741824
    # SSD disk budget per NPU worker rank: 10 GiB.
    export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=$((10 * 1024 * 1024 * 1024))
    export MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=$((10 * 1024 * 1024 * 1024))
    export MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru
    KV_ROLE=kv_consumer
    LOOKUP_RPC_PORT=$((37100 + DP_RANK))

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --limit-mm-per-prompt '{"image":8,"video":0}' \
        --enable-request-id-headers \
        --quantization ascend \
        --dtype bfloat16 \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 1 \
        --enable-expert-parallel \
        --enable-eplb \
        --eplb-config '{"num_redundant_experts":32,"window_size":200,"step_interval":200,"use_async":true}' \
        --distributed-executor-backend mp \
        --seed 1024 \
        --max-model-len "$MAX_MODEL_LEN" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --block-size 128 \
        --kv-cache-dtype int8 \
        --kv-cache-dtype-skip-layers 0 1 2 57 58 59 \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --disable-hybrid-kv-cache-manager \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "rejection_sample_method":"standard",
            "enforce_eager":false,
            "kv_cache_dtype":"'"$M31_DRAFT_KV"'"
        }' \
        --attention-config '{"indexer_decode_cp":'"$M31_INDEXER_CP"'}' \
        --reasoning-parser minimax_m3 \
        --data-parallel-size 8 \
        --data-parallel-size-local 1 \
        --data-parallel-rank "$DP_RANK" \
        --data-parallel-address "$LOCAL_IP" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --cp-kv-cache-interleave-size 128 \
        --no-enable-batch-sharded-sampling \
        --compilation-config "$COMPILATION_CONFIG" \
        --additional-config '{
            "eplb_config":{"mode":"dynamic","load_collection_phase":"all"},
            "enable_cpu_binding":true,
            "multistream_overlap_shared_expert":false,
            "enable_shared_expert_dp":true,
            "enable_flashcomm1":true,
            "weight_nz_mode":1,
            "enable_fused_mc2":3
        }' \
        --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "'"$KV_ROLE"'",
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_buffer_device": "npu",
                        "kv_role": "'"$KV_ROLE"'",
                        "kv_port": '"$KV_PORT"',
                        "kv_connector_extra_config": {
                            "use_ascend_direct": true,
                            "prefill": {"dp_size": 1, "tp_size": 4, "pp_size": 4, "pp_layer_partition": "17,15,15,13"},
                            "decode": {"dp_size": 8, "tp_size": 4, "pp_size": 1}
                        }
                    },
                    {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": "'"$KV_ROLE"'",
                        "kv_connector_extra_config": {
                            "backend": "mooncake",
                            "lookup_rpc_port": '"$LOOKUP_RPC_PORT"',
                            "use_layerwise": false,
                            "enable_lookup": false,
                            "save_decode_cache": false
                        }
                    }
                ]
            }
        }'
    ```

    **3. Second Decode node**

    Save as `run_decode_d2.sh` alongside `mooncake.json`.

    ```bash
    #!/usr/bin/env bash
    set -e

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A8"
    LOCAL_IP="<CURRENT_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    DECODE_HEAD_IP="<DECODE1_NODE_IP>"
    LOCAL_RANK=${1:-}
    if [[ ! "$LOCAL_RANK" =~ ^[0-3]$ ]]; then
        echo "Usage: bash $0 <0|1|2|3>" >&2
        exit 2
    fi
    DP_RANK=$((LOCAL_RANK + 4))
    SERVICE_PORT=$((19300 + LOCAL_RANK))
    DP_RPC_PORT=16920
    KV_PORT=$((26000 + LOCAL_RANK*32))
    MAX_NUM_SEQS=128
    MAX_MODEL_LEN=1048576
    MAX_BATCHED_TOKENS=1024
    GPU_MEMORY_UTILIZATION=0.95
    COMPILATION_CONFIG='{"cudagraph_mode":"FULL_DECODE_ONLY"}'

    M31_DRAFT_KV=bfloat16
    M31_INDEXER_CP=true

    # Fixed runtime configuration.
    export VLLM_HOST_IP="$LOCAL_IP"
    export VLLM_USE_V2_MODEL_RUNNER=1
    export HCCL_BUFFSIZE=256
    export HCCL_IF_IP="$LOCAL_IP"
    unset HCCL_INTRA_ROCE_ENABLE
    export HCCL_OP_EXPANSION_MODE=AIV
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES="$((LOCAL_RANK*4)),$((LOCAL_RANK*4+1)),$((LOCAL_RANK*4+2)),$((LOCAL_RANK*4+3))"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'

    # Optional: only if Mooncake is installed in a non-standard path.
    if [ -n "${MOONCAKE_LIB_DIRS:-}" ]; then
        export LD_LIBRARY_PATH="${MOONCAKE_LIB_DIRS}:${LD_LIBRARY_PATH:-}"
    fi
    export MOONCAKE_CONFIG_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/mooncake.json"
    unset MOONCAKE_MASTER MOONCAKE_GLOBAL_SEGMENT_SIZE
    export ASCEND_ENABLE_USE_FABRIC_MEM=1
    export PYTHONHASHSEED=0
    # SSD I/O buffer per worker: 1GB, aligned for A3 fabric memory.
    export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=1073741824
    # SSD disk budget per NPU worker rank: 10 GiB.
    export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=$((10 * 1024 * 1024 * 1024))
    export MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=$((10 * 1024 * 1024 * 1024))
    export MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru
    KV_ROLE=kv_consumer
    LOOKUP_RPC_PORT=$((37100 + DP_RANK))

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --limit-mm-per-prompt '{"image":8,"video":0}' \
        --enable-request-id-headers \
        --quantization ascend \
        --dtype bfloat16 \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 1 \
        --enable-expert-parallel \
        --enable-eplb \
        --eplb-config '{"num_redundant_experts":32,"window_size":200,"step_interval":200,"use_async":true}' \
        --distributed-executor-backend mp \
        --seed 1024 \
        --max-model-len "$MAX_MODEL_LEN" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --block-size 128 \
        --kv-cache-dtype int8 \
        --kv-cache-dtype-skip-layers 0 1 2 57 58 59 \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --disable-hybrid-kv-cache-manager \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "rejection_sample_method":"standard",
            "enforce_eager":false,
            "kv_cache_dtype":"'"$M31_DRAFT_KV"'"
        }' \
        --attention-config '{"indexer_decode_cp":'"$M31_INDEXER_CP"'}' \
        --reasoning-parser minimax_m3 \
        --data-parallel-size 8 \
        --data-parallel-size-local 1 \
        --data-parallel-rank "$DP_RANK" \
        --data-parallel-address "$DECODE_HEAD_IP" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --cp-kv-cache-interleave-size 128 \
        --no-enable-batch-sharded-sampling \
        --compilation-config "$COMPILATION_CONFIG" \
        --additional-config '{
            "eplb_config":{"mode":"dynamic","load_collection_phase":"all"},
            "enable_cpu_binding":true,
            "multistream_overlap_shared_expert":false,
            "enable_shared_expert_dp":true,
            "enable_flashcomm1":true,
            "weight_nz_mode":1,
            "enable_fused_mc2":3
        }' \
        --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "'"$KV_ROLE"'",
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_buffer_device": "npu",
                        "kv_role": "'"$KV_ROLE"'",
                        "kv_port": '"$KV_PORT"',
                        "kv_connector_extra_config": {
                            "use_ascend_direct": true,
                            "prefill": {"dp_size": 1, "tp_size": 4, "pp_size": 4, "pp_layer_partition": "17,15,15,13"},
                            "decode": {"dp_size": 8, "tp_size": 4, "pp_size": 1}
                        }
                    },
                    {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": "'"$KV_ROLE"'",
                        "kv_connector_extra_config": {
                            "backend": "mooncake",
                            "lookup_rpc_port": '"$LOOKUP_RPC_PORT"',
                            "use_layerwise": false,
                            "enable_lookup": false,
                            "save_decode_cache": false
                        }
                    }
                ]
            }
        }'
    ```

=== "950DT products"

    Keep the [four Decode endpoints from Section 5.3.1](#531-direct-pd-disaggregation) for both 128K and 16K inputs. Start one Prefill process on P and two Decode processes on each of D1 and D2. Each Decode process uses four NPUs, so the SSD budget in Section 5.4.1 still covers eight workers per host.

    **1. Prefill node**

    Save as `run_prefill.sh` alongside `mmc-local.conf` and `memcache_env.sh`.

    ```bash
    #!/usr/bin/env bash
    set -e

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A4"
    LOCAL_IP="<CURRENT_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    SERVICE_PORT=31050
    DP_RPC_PORT=6884
    KV_PORT=30000
    MAX_NUM_SEQS=128
    MAX_MODEL_LEN=1048576
    MAX_BATCHED_TOKENS=16384
    LONG_PREFILL_TOKEN_THRESHOLD=2048
    GPU_MEMORY_UTILIZATION=0.92

    # Fixed runtime configuration.
    export VLLM_PP_LAYER_PARTITION="31,29"
    export VLLM_USE_FASTOKENS=1
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=1800
    export HCCL_BUFFSIZE=1024
    export HCCL_IF_IP="$LOCAL_IP"
    export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    source "$(dirname "${BASH_SOURCE[0]}")/memcache_env.sh"
    KV_ROLE=kv_producer
    LOOKUP_RPC_PORT=37000

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --data-parallel-size 1 \
        --data-parallel-size-local 1 \
        --data-parallel-address "$LOCAL_IP" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 2 \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --long-prefill-token-threshold "$LONG_PREFILL_TOKEN_THRESHOLD" \
        --max-model-len "$MAX_MODEL_LEN" \
        --disable-hybrid-kv-cache-manager \
        --enable-expert-parallel \
        --quantization ascend \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --distributed-executor-backend mp \
        --kv-cache-dtype fp8 \
        --reasoning-parser minimax_m3 \
        --enable-auto-tool-choice \
        --tool-call-parser minimax_m3 \
        --language-model-only \
        --safetensors-load-strategy prefetch \
        --enforce-eager \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --enable-prompt-tokens-details \
        --attention-config '{"indexer_kv_dtype":"mxfp4"}' \
        --additional-config '{
            "enable_cpu_binding": true,
            "multistream_overlap_shared_expert": false,
            "enable_shared_expert_dp": true,
            "enable_flashcomm1": true,
            "enable_fused_mc2": 3
        }' \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "enforce_eager":true,
            "kv_cache_dtype":"bfloat16"
        }' \
        --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "'"$KV_ROLE"'",
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_buffer_device": "npu",
                        "kv_role": "'"$KV_ROLE"'",
                        "kv_port": '"$KV_PORT"',
                        "kv_connector_extra_config": {
                            "use_ascend_direct": true,
                            "ascend_local_comm_res_path": "/etc/hixlep",
                            "prefill": {"dp_size": 1, "tp_size": 4, "pp_size": 2},
                            "decode": {"dp_size": 4, "tp_size": 4, "pp_size": 1}
                        }
                    },
                    {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": "'"$KV_ROLE"'",
                        "kv_connector_extra_config": {
                            "backend": "memcache",
                            "lookup_rpc_port": '"$LOOKUP_RPC_PORT"',
                            "use_layerwise": true,
                            "enable_lookup": true,
                            "save_decode_cache": false
                        }
                    }
                ]
            }
        }'
    ```

    **2. First Decode node (D1)**

    Save the following as `run_decode_d1.sh` beside `mmc-local.conf` and `memcache_env.sh` on D1. Both processes use D1 as the DP master and serve ranks 0 and 1.

    ```bash
    #!/usr/bin/env bash
    set -e

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A4"
    LOCAL_IP="<CURRENT_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    # D1 is the DP master. Set DECODE_HEAD_IP to this address on D2.
    DECODE_HEAD_IP="$LOCAL_IP"
    DP_RPC_PORT=6885

    LOCAL_INDEX="${1:-}"
    if [[ "$LOCAL_INDEX" != 0 && "$LOCAL_INDEX" != 1 ]]; then
        echo "Usage: bash $0 <0|1>" >&2
        exit 2
    fi
    DP_RANK=$LOCAL_INDEX
    SERVICE_PORT=$((31060 + LOCAL_INDEX))
    KV_PORT=$((25000 + 32 * LOCAL_INDEX))
    NPU_BASE=$((4 * LOCAL_INDEX))
    HCCL_BASE=$((60000 + 200 * LOCAL_INDEX))

    MAX_NUM_SEQS=128
    MAX_MODEL_LEN=1048576
    MAX_BATCHED_TOKENS=8192
    GPU_MEMORY_UTILIZATION=0.92

    # Fixed runtime configuration.
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=1800
    export HCCL_BUFFSIZE=1024
    export HCCL_IF_IP="$LOCAL_IP"
    export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES="$NPU_BASE,$((NPU_BASE + 1)),$((NPU_BASE + 2)),$((NPU_BASE + 3))"
    export HCCL_NPU_SOCKET_PORT_RANGE="$HCCL_BASE-$((HCCL_BASE + 100))"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    source "$(dirname "${BASH_SOURCE[0]}")/memcache_env.sh"
    KV_ROLE=kv_consumer
    LOOKUP_RPC_PORT=$((37100 + DP_RANK))

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --data-parallel-size 4 \
        --data-parallel-size-local 1 \
        --data-parallel-rank "$DP_RANK" \
        --data-parallel-address "$DECODE_HEAD_IP" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 1 \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --max-model-len "$MAX_MODEL_LEN" \
        --disable-hybrid-kv-cache-manager \
        --enable-batch-sharded-sampling \
        --enable-expert-parallel \
        --quantization ascend \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --distributed-executor-backend mp \
        --kv-cache-dtype fp8 \
        --reasoning-parser minimax_m3 \
        --enable-auto-tool-choice \
        --tool-call-parser minimax_m3 \
        --language-model-only \
        --safetensors-load-strategy prefetch \
        --enable-prefix-caching \
        --seed 1024 \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --attention-config '{"indexer_kv_dtype":"mxfp4","indexer_decode_cp":true}' \
        --cp-kv-cache-interleave-size 128 \
        --additional-config '{
            "enable_cpu_binding": true,
            "ascend_compilation_config": {
                "fuse_qknorm_rope": false
            },
            "multistream_overlap_shared_expert": true,
            "enable_shared_expert_dp": true,
            "enable_flashcomm1": true,
            "enable_fused_mc2": 0
        }' \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "kv_cache_dtype":"bfloat16"
        }' \
        --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "'"$KV_ROLE"'",
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_buffer_device": "npu",
                        "kv_role": "'"$KV_ROLE"'",
                        "kv_port": '"$KV_PORT"',
                        "kv_connector_extra_config": {
                            "use_ascend_direct": true,
                            "ascend_local_comm_res_path": "/etc/hixlep",
                            "prefill": {"dp_size": 1, "tp_size": 4, "pp_size": 2},
                            "decode": {"dp_size": 4, "tp_size": 4, "pp_size": 1}
                        }
                    },
                    {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": "'"$KV_ROLE"'",
                        "kv_connector_extra_config": {
                            "backend": "memcache",
                            "lookup_rpc_port": '"$LOOKUP_RPC_PORT"',
                            "use_layerwise": false,
                            "enable_lookup": false,
                            "save_decode_cache": false
                        }
                    }
                ]
            }
        }'
    ```

    **3. Second Decode node (D2)**

    Save the following as `run_decode_d2.sh` beside `mmc-local.conf` and `memcache_env.sh` on D2. Set `DECODE_HEAD_IP` to D1's IP. The two processes serve ranks 2 and 3.

    ```bash
    #!/usr/bin/env bash
    set -e

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A4"
    LOCAL_IP="<CURRENT_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    # Use the same DP master address as D1.
    DECODE_HEAD_IP="<DECODE1_NODE_IP>"
    DP_RPC_PORT=6885

    LOCAL_INDEX="${1:-}"
    if [[ "$LOCAL_INDEX" != 0 && "$LOCAL_INDEX" != 1 ]]; then
        echo "Usage: bash $0 <0|1>" >&2
        exit 2
    fi
    DP_RANK=$((LOCAL_INDEX + 2))
    SERVICE_PORT=$((31060 + LOCAL_INDEX))
    KV_PORT=$((25000 + 32 * LOCAL_INDEX))
    NPU_BASE=$((4 * LOCAL_INDEX))
    HCCL_BASE=$((60000 + 200 * LOCAL_INDEX))

    MAX_NUM_SEQS=128
    MAX_MODEL_LEN=1048576
    MAX_BATCHED_TOKENS=8192
    GPU_MEMORY_UTILIZATION=0.92

    # Fixed runtime configuration.
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=1800
    export HCCL_BUFFSIZE=1024
    export HCCL_IF_IP="$LOCAL_IP"
    export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES="$NPU_BASE,$((NPU_BASE + 1)),$((NPU_BASE + 2)),$((NPU_BASE + 3))"
    export HCCL_NPU_SOCKET_PORT_RANGE="$HCCL_BASE-$((HCCL_BASE + 100))"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    source "$(dirname "${BASH_SOURCE[0]}")/memcache_env.sh"
    KV_ROLE=kv_consumer
    LOOKUP_RPC_PORT=$((37100 + DP_RANK))

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --data-parallel-size 4 \
        --data-parallel-size-local 1 \
        --data-parallel-rank "$DP_RANK" \
        --data-parallel-address "$DECODE_HEAD_IP" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 1 \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --max-model-len "$MAX_MODEL_LEN" \
        --disable-hybrid-kv-cache-manager \
        --enable-batch-sharded-sampling \
        --enable-expert-parallel \
        --quantization ascend \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --distributed-executor-backend mp \
        --kv-cache-dtype fp8 \
        --reasoning-parser minimax_m3 \
        --enable-auto-tool-choice \
        --tool-call-parser minimax_m3 \
        --language-model-only \
        --safetensors-load-strategy prefetch \
        --enable-prefix-caching \
        --seed 1024 \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --attention-config '{"indexer_kv_dtype":"mxfp4","indexer_decode_cp":true}' \
        --cp-kv-cache-interleave-size 128 \
        --additional-config '{
            "enable_cpu_binding": true,
            "ascend_compilation_config": {
                "fuse_qknorm_rope": false
            },
            "multistream_overlap_shared_expert": true,
            "enable_shared_expert_dp": true,
            "enable_flashcomm1": true,
            "enable_fused_mc2": 0
        }' \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "kv_cache_dtype":"bfloat16"
        }' \
        --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "'"$KV_ROLE"'",
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_buffer_device": "npu",
                        "kv_role": "'"$KV_ROLE"'",
                        "kv_port": '"$KV_PORT"',
                        "kv_connector_extra_config": {
                            "use_ascend_direct": true,
                            "ascend_local_comm_res_path": "/etc/hixlep",
                            "prefill": {"dp_size": 1, "tp_size": 4, "pp_size": 2},
                            "decode": {"dp_size": 4, "tp_size": 4, "pp_size": 1}
                        }
                    },
                    {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": "'"$KV_ROLE"'",
                        "kv_connector_extra_config": {
                            "backend": "memcache",
                            "lookup_rpc_port": '"$LOOKUP_RPC_PORT"',
                            "use_layerwise": false,
                            "enable_lookup": false,
                            "save_decode_cache": false
                        }
                    }
                ]
            }
        }'
    ```

    !!! note "16K input on 950DT"

        Apply the [16K Decode settings](#950dt-decode-settings) to both pooled Decode scripts. Keep the pooled Prefill script and the `MultiConnector` settings unchanged.

#### 5.4.4 Start the Services

=== "A3 series (W4A8)"

    1. Start `mooncake_master` on the Prefill node or another reachable host, and use its actual IP in every `mooncake.json`. Confirm port `50088` is reachable from all model nodes:

        ```bash
        mooncake_master \
        --port 50088 \
        --eviction_high_watermark_ratio 0.9 \
        --eviction_ratio 0.1 \
        --default_kv_lease_ttl 11000 \
        --enable_offload=true \
        --client_ttl=120
        ```

        These are example Master settings: `default_kv_lease_ttl=11000` is in milliseconds, while `client_ttl=120` is in seconds. The eviction ratios are dimensionless; see the [Mooncake Master parameter table](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#step-2-configure-mooncakejson-and-start-mooncake_master) for their meanings and supported ranges. Keep `enable_offload=true` for this SSD-offload deployment.

        Before starting the model services, run this TCP connectivity check from each model container, replacing the Master IP. Continue only after it succeeds and the Master logs show successful startup. If it fails, check the Master process, bind address, and network access, then retry:

        ```bash
        python3 - <<'PYCODE'
        import socket

        with socket.create_connection(("<MOONCAKE_MASTER_IP>", 50088), timeout=5):
            print("Mooncake Master TCP endpoint is reachable")
        PYCODE
        ```

        This checks the TCP listener; successful worker registration and KV operations are verified in Section 5.4.5.

    2. Start the first A3 Decode node (global DP ranks 0–3). Use the pooled `run_decode_d1.sh`, not the normal-PD script:

        ```bash
        for rank in 0 1 2 3; do
            nohup bash run_decode_d1.sh "$rank" > "decode-$rank.log" 2>&1 &
        done
        ```

        Wait for rank 0 to print `Started DP Coordinator process`. Start the second node from another shell; initialization needs both D nodes.

    3. Start the second A3 Decode node (global DP ranks 4–7; A3 only). `LOCAL_IP` is the second node's IP, but `DECODE_HEAD_IP` remains the first Decode node's IP:

        ```bash
        for rank in 0 1 2 3; do
            nohup bash run_decode_d2.sh "$rank" > "decode-$((rank+4)).log" 2>&1 &
        done
        ```

        D1 exposes API ports `19200`–`19203`; D2 exposes `19300`–`19303`. Wait for all eight DP ranks to print `Application startup complete`.

    4. Start Prefill using the pooled `run_prefill.sh`:

        ```bash
        nohup bash run_prefill.sh > prefill.log 2>&1 &
        ```

        Wait for Prefill to print `Application startup complete` on port `19100`.

    5. Start the request router. Use the `proxy_server.sh` from Section 5.3.1 to register one Prefill endpoint and eight Decode endpoints.

        ```bash
        bash proxy_server.sh
        ```

=== "950DT products"

    **1. Start one Memcache MetaService on P.**

    Save `start_meta.sh` beside `mmc-meta.conf` and `memcache_env.sh` on P.

    ```bash
    #!/usr/bin/env bash
    set -e
    source "$(dirname "${BASH_SOURCE[0]}")/memcache_env.sh"
    export MMC_META_CONFIG_PATH="$MMC_DIR/mmc-meta.conf"
    python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'
    ```

    ```bash
    nohup bash start_meta.sh > meta.log 2>&1 &
    ```

    Check `meta.log` for startup errors. Confirm that the MetaService and configuration store ports (`15000` and `16000`) are reachable from all three containers.

    **2. Start the pooled services on P, D1 and D2.**

    Run the corresponding commands on each host within a few seconds of the others. Start both ranks on each Decode host.

    ```bash
    # P
    nohup bash run_prefill.sh > prefill.log 2>&1 &
    ```

    ```bash
    # D1
    for i in 0 1; do
        nohup bash run_decode_d1.sh "$i" > "decode-$i.log" 2>&1 &
    done
    ```

    ```bash
    # D2
    for i in 0 1; do
        nohup bash run_decode_d2.sh "$i" > "decode-$((i + 2)).log" 2>&1 &
    done
    ```

    Wait for all five APIs to become ready. Check P on `31050` and both D1 and D2 on `31060` and `31061` using the `/health` checks in [Request routing](#950dt-request-routing).

    **3. Start the request router.**

    Start either `bash proxy_server.sh` or `bash motor_server.sh` from Section 5.3.1. Use the same four Decode endpoints with either router.

#### 5.4.5 Verification

1. Check the pool on each host.
    - **A3** — Verify that Mooncake Master runs with `--enable_offload=true` on port `50088`. Check that workers register their `4GB` segments under the same `tenant_id` and initialize SSD storage under `ssd_offload_path`.
    - **950DT** — Check `meta.log` and the worker logs for LocalService registration and UBS IO initialization. Confirm that each host uses the dedicated device in its `mmc-local.conf`. Verify that the router lists four Decode endpoints, two per host.
2. Send a request to the selected router on port `19080` with model name `minimax-m3.1-flash` as shown in [Section 6](#6-functional-verification). Check that Decode receives KV from Prefill through `MooncakeConnectorV2`.
3. Repeat a long prefix after it leaves the local Prefill cache. Check the Prefill logs for a successful pool lookup and load. On 950DT, `--enable-prompt-tokens-details` lets the example proxy report `usage.prompt_tokens_details.cached_tokens`. This count alone cannot identify the cache tier.
4. To test SSD reuse, warm up enough distinct prefixes to evict the first prefix from DRAM. Request it again while the pool is still running. Check for a corresponding SSD write and read in Mooncake Store on A3 or UBS IO on 950DT. A DRAM hit alone does not verify SSD reuse.

### 5.5 1M-Token Context Deployment {: #55-1m-token-context-deployment }

On both A3 and 950DT, set `--max-model-len 1048576` on Prefill and Decode. This 1M-token context includes **1,047,552 input tokens** (including the chat template) and **1,024 tokens reserved for output**. Both deployments use text-only 1P1D with one Prefill host and two hosts for a single distributed Decode service. Disable local prefix caching on all three hosts.

=== "Atlas 800I A3 (W4A8)"

    ```text
    Client → Proxy (:19080) → Prefill (DP1 × TP8 × PP2, :31050)
                                 │ Mooncake KV transfer
                                 ▼
                         Distributed Decode (DP4 × TP8 / EP32)
                         ├─ D1: ranks 0–1 (:31260, :31261)
                         └─ D2: ranks 2–3 (:31260, :31261)
    ```

    The W4A8 example uses three Atlas 800I A3 hosts, each with 16 visible 64 GB NPUs. The two Decode hosts share one global DP4 × TP8 × PP1 group. Use the model image and shared W4A8 checkpoint from Sections 3 and 4 on every host.

    | Host | Global DP / TP / PP | Local DP ranks | API ports | Batched-token budget |
    | --- | --- | --- | --- | --- |
    | Prefill host | 1 / 8 / 2 | 0 | 31050 | 8192 |
    | Decode host 1 | 4 / 8 / 1 | 0–1 | 31260, 31261 | 1 |
    | Decode host 2 | 4 / 8 / 1 | 2–3 | 31260, 31261 | 1 |

    The scripts configure one sequence per Decode replica. Both roles use eager execution, Model Runner V2, BF16 KV caches, and chunked prefill. Speculative decoding, prefix caching, asynchronous scheduling, and static kernels are disabled. The batched-token budget limits each iteration; it does not limit the total input length.

    The Decode template prefetches router and attention-projection weights from CPU using `gate.weight`, `qkv_proj.weight`, and `o_proj.weight`. Other weights remain on NPU. Decode uses `weight_nz_mode=0` so the selected projection weights use ordinary layouts for prefetching. Allow for these CPU-to-NPU transfers when evaluating latency; tune performance separately.

=== "950DT products"

    This text-only W4A4 profile uses three 950DT products hosts, each with eight 96 GB NPUs (24 NPUs in total). One Prefill service uses DP1 × TP4 × PP2 on the first host. One distributed Decode service uses a global DP4 × TP4 × PP1 / EP16 group across the other two hosts: D1 serves ranks 0–1 and D2 serves ranks 2–3. Each Decode host exposes one HTTP API for its two local ranks; D2 also serves HTTP and must not use `--headless`.

    ```text
    Client → Proxy (:19080) → Prefill (DP1 × TP4 × PP2, :31050)
                                 │ Mooncake KV transfer
                                 ▼
                         Distributed Decode (DP4 × TP4 / EP16)
                         ├─ D1: ranks 0–1 (:31060)
                         └─ D2: ranks 2–3 (:31060)
    ```

    | Host | Global DP / TP / PP | Local DP ranks | API port | Batched-token budget |
    | --- | --- | --- | --- | --- |
    | Prefill host | 1 / 4 / 2 | 0 | 31050 | 8192 |
    | Decode host 1 | 4 / 4 / 1 | 0–1 | 31060 | 8192 |
    | Decode host 2 | 4 / 4 / 1 | 2–3 | 31060 | 8192 |

    All roles use Model Runner V2, `--kv-cache-dtype fp8`, `MAX_MODEL_LEN=1048576`, `MAX_NUM_SEQS=1`, and disabled local prefix caching. DSpark uses seven draft tokens with BF16 draft KV cache and `enforce_eager=true` on all three hosts. Prefill is eager; Decode keeps target graph mode `FULL_DECODE_ONLY` and `fuse_qknorm_rope=true`, with graph capture size left to the runtime default. For DSpark graph settings on shorter contexts, see [Section 5.3](#53-pd-disaggregation-1p1d).

    Prefill uses `gpu-memory-utilization=0.85` and `HCCL_BUFFSIZE=512`; both Decode hosts use `0.92` and `1024`, respectively. KV memory is allocated from that budget, without an explicit `--kv-cache-memory-bytes` or CPU weight offload.

#### 5.5.1 Preparation

Complete the communication checks in [Section 3.2](#32-verify-multi-node-communication), and prepare the containers, platform-specific weights, and Mooncake dependencies from Sections 4 and 5.3. Replace the IP/NIC placeholders with each host's communication-network IP and matching interface. Adjust the CANN environment-script path if needed. Both profiles use `MooncakeConnectorV2` for direct P→D KV transfer, without a KV cache pool.

=== "Atlas 800I A3 (W4A8)"

    Use W4A8 weights. The templates set `VLLM_HOST_IP` as well as the HCCL/GLOO interfaces so KV-transfer endpoints advertise the intended network.

    Use the same `launch_online_dp.py` as [MiniMax-M3 Section 5.3.1](MiniMax-M3.md#531-prefill-decode-disaggregation): copy that section's complete Python launcher, including its `--pp-size` option. Create separate role directories inside the containers:

    ```bash
    mkdir -p /workspace/m31-1m/prefill /workspace/m31-1m/decode
    ```

    Save a copy of `launch_online_dp.py` in each role directory that will be used. Save the Prefill template below as `/workspace/m31-1m/prefill/run_dp_template.sh` on P, and the Decode template as `/workspace/m31-1m/decode/run_dp_template.sh` on both D hosts. Keep P and D directories separate even on shared storage: the launcher reads `./run_dp_template.sh` from its working directory.

    The templates use named environment variables. Set host-specific values in the launch blocks in Section 5.5.3; the launcher supplies each engine's `DP_RANK`, `SERVICE_PORT`, and `VISIBLE_DEVICES`. Each engine occupies `TP_SIZE × PP_SIZE` NPUs. Each Decode engine serves one DP rank with `--data-parallel-size-local 1`; the launcher's `--dp-size-local 2` starts two engines per D host. Both D hosts use the first D host's IP as `DP_ADDRESS` and share one global DP4 group.

=== "950DT products"

    Use the W4A4 weights and the 950DT container from Section 4. For this profile, keep the host's `/etc/hixlep` mount and omit the `/etc/hccl_rootinfo.json` bind mount. The scripts use the installed communication SDK's resource discovery and leave `ascend_local_comm_res_path` unset in the connector. Keep each host's own fabric configuration; do not copy another host's identity files. Verify NPU-buffer transfer among all three hosts as well as the cross-host Decode HCCL group before loading the model. TCP reachability alone does not verify the NPU data path.

    ```bash
    mkdir -p /workspace/m31-1m
    cd /workspace/m31-1m
    ```

    Save the following role scripts in that directory on their respective hosts. This profile uses native local-DP launch: one `vllm serve` command per host, with two local DP ranks on each Decode host. It does not use the A3 `launch_online_dp.py` launcher. Keep `DECODE_HEAD_IP` set to D1's communication IP on both Decode hosts, with DP RPC port `6885` and KV port `26900`.

#### 5.5.2 Service Scripts

=== "Atlas 800I A3 (W4A8)"

    **1. Prefill node: `prefill/run_dp_template.sh`**

    ```bash
    #!/usr/bin/env bash
    set -eo pipefail

    unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
    source /usr/local/Ascend/ascend-toolkit/set_env.sh

    # Set this host's communication IP, NIC and W4A8 weight path.
    export LOCAL_IP="${LOCAL_IP:-<CURRENT_NODE_IP>}"
    export NIC_NAME="${NIC_NAME:-<CURRENT_NODE_NIC>}"
    export MODEL_PATH="${MODEL_PATH:-/models/MiniMax-M3.1-Flash-W4A8}"

    # The launcher supplies these values for the Prefill engine.
    export DP_SIZE=${DP_SIZE:-1}
    export TP_SIZE=${TP_SIZE:-8}
    export PP_SIZE=${PP_SIZE:-2}
    export SERVICE_PORT=${SERVICE_PORT:-31050}
    export VISIBLE_DEVICES="${VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"

    export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200
    export VLLM_PP_LAYER_PARTITION="30,30"
    export VLLM_USE_V2_MODEL_RUNNER=1
    export HCCL_BUFFSIZE=256
    export HCCL_OP_EXPANSION_MODE=AIV
    export HCCL_IF_IP="$LOCAL_IP"
    export VLLM_HOST_IP="$LOCAL_IP"
    export HCCL_CONNECT_TIMEOUT=120
    export HCCL_EXEC_TIMEOUT=3600
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_ENABLE_USE_FABRIC_MEM=1
    export ASCEND_RT_VISIBLE_DEVICES="$VISIBLE_DEVICES"
    if [ -n "${MOONCAKE_LIB_DIRS:-}" ]; then
        export LD_LIBRARY_PATH="${MOONCAKE_LIB_DIRS}:${LD_LIBRARY_PATH:-}"
    fi
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    vllm serve "$MODEL_PATH" \
        --enforce-eager \
        --compilation-config '{"cudagraph_mode":"NONE"}' \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --data-parallel-size "$DP_SIZE" \
        --tensor-parallel-size "$TP_SIZE" \
        --pipeline-parallel-size "$PP_SIZE" \
        --distributed-executor-backend mp \
        --served-model-name minimax-m3.1-flash \
        --enable-expert-parallel \
        --seed 1024 \
        --max-model-len 1048576 \
        --max-num-seqs 1 \
        --max-num-batched-tokens 8192 \
        --long-prefill-token-threshold 8192 \
        --enable-chunked-prefill \
        --no-enable-prefix-caching \
        --no-async-scheduling \
        --trust-remote-code \
        --quantization ascend \
        --dtype bfloat16 \
        --block-size 128 \
        --hf-overrides '{"architectures":["MiniMaxM3SparseForCausalLM"]}' \
        --gpu-memory-utilization 0.95 \
        --kv-cache-dtype bfloat16 \
        --language-model-only \
        --additional-config '{
        "enable_cpu_binding": true,
        "ascend_compilation_config": {
            "enable_static_kernel": false,
            "fuse_norm_quant": false,
            "fuse_qknorm_rope": false
        },
        "multistream_overlap_shared_expert": true,
        "weight_nz_mode": 1,
        "enable_shared_expert_dp": false,
        "enable_flashcomm1": true
    }' \
        --kv-transfer-config '{
        "kv_connector": "MooncakeConnectorV2",
        "kv_buffer_device": "npu",
        "kv_role": "kv_producer",
        "kv_port": 20000,
        "engine_id": "m31-1m-prefill-0",
        "kv_connector_extra_config": {
            "use_ascend_direct": true,
            "prefill": {
                "dp_size": 1,
                "tp_size": 8,
                "pp_size": 2,
                "pp_layer_partition": "30,30"
            },
            "decode": {
                "dp_size": 4,
                "tp_size": 8,
                "pp_size": 1
            }
        }
    }'
    ```

    **2. Decode nodes: `decode/run_dp_template.sh`**

    ```bash
    #!/usr/bin/env bash
    set -eo pipefail

    unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
    source /usr/local/Ascend/ascend-toolkit/set_env.sh

    # Set this host's communication IP, NIC and W4A8 weight path.
    export LOCAL_IP="${LOCAL_IP:-<CURRENT_NODE_IP>}"
    export NIC_NAME="${NIC_NAME:-<CURRENT_NODE_NIC>}"
    export MODEL_PATH="${MODEL_PATH:-/models/MiniMax-M3.1-Flash-W4A8}"

    # Both D hosts use the first D host's IP as the global DP coordinator.
    export DP_SIZE=${DP_SIZE:-4}
    export TP_SIZE=${TP_SIZE:-8}
    export PP_SIZE=${PP_SIZE:-1}
    export DP_RANK=${DP_RANK:-0}
    export DP_ADDRESS="${DP_ADDRESS:-<FIRST_DECODE_NODE_IP>}"
    export DP_RPC_PORT=${DP_RPC_PORT:-31422}
    export SERVICE_PORT=${SERVICE_PORT:-31260}
    export VISIBLE_DEVICES="${VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

    unset VLLM_PP_LAYER_PARTITION

    export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200
    export VLLM_USE_V2_MODEL_RUNNER=1
    export HCCL_BUFFSIZE=8
    export HCCL_IF_IP="$LOCAL_IP"
    export VLLM_HOST_IP="$LOCAL_IP"
    export HCCL_CONNECT_TIMEOUT=120
    export HCCL_EXEC_TIMEOUT=3600
    export HCCL_OP_EXPANSION_MODE="AIV"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_ENABLE_USE_FABRIC_MEM=1
    export ASCEND_RT_VISIBLE_DEVICES="$VISIBLE_DEVICES"
    if [ -n "${MOONCAKE_LIB_DIRS:-}" ]; then
        export LD_LIBRARY_PATH="${MOONCAKE_LIB_DIRS}:${LD_LIBRARY_PATH:-}"
    fi
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    KV_PORT=$((21000 + DP_RANK * 64))

    vllm serve "$MODEL_PATH" \
        --data-parallel-rank "$DP_RANK" \
        --data-parallel-size-local 1 \
        --data-parallel-address "$DP_ADDRESS" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --enforce-eager \
        --compilation-config '{"cudagraph_mode":"NONE"}' \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --data-parallel-size "$DP_SIZE" \
        --tensor-parallel-size "$TP_SIZE" \
        --pipeline-parallel-size "$PP_SIZE" \
        --distributed-executor-backend mp \
        --served-model-name minimax-m3.1-flash \
        --enable-expert-parallel \
        --seed 1024 \
        --max-model-len 1048576 \
        --max-num-seqs 1 \
        --max-num-batched-tokens 1 \
        --long-prefill-token-threshold 1 \
        --enable-chunked-prefill \
        --no-enable-prefix-caching \
        --no-async-scheduling \
        --trust-remote-code \
        --quantization ascend \
        --dtype bfloat16 \
        --block-size 128 \
        --hf-overrides '{"architectures":["MiniMaxM3SparseForCausalLM"]}' \
        --gpu-memory-utilization 0.99 \
        --kv-cache-memory-bytes 48421142528 \
        --offload-backend prefetch \
        --offload-group-size 1 \
        --offload-num-in-group 1 \
        --offload-prefetch-step 1 \
        --offload-params gate.weight qkv_proj.weight o_proj.weight \
        --kv-cache-dtype bfloat16 \
        --language-model-only \
        --additional-config '{
        "enable_cpu_binding": true,
        "ascend_compilation_config": {
            "enable_static_kernel": false,
            "fuse_norm_quant": false,
            "fuse_qknorm_rope": false
        },
        "multistream_overlap_shared_expert": false,
        "weight_nz_mode": 0,
        "enable_shared_expert_dp": false,
        "enable_flashcomm1": false
    }' \
        --kv-transfer-config '{
        "kv_connector": "MooncakeConnectorV2",
        "kv_buffer_device": "npu",
        "kv_role": "kv_consumer",
        "kv_port": '"$KV_PORT"',
        "engine_id": "m31-1m-decode-'"$DP_RANK"'",
        "kv_connector_extra_config": {
            "use_ascend_direct": true,
            "prefill": {
                "dp_size": 1,
                "tp_size": 8,
                "pp_size": 2,
                "pp_layer_partition": "30,30"
            },
            "decode": {
                "dp_size": 4,
                "tp_size": 8,
                "pp_size": 1
            }
        }
    }'
    ```

    Keep the tested Decode settings on both hosts: `HCCL_BUFFSIZE=8`, token budget and long-prefill threshold `1`, and `48421142528` bytes of KV cache per worker. The KV handshake port is `21000 + DP_RANK × 64`, giving `21000`, `21064`, `21128`, and `21192`; Prefill uses `20000`. These ports are separate from the HTTP and DP RPC ports. If changing TP/PP/DP, update both roles' KV-transfer layouts and all launch mappings together.

=== "950DT products"

    **1. Prefill node: `run_prefill.sh`**

    ```bash
    #!/usr/bin/env bash
    set -e
    unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1
    export VLLM_WORKER_MULTIPROC_METHOD=spawn
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    export HCCL_CONNECT_TIMEOUT=180
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A4"
    LOCAL_IP="<PREFILL_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    SERVICE_PORT=31050
    DP_RPC_PORT=6884
    KV_PORT=30000
    MAX_NUM_SEQS=1
    MAX_MODEL_LEN=1048576
    MAX_BATCHED_TOKENS=8192
    GPU_MEMORY_UTILIZATION=0.85

    # Fixed runtime configuration.
    export VLLM_USE_FASTOKENS=1
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=1800
    export HCCL_BUFFSIZE=512
    export HCCL_IF_IP="$LOCAL_IP"
    export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --data-parallel-size 1 \
        --data-parallel-size-local 1 \
        --data-parallel-address "$LOCAL_IP" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 2 \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --dtype bfloat16 \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --max-model-len "$MAX_MODEL_LEN" \
        --disable-hybrid-kv-cache-manager \
        --enable-expert-parallel \
        --quantization ascend \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --distributed-executor-backend mp \
        --kv-cache-dtype fp8 \
        --reasoning-parser minimax_m3 \
        --enable-auto-tool-choice \
        --tool-call-parser minimax_m3 \
        --language-model-only \
        --safetensors-load-strategy prefetch \
        --enforce-eager \
        --enable-chunked-prefill \
        --no-enable-prefix-caching \
        --additional-config '{
            "enable_cpu_binding": true,
            "multistream_overlap_shared_expert": false,
            "enable_shared_expert_dp": true,
            "enable_flashcomm1": true,
            "enable_fused_mc2": 3
        }' \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "enforce_eager":true,
            "kv_cache_dtype":"bfloat16"
        }' \
        --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "kv_port": "'"$KV_PORT"'",
            "kv_connector_extra_config": {
                "use_ascend_direct": true,
                "prefill": {
                    "dp_size": 1,
                    "tp_size": 4,
                    "pp_size": 2
                },
                "decode": {
                    "dp_size": 4,
                    "tp_size": 4,
                    "pp_size": 1
                }
            }
        }'
    ```

    **2. First Decode node: `run_decode_head.sh` (DP ranks 0–1)**

    ```bash
    #!/usr/bin/env bash
    set -e
    unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1
    export VLLM_WORKER_MULTIPROC_METHOD=spawn
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    export HCCL_CONNECT_TIMEOUT=180
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A4"
    LOCAL_IP="<FIRST_DECODE_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    # D1 is the Data Parallel master; D2 must use the same value.
    DECODE_HEAD_IP="$LOCAL_IP"
    SERVICE_PORT=31060
    DP_RPC_PORT=6885
    KV_PORT=26900
    MAX_NUM_SEQS=1
    MAX_MODEL_LEN=1048576
    MAX_BATCHED_TOKENS=8192
    GPU_MEMORY_UTILIZATION=0.92

    # Fixed runtime configuration.
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=1800
    export HCCL_BUFFSIZE=1024
    export HCCL_IF_IP="$LOCAL_IP"
    export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --data-parallel-size 4 \
        --data-parallel-size-local 2 \
        --data-parallel-start-rank 0 \
        --data-parallel-address "$DECODE_HEAD_IP" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 1 \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --dtype bfloat16 \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --max-model-len "$MAX_MODEL_LEN" \
        --disable-hybrid-kv-cache-manager \
        --enable-expert-parallel \
        --quantization ascend \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --distributed-executor-backend mp \
        --kv-cache-dtype fp8 \
        --reasoning-parser minimax_m3 \
        --enable-auto-tool-choice \
        --tool-call-parser minimax_m3 \
        --language-model-only \
        --safetensors-load-strategy prefetch \
        --no-enable-prefix-caching \
        --seed 1024 \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --additional-config '{
            "enable_cpu_binding": true,
            "ascend_compilation_config": {
                "fuse_norm_quant": false,
                "fuse_qknorm_rope": true
            },
            "multistream_overlap_shared_expert": false,
            "enable_shared_expert_dp": true,
            "enable_flashcomm1": true
        }' \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "enforce_eager":true,
            "kv_cache_dtype":"bfloat16"
        }' \
        --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_consumer",
            "kv_port": "'"$KV_PORT"'",
            "kv_connector_extra_config": {
                "use_ascend_direct": true,
                "prefill": {
                    "dp_size": 1,
                    "tp_size": 4,
                    "pp_size": 2
                },
                "decode": {
                    "dp_size": 4,
                    "tp_size": 4,
                    "pp_size": 1
                }
            }
        }'
    ```

    **3. Second Decode node: `run_decode_worker.sh` (DP ranks 2–3)**

    ```bash
    #!/usr/bin/env bash
    set -e
    unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1
    export VLLM_WORKER_MULTIPROC_METHOD=spawn
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    export HCCL_CONNECT_TIMEOUT=180
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

    # Configure these values for the current host.
    MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A4"
    LOCAL_IP="<SECOND_DECODE_NODE_IP>"
    NIC_NAME="<CURRENT_NODE_NIC>"
    DECODE_HEAD_IP="<FIRST_DECODE_NODE_IP>"
    SERVICE_PORT=31060
    DP_RPC_PORT=6885
    KV_PORT=26900
    MAX_NUM_SEQS=1
    MAX_MODEL_LEN=1048576
    MAX_BATCHED_TOKENS=8192
    GPU_MEMORY_UTILIZATION=0.92

    # Fixed runtime configuration.
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=1800
    export HCCL_BUFFSIZE=1024
    export HCCL_IF_IP="$LOCAL_IP"
    export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --data-parallel-size 4 \
        --data-parallel-size-local 2 \
        --data-parallel-start-rank 2 \
        --data-parallel-address "$DECODE_HEAD_IP" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 1 \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --dtype bfloat16 \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --max-model-len "$MAX_MODEL_LEN" \
        --disable-hybrid-kv-cache-manager \
        --enable-expert-parallel \
        --quantization ascend \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --distributed-executor-backend mp \
        --kv-cache-dtype fp8 \
        --reasoning-parser minimax_m3 \
        --enable-auto-tool-choice \
        --tool-call-parser minimax_m3 \
        --language-model-only \
        --safetensors-load-strategy prefetch \
        --no-enable-prefix-caching \
        --seed 1024 \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --additional-config '{
            "enable_cpu_binding": true,
            "ascend_compilation_config": {
                "fuse_norm_quant": false,
                "fuse_qknorm_rope": true
            },
            "multistream_overlap_shared_expert": false,
            "enable_shared_expert_dp": true,
            "enable_flashcomm1": true
        }' \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "enforce_eager":true,
            "kv_cache_dtype":"bfloat16"
        }' \
        --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_consumer",
            "kv_port": "'"$KV_PORT"'",
            "kv_connector_extra_config": {
                "use_ascend_direct": true,
                "prefill": {
                    "dp_size": 1,
                    "tp_size": 4,
                    "pp_size": 2
                },
                "decode": {
                    "dp_size": 4,
                    "tp_size": 4,
                    "pp_size": 1
                }
            }
        }'
    ```

    Keep the topology declarations identical in all three connectors. Prefill uses DP RPC port `6884` and KV port `30000`; Decode uses `6885` and `26900`. These are separate from the HTTP ports. Prefix caching remains disabled on P and both D hosts, including when repeating an identical prompt.

#### 5.5.3 Start the Services

=== "Atlas 800I A3 (W4A8)"

    **1. Prefill node**

    ```bash
    cd /workspace/m31-1m/prefill

    export LOCAL_IP="<PREFILL_NODE_IP>"
    export NIC_NAME="<PREFILL_NODE_NIC>"
    export MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A8"
    export DP_SIZE=1
    export TP_SIZE=8
    export PP_SIZE=2
    export LOCAL_DP_SIZE=1
    export DP_RANK_START=0
    export DP_ADDRESS="$LOCAL_IP"
    export DP_RPC_PORT=6884
    export SERVICE_PORT=31050

    python launch_online_dp.py \
        --dp-size "$DP_SIZE" --tp-size "$TP_SIZE" --pp-size "$PP_SIZE" \
        --dp-size-local "$LOCAL_DP_SIZE" --dp-rank-start "$DP_RANK_START" \
        --dp-address "$DP_ADDRESS" --dp-rpc-port "$DP_RPC_PORT" \
        --vllm-start-port "$SERVICE_PORT"
    ```

    **2. First Decode node: global DP ranks 0–1**

    ```bash
    cd /workspace/m31-1m/decode

    export LOCAL_IP="<FIRST_DECODE_NODE_IP>"
    export NIC_NAME="<FIRST_DECODE_NODE_NIC>"
    export MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A8"
    export DP_SIZE=4
    export TP_SIZE=8
    export PP_SIZE=1
    export LOCAL_DP_SIZE=2
    export DP_RANK_START=0
    export DP_ADDRESS="$LOCAL_IP"
    export DP_RPC_PORT=31422
    export SERVICE_PORT=31260

    python launch_online_dp.py \
        --dp-size "$DP_SIZE" --tp-size "$TP_SIZE" --pp-size "$PP_SIZE" \
        --dp-size-local "$LOCAL_DP_SIZE" --dp-rank-start "$DP_RANK_START" \
        --dp-address "$DP_ADDRESS" --dp-rpc-port "$DP_RPC_PORT" \
        --vllm-start-port "$SERVICE_PORT"
    ```

    This starts the DP coordinator and the first two engines. Keep this command running and start the second D host from another shell; do not wait for the first D host to become fully healthy before starting the second.

    **3. Second Decode node: global DP ranks 2–3**

    ```bash
    cd /workspace/m31-1m/decode

    export LOCAL_IP="<SECOND_DECODE_NODE_IP>"
    export NIC_NAME="<SECOND_DECODE_NODE_NIC>"
    export MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A8"
    export DP_SIZE=4
    export TP_SIZE=8
    export PP_SIZE=1
    export LOCAL_DP_SIZE=2
    export DP_RANK_START=2
    export DP_ADDRESS="<FIRST_DECODE_NODE_IP>"
    export DP_RPC_PORT=31422
    export SERVICE_PORT=31260

    python launch_online_dp.py \
        --dp-size "$DP_SIZE" --tp-size "$TP_SIZE" --pp-size "$PP_SIZE" \
        --dp-size-local "$LOCAL_DP_SIZE" --dp-rank-start "$DP_RANK_START" \
        --dp-address "$DP_ADDRESS" --dp-rpc-port "$DP_RPC_PORT" \
        --vllm-start-port "$SERVICE_PORT"
    ```

    The launcher's device assignment is:

    | Host / DP rank | Local logical NPUs | API port |
    | --- | --- | --- |
    | Prefill / 0 | 0–15 | 31050 |
    | First D / 0 | 0–7 | 31260 |
    | First D / 1 | 8–15 | 31261 |
    | Second D / 2 | 0–7 | 31260 |
    | Second D / 3 | 8–15 | 31261 |

    Wait for all five APIs to report `Application startup complete` and return HTTP 200 from `/health`. Run the two D launch commands concurrently until their shared initialization completes.

    Check that each engine reports enough KV-cache tokens for `1048576` total tokens and that Decode logs confirm weight prefetching. Cache capacity alone does not establish functional readiness: retain operator workspace and complete the long-input test below when using a different image, checkpoint, or memory budget.

    **4. Proxy: one Prefill endpoint and four Decode endpoints**

    Reuse the proxy prepared in Section 5.3. Set the three host IPs and start it inside the Prefill container:

    ```bash
    PREFILL_IP="<PREFILL_NODE_IP>"
    DECODE1_IP="<FIRST_DECODE_NODE_IP>"
    DECODE2_IP="<SECOND_DECODE_NODE_IP>"
    python3 /workspace/load_balance_proxy_server_example.py \
        --host 0.0.0.0 --port 19080 \
        --prefiller-hosts "$PREFILL_IP" --prefiller-ports 31050 \
        --decoder-hosts "$DECODE1_IP" "$DECODE1_IP" "$DECODE2_IP" "$DECODE2_IP" \
        --decoder-ports 31260 31261 31260 31261 \
        --workers 1
    ```

    Alternatively, start MindIE-Motor Coordinator on the same host and port.

    ```bash
    PREFILL_IP="<PREFILL_NODE_IP>"
    DECODE1_IP="<FIRST_DECODE_NODE_IP>"
    DECODE2_IP="<SECOND_DECODE_NODE_IP>"
    unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY ALL_PROXY all_proxy

    python3 -m coord \
        --host 0.0.0.0 --port 19080 \
        --prefill "${PREFILL_IP}:31050" \
        --decode "${DECODE1_IP}:31260,31261;${DECODE2_IP}:31260,31261"
    ```

=== "950DT products"

    Run the following in `/workspace/m31-1m` on each respective host, from separate shells. Start all three roles within a few seconds of each other; both Decode hosts must join the global DP group before initialization can complete.

    **1. Prefill node**

    ```bash
    nohup bash run_prefill.sh > prefill.log 2>&1 &
    ```

    **2. First Decode node**

    ```bash
    nohup bash run_decode_head.sh > decode-head.log 2>&1 &
    ```

    **3. Second Decode node**

    ```bash
    nohup bash run_decode_worker.sh > decode-worker.log 2>&1 &
    ```

    Wait for all three APIs to print `Application startup complete` and return HTTP 200 from `/health`: P on `31050`, D1 and D2 on `31060`. Check KV-token capacity on P and every Decode replica before sending the long prompt.

    **4. Proxy: one Prefill endpoint and two Decode endpoints**

    Reuse the proxy prepared in Section 5.3. Start it inside the Prefill container after setting the host IPs:

    ```bash
    PREFILL_IP="<PREFILL_NODE_IP>"
    DECODE1_IP="<FIRST_DECODE_NODE_IP>"
    DECODE2_IP="<SECOND_DECODE_NODE_IP>"
    python3 /workspace/load_balance_proxy_server_example.py \
        --host 0.0.0.0 --port 19080 \
        --prefiller-hosts "$PREFILL_IP" --prefiller-ports 31050 \
        --decoder-hosts "$DECODE1_IP" "$DECODE2_IP" \
        --decoder-ports 31060 31060 \
        --max-retries 0 --workers 1
    ```

    Alternatively, start MindIE-Motor Coordinator on the same host and port.

    ```bash
    PREFILL_IP="<PREFILL_NODE_IP>"
    DECODE1_IP="<FIRST_DECODE_NODE_IP>"
    DECODE2_IP="<SECOND_DECODE_NODE_IP>"
    unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY ALL_PROXY all_proxy

    python3 -m coord \
        --host 0.0.0.0 --port 19080 \
        --prefill "${PREFILL_IP}:31050" \
        --decode "${DECODE1_IP}:31060;${DECODE2_IP}:31060"
    ```

    The two Decode endpoints front four DP ranks in one distributed service. Register each host once, keeping the API enabled on D2. Send requests to the proxy on port `19080` with model name `minimax-m3.1-flash`.

#### 5.5.4 Verify the 1M-Token Context {: #554-verify-the-1m-input }

=== "Atlas 800I A3 (W4A8)"

    Send requests to the proxy to exercise KV transfer. First run the text request in Section 6.1 and check that the response is coherent. The example below builds a 1,047,552-token prompt with three distinct records near 5%, 50%, and 95% of the input. It allows up to 1,024 output tokens and stops when the model finishes. Run it from `/workspace/m31-1m` in a container with the checkpoint tokenizer.

    ```bash
    export MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A8"
    export SERVED_MODEL_NAME=minimax-m3.1-flash
    python3 - <<'PYCODE'
    import json
    import os
    import random
    from pathlib import Path
    from transformers import AutoTokenizer

    n = 1047552
    tokenizer = AutoTokenizer.from_pretrained(
        os.environ["MODEL_PATH"], trust_remote_code=True, local_files_only=True)
    marker = "UNIQUE_LONG_ARCHIVE_PLACEHOLDER_741b"
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": marker}], tokenize=False,
        add_generation_prompt=True, thinking_mode="disabled")
    prefix, suffix = rendered.split(marker)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    values = {"alpha": "8f3a31a57f3ea87f", "beta": "5c4af4dc5228aa06",
              "gamma": "5345ade0b95e93dc"}
    head = encode(prefix) + encode(
        "Read the archive. Retrieve the exact secret values for alpha, beta, gamma.\n")
    tail = encode("\nReturn only a JSON object with keys alpha, beta, gamma.\n") + encode(suffix)
    needles = [encode(f"\nUNIQUE SECRET RECORD: {key} = {value}\n")
               for key, value in values.items()]
    rng = random.Random(1104)
    pool = encode("".join(
        f"Ordinary archive record {i:06d}: storage code {rng.randrange(10**8):08d}; "
        "this record contains no secret value.\n" for i in range(4096)))
    budget = n - len(head) - len(tail) - sum(map(len, needles))
    body, previous = [], 0
    for index, stop in enumerate([budget // 20, budget // 2, budget * 19 // 20, budget]):
        size = stop - previous
        body.extend((pool * (size // len(pool) + 1))[:size])
        if index < len(needles):
            body.extend(needles[index])
        previous = stop
    ids = head + body + tail
    assert len(ids) == n
    Path("request-1m.json").write_text(json.dumps({
        "model": os.environ["SERVED_MODEL_NAME"], "prompt": ids,
        "max_tokens": 1024, "temperature": 0, "stream": False,
        "add_special_tokens": False,
    }))
    Path("expected-1m.json").write_text(json.dumps(values))
    print(f"Prepared {len(ids)} input tokens")
    PYCODE

    curl --noproxy '*' --fail-with-body --max-time 1800 \
        "http://<PROXY_IP>:19080/v1/completions" \
        -H 'Content-Type: application/json' \
        --data-binary @request-1m.json -o response-1m.json

    python3 - <<'PYCODE'
    import json
    from pathlib import Path
    response = json.loads(Path("response-1m.json").read_text())
    expected = json.loads(Path("expected-1m.json").read_text())
    text = response["choices"][0]["text"]
    assert response["usage"]["prompt_tokens"] == 1047552
    assert 0 < response["usage"]["completion_tokens"] <= 1024
    assert response["choices"][0]["finish_reason"] == "stop"
    assert all(value in text for value in expected.values())
    assert "\ufffd" not in text
    print("PASS — 1,047,552 input tokens and all three records retrieved")
    PYCODE
    ```

    Also compare backend `/metrics` snapshots before and after the request: the Prefill `vllm:prompt_tokens_total` counter and the receiving Decode `vllm:external_prefix_cache_hits_total` counter should both increase by `1047552`. Repeat against a replica on the other Decode host when validating a new deployment.

=== "950DT products"

    First check a short request through the proxy as in Section 6.1. Then generate the retrieval input with the W4A4 tokenizer. The streaming example sends 1,047,552 input tokens and sets `ignore_eos=true` to generate all 1,024 output tokens at concurrency one.

    ```bash
    cd /workspace/m31-1m
    export MODEL_PATH="/models/MiniMax-M3.1-Flash-W4A4"
    export SERVED_MODEL_NAME=minimax-m3.1-flash
    python3 - <<'PYCODE'
    import json
    import os
    import random
    from pathlib import Path
    from transformers import AutoTokenizer

    n = 1047552
    tokenizer = AutoTokenizer.from_pretrained(
        os.environ["MODEL_PATH"], trust_remote_code=True, local_files_only=True)
    marker = "UNIQUE_LONG_ARCHIVE_PLACEHOLDER_741b"
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": marker}], tokenize=False,
        add_generation_prompt=True, thinking_mode="disabled")
    prefix, suffix = rendered.split(marker)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    values = {"alpha": "8f3a31a57f3ea87f", "beta": "5c4af4dc5228aa06",
              "gamma": "5345ade0b95e93dc"}
    head = encode(prefix) + encode(
        "Read the archive. Retrieve the exact secret values for alpha, beta, gamma.\n")
    tail = encode("\nReturn only a JSON object with keys alpha, beta, gamma.\n") + encode(suffix)
    needles = [encode(f"\nUNIQUE SECRET RECORD: {key} = {value}\n")
               for key, value in values.items()]
    rng = random.Random(1104)
    pool = encode("".join(
        f"Ordinary archive record {i:06d}: storage code {rng.randrange(10**8):08d}; "
        "this record contains no secret value.\n" for i in range(4096)))
    budget = n - len(head) - len(tail) - sum(map(len, needles))
    body, previous = [], 0
    for index, stop in enumerate([budget // 20, budget // 2, budget * 19 // 20, budget]):
        size = stop - previous
        body.extend((pool * (size // len(pool) + 1))[:size])
        if index < len(needles):
            body.extend(needles[index])
        previous = stop
    ids = head + body + tail
    assert len(ids) == n
    Path("request-1m.json").write_text(json.dumps({
        "model": os.environ["SERVED_MODEL_NAME"], "prompt": ids,
        "max_tokens": 1024, "temperature": 0, "seed": 1024,
        "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True},
        "add_special_tokens": False,
    }))
    Path("expected-1m.json").write_text(json.dumps(values))
    print(f"Prepared {len(ids)} input tokens")
    PYCODE

    curl --noproxy '*' --fail-with-body --no-buffer --max-time 1800 \
        "http://<PROXY_IP>:19080/v1/completions" \
        -H 'Content-Type: application/json' \
        --data-binary @request-1m.json -D response-1m.headers -o response-1m.sse

    python3 - <<'PYCODE'
    import json
    from pathlib import Path

    lines = Path("response-1m.sse").read_text().splitlines()
    assert "data: [DONE]" in lines
    events = [json.loads(line[5:].strip()) for line in lines
              if line.startswith("data:") and line[5:].strip() != "[DONE]"]
    usage = [event["usage"] for event in events if event.get("usage")][-1]
    text = "".join(choice.get("text", "") for event in events
                   for choice in event.get("choices", []))
    expected = json.loads(Path("expected-1m.json").read_text())
    assert usage["prompt_tokens"] == 1047552
    assert usage["completion_tokens"] == 1024
    assert usage["prompt_tokens_details"]["cached_tokens"] == 0
    assert all(value in text for value in expected.values())
    assert "\ufffd" not in text
    Path("response-1m.txt").write_text(text)
    print("PASS — 1,047,552 input tokens, 1,024 output tokens and all three records retrieved")
    PYCODE
    ```

    Compare `/metrics` snapshots before and after each request. Prefill `vllm:prompt_tokens_total` and the receiving Decode rank's `vllm:external_prefix_cache_hits_total` should each increase by `1047552` as a result of the live P→D transfer. Confirm that `vllm:prefix_cache_hits_total` stays unchanged on all three hosts and that `vllm:num_preemptions_total` does not increase. Repeat the check through the other Decode host.

## 6 Functional Verification {: #6-functional-verification }

Replace `{ip}` and `{port}` with the service endpoint. All examples use `minimax-m3.1-flash` as the served model name.

### 6.1 Text

```bash
curl http://{ip}:{port}/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d @- <<EOF
{
  "model": "minimax-m3.1-flash",
  "messages": [
    {
      "role": "user",
      "content": "Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.\n\nA student regrets that he fell asleep during a lecture in electrochemistry, facing the following incomplete statement in a test:\nThermodynamically, oxygen is a …oxidant in basic solutions. Kinetically, oxygen reacts …in acidic solutions.\nWhich combination of weaker/stronger and faster/slower is correct?\n\nA) weaker - faster\nB) stronger - faster\nC) weaker - slower\nD) stronger - slower"
    }
  ],
  "max_tokens": 8000,
  "temperature": 1.0
}
EOF
```

Expected result: the answer is C.

### 6.2 Single Image

Start the service with image input enabled, for example `--limit-mm-per-prompt '{"image":1,"video":0}'`. Replace `${IMAGE_PATH}` with a local image path on the client side.

```bash
IMAGE_PATH=/path/to/image.jpg
IMAGE_BASE64="$(base64 -w 0 "${IMAGE_PATH}")"

curl http://{ip}:{port}/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d @- <<EOF
{
  "model": "minimax-m3.1-flash",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,${IMAGE_BASE64}"}},
        {"type": "text", "text": "Briefly describe this image."}
      ]
    }
  ],
  "max_tokens": 512,
  "temperature": 0
}
EOF
```

Expected result: HTTP 200 response with a JSON body containing non-empty `choices` and generated text describing the image.

### 6.3 Single Video

Start the service with video input enabled, for example `--limit-mm-per-prompt '{"image":0,"video":1}'`. If the request uses `file://` local video paths, also add `--allowed-local-media-path /` or a narrower allowed directory. If `media_io_kwargs.video.num_frames` is not specified, vLLM samples 32 frames by default.

```bash
curl http://{ip}:{port}/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minimax-m3.1-flash",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "video_url",
            "video_url": {
              "url": "file:///path/to/video.mp4"
            }
          },
          {
            "type": "text",
            "text": "Briefly describe the main content of this video."
          }
        ]
      }
    ],
    "max_tokens": 512,
    "temperature": 0
  }'
```

Expected result: HTTP 200 response with a JSON body containing non-empty `choices` and generated text describing the video content.

### 6.4 Mixed Image and Video Request

Start the service with both image and video input enabled. For the following request, use `--limit-mm-per-prompt '{"image":1,"video":1}'`. If the request uses `file://` local video paths, also add `--allowed-local-media-path /` or a narrower allowed directory.

```bash
IMAGE_BASE64="$(base64 -w 0 /path/to/image.jpg)"

curl http://{ip}:{port}/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d @- <<EOF
{
  "model": "minimax-m3.1-flash",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,${IMAGE_BASE64}"}},
        {"type": "video_url", "video_url": {"url": "file:///path/to/video.mp4"}},
        {"type": "text", "text": "Describe the image and video separately, and explain whether they are related."}
      ]
    }
  ],
  "max_tokens": 2048,
  "temperature": 0
}
EOF
```

Expected result: HTTP 200 response with a JSON body containing non-empty `choices` and generated text that describes the image and video separately and explains whether they are related.

Reasoning tokens count toward `max_tokens`. If `choices[0].finish_reason` is `"length"` and `choices[0].message.content` is empty or `null`, increase `max_tokens` within the model's context limit and retry.

## 7 Accuracy Evaluation

### 7.1 Using AISBench

For detailed instructions, refer to [Using AISBench for accuracy evaluation](../../developer_guide/evaluation/using_ais_bench.md).

### 7.2 Text Evaluation {: #72-text-evaluation }

| Dataset | Hardware | Score | max-model-len | max-num-seqs | max_out_len | batch_size | generation_kwargs |
|---------|----------|-------|---------------|--------------|-------------|------------|-------------------|
| AIME2026 | Ascend 950DT products | 93.33@repeat4 | 263000 | 32 | 81920 | 32 | temperature=1.0, top_p=0.95, reasoning_effort="max", chat_template_kwargs={"thinking_mode":"enabled"} |
| AIME2026 | A3 | 93.33@repeat1 | 263000 | 32 | 81920 | 32 | temperature=1.0, top_p=0.95, reasoning_effort="max", chat_template_kwargs={"thinking_mode":"enabled"} |
| AIME2026 | A2 | 93.33@repeat1 | 133000 | 32 | 81920 | 32 | temperature=1.0, top_p=0.95, reasoning_effort="max", chat_template_kwargs={"thinking_mode":"enabled"} |
| MMMU PRO | Ascend 950DT products | 80.35 | 133000 | 128 | 81920 | 32 | temperature=1, top_p=0.95, reasoning_effort="max" |
| MMMU PRO | A3 | 79.6 | 133000 | 128 | 81920 | 32 | temperature=1, top_p=0.95, reasoning_effort="max" |

## 8 Performance Evaluation

### 8.1 Using AISBench

For setup details, including installation, dataset download, and configuration, please refer to [Using AISBench](../../developer_guide/evaluation/using_ais_bench.md#execute-performance-evaluation) for details.

The following is an example configuration for the performance evaluation config file:

```python
# Example configuration: benchmarks/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py
from ais_bench.benchmark.models import VLLMCustomAPIChat
from ais_bench.benchmark.utils.postprocess.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChat,
        abbr="vllm-api-stream-chat",
        path="your_model_path",
        model="minimax-m3.1-flash",
        stream=True,
        request_rate=0,
        use_timestamp=False,
        retry=2,
        host_ip="127.0.0.1",
        host_port=11223,
        max_out_len=1024,
        batch_size=32,
        trust_remote_code=False,
        generation_kwargs=dict(
            temperature=0,
            ignore_eos=True
        ),
    )
]
```

Set `host_ip` and `host_port` to the endpoint for your deployment.

| Deployment | Host | Port |
| --- | --- | --- |
| Single node or A2 two-node colocation | `127.0.0.1` on the API host | `11223` |
| A2 six-host PD (Section 5.3.1) | Proxy host | `1999` |
| A3 or 950DT PD (Sections 5.3.1 and 5.4) | Proxy host or, on 950DT, Coordinator host | `19080` |
| A3 or 950DT 1M context (Section 5.5) | Proxy host | `19080` |

**Run the performance evaluation using the GSM8K dataset as an example:**

```bash
ais_bench --models vllm_api_stream_chat --datasets gsm8k_gen_0_shot_cot_str_perf --debug --summarizer default_perf --mode perf --num-prompts 128
```

Expected result: the run prints a performance summary that includes request throughput (req/s), output-token throughput (token/s), mean and P99 TTFT, mean and P99 TPOT, and the number of completed and failed requests. A run is valid when the failed-request count is zero and the sample count matches `--num-prompts`.

## 9 Performance Tuning

### 9.1 Recommended Configurations

Use the commands in [Section 5](#5-online-service-deployment) as starting configurations. They are not globally optimal: the appropriate settings depend on request lengths, concurrency, prefix-cache hit rate, and the available device memory. Evaluate each adjustment with the same workload and compare latency, throughput, and memory use.

| Scenario | Starting Configuration | Parameters to Evaluate | Validation |
| --- | --- | --- | --- |
| Long context | Three-host PD on A3 and 950DT uses `1048576` tokens with or without KV cache pooling. Single-node and A2 examples use `133000`. | Set `MAX_MODEL_LEN` for the combined input and output budget and reduce `--max-num-seqs` if KV cache capacity is insufficient. | Confirm the requested context fits at the target concurrency before increasing load. |
| Low latency | Single-node examples in Section 5.1. | Reduce request concurrency and compare `--max-num-seqs` and `--max-num-batched-tokens` settings. | Compare TTFT and TPOT alongside output-token throughput. |
| High throughput | PD examples in Section 5.3. | Adjust `MAX_NUM_SEQS` and `MAX_BATCHED_TOKENS` on Prefill and Decode separately while keeping both connector topology declarations consistent. | Increase offered load gradually and check throughput, latency, and failed requests. |

### 9.2 Tuning Guidelines

#### 9.2.1 DSpark and KV Cache Configuration {: #921-dspark-and-kv-cache-configuration }

The single-node examples in Section 5.1 and Decode examples in Sections 5.3 and 5.4 use platform-specific DSpark draft execution modes:

| Setting | A2 | A3 | 950DT products |
| --- | --- | --- | --- |
| Target `--compilation-config` | `"cudagraph_mode":"FULL_DECODE_ONLY"` (Decode; Prefill uses `--enforce-eager`) | `"cudagraph_mode":"FULL_DECODE_ONLY"` | `"cudagraph_mode":"FULL_DECODE_ONLY"` |
| Draft `--speculative-config` | `"enforce_eager":true` | `"enforce_eager":false` | `"enforce_eager":true` in Section 5.1. Omit `enforce_eager` on Decode in Sections 5.3.1 and 5.4. |
| `ascend_compilation_config` inside `--additional-config` | Not set. | Keep the existing fusion settings. | Keep the original fusion settings. |

In Sections 5.3.1 and 5.4, keep Prefill's `--enforce-eager` and draft `"enforce_eager":true`. Decode draft execution is independent of the target model's `FULL_DECODE_ONLY` setting. The A2 six-host PD and two-node colocation examples use eager drafts. The 950DT 1M profile also uses an eager draft. The A3 1M profile disables speculative decoding.

The six-host A2 example uses `enable_fused_mc2=2` on Prefill and Decode. A3 uses `3` on both roles in Sections 5.3.1 and 5.4. On 950DT, Prefill uses `3` for both input lengths. Decode uses `0` for 128K and `3` for 16K. See [950DT Decode settings](#950dt-decode-settings).

On 950DT, keep `--kv-cache-dtype fp8` for the target model and `"kv_cache_dtype":"bfloat16"` in `--speculative-config` for the DSpark draft. See [Section 5.3.1](#531-direct-pd-disaggregation) for the 950DT Decode cache layout and the separate Indexer cache setting.

#### 9.2.2 Workload-Specific Tuning

Change one parameter at a time and retain the command and benchmark result for each run. For general methods, refer to [Optimization and Tuning](../../developer_guide/performance_and_debug/optimization_and_tuning.md). For feature descriptions and configuration constraints, refer to the [Feature Matrix](../../user_guide/support_matrix/feature_matrix.md) and [Speculative Decoding Guide](../../user_guide/feature_guide/speculative_decoding.md#dspark).

#### 9.2.3 Tool-Assisted Tuning with msModeling

The msModeling tool (MindStudio-Modeling) optimizes serving and benchmark parameters together, combining measured results with knowledge-base experience to determine a better parameter set in one run and push performance toward the hardware limit.

For the complete, step-by-step usage guide please refer to **[Optix-for-PD-disaggregation](https://gitcode.com/Ascend/msmodeling/blob/master/docs/en/quick_start/optix_agent_pd_disaggregation.md)**.

## 10 FAQ {: #10-faq }

For common environment, installation, and general parameter issues, refer to the [Public FAQs](../../faqs.md). This section covers MiniMax-M3.1-Flash-specific deployment issues.

### 10.1 DSpark Draft Initialization Fails with FP8 KV Cache

**Symptom:** A 950DT products PD service fails while initializing the DSpark draft because FP8 KV quantization parameters are missing.

**Cause:** The draft inherits the main model's FP8 KV cache configuration unless a draft cache dtype is specified.

**Resolution:** Keep the main-model argument `--kv-cache-dtype fp8`, and set `kv_cache_dtype` to `bfloat16` inside `--speculative-config` on both Prefill and Decode:

```json
{
    "method": "dspark",
    "num_speculative_tokens": 7,
    "kv_cache_dtype": "bfloat16"
}
```

The scripts in Section 5.3 already include this setting. It changes only the draft KV cache dtype; keep the draft execution mode appropriate to the deployment role, as described in [DSpark and KV Cache Configuration](#921-dspark-and-kv-cache-configuration).

### 10.2 Model Loading Is Still in Progress or Startup Fails {: #102-model-loading-is-still-in-progress-or-startup-fails }

**Symptom:** The API is not ready while loading the approximately 428B-parameter checkpoint or capturing graphs.

**Cause:** Weight loading, initialization, and graph capture depend on storage speed, the hardware, and the selected configuration. Elapsed time alone does not distinguish ongoing initialization from a failure.

**Resolution:** For single-node deployment, follow the foreground logs and check that the health endpoint returns `200`. For PD deployment in Sections 5.3.1 and 5.4, run `tail -f prefill.log` on each Prefill host and follow the logs for each Decode rank on its host.

- On A2, run `tail -f decode-0.log decode-1.log` on each of D1–D4.
- On A3, run `tail -f decode-0.log decode-1.log decode-2.log decode-3.log` on D1 and `tail -f decode-4.log decode-5.log decode-6.log decode-7.log` on D2.
- On 950DT, run `tail -f decode-0.log decode-1.log` on D1 and `tail -f decode-2.log decode-3.log` on D2.

Allow initialization to continue while the logs show progress. Start the selected router once all HTTP-serving instances print `Application startup complete`.

If logs stop progressing or the process exits, inspect the first error in every affected role log. Check that `MODEL_PATH` points to the matching weight variant mounted in Section 4, confirm the expected devices are visible with `npu-smi info`, and compare the actual startup command with the corresponding platform example. For PD communication failures, also recheck `LOCAL_IP`, `NIC_NAME`, and [inter-node connectivity](#32-verify-multi-node-communication). For memory errors, review the context budget and concurrency described in [Section 5](#5-online-service-deployment) and the [out-of-memory FAQ](../../faqs.md#12-how-to-handle-the-out-of-memory-issue).

### 10.3 Container Start Fails with a Glibc Version Error {: #docker-runtime-glibc-faq }

{% include "getting_started/installation/ascend_docker_runtime_glibc_faq.inc.md" %}
