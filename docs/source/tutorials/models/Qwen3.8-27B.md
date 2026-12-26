# Qwen3.8-27B

## 1 Introduction

!!! note

    The "PD Separation Deployment" mentioned in this document is provided only as an example/reference design to demonstrate the basic process of deploying Prefill and Decode in separated mode. It is not recommended for use in the production environment.

    **For the production environment on the customer side, [MindIE Motor](https://www.hiascend.com/document/detail/en/mindie/latest/quickstart/docs/en/user_guide/quick_start.md) + vLLM-Ascend is recommended.**

Qwen3.8-27B is the 27-billion-parameter dense member of the Qwen3.8 family, the most capable generation in the Qwen open-model family to date. Built on the architectural foundation of Qwen3.5, it shares the same hybrid-attention backbone as the 2.4T MoE flagship: of its 64 layers, only 16 run full (gated) attention (`full_attention_interval: 4`) while the other 48 run linear attention (Gated DeltaNet) with a constant recurrent state. It ships with a built-in MTP (Multi-Token Prediction) draft head and a native 262,144-token context window.

Qwen3.8-27B delivers substantial gains over Qwen3.5/Qwen3.6 across coding, professional work, research, and long-horizon agentic tasks. It features stronger autonomous planning, more reliable end-to-end task completion, and broader downstream compatibility with popular harnesses and development tools.

This document focuses on text serving on Ascend NPUs. It describes the main validation steps for the model, including supported features, prerequisites, installation, online service deployment, Prefill-Decode (PD) disaggregation, functional verification, accuracy and performance evaluation, performance tuning, and FAQs.

Qwen3.8-27B is first supported in **vLLM-Ascend v0.23.0**. This document is validated and written based on **vLLM-Ascend v0.34.0**; the A2/A3 C8 INT8 KV cache requires the same release with FlashInfer support. To use the latest features, it is recommended to use the latest release candidate or official version.

## 2 Supported Features

Refer to [supported features](../../user_guide/support_matrix/supported_features.md) to get the model's supported feature matrix.

Refer to [Feature Guide](../../user_guide/feature_guide/index.md) to get feature configuration details.

## 3 Prerequisites

### 3.1 Model Weight

The following model weights are available:

|  Weight Version                              | Hardware Requirements | Download Links |
|----------------------------------------------|-----------------------|----------------|
| `Qwen3.8-27B` (BF16 version)                 | 1 950DT Products (96GB × 8) node or 1 950PR Products (128GB × 8) node or 1 Atlas 800I A3 (64GB × 16) node <br>or 1 Atlas 800I A2 (64GB × 8) node | [ModelScope](https://www.modelscope.cn/models/Qwen/Qwen3.8-27B) |
| `Qwen3.8-27B-w8a8` (Quantized version)       | 1 Atlas 800I A3 (64GB × 16) node or 1 Atlas 800I A2 (64GB × 8) node | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8) |
| `Qwen3.8-27B-w8a8c8` (Quantized version)     | 1 Atlas 800I A3 (64GB × 16) node or 1 Atlas 800I A2 (64GB × 8) node | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8c8) |
| `Qwen3.8-27B-w8a8-mxfp8-mtp` (Quantized version) | 1 950DT Products (96GB × 8) node or 1 950PR Products (128GB × 8) node | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8-mxfp8-mtp) |
| `Qwen3.8-27B-w8a8c8-mxfp8` (Quantized version) | 1 950DT Products (96GB × 8) node or 1 950PR Products (128GB × 8) node | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8) |
| `Qwen3.8-27B-w8a8-310p` (Quantized version)  | 1 Atlas 300I Duo  | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8-310p) |

- `Qwen3.8-27B-w8a8c8` (W8A8 quantization with C8 INT8 KV cache): serve it with `--kv-cache-dtype int8` on Atlas 800I A3 / Atlas 800I A2; the checkpoint's full-attention layers declare the `QK_INT8_DYNAMIC_V_INT8` attention quant type. Recommended for long-sequence scenarios.
- `Qwen3.8-27B-w8a8c8-mxfp8` (W8A8 MXFP8 quantization with C8 MXFP8 KV cache): serve it with `--kv-cache-dtype mxfp8`; recommended for long-sequence scenarios.

!!! note "Atlas 800I A2 HBM requirements"

    The Atlas 800I A2 examples target 64GB HBM per NPU; on 32GB HBM devices, use the W8A8 checkpoint, increase TP, and lower `--max-model-len` (not validated in this tutorial).

It is recommended to download the model weight to the shared directory of multiple nodes, such as `/root/.cache/`.

> **Path description**: Download the model weights to a directory of your choice and record it. Ensure the model path in the subsequent deployment command matches this directory.

## 4 Installation

### 4.1 Docker Image Installation

{% include "getting_started/installation/ascend_docker_runtime.inc.md" %}

{% include "getting_started/installation/ascend_docker_runtime_glibc_warning.inc.md" %}

Select an image based on your machine type and start the Docker container on your node. Refer to [using docker](../../getting_started/installation.md#installation-ascend-docker-runtime).

> **Model weight path**: If you plan to use local weight later, mount the weight path into the container using the -v option.

=== "950PR&950DT Products"

    Start the Docker image on each node.

    ```bash
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a5
    export NAME=vllm-ascend

    docker run --rm \
        -e ASCEND_VISIBLE_DEVICES=0-7 \
        --name $NAME \
        --net=host \
        --shm-size=1g \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
        -v /etc/hixlep/:/etc/hixlep/ \
        -v /root/.cache:/root/.cache \
        -v /usr/local/sbin:/usr/local/sbin \
        -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
        -v /usr/lib64:/usr/lib64 \
        -it $IMAGE bash
    ```

=== "Atlas 800I A3"

    Start the Docker image on each node.

    ```bash
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a3
    export NAME=vllm-ascend

    docker run --rm \
        -e ASCEND_VISIBLE_DEVICES=0-15 \
        --name $NAME \
        --net=host \
        --shm-size=1g \
        -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
        -v /root/.cache:/root/.cache \
        -it $IMAGE bash
    ```

=== "Atlas 800I A2"

    Start the Docker image on each node.

    ```bash
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}
    export NAME=vllm-ascend

    docker run --rm \
        -e ASCEND_VISIBLE_DEVICES=0-7 \
        --name $NAME \
        --shm-size=1g \
        --net=host \
        -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
        -v /root/.cache:/root/.cache \
        -it $IMAGE bash
    ```

=== "Atlas 300I Duo"

    Start the Docker image on each node.

    ```bash
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-310p
    export NAME=vllm-ascend

    docker run --rm \
        -e ASCEND_VISIBLE_DEVICES=0-7 \
        --name $NAME \
        --shm-size=1g \
        -v /root/.cache:/root/.cache \
        -it $IMAGE bash
    ```

After entering the container, verify that vLLM and vLLM-Ascend can be imported:

```shell
python -c "import vllm, vllm_ascend; print('vllm and vllm_ascend are ready')"
```

Expected output:

```output
vllm and vllm_ascend are ready
```

### 4.2 Source Code Installation

You can also build and install `vllm-ascend` from source. Refer to [set up using Python](../../getting_started/installation.md#installation-software-environment).

If you want to deploy a multi-node service, install the same version of vLLM and vLLM-Ascend on each node.

!!! note

    On Atlas 300I Duo, you may need to uninstall `triton-ascend` and `triton` to avoid dependency conflicts:

    ```bash
    pip uninstall -y triton-ascend triton
    ```

## 5 Online Service Deployment {: #5-online-service-deployment }

### 5.1 Single-Node Online Deployment

Single-node deployment completes both Prefill and Decode within the same node, suitable for development, testing, and medium-scale inference scenarios. On Atlas 300I Duo, at least 2 devices are required.

Before starting the service:

- Replace the model path, parallel sizes and service port with values from the target environment.

=== "950DT Products"

    The following example is for 950DT Products.

    ```bash
    #!/bin/sh
    # MODEL_PATH can be a ModelScope model id (e.g., Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8) or a local directory path
    export MODEL_PATH=Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8
    export VLLM_USE_MODELSCOPE=True
    export HCCL_BUFFSIZE=512
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    sysctl -w vm.swappiness=0 || true
    sysctl -w kernel.numa_balancing=0 || true
    sysctl -w kernel.sched_migration_cost_ns=50000 || true  # no-op on EEVDF (Linux 6.6+), which removed this parameter

    vllm serve $MODEL_PATH \
        --host 0.0.0.0 \
        --port 8000 \
        --data-parallel-size 1 \
        --tensor-parallel-size 1 \
        --kv-cache-dtype mxfp8 \
        --served-model-name qwen3.8 \
        --max-num-seqs 32 \
        --max-model-len 262144 \
        --max-num-batched-tokens 16384 \
        --trust-remote-code \
        --mm-processor-cache-gb 0 \
        --mm-encoder-tp-mode data \
        --mm-processor-cache-type shm \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder \
        --reasoning-parser qwen3 \
        --gpu-memory-utilization 0.9 \
        --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
        --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
        --additional-config '{"enable_cpu_binding": true, "enable_flashcomm1": true}'
    ```

    Key Parameter Descriptions:

    - `--data-parallel-size 1` and `--tensor-parallel-size 1` are common settings for data parallelism (DP) and tensor parallelism (TP) sizes.
    - `--max-model-len` represents the context length, which is the maximum value of the input plus output for a single request.
    - `--max-num-seqs` indicates the maximum number of requests that each DP group is allowed to process. If the number of requests sent to the service exceeds this limit, the excess requests will remain in a waiting state and will not be scheduled. Note that the time spent in the waiting state is also counted in metrics such as TTFT and TPOT. Therefore, when testing performance, it is generally recommended that `--max-num-seqs` * `--data-parallel-size` >= the actual total concurrency.
    - `--max-num-batched-tokens` represents the maximum number of tokens that the model can process in a single step. Currently, vLLM V1 scheduling enables ChunkPrefill/SplitFuse by default, which means:
        - (1) If the input length of a request is greater than `--max-num-batched-tokens`, it will be divided into multiple rounds of computation according to `--max-num-batched-tokens`.
        - (2) Decode requests are prioritized for scheduling, and prefill requests are scheduled only if there is available capacity.
        - Generally, if `--max-num-batched-tokens` is set to a larger value, the overall latency will be lower, but the pressure on HBM memory (activation value usage) will be greater.
    - `--gpu-memory-utilization` represents the proportion of HBM that vLLM will use for actual inference. Its essential function is to calculate the available KV cache size. During the warm-up phase (referred to as profile run in vLLM), vLLM records the peak HBM memory usage during an inference process with an input size of `--max-num-batched-tokens`. The available kv cache size is then calculated as: `--gpu-memory-utilization` * HBM size - peak HBM memory usage. Therefore, the larger the value of `--gpu-memory-utilization`, the more kv cache can be used. However, since the HBM memory usage during the warm-up phase may differ from that during actual inference (e.g., due to uneven EP load), setting `--gpu-memory-utilization` too high may lead to OOM (Out of Memory) issues during actual inference. The default value is `0.9`.
    - The ModelSlim quantization of the weight is detected automatically from the checkpoint; explicitly passing `--quantization ascend` is not required.
    - `--kv-cache-dtype mxfp8` enables the C8 (MXFP8 KV cache) and is required by the `Qwen3.8-27B-w8a8c8-mxfp8` weights. It stores the KV cache of the full-attention layers as FP8 (E4M3) with E8M0 scales, and runs the full-attention layers on the dedicated QFA (quant Flash Attention) kernel. The W8A8C8 weights bring performance gains in long-sequence scenarios. With this option, `--block-size` must be a multiple of `512` (it defaults to `512` if unset).
    - For short-sequence scenarios (e.g., 16k input length), the W8A8 weights (e.g., `Qwen3.8-27B-w8a8-mxfp8-mtp`) are recommended instead. When serving a W8A8 weight, remove `--kv-cache-dtype mxfp8` from the startup command. Note that the MXFP8 KV cache (`--kv-cache-dtype mxfp8`) is only supported on 950PR&950DT Products; on Atlas 800I A3 / Atlas 800I A2, use the INT8 KV cache (`--kv-cache-dtype int8`) with the `Qwen3.8-27B-w8a8c8` weight instead.
    - Prefix caching is enabled by default; disable it with `--no-enable-prefix-caching`. For workloads with long shared prefixes, finer-grained hybrid prefix matching can be enabled with `--prefix-match-unit 16`. The match unit must divide every KV cache group's block size. A smaller unit can reuse more of a partial physical page, at the cost of additional hash metadata, copy-on-write operations, and an extra prefill split at the final matching boundary.
    - `--enable-auto-tool-choice` allows the model to select a tool, `--tool-call-parser qwen3_coder` parses tool calls, and `--reasoning-parser qwen3` separates reasoning from the final answer.
    - `--speculative-config` enables the MTP head shipped with `Qwen3.8-27B` via the `mtp` method; earlier releases spelled this method `qwen3_5_mtp`.
    - `--compilation-config` contains configurations related to the aclgraph graph mode. The most significant configurations are `"cudagraph_mode"` and `"cudagraph_capture_sizes"`, which have the following meanings:
        - `"cudagraph_mode"`: represents the specific graph mode. Currently, `"PIECEWISE"` and `"FULL_DECODE_ONLY"` are supported. The graph mode is mainly used to reduce the cost of operator dispatch. Currently, `"FULL_DECODE_ONLY"` is recommended.
        - `"cudagraph_capture_sizes"`: specifies the batch size tiers at which graphs are captured. The default value is `[1, 2, 4, 8, 16, 24, 32, 40,..., --max-num-seqs]`. In the graph mode, the batch size of each captured graph is fixed, and an actual batch size between two adjacent capture sizes is automatically padded up to the next capture size. Currently, the default setting is recommended. Only in some scenarios is it necessary to set this separately to achieve optimal performance.
    - `--mm-processor-cache-gb` sets the size (in GiB) of the multimodal processor cache, which is used to avoid re-processing past multimodal inputs. The cache is duplicated in each API server process and engine core process, so the total host memory usage is the cache size multiplied by the number of these processes. A value of `0` disables this cache completely.
    - `--mm-encoder-tp-mode` indicates how to optimize multimodal encoder inference using tensor parallelism (TP). `data` splits the batched encoder input data across TP ranks while each rank hosts the full encoder weights, and is recommended when multimodal inputs are used. The default mode `weights` splits the encoder weights across TP ranks instead.
    - `--mm-processor-cache-type` sets the cache type used by the multimodal preprocessor and mapper. `shm` uses a shared-memory FIFO cache, while the default `lru` uses a mirrored LRU cache.
    - `--additional-config` contains Ascend-specific optimization options:
        - `"enable_cpu_binding": true` enables Ascend-native CPU binding, which pins the worker process, key runtime threads, memory pages, and NPU IRQs to CPU ranges close to the driven NPU, reducing cross-NUMA traffic and thread preemption and improving latency stability. It is enabled by default starting from vllm-ascend v0.18.0rc1.
        - `"enable_flashcomm1": true` enables the FlashComm communication optimization, which splits the tensor-parallel AllReduce into Reduce-Scatter and All-Gather to reduce communication overhead and improve prefill throughput.

=== "950PR Products"

    The following example is for 950PR Products. It uses the same W8A8C8 MXFP8 configuration (`Qwen3.8-27B-w8a8c8-mxfp8` with `--kv-cache-dtype mxfp8`) as the 950DT example, on a single NPU.

    ```bash
    #!/bin/sh
    # MODEL_PATH can be a ModelScope model id (e.g., Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8) or a local directory path
    export MODEL_PATH=Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8
    export VLLM_USE_MODELSCOPE=True
    export HCCL_BUFFSIZE=512
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    sysctl -w vm.swappiness=0 || true
    sysctl -w kernel.numa_balancing=0 || true
    sysctl -w kernel.sched_migration_cost_ns=50000 || true  # no-op on EEVDF (Linux 6.6+), which removed this parameter

    vllm serve $MODEL_PATH \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder \
        --host 0.0.0.0 \
        --port 8000 \
        --data-parallel-size 1 \
        --tensor-parallel-size 1 \
        --kv-cache-dtype mxfp8 \
        --served-model-name qwen3.8 \
        --max-num-seqs 32 \
        --max-model-len 262144 \
        --max-num-batched-tokens 16384 \
        --trust-remote-code \
        --mm-processor-cache-gb 0 \
        --mm-encoder-tp-mode data \
        --mm-processor-cache-type shm \
        --gpu-memory-utilization 0.9 \
        --reasoning-parser qwen3 \
        --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
        --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
        --additional-config '{"enable_cpu_binding": true, "enable_flashcomm1": true}'
    ```

    Key Parameter Descriptions:

    - `--data-parallel-size 1` and `--tensor-parallel-size 1` are common settings for data parallelism (DP) and tensor parallelism (TP) sizes.
    - `--max-model-len` represents the context length, which is the maximum value of the input plus output for a single request.
    - `--max-num-seqs` indicates the maximum number of requests that each DP group is allowed to process. If the number of requests sent to the service exceeds this limit, the excess requests will remain in a waiting state and will not be scheduled. Note that the time spent in the waiting state is also counted in metrics such as TTFT and TPOT. Therefore, when testing performance, it is generally recommended that `--max-num-seqs` * `--data-parallel-size` >= the actual total concurrency.
    - `--max-num-batched-tokens` represents the maximum number of tokens that the model can process in a single step. Currently, vLLM v1 scheduling enables ChunkPrefill/SplitFuse by default, which means:
        - (1) If the input length of a request is greater than `--max-num-batched-tokens`, it will be divided into multiple rounds of computation according to `--max-num-batched-tokens`.
        - (2) Decode requests are prioritized for scheduling, and prefill requests are scheduled only if there is available capacity.
        - Generally, if `--max-num-batched-tokens` is set to a larger value, the overall latency will be lower, but the pressure on HBM memory (activation value usage) will be greater.
    - `--gpu-memory-utilization` represents the proportion of HBM that vLLM will use for actual inference. Its essential function is to calculate the available KV cache size. During the warm-up phase (referred to as profile run in vLLM), vLLM records the peak HBM memory usage during an inference process with an input size of `--max-num-batched-tokens`. The available kv cache size is then calculated as: `--gpu-memory-utilization` * HBM size - peak HBM memory usage. Therefore, the larger the value of `--gpu-memory-utilization`, the more kv cache can be used. However, since the HBM memory usage during the warm-up phase may differ from that during actual inference (e.g., due to uneven EP load), setting `--gpu-memory-utilization` too high may lead to OOM (Out of Memory) issues during actual inference. The default value is `0.9`.
    - The ModelSlim quantization of the weight is detected automatically from the checkpoint; explicitly passing `--quantization ascend` is not required.
    - `--kv-cache-dtype mxfp8` enables the C8 (MXFP8 KV cache) and is required by the `Qwen3.8-27B-w8a8c8-mxfp8` weights. It stores the KV cache of the full-attention layers as FP8 (E4M3) with E8M0 scales, and runs the full-attention layers on the dedicated QFA (quant flash attention) kernel. The W8A8C8 weights bring performance gains in long-sequence scenarios. With this option, `--block-size` must be a multiple of `512` (it defaults to `512` if unset).
    - For short-sequence scenarios (e.g., 16k input length), the W8A8 weights (e.g., `Qwen3.8-27B-w8a8-mxfp8-mtp`) are recommended instead. When serving a W8A8 weight, remove `--kv-cache-dtype mxfp8` from the startup command. Note that the MXFP8 KV cache (`--kv-cache-dtype mxfp8`) is only supported on 950PR&950DT Products; on Atlas 800I A3 / Atlas 800I A2, use the INT8 KV cache (`--kv-cache-dtype int8`) with the `Qwen3.8-27B-w8a8c8` weight instead.
    - Prefix caching is enabled by default; disable it with `--no-enable-prefix-caching`. For workloads with long shared prefixes, finer-grained hybrid prefix matching can be enabled with `--prefix-match-unit 16`. The match unit must divide every KV cache group's block size. A smaller unit can reuse more of a partial physical page, at the cost of additional hash metadata, copy-on-write operations, and an extra prefill split at the final matching boundary.
    - `--enable-auto-tool-choice` and `--tool-call-parser qwen3_coder` enable automatic tool selection and parse Qwen tool calls into OpenAI-compatible `tool_calls` responses.
    - `--speculative-config` enables the MTP head shipped with `Qwen3.8-27B` via the `mtp` method; earlier releases spelled this method `qwen3_5_mtp`.
    - `--compilation-config` contains configurations related to the aclgraph graph mode. The most significant configurations are `"cudagraph_mode"` and `"cudagraph_capture_sizes"`, which have the following meanings:
        - `"cudagraph_mode"`: represents the specific graph mode. Currently, `"PIECEWISE"` and `"FULL_DECODE_ONLY"` are supported. The graph mode is mainly used to reduce the cost of operator dispatch. Currently, `"FULL_DECODE_ONLY"` is recommended.
        - `"cudagraph_capture_sizes"`: specifies the batch size tiers at which graphs are captured. The default value is `[1, 2, 4, 8, 16, 24, 32, 40,..., --max-num-seqs]`. In the graph mode, the batch size of each captured graph is fixed, and an actual batch size between two adjacent capture sizes is automatically padded up to the next capture size. Currently, the default setting is recommended. Only in some scenarios is it necessary to set this separately to achieve optimal performance.
    - `--mm-processor-cache-gb` sets the size (in GiB) of the multimodal processor cache, which is used to avoid re-processing past multimodal inputs. The cache is duplicated in each API server process and engine core process, so the total host memory usage is the cache size multiplied by the number of these processes. A value of `0` disables this cache completely.
    - `--mm-encoder-tp-mode` indicates how to optimize multimodal encoder inference using tensor parallelism (TP). `data` splits the batched encoder input data across TP ranks while each rank hosts the full encoder weights, and is recommended when multimodal inputs are used. The default mode `weights` splits the encoder weights across TP ranks instead.
    - `--mm-processor-cache-type` sets the cache type used by the multimodal preprocessor and mapper. `shm` uses a shared-memory FIFO cache, while the default `lru` uses a mirrored LRU cache.
    - `--additional-config` contains Ascend-specific optimization options:
        - `"enable_cpu_binding": true` enables Ascend-native CPU binding, which pins the worker process, key runtime threads, memory pages, and NPU IRQs to CPU ranges close to the driven NPU, reducing cross-NUMA traffic and thread preemption and improving latency stability. It is enabled by default starting from vllm-ascend v0.18.0rc1.
        - `"enable_flashcomm1": true` enables the FlashComm communication optimization, which splits the tensor-parallel AllReduce into Reduce-Scatter and All-Gather to reduce communication overhead and improve prefill throughput.

=== "Atlas 800I A3"

    The following example is for Atlas 800I A3.

    ```bash
    #!/bin/sh
    # MODEL_PATH can be a ModelScope model id (e.g., Eco-Tech/Qwen3.8-27B-w8a8c8) or a local directory path
    export MODEL_PATH=Eco-Tech/Qwen3.8-27B-w8a8c8
    export VLLM_USE_MODELSCOPE=True
    export HCCL_BUFFSIZE=512
    export HCCL_OP_EXPANSION_MODE="AIV"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    sysctl -w vm.swappiness=0 || true
    sysctl -w kernel.numa_balancing=0 || true
    sysctl -w kernel.sched_migration_cost_ns=50000 || true  # no-op on EEVDF (Linux 6.6+), which removed this parameter

    vllm serve $MODEL_PATH \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder \
        --host 0.0.0.0 \
        --port 8000 \
        --data-parallel-size 1 \
        --tensor-parallel-size 2 \
        --kv-cache-dtype int8 \
        --served-model-name qwen3.8 \
        --max-num-seqs 32 \
        --max-model-len 262144 \
        --max-num-batched-tokens 16384 \
        --trust-remote-code \
        --dtype bfloat16 \
        --reasoning-parser qwen3 \
        --mm-processor-cache-gb 0 \
        --mm-encoder-tp-mode data \
        --mm-processor-cache-type shm \
        --gpu-memory-utilization 0.9 \
        --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
        --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
        --additional-config '{"enable_cpu_binding":true}'
    ```

    Key Parameter Descriptions:

    - `--data-parallel-size 1` and `--tensor-parallel-size 2` are common settings for data parallelism (DP) and tensor parallelism (TP) sizes.
    - `--max-model-len` represents the context length, which is the maximum value of the input plus output for a single request.
    - `--max-num-seqs` indicates the maximum number of requests that each DP group is allowed to process. If the number of requests sent to the service exceeds this limit, the excess requests will remain in a waiting state and will not be scheduled. Note that the time spent in the waiting state is also counted in metrics such as TTFT and TPOT. Therefore, when testing performance, it is generally recommended that `--max-num-seqs` * `--data-parallel-size` >= the actual total concurrency.
    - `--max-num-batched-tokens` represents the maximum number of tokens that the model can process in a single step. Currently, vLLM v1 scheduling enables ChunkPrefill/SplitFuse by default, which means:
        - (1) If the input length of a request is greater than `--max-num-batched-tokens`, it will be divided into multiple rounds of computation according to `--max-num-batched-tokens`.
        - (2) Decode requests are prioritized for scheduling, and prefill requests are scheduled only if there is available capacity.
        - Generally, if `--max-num-batched-tokens` is set to a larger value, the overall latency will be lower, but the pressure on HBM memory (activation value usage) will be greater.
    - `--gpu-memory-utilization` represents the proportion of HBM that vLLM will use for actual inference. Its essential function is to calculate the available KV cache size. During the warm-up phase (referred to as profile run in vLLM), vLLM records the peak HBM memory usage during an inference process with an input size of `--max-num-batched-tokens`. The available kv cache size is then calculated as: `--gpu-memory-utilization` * HBM size - peak HBM memory usage. Therefore, the larger the value of `--gpu-memory-utilization`, the more kv cache can be used. However, since the HBM memory usage during the warm-up phase may differ from that during actual inference (e.g., due to uneven EP load), setting `--gpu-memory-utilization` too high may lead to OOM (Out of Memory) issues during actual inference. The default value is `0.9`.
    - The ModelSlim quantization of the weight is detected automatically from the checkpoint; explicitly passing `--quantization ascend` is not required.
    - Prefix caching is enabled by default; disable it with `--no-enable-prefix-caching`. For workloads with long shared prefixes, finer-grained hybrid prefix matching can be enabled with `--prefix-match-unit 16`. The match unit must divide every KV cache group's block size. A smaller unit can reuse more of a partial physical page, at the cost of additional hash metadata, copy-on-write operations, and an extra prefill split at the final matching boundary.
    - `--speculative-config` enables the MTP head shipped with `Qwen3.8-27B` via the `mtp` method; earlier releases spelled this method `qwen3_5_mtp`.
    - `--compilation-config` contains configurations related to the aclgraph graph mode. The most significant configurations are `"cudagraph_mode"` and `"cudagraph_capture_sizes"`, which have the following meanings:
        - `"cudagraph_mode"`: represents the specific graph mode. Currently, `"PIECEWISE"` and `"FULL_DECODE_ONLY"` are supported. The graph mode is mainly used to reduce the cost of operator dispatch. Currently, `"FULL_DECODE_ONLY"` is recommended.
        - `"cudagraph_capture_sizes"`: specifies the batch size tiers at which graphs are captured. The default value is `[1, 2, 4, 8, 16, 24, 32, 40,..., --max-num-seqs]`. In the graph mode, the batch size of each captured graph is fixed, and an actual batch size between two adjacent capture sizes is automatically padded up to the next capture size. Currently, the default setting is recommended. Only in some scenarios is it necessary to set this separately to achieve optimal performance.
    - `--dtype bfloat16` sets the data type for model weights and activations. `bfloat16` is used on Atlas 800I A3; `float16` is required on Atlas 300I Duo instead.
    - `--reasoning-parser qwen3` enables the reasoning output parser for the OpenAI-compatible API. It splits the model's thinking content from the final answer and returns it in the `reasoning_content` field of `chat.completions` responses.
    - `--enable-auto-tool-choice` and `--tool-call-parser qwen3_coder` enable automatic tool selection and parse Qwen tool calls into OpenAI-compatible `tool_calls` responses.
    - `--mm-processor-cache-gb` sets the size (in GiB) of the multimodal processor cache, which is used to avoid re-processing past multimodal inputs. The cache is duplicated in each API server process and engine core process, so the total host memory usage is the cache size multiplied by the number of these processes. A value of `0` disables this cache completely.
    - `--mm-encoder-tp-mode` indicates how to optimize multimodal encoder inference using tensor parallelism (TP). `data` splits the batched encoder input data across TP ranks while each rank hosts the full encoder weights, and is recommended when multimodal inputs are used. The default mode `weights` splits the encoder weights across TP ranks instead.
    - `--mm-processor-cache-type` sets the cache type used by the multimodal preprocessor and mapper. `shm` uses a shared-memory FIFO cache, while the default `lru` uses a mirrored LRU cache.
    - `--additional-config` contains Ascend-specific optimization options:
        - `"enable_cpu_binding": true` enables Ascend-native CPU binding, which pins the worker process, key runtime threads, memory pages, and NPU IRQs to CPU ranges close to the driven NPU, reducing cross-NUMA traffic and thread preemption and improving latency stability. It is enabled by default starting from vllm-ascend v0.18.0rc1.
    - `HCCL_OP_EXPANSION_MODE="AIV"` accelerates decode-side small-message collectives; unset it for long-input prefill-heavy workloads, where AIV slows down prefill.
    - `--kv-cache-dtype int8` enables the C8 INT8 KV cache on Atlas 800I A3 / Atlas 800I A2. It stores the full-attention layers' KV cache as INT8 instead of BF16, roughly doubling the full-attention KV payload capacity and halving the KV bytes read per attention step in those layers. The hybrid model's recurrent-state cache and page padding are unchanged, so the effect on total usable KV capacity and measured bandwidth depends on the workload. This option requires the `Qwen3.8-27B-w8a8c8` weight. Using it with a weight that does not declare the `QK_INT8_DYNAMIC_V_INT8` quant type raises a `ValueError` at startup naming the expected values. The benefit grows with context length, prefix reuse, and decode concurrency; for short-sequence workloads the difference is marginal, and the plain `Qwen3.8-27B-w8a8` weight remains the simpler choice. After startup, verify the C8 path is active by checking the log for `A3 QFA INT8 KV cache attention enabled`.

=== "Atlas 800I A2"

    The following example is for Atlas 800I A2. On the 8-NPU (64GB) A2 node, TP2 is used; the parameter values match the validated A2 deployment. This example targets 64GB HBM per NPU; for 32GB HBM devices, see the Atlas 800I A2 note in Section 3.1.

    ```bash
    #!/bin/sh
    # MODEL_PATH can be a ModelScope model id (e.g., Eco-Tech/Qwen3.8-27B-w8a8c8) or a local directory path
    export MODEL_PATH=Eco-Tech/Qwen3.8-27B-w8a8c8
    export VLLM_USE_MODELSCOPE=True
    export TASK_QUEUE_ENABLE=1
    export HCCL_BUFFSIZE=512
    export HCCL_OP_EXPANSION_MODE="AIV"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    sysctl -w vm.swappiness=0 || true
    sysctl -w kernel.numa_balancing=0 || true
    sysctl -w kernel.sched_migration_cost_ns=50000 || true  # no-op on EEVDF (Linux 6.6+), which removed this parameter

    vllm serve $MODEL_PATH \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder \
        --host 0.0.0.0 \
        --port 8000 \
        --data-parallel-size 1 \
        --tensor-parallel-size 2 \
        --kv-cache-dtype int8 \
        --quantization ascend \
        --served-model-name qwen3.8 \
        --max-num-seqs 32 \
        --max-model-len 262144 \
        --max-num-batched-tokens 16384 \
        --trust-remote-code \
        --allowed-local-media-path / \
        --dtype bfloat16 \
        --reasoning-parser qwen3 \
        --mm-processor-cache-gb 0 \
        --mm-encoder-tp-mode data \
        --mm-processor-cache-type shm \
        --enable-prefix-caching \
        --gpu-memory-utilization 0.9 \
        --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}' \
        --compilation-config '{"cudagraph_capture_sizes":[4,8,16,32,64,128],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --additional-config '{"enable_cpu_binding":true,"weight_nz_mode":2}'
    ```

    Key Parameter Descriptions:

    - `--data-parallel-size 1` and `--tensor-parallel-size 2` are common settings for data parallelism (DP) and tensor parallelism (TP) sizes. On the 8-NPU A2 node, a TP2 group leaves the remaining 6 NPUs free for more TP2/DP groups or the PD deployment in [Section 5.2](#52-prefill-decode-disaggregation).
    - `--max-model-len` represents the context length, which is the maximum value of the input plus output for a single request. `Qwen3.8-27B` supports up to 262144 tokens.
    - `--max-num-seqs` indicates the maximum number of requests that each DP group is allowed to process. If the number of requests sent to the service exceeds this limit, the excess requests will remain in a waiting state and will not be scheduled.
    - `--max-num-batched-tokens` represents the maximum number of tokens that the model can process in a single step. It is set to `16384`, same as the other platform examples.
    - `--gpu-memory-utilization` represents the proportion of HBM that vLLM will use for actual inference. Its essential function is to calculate the available kv_cache size. The default value is `0.9`.
    - `--quantization ascend` indicates that quantization is used. To disable quantization, remove this option.
    - `--enable-prefix-caching` enables prefix caching, which is the default behavior. To disable it, use `--no-enable-prefix-caching`.
    - `--enable-auto-tool-choice` and `--tool-call-parser qwen3_coder` enable automatic tool selection and parse Qwen tool calls into OpenAI-compatible `tool_calls` responses.
    - `--speculative-config` uses `qwen3_5_mtp` for `Qwen3.8-27B` because it shares the same MTP head design as `Qwen3.5-27B`. On A2 the validated deployment uses `num_speculative_tokens: 3`.
    - `--compilation-config` contains configurations related to the aclgraph graph mode. `cudagraph_mode` is set to `FULL_DECODE_ONLY`, which is recommended. On A2 the validated deployment sets `cudagraph_capture_sizes` to `[4,8,16,32,64,128]`: with `num_speculative_tokens = 3`, each capture size is a multiple of `num_speculative_tokens + 1 = 4`, so the actual decode batch size hits a captured graph.
    - `--additional-config` contains Ascend-specific optimization options:
        - `"enable_cpu_binding": true` enables Ascend-native CPU binding, which pins the worker process, key runtime threads, memory pages, and NPU IRQs to CPU ranges close to the driven NPU, reducing cross-NUMA traffic and thread preemption and improving latency stability. It is enabled by default starting from vllm-ascend v0.18.0rc1.
        - `"weight_nz_mode": 2` pre-converts supported GEMM weights to the NZ layout at load time, which reduces the online layout-conversion overhead of the Ascend GEMM kernels on A2.
    - `HCCL_OP_EXPANSION_MODE="AIV"` accelerates decode-side small-message collectives; unset it for long-input prefill-heavy workloads, where AIV slows down prefill.

=== "Atlas 300I Duo"

    Currently only the **TP** scenario is supported. Choose **TP=2** or **TP=4** according to the available devices. Replace `MODEL_PATH` with a ModelScope model id or a local directory path.

    === "Qwen3.8-27B-w8a8-310p"

        Startup Command:

        ```bash
        #!/bin/sh
        # MODEL_PATH can be a ModelScope model id (e.g., Eco-Tech/Qwen3.8-27B-w8a8-310p) or a local directory path
        export MODEL_PATH=Eco-Tech/Qwen3.8-27B-w8a8-310p
        export VLLM_USE_MODELSCOPE=True

        vllm serve $MODEL_PATH \
            --enable-auto-tool-choice \
            --tool-call-parser qwen3_coder \
            --host 0.0.0.0 \
            --port 8000 \
            --tensor-parallel-size 4 \
            --served-model-name qwen3.8 \
            --max-num-seqs 128 \
            --max-model-len 16384 \
            --trust-remote-code \
            --gpu-memory-utilization 0.90 \
            --mamba-ssm-cache-dtype float16 \
            --dtype float16 \
            --reasoning-parser qwen3 \
            --speculative-config '{"method": "mtp","num_speculative_tokens":1}' \
            --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [2,16]}' \
            --additional-config '{"ascend_compilation_config": {"enable_npugraph_ex": false}}'
        ```

    Key Parameter Descriptions:

    - `--tensor-parallel-size` sets the tensor parallel size. Choose **TP=2** or **TP=4** according to the available devices.
    - `--max-model-len` represents the context length, which is the maximum value of the input plus output for a single request. Configure it based on the actual workload and available memory; `Qwen3.8-27B` supports up to 262144 tokens.
    - `--max-num-seqs` indicates the maximum number of concurrent requests.
    - `--gpu-memory-utilization` represents the proportion of HBM that vLLM will use for actual inference. Configure this value according to the actual device memory; setting it too high may cause OOM. The default value is `0.9`.
    - `--mamba-ssm-cache-dtype` sets the data type of the Mamba SSM cache. On Atlas 300I Duo, only `float16` is supported.
    - `--dtype float16` must be set on Atlas 300I Duo. These devices only support the FP16 data type.
    - `--enable-auto-tool-choice` and `--tool-call-parser qwen3_coder` enable automatic tool selection and parse Qwen tool calls into OpenAI-compatible `tool_calls` responses.
    - `--speculative-config` enables the MTP head shipped with `Qwen3.8-27B` via the `mtp` method; earlier releases spelled this method `qwen3_5_mtp`. On Atlas 300I Duo, it is recommended to set `num_speculative_tokens` to `1`.
    - `--compilation-config` contains configurations related to the aclgraph graph mode. The most significant configurations are `"cudagraph_mode"` and `"cudagraph_capture_sizes"`, which have the following meanings:
        - `"cudagraph_mode"`: represents the specific graph mode. Currently, `"PIECEWISE"` and `"FULL_DECODE_ONLY"` are supported. The graph mode is mainly used to reduce the cost of operator dispatch. Currently, `"FULL_DECODE_ONLY"` is recommended.
        - `"cudagraph_capture_sizes"`: specifies the batch size tiers at which graphs are captured. When tensor parallelism (TP) is enabled, hardware event-id constraints allow at most two capture sizes (for example, `[1, 8]`).
        With MTP enabled, calculate each capture size as `n * (num_speculative_tokens + 1)`, where `n` is a capture size for the deployment without MTP. For example, when `num_speculative_tokens` is `1`, the non-MTP sizes `[1,2,4,8]` become `[2,4,8,16]`.
    - `--additional-config` with `"ascend_compilation_config": {"enable_npugraph_ex": false}` is required on Atlas 300I Duo because `enable_npugraph_ex` is not supported on this platform.

Wait until the engine finishes loading weights and graph capture. A successful startup includes output similar to the following:

```output
INFO:     Started server process
INFO:     Waiting for application startup.
INFO:     Application startup complete.
```

### 5.2 Prefill-Decode Disaggregation {: #52-prefill-decode-disaggregation }

PD disaggregation separates Prefill and Decode into different service groups. Prefill groups process large prompt chunks with a large `--max-num-batched-tokens` in eager mode; Decode groups serve token generation with a small `--max-num-batched-tokens`, `FULL_DECODE_ONLY` aclgraph, and the recompute scheduler. A Pull proxy forwards each request to Prefill first and then to Decode, and Decode pulls the KV cache from Prefill through Mooncake.

The launch scripts below tune kernel parameters with `sysctl`. This requires `root` **and** write permission on `/proc/sys` — inside a container, being `root` (`id -u` returning `0`) is not sufficient by default: a non-privileged container mounts `/proc/sys` read-only. Use a privileged container (`--privileged`), or configure these kernel parameters on the host beforehand. Verify with a dry-run write before starting:

```shell
id -u          # must print 0 for root
sysctl -w vm.swappiness=0 && echo OK   # dry-run the write permission; "OK" means /proc/sys is writable
```

The scripts run under `set -euo pipefail`; a `sysctl` call that fails (for example `kernel.sched_migration_cost_ns`, which the EEVDF scheduler removed in Linux 6.6+) aborts the launch, so the scripts guard each tuning call with `|| true`.

We recommend using Mooncake for deployment. Refer to [Mooncake](../features/pd_disaggregation_mooncake_multi_node.md) for the general PD disaggregation workflow. The A3 and 950PR&950DT examples use `MooncakeConnectorV2`; the A2 example uses `MooncakeConnectorV1` (verified on hardware). Both are listed in [Section 5.3](#53-request-forwarding).

Each hardware profile has its own tab below.

=== "950PR&950DT Products"

    This example deploys **4P1D on one 950-series host** with the `Qwen3.8-27B-w8a8c8-mxfp8` checkpoint and C8 (`--kv-cache-dtype mxfp8`). Each group is single-NPU TP1, following the DP-first principle for this model size. P1-P4 use the same script with different `ASCEND_RT_VISIBLE_DEVICES` `(0/1/2/3)`, HTTP port (9090/9092/9094/9096), Mooncake `kv_port` (58010/58020/58030/58040), and `engine_id` `3/4/5/6`. The values below are for P1.

    | Service group | NPUs | TP | DP | HTTP port | Mooncake KV port | `engine_id` |
    | ------------- | ---- | -- | -- | --------- | ---------------- | ----------- |
    | Prefill P1-P4 | 0-3 | 1 | 1 | 9090/9092/9094/9096 | 58010/58020/58030/58040 | `3/4/5/6` |
    | Decode D | 4 | 1 | 1 | 10000 | 58080 | 2 |

    Before starting:

    - Each Prefill script hardcodes its own `ASCEND_RT_VISIBLE_DEVICES` (P1=`0`, P2=`1`, P3=`2`, P4=`3`); edit the export line in each copy before running.

    **Key Parameter Descriptions:**

    - `--async-scheduling` enables asynchronous scheduling to overlap CPU scheduling work with model execution.
    - `--distributed-executor-backend mp` uses multiprocessing on each node for the local workers.
    - `--no-disable-hybrid-kv-cache-manager` keeps the hybrid KV cache manager enabled, which manages the Gated DeltaNet recurrent state and the full-attention KV cache in one place for this hybrid-attention model.
    - `ASCEND_LOCAL_COMM_RES` selects the local communication resource layout of the 950-series fabric; both roles pin version `1.3` in the validated image — keep the version exactly as shown when changing images.
    - Both the Prefill and Decode services set `--enable-auto-tool-choice` and `--tool-call-parser qwen3_coder` so tool-call requests work through the proxy; keep these options identical on both roles.
    - `HCCL_OP_EXPANSION_MODE="AI_CPU"` routes small HCCL collectives to the AI CPU cores; the A2/A3 examples in section 5.1 use AIV for the same purpose instead.

    **Prefill:**

    ```shell
    #!/usr/bin/env bash
    set -euo pipefail

    unset ftp_proxy
    unset https_proxy
    unset http_proxy

    MODEL_PATH="<LOCAL_W8A8C8_MODEL_PATH>"   # e.g. Qwen3.8-27B-w8a8c8-mxfp8

    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export ASCEND_RT_VISIBLE_DEVICES=0
    export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
    export OMP_NUM_THREADS=1
    sysctl -w vm.swappiness=0 || true
    sysctl -w kernel.numa_balancing=0 || true
    sysctl -w kernel.sched_migration_cost_ns=50000 || true  # no-op on EEVDF (Linux 6.6+), which removed this parameter
    export TASK_QUEUE_ENABLE=1

    # Single-host deployment; use the host service IP for multi-host deployment
    export HCCL_IF_IP="127.0.0.1"
    export HCCL_OP_EXPANSION_MODE="AI_CPU"
    export HCCL_BUFFSIZE=1024
    export ASCEND_BUFFER_POOL="0:0"
    # e.g. enp48s3u1u1; find the active NIC with "ip a" (do not use "lo",
    # or Mooncake transfer setup fails)
    export NETWORK_CARD_NAME="<SERVICE_NETWORK_INTERFACE>"
    export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"

    vllm serve "${MODEL_PATH}" \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder \
        --served-model-name "qwen3.8" \
        --host 0.0.0.0 \
        --port 9090 \
        --data-parallel-size 1 \
        --tensor-parallel-size 1 \
        --kv-cache-dtype mxfp8 \
        --max-model-len 262144 \
        --max-num-batched-tokens 16384 \
        --max-num-seqs 32 \
        --gpu-memory-utilization 0.90 \
        --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
        --trust-remote-code \
        --async-scheduling \
        --enforce-eager \
        --mm-processor-cache-gb 3 \
        --mm-encoder-tp-mode data \
        --mm-processor-cache-type shm \
        --additional-config '{"enable_cpu_binding": true, "enable_flashcomm1": true}' \
        --distributed-executor-backend mp \
        --no-disable-hybrid-kv-cache-manager \
        --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_buffer_device": "npu",
            "kv_role": "kv_producer",
            "kv_port": "58010",
            "engine_id": "3",
            "kv_connector_extra_config": {
                "prefill": {"dp_size": 1, "tp_size": 1},
                "decode":  {"dp_size": 1, "tp_size": 1}
            }
        }'
    ```

    **Decode:**

    ```shell
    #!/usr/bin/env bash
    set -euo pipefail

    unset ftp_proxy
    unset https_proxy
    unset http_proxy

    MODEL_PATH="<LOCAL_W8A8C8_MODEL_PATH>"

    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export ASCEND_RT_VISIBLE_DEVICES=4
    export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
    export OMP_NUM_THREADS=1
    sysctl -w vm.swappiness=0 || true
    sysctl -w kernel.numa_balancing=0 || true
    sysctl -w kernel.sched_migration_cost_ns=50000 || true  # no-op on EEVDF (Linux 6.6+), which removed this parameter
    export TASK_QUEUE_ENABLE=1

    export HCCL_IF_IP="127.0.0.1"
    export HCCL_OP_EXPANSION_MODE="AI_CPU"
    export HCCL_BUFFSIZE=1024
    export ASCEND_BUFFER_POOL="0:0"
    # e.g. enp48s3u1u1; find the active NIC with "ip a" (do not use "lo",
    # or Mooncake transfer setup fails)
    export NETWORK_CARD_NAME="<SERVICE_NETWORK_INTERFACE>"
    export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"

    vllm serve "${MODEL_PATH}" \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder \
        --served-model-name "qwen3.8" \
        --host 0.0.0.0 \
        --port 10000 \
        --data-parallel-size 1 \
        --tensor-parallel-size 1 \
        --kv-cache-dtype mxfp8 \
        --max-model-len 262144 \
        --max-num-batched-tokens 512 \
        --max-num-seqs 32 \
        --gpu-memory-utilization 0.90 \
        --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
        --trust-remote-code \
        --async-scheduling \
        --mm-processor-cache-gb 3 \
        --mm-encoder-tp-mode data \
        --mm-processor-cache-type shm \
        --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
        --additional-config '{"enable_cpu_binding": true, "scheduler_config": {"recompute_scheduler_enable": true}}' \
        --distributed-executor-backend mp \
        --no-disable-hybrid-kv-cache-manager \
        --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_buffer_device": "npu",
            "kv_role": "kv_consumer",
            "kv_port": "58080",
            "engine_id": "2",
            "kv_connector_extra_config": {
                "prefill": {"dp_size": 1, "tp_size": 1},
                "decode":  {"dp_size": 1, "tp_size": 1}
            }
        }'
    ```

    **Proxy:**

    After all services report ready, start the standard Pull proxy on the same host:

    ```shell
    unset ftp_proxy
    unset https_proxy
    unset http_proxy

    python load_balance_proxy_server_example.py \
        --port 8090 \
        --host 0.0.0.0 \
        --prefiller-hosts 127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1 \
        --prefiller-ports 9090 9092 9094 9096 \
        --decoder-hosts 127.0.0.1 \
        --decoder-ports 10000
    ```

    Alternatively, use the MindIE-Motor Coordinator as the inference proxy for PD disaggregation.

    ```shell
    unset ftp_proxy
    unset https_proxy
    unset http_proxy

    python3 -m coord \
        --host 0.0.0.0 \
        --port 8090 \
        --prefill "127.0.0.1:9090" \
        --prefill "127.0.0.1:9092" \
        --prefill "127.0.0.1:9094" \
        --prefill "127.0.0.1:9096" \
        --decode "127.0.0.1:10000"
    ```

    Send client requests to `http://<HOST_IP>:8090`.

    **Service Verification:**

    Check `/health` on all four Prefill ports and the Decode port:

    ```bash
    curl --fail http://127.0.0.1:9090/health
    curl --fail http://127.0.0.1:9092/health
    curl --fail http://127.0.0.1:9094/health
    curl --fail http://127.0.0.1:9096/health
    curl --fail http://127.0.0.1:10000/health
    ```

    After all services report ready, start the proxy (see **Proxy** above) and verify the complete PD path:

    ```bash
    curl --fail http://127.0.0.1:8090/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{"model": "qwen3.8", "messages": [{"role": "user", "content": "Who are you?"}], "max_tokens": 16}'
    ```

    **C8 requirements for PD:**

    - P and D must use the same checkpoint revision, tokenizer, quantization metadata, and `--kv-cache-dtype mxfp8`.
    - C8 (`--kv-cache-dtype mxfp8`) is supported on 950PR&950DT Products only. With it enabled, `--block-size` must be a multiple of 512 (it defaults to 512 if unset).
    - After the PD data path is up, check outputs for repeated punctuation or abnormal repetition, which indicate a KV-transfer or quantization mismatch.

=== "Atlas 800I A3"

    This example deploys **3P1D on one 16-NPU Atlas 800I A3 host** with the `Qwen3.8-27B-w8a8c8` checkpoint and C8 (`--kv-cache-dtype int8`), for the 64K-input / 1K-output workload with a 0% prefix-cache hit rate. Each service group uses TP2 on 2 NPUs. "3P1D" describes four service groups; it does not mean that P and D must occupy separate hosts.

    | Service group | Physical devices | TP | DP | HTTP port | Mooncake KV port | `engine_id` |
    |---------------|------------------|----|----|-----------|------------------|-------------|
    | Prefill P0    | 8,9              | 2  | 1  | 8081      | 58010            | 0           |
    | Prefill P1    | 10,11            | 2  | 1  | 8082      | 58020            | 1           |
    | Prefill P2    | 12,13            | 2  | 1  | 8083      | 58030            | 2           |
    | Decode D0     | 14,15            | 2  | 1  | 8088      | 58080            | 7           |

    Before starting:

    - Run P and D in separate terminals. P0, P1, and P2 use the same Prefill script with different `ASCEND_RT_VISIBLE_DEVICES`, HTTP port, Mooncake `kv_port`, and `engine_id` values.
    - Confirm the host-wide `sysctl` settings above once per host.

    **Prefill:**

    Create `run_p.sh` on the A3 host:

    ```shell
    #!/usr/bin/env bash
    set -euo pipefail

    unset ftp_proxy
    unset https_proxy
    unset http_proxy

    MODEL_PATH="<LOCAL_W8A8C8_MODEL_PATH>"   # e.g. Qwen3.8-27B-w8a8c8

    export ASCEND_RT_VISIBLE_DEVICES=8,9
    export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
    export OMP_NUM_THREADS=1
    sysctl -w vm.swappiness=0 || true
    sysctl -w kernel.numa_balancing=0 || true
    sysctl -w kernel.sched_migration_cost_ns=50000 || true  # no-op on EEVDF (Linux 6.6+), which removed this parameter
    export TASK_QUEUE_ENABLE=2

    # HCCL_OP_EXPANSION_MODE="AIV" is only used on the Decode side; unset any
    # value inherited from a previous Decode/co-located session in this terminal,
    # otherwise long-input Prefill slows down.
    unset HCCL_OP_EXPANSION_MODE

    # Single-host deployment; use the host service IP for multi-host deployment
    export HCCL_IF_IP="127.0.0.1"
    export HCCL_BUFFSIZE=1024
    export VLLM_KV_CACHE_LAYOUT=HND
    export ASCEND_BUFFER_POOL="0:0"
    # e.g. enp48s3u1u1; find the active NIC with "ip a" (do not use "lo",
    # or Mooncake transfer setup fails)
    export NETWORK_CARD_NAME="<SERVICE_NETWORK_INTERFACE>"
    export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"

    vllm serve "${MODEL_PATH}" \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder \
        --host 0.0.0.0 \
        --port 8081 \
        --data-parallel-size 1 \
        --tensor-parallel-size 2 \
        --kv-cache-dtype int8 \
        --served-model-name "qwen3.8" \
        --max-model-len 262144 \
        --max-num-batched-tokens 16384 \
        --max-num-seqs 32 \
        --gpu-memory-utilization 0.9 \
        --enforce-eager \
        --no-enable-prefix-caching \
        --trust-remote-code \
        --distributed-executor-backend mp \
        --no-disable-hybrid-kv-cache-manager \
        --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
        --additional-config '{"enable_cpu_binding": true, "enable_flashcomm1": true}' \
        --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_buffer_device": "npu",
            "kv_role": "kv_producer",
            "kv_port": "58010",
            "engine_id": "0",
            "kv_connector_extra_config": {
                "prefill": {"dp_size": 1, "tp_size": 2},
                "decode":  {"dp_size": 1, "tp_size": 2}
            }
        }'
    ```

    Run the script once per Prefill group in separate terminals:

    ```shell
    bash run_p.sh   # P0; repeat with P1/P2 values for the other two groups
    ```

    If a Prefill service does not become ready, confirm that its two devices are free, and that its HTTP port and Mooncake KV port are unused.

    **Decode:**

    Create `run_d.sh` on the same host. Use the same checkpoint, tokenizer, `--served-model-name`, and MTP configuration as Prefill.

    ```shell
    #!/usr/bin/env bash
    set -euo pipefail

    unset ftp_proxy
    unset https_proxy
    unset http_proxy

    MODEL_PATH="<LOCAL_W8A8C8_MODEL_PATH>"

    export ASCEND_RT_VISIBLE_DEVICES=14,15
    export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
    export OMP_NUM_THREADS=1
    sysctl -w vm.swappiness=0 || true
    sysctl -w kernel.numa_balancing=0 || true
    sysctl -w kernel.sched_migration_cost_ns=50000 || true  # no-op on EEVDF (Linux 6.6+), which removed this parameter
    export TASK_QUEUE_ENABLE=1

    export HCCL_IF_IP="127.0.0.1"
    export HCCL_OP_EXPANSION_MODE="AIV"
    export HCCL_BUFFSIZE=1024
    export VLLM_KV_CACHE_LAYOUT=HND
    export ASCEND_BUFFER_POOL="0:0"
    # e.g. enp48s3u1u1; find the active NIC with "ip a" (do not use "lo",
    # or Mooncake transfer setup fails)
    export NETWORK_CARD_NAME="<SERVICE_NETWORK_INTERFACE>"
    export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"

    vllm serve "${MODEL_PATH}" \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder \
        --host 0.0.0.0 \
        --port 8088 \
        --data-parallel-size 1 \
        --tensor-parallel-size 2 \
        --kv-cache-dtype int8 \
        --served-model-name "qwen3.8" \
        --max-model-len 262144 \
        --max-num-batched-tokens 512 \
        --max-num-seqs 32 \
        --gpu-memory-utilization 0.90 \
        --dtype bfloat16 \
        --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
        --no-enable-prefix-caching \
        --trust-remote-code \
        --distributed-executor-backend mp \
        --no-disable-hybrid-kv-cache-manager \
        --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
        --additional-config '{"enable_cpu_binding": true, "enable_flashcomm1": true, "scheduler_config": {"recompute_scheduler_enable": true}}' \
        --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_buffer_device": "npu",
            "kv_role": "kv_consumer",
            "kv_port": "58080",
            "engine_id": "7",
            "kv_connector_extra_config": {
                "prefill": {"dp_size": 1, "tp_size": 2},
                "decode":  {"dp_size": 1, "tp_size": 2}
            }
        }'
    ```

    ```shell
    bash run_d.sh
    ```

    **Proxy:**

    After all P and D services report ready, start the standard Pull proxy on the same host. Run the command from the directory containing `load_balance_proxy_server_example.py` (see [Section 5.3](#53-request-forwarding)):

    ```shell
    unset ftp_proxy
    unset https_proxy
    unset http_proxy

    python load_balance_proxy_server_example.py \
        --port 8199 \
        --host 0.0.0.0 \
        --prefiller-hosts 127.0.0.1 127.0.0.1 127.0.0.1 \
        --prefiller-ports 8081 8082 8083 \
        --decoder-hosts 127.0.0.1 \
        --decoder-ports 8088
    ```

    Alternatively, use the MindIE-Motor Coordinator as the inference proxy for PD disaggregation.

    ```shell
    unset ftp_proxy
    unset https_proxy
    unset http_proxy

    python3 -m coord \
        --host 0.0.0.0 \
        --port 8199 \
        --prefill "127.0.0.1:8081" \
        --prefill "127.0.0.1:8082" \
        --prefill "127.0.0.1:8083" \
        --decode "127.0.0.1:8088"
    ```

    Send client requests to `http://<HOST_IP>:8199`.

    **Service Verification:**

    Check `/health` on all three Prefill ports and the Decode port:

    ```bash
    curl --fail http://127.0.0.1:8081/health
    curl --fail http://127.0.0.1:8082/health
    curl --fail http://127.0.0.1:8083/health
    curl --fail http://127.0.0.1:8088/health
    ```

    After all services report ready, start the proxy (see **Proxy** above) and verify the complete PD path:

    ```bash
    curl --fail http://127.0.0.1:8199/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{"model": "qwen3.8", "messages": [{"role": "user", "content": "Who are you?"}], "max_tokens": 16}'
    ```

    **Key Parameter Descriptions:**

    The P:D group ratio and the parameter values in the two scripts should be adapted to the workload:

    - P and D must use the same `Qwen3.8-27B-w8a8c8` checkpoint revision, tokenizer, quantization metadata, and `--kv-cache-dtype int8`.
    - `VLLM_KV_CACHE_LAYOUT=HND` selects the HND KV layout required by the Mooncake KV transfer when the cache uses the C8 INT8 layout; set it on both roles.
    - `--distributed-executor-backend mp` runs the local workers as separate processes, and `--no-disable-hybrid-kv-cache-manager` keeps the hybrid KV cache manager enabled: it manages the Gated DeltaNet recurrent state and the full-attention KV cache in one place for this hybrid-attention model.
    - Both the Prefill and Decode services set `--enable-auto-tool-choice` and `--tool-call-parser qwen3_coder` so tool-call requests work through the proxy; keep these options identical on both roles.
    - The P:D group ratio follows the workload. Workloads dominated by long, uncached inputs (e.g., long-context summarization over unique documents) need more Prefill groups; workloads with a high prefix-cache hit rate spend most wall time in decode and shift capacity toward Decode (e.g., 1P2D).
    - On Prefill, `--max-num-batched-tokens` bounds the tokens prefilled per round; a longer prompt is split into multiple rounds. The example uses `16384`, unified with the other PD recipes in this tutorial. Scale it up within the HBM activation budget when a prompt should be prefilled in a single round; a cold request of the full length can transiently exceed the activation budget and cause OOM.
    - `--max-num-seqs` on Prefill bounds concurrent prefill batches per group. Keep it small for long-input workloads so each chunk gets the full HBM activation budget; larger values are reasonable for short inputs.
    - Qwen3.8-27B is a hybrid-attention model: only 16 of 64 layers use full attention, and the other 48 Gated DeltaNet layers carry a recurrent state. To enable prefix caching in PD mode, replace `--no-enable-prefix-caching` with `--enable-prefix-caching` on P and D, and keep the choice identical on both roles; the recurrent-state cache is aligned with the KV blocks automatically, no extra flag is needed.
    - The FLA Ascend C prefill kernel for the linear-attention layers is enabled automatically on hardware profiles that support it, so no extra configuration is needed for prefill throughput.
    - `HCCL_OP_EXPANSION_MODE="AIV"` is set only on Decode. Do not export it (directly or through a shared terminal) when launching Prefill; long-input prefill slows down with AIV.
    - Keep `--served-model-name`, the checkpoint, and the MTP `method`/`num_speculative_tokens` identical on P and D; change them only together.
    - On Decode, the `cudagraph_capture_sizes` are coupled to MTP: with `num_speculative_tokens = N`, each capture size must be a multiple of `N + 1`. The default capture sizes follow this rule automatically; only when overriding them explicitly, regenerate the list accordingly (e.g., `N = 4` → `5, 10, 15, ...`) — otherwise the actual decode batch size cannot hit a captured graph, aclgraph silently falls back to eager, and TPOT degrades.
    - `engine_id` must be unique across all services in the same PD cluster. Each service must also use its own HTTP port and Mooncake KV port.
    - If multiple PD deployments run on the same host, stagger their HTTP and Mooncake KV ports.

=== "Atlas 800I A2"

    This example deploys **1P1D on one 8-NPU Atlas 800I A2 host**, with each service group using TP2 on 2 NPUs. On A2 (8 x 64GB per node), TP2 is the recommended group size: TP1 does not provide enough HBM headroom for the 262144-token context, and TP4 would leave only 2 NPUs for the whole PD cluster.

    The launch flow follows the Atlas 800I A3 tab: the same `sysctl` prerequisites, the same Mooncake workflow, and the standard Pull proxy in [Section 5.3](#53-request-forwarding). The differences are listed below.

    | Service group | Physical devices | TP | DP | HTTP port | Mooncake KV port | `engine_id` |
    |---------------|-----------------|----|----|-----------|------------------|-------------|
    | Prefill P0    | 4,5             | 2  | 1  | 18081     | 58010            | 0           |
    | Decode D0     | 0,1             | 2  | 1  | 18088     | 58080            | 7           |

    Before starting:

    - Run P and D in separate terminals.

    **Prefill:**

    Create `run_p_a2.sh` on the A2 host:

    ```shell
    #!/usr/bin/env bash
    set -euo pipefail

    unset ftp_proxy
    unset https_proxy
    unset http_proxy

    MODEL_PATH="<LOCAL_W8A8C8_MODEL_PATH>"   # e.g. Qwen3.8-27B-w8a8c8

    unset HCCL_OP_EXPANSION_MODE
    export ASCEND_RT_VISIBLE_DEVICES=4,5
    export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
    export OMP_NUM_THREADS=1
    export HCCL_NPU_SOCKET_PORT_RANGE=61400-61499
    sysctl -w vm.swappiness=0 || true
    sysctl -w kernel.numa_balancing=0 || true
    sysctl -w kernel.sched_migration_cost_ns=50000 || true  # no-op on EEVDF (Linux 6.6+), which removed this parameter
    export TASK_QUEUE_ENABLE=2
    export HCCL_BUFFSIZE=1024
    export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
    export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}
    export ASCEND_BUFFER_POOL="0:0"

    vllm serve "${MODEL_PATH}" \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder \
        --served-model-name "qwen3.8" \
        --host 0.0.0.0 \
        --port 18081 \
        --kv-cache-dtype int8 \
        --data-parallel-size 1 \
        --tensor-parallel-size 2 \
        --max-model-len 262144 \
        --max-num-batched-tokens 16384 \
        --max-num-seqs 32 \
        --gpu-memory-utilization 0.90 \
        --enforce-eager \
        --enable-prefix-caching \
        --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":4}' \
        --trust-remote-code --async-scheduling \
        --allowed-local-media-path / \
        --quantization ascend \
        --mm-processor-cache-gb 0 --mm-encoder-tp-mode data --mm-processor-cache-type shm \
        --additional-config '{"enable_cpu_binding":true,"gdn_prefill_backend":"fla_npu"}' \
        --distributed-executor-backend mp \
        --no-disable-hybrid-kv-cache-manager \
        --kv-transfer-config '{
      "kv_connector": "MooncakeConnectorV1",
      "kv_buffer_device": "npu",
      "kv_role": "kv_producer",
      "kv_port": "58010",
      "engine_id": "0",
      "kv_connector_extra_config": {
        "prefill": {
          "tp_size": 2,
          "dp_size": 1
        },
        "decode": {
          "dp_size": 1,
          "tp_size": 2
        }
      }
    }'
    ```

    ```shell
    bash run_p_a2.sh
    ```

    **Decode:**

    Create `run_d_a2.sh` on the same host. Use the same checkpoint, tokenizer, `--served-model-name`, and MTP configuration as Prefill.

    ```shell
    #!/usr/bin/env bash
    set -euo pipefail

    unset ftp_proxy
    unset https_proxy
    unset http_proxy

    MODEL_PATH="<LOCAL_W8A8C8_MODEL_PATH>"

    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
    export OMP_NUM_THREADS=1
    export HCCL_NPU_SOCKET_PORT_RANGE=61500-61599
    sysctl -w vm.swappiness=0 || true
    sysctl -w kernel.numa_balancing=0 || true
    sysctl -w kernel.sched_migration_cost_ns=50000 || true  # no-op on EEVDF (Linux 6.6+), which removed this parameter
    export TASK_QUEUE_ENABLE=1
    export HCCL_OP_EXPANSION_MODE="AIV"
    export HCCL_BUFFSIZE=1024
    export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
    export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}
    export ASCEND_BUFFER_POOL="0:0"

    vllm serve "${MODEL_PATH}" \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder \
        --served-model-name "qwen3.8" \
        --host 0.0.0.0 --port 18088 \
        --kv-cache-dtype int8 \
        --data-parallel-size 1 \
        --tensor-parallel-size 2 \
        --max-model-len 262144 \
        --max-num-batched-tokens 512 \
        --max-num-seqs 32 \
        --gpu-memory-utilization 0.92 \
        --compilation-config '{"cudagraph_capture_sizes":[5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100,105,110,115,120,125,130,135,140,145,150,155,160,180,200],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --enable-prefix-caching \
        --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":4}' \
        --trust-remote-code --async-scheduling \
        --allowed-local-media-path / \
        --quantization ascend --dtype bfloat16 \
        --mm-processor-cache-gb 0 --mm-encoder-tp-mode data --mm-processor-cache-type shm \
        --additional-config '{"enable_cpu_binding":true,"recompute_scheduler_enable":true}' \
        --distributed-executor-backend mp \
        --no-disable-hybrid-kv-cache-manager \
        --kv-transfer-config '{
      "kv_connector": "MooncakeConnectorV1",
      "kv_buffer_device": "npu",
      "kv_role": "kv_consumer",
      "kv_port": "58080",
      "engine_id": "7",
      "kv_connector_extra_config": {
        "prefill": {
          "tp_size": 2,
          "dp_size": 1
        },
        "decode": {
          "dp_size": 1,
          "tp_size": 2
        }
      }
    }'
    ```

    ```shell
    bash run_d_a2.sh
    ```

    **Proxy:**

    After both services report ready, start the standard Pull proxy on the same host. Run the command from the directory containing `load_balance_proxy_server_example.py` (see [Section 5.3](#53-request-forwarding)):

    ```shell
    unset ftp_proxy
    unset https_proxy
    unset http_proxy

    python load_balance_proxy_server_example.py \
        --port 8199 \
        --host 0.0.0.0 \
        --prefiller-hosts 127.0.0.1 \
        --prefiller-ports 18081 \
        --decoder-hosts 127.0.0.1 \
        --decoder-ports 18088
    ```

    Send client requests to `http://<HOST_IP>:8199`.

    **Service Verification:**

    Check `/health` on both services:

    ```bash
    curl --fail http://127.0.0.1:18081/health
    curl --fail http://127.0.0.1:18088/health
    ```

    After both services report ready, start the proxy (see **Proxy** above) and verify the complete PD path:

    ```bash
    curl --fail http://127.0.0.1:8199/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{"model": "qwen3.8", "messages": [{"role": "user", "content": "Who are you?"}], "max_tokens": 16}'
    ```

    **Key differences from the A3 example:**

    - `VLLM_ASCEND_ENABLE_FLASHCOMM1=1` is exported on both roles to enable the FlashComm communication optimization for TP2 groups. It is equivalent to `--additional-config '{"enable_flashcomm1": true}'` and enables sequence parallelism for dense Qwen3-family checkpoints, which reduces tensor-parallel communication for this dense model.
    - `--async-scheduling` and `--distributed-executor-backend mp` are used on both roles (the A3 example does not set them).
    - Prefill uses `--max-num-batched-tokens 16384` with `--max-num-seqs 32`, unified with the other PD recipes in this tutorial. Both roles use the same `--max-model-len 262144`.
    - Decode uses `--max-num-seqs 32` with `cudagraph_capture_sizes` stepping by 5 up to 160 (plus 180 and 200 for headroom): each capture size is a multiple of `num_speculative_tokens + 1 = 5`. The A3 example uses `num_speculative_tokens = 3` with 4-multiples instead.
    - Both roles set `--enable-auto-tool-choice` and `--tool-call-parser qwen3_coder` so tool-call requests work through the proxy.
    - `HCCL_NPU_SOCKET_PORT_RANGE` pins the HCCL socket port range per role (`61400-61499` for Prefill and `61500-61599` for Decode) so that concurrent P and D launches on the same host do not contend for ports; adjust the ranges when running multiple PD deployments on one host.

### 5.3 Request Forwarding {: #53-request-forwarding }

Use the proxy paired with the actual connector, rather than choosing it by hardware name. The standard proxy script is in `examples/disaggregated_prefill_v1/`; run the command from that directory. Replace the example hosts with reachable service IPs and use each service's HTTP port. `--served-model-name` is a server-side CLI parameter configured identically when launching P and D; the client is not involved in configuring it, but each client request must set its `model` field to that same served-model name (for example `"model": "qwen3.8"` in the request body).

| Connector | Request Order | Proxy | Scope |
| --------- | ------------- | ----- | ----- |
| `MooncakeConnectorV2` | Proxy calls P, then D; D pulls KV | `load_balance_proxy_server_example.py` | A3 and 950PR&950DT tabs in [Section 5.2](#52-prefill-decode-disaggregation) |
| `MooncakeConnectorV1` | Proxy calls P, then D; D pulls KV | `load_balance_proxy_server_example.py` | A2 tab in [Section 5.2](#52-prefill-decode-disaggregation); the A2 deployment is verified with V1 |

Do not use a DP RPC port or a Mooncake KV-transfer port as a proxy backend. If requests reach the proxy but return no output, verify the P and D `/health` endpoints from the proxy host, confirm that the configured backend addresses exactly match each service's `--host` and HTTP port, and then run the end-to-end checks in [Section 6](#6-functional-verification).

### 5.5 KV Cache Pooling with MemCache {: #55-kv-cache-pooling-with-memcache }

Add a shared MemCache DRAM KV cache pool on top of the PD deployment in [Section 5.3](#53-prefill-decode-disaggregation-950pr950dt-products). Prefill (P) looks up and stores reusable prefixes through `AscendStoreConnector`, while Decode (D) still pulls the current request's KV from P through the Mooncake connector. Keep the device assignment, parallelism, service ports, `engine_id` values, `--kv-cache-dtype`, and every other flag from [Section 5.3](#53-prefill-decode-disaggregation-950pr950dt-products); only the KV-transfer configuration, the MemCache environment, and the pooled startup order change.

Refer to the [MemCache deployment guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend) for the connector reference, the standalone provider, and the network and transport requirements. On Atlas 800I A3, the same connectors apply on top of [Section 5.2](#52-prefill-decode-disaggregation-atlas-800i-a3) with `ock.mmc.local_service.protocol = device_sdma` and LingQu Computing Network 1.5 or later.

!!! note

    Validate the pool on your own hardware before relying on it in production. Pool capacity, supported transport, and MemCache package versions differ between products and releases.

#### 5.5.1 Prepare MemCache

Check that the image ships compatible MemCache and MemFabric packages, each at least version `1.3.0`:

```bash
python3 -m pip show memcache-hybrid memfabric-hybrid
```

If either package is missing, follow the software installation step in the [MemCache deployment guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend) using the Python environment that runs `vllm`. On 950PR&950DT Products, also provide the UB devices and the HIXL endpoint resources described there, for example mounted at `/etc/hixlep`.

Choose an absolute `<MEMCACHE_CONFIG_DIR>` inside the container and save the following block as `memcache-env.sh`. Set each library path to the corresponding package `Location` from `pip show` plus `/memcache_hybrid/lib` or `/memfabric_hybrid/lib`. Source this file for the MetaService and for both launchers so that they load the same libraries and share the same `PYTHONHASHSEED`.

```bash
export MEMCACHE_LIB_DIR="<MEMCACHE_LIBRARY_DIRECTORY>"
export MEMFABRIC_LIB_DIR="<MEMFABRIC_LIBRARY_DIRECTORY>"
export PYTHON_LIB_DIR="$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR") or "")')"
export LD_LIBRARY_PATH="${MEMCACHE_LIB_DIR}:${MEMFABRIC_LIB_DIR}${PYTHON_LIB_DIR:+:${PYTHON_LIB_DIR}}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONHASHSEED=0
```

Save the following as `mmc-meta.conf` in `<MEMCACHE_CONFIG_DIR>`. Replace `<META_SERVICE_IP>` with `127.0.0.1` for a single-container deployment, or with an address on the MetaService host that both P and D can reach. The example uses `55037` for the MetaService, `56037` for the ConfigStore, and `58037` for metrics; if you change a port, update the corresponding endpoint here and in `mmc-local.conf`.

```ini
ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:55037
ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:56037
ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:58037
ock.mmc.log_level = info
```

Start one MetaService in its own terminal and leave it running:

```bash
source "<MEMCACHE_CONFIG_DIR>/memcache-env.sh"
export MMC_META_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-meta.conf"
python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'
```

#### 5.5.2 Configure Prefill and Decode

Save the following as `mmc-local.conf` in `<MEMCACHE_CONFIG_DIR>` on both the P and the D host. Size `ock.mmc.local_service.dram.size` for the prefix lengths under test and for the host memory left after reserving memory for both serving processes.

```ini
ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:55037
ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:56037
ock.mmc.log_level = info
ock.mmc.local_service.world_size = 256
ock.mmc.local_service.protocol = device_urma
ock.mmc.local_service.dram.size = 1GB
ock.mmc.local_service.max.dram.size = 1024GB
ock.mmc.local_service.storage.enabled = false
```

In both the Prefill and the Decode launcher from [Section 5.3](#53-prefill-decode-disaggregation-950pr950dt-products), add the following after the existing runtime and library setup and before `vllm serve`:

```bash
source "<MEMCACHE_CONFIG_DIR>/memcache-env.sh"
export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-local.conf"
```

Replace the existing `--kv-transfer-config` value in each launcher with the corresponding object below, enclosed in single quotes. `MultiConnector` groups the Mooncake connector with `AscendStoreConnector`. `lookup_rpc_port` identifies a local IPC socket, so P and D must use different identifiers.

**Prefill**

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_producer",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "MooncakeConnectorV1",
        "kv_role": "kv_producer",
        "kv_port": "58010",
        "engine_id": "3",
        "kv_connector_extra_config": {
          "prefill": {"dp_size": 1, "tp_size": 1},
          "decode": {"dp_size": 1, "tp_size": 1}
        }
      },
      {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
          "backend": "memcache",
          "lookup_rpc_port": "0",
          "use_layerwise": false
        }
      }
    ]
  }
}
```

**Decode**

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_consumer",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "MooncakeConnectorV1",
        "kv_role": "kv_consumer",
        "kv_port": "58080",
        "engine_id": "2",
        "kv_connector_extra_config": {
          "prefill": {"dp_size": 1, "tp_size": 1},
          "decode": {"dp_size": 1, "tp_size": 1}
        }
      },
      {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
          "backend": "memcache",
          "lookup_rpc_port": "1",
          "use_layerwise": false
        }
      }
    ]
  }
}
```

Set `use_layerwise` to `true` for per-layer KV access, which requires `save_decode_cache=true` on Decode and matching settings on both sides. Set `enable_lookup` to `true` if Decode should also load from the pool, and keep `kv_load_failure_policy` consistent across P and D.

#### 5.5.3 Start and Verify the Pooled Deployment

1. Export `VLLM_SERVER_DEV_MODE=1` in the Prefill terminal, wait for the MetaService to become ready, then run the Prefill and Decode launchers in separate terminals. Confirm LocalService registration and DRAM capacity in the MemCache logs or at the metrics endpoint configured above.
2. Check the P and D `/health` endpoints on the service IP and their HTTP ports. Once both respond, start the Pull proxy as described in [Section 5.4](#54-request-forwarding) and send a short request to confirm that generation works and that the logs report a successful KV transfer.
3. Send a long prompt through the proxy and wait for the Prefill logs to confirm that the prefix was saved to the pool.
4. Clear only the local NPU prefix cache by calling Prefill directly; `reset_external=false` keeps the stored prefix in the shared pool:

    ```bash
    curl --noproxy '*' --fail --silent --show-error -X POST \
      'http://<PREFILL_IP>:9090/reset_prefix_cache?reset_external=false'
    ```

5. Send the same long prefix again with a different suffix. The request should return generated text, the Prefill logs should report a positive `kvpool hit tokens` count, and the MemCache logs should show a successful read.

## 6 Functional Verification {: #6-functional-verification }

After the service is started, the model can be invoked by sending a prompt. Two API interfaces are supported: `completions` and `chat/completions`. Use the `--served-model-name` you configured (`qwen3.8` for `Qwen3.8-27B`).

**Completions API:**

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "qwen3.8",
        "prompt": "The future of AI is",
        "max_tokens": 50,
        "temperature": 0.7
    }'
```

**Chat Completions API:**

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "qwen3.8",
        "messages": [
            {"role": "user", "content": "The future of AI is"}
        ],
        "max_completion_tokens": 1024,
        "temperature": 1.0,
        "top_p": 0.95,
        "reasoning_effort": "xhigh",
        "chat_template_kwargs": {
            "enable_thinking": true,
            "preserve_thinking": true
        }
    }'
```

Thinking mode is on by default and can be disabled by setting `enable_thinking` to `false` in `chat_template_kwargs`. The example above keeps thinking mode on, and `preserve_thinking` retains the reasoning context of historical messages.

Set `reasoning_effort` in the top-level Chat Completions request body to adjust
the model's reasoning depth. The example above uses `xhigh`; omit the field to
use the default `xhigh`. The model officially supports these levels:

- `xhigh`: default; deeper reasoning for complex tasks.
- `medium`: balances accuracy and speed.
- `low`: prioritizes speed and cost.

Expected Result: The service returns HTTP 200 OK. The JSON response contains the `choices` field with generated text. Example output for the completions API (content truncated for brevity):

```json
{
    "id": "cmpl-xxxxxxxxxxxxx",
    "object": "text_completion",
    "created": 1780971952,
    "model": "qwen3.8",
    "choices": [
        {
            "index": 0,
            "text": "The future of AI is a rapidly evolving landscape with breakthroughs in natural language understanding, multimodal reasoning, and autonomous agents. As models grow more capable and efficient...",
            "logprobs": null,
            "finish_reason": "length"
        }
    ],
    "usage": {
        "prompt_tokens": 4,
        "total_tokens": 54,
        "completion_tokens": 50
    }
}
```

## 7 Accuracy Evaluation

Here is an accuracy evaluation method.

### 7.1 Using AISBench

1. Refer to [Using AISBench](../../developer_guide/evaluation/using_ais_bench.md) for details.

2. After execution, you can get the result. Here are the results of `Qwen3.8-27B`, `Qwen3.8-27B-w8a8` and `Qwen3.8-27B-w8a8-mxfp8` in `vllm-ascend:v0.23.0` for reference only.

| dataset | model | metric | mode | vllm-api-general-chat |
|----- | ----- | ----- | ----- | -----|
| GPQA Diamond | Qwen3.8-27B | accuracy | gen | 90.40 |
| GPQA Diamond | Qwen3.8-27B-w8a8 | accuracy | gen | 89.90 |
| GPQA Diamond | Qwen3.8-27B-w8a8-mxfp8 | accuracy | gen | 89.39 |

## 8 Performance Evaluation

### 8.1 Using AISBench

Refer to [Using AISBench for performance evaluation](../../developer_guide/evaluation/using_ais_bench.md#execute-performance-evaluation) for details.

### 8.2 Using vLLM Benchmark

Refer to [vLLM benchmark](https://docs.vllm.ai/en/latest/benchmarking/) for more details.

## 9 Performance Tuning

### 9.1 Recommended Configurations

> **Note**: The current documentation focuses on the rapid adaptation and validation of the Qwen3.8-27B model on Ascend NPUs. Performance tuning results have not yet been fully verified. Recommended configurations for typical scenarios (e.g., long context, low latency, and high throughput) will be supplemented and updated here once the corresponding validation is completed. In the meantime, please refer to [Section 9.2](#92-tuning-guidelines) for general tuning guidance.
>
> **Atlas 300I Duo**: Currently only the TP scenario is supported. Choose **TP=2** or **TP=4** according to the available devices. With **TP=4**, `--max-model-len` can support **128k** and **256k** long-sequence scenarios.
>
> **950PR&950DT Products**: The `Qwen3.8-27B-w8a8c8-mxfp8` model weight easily fits in a single NPU (96GB HBM per NPU on 950DT Products, 128GB on 950PR Products). Following the **DP-first** principle, **TP=1 is the recommended default** for most scenarios, and the remaining NPUs should be allocated to DP for parallel request batches. The C8 weights are recommended for long-sequence scenarios and are served with `--kv-cache-dtype mxfp8`; for short-sequence scenarios (e.g., 16k input), use `Qwen3.8-27B-w8a8-mxfp8-mtp` without `--kv-cache-dtype mxfp8`. `--max-model-len` can support up to **262144 tokens** in the same TP=1 + DP=8 layout.

### 9.2 Tuning Guidelines {: #92-tuning-guidelines }

**Prefix cache retention.** With prefix caching enabled, try adding [`--prefix-cache-retention-interval None`](https://docs.vllm.ai/en/latest/configuration/engine_args/#-prefix-cache-retention-interval) to the serving command (Prefill in PD)
for cold requests that share a long prefix and have different suffixes.
Check HBM usage, since retaining more checkpoints can increase cache use.

**Hybrid block size and prefix-cache hit rate.** For hybrid models such as Qwen3.8-27B, the effective block size is derived at startup so that one attention page can index the recurrent-state (mamba) cache page: it is computed from the per-NPU ssm/conv state size and the per-token attention KV size, and the `--block-size` CLI value acts only as a lower bound. For Qwen3.8-27B the resolved value is `896` when the KV cache uses the default bf16 dtype; with `--kv-cache-dtype mxfp8` the C8 kernel block is `512` tokens, so the value is a multiple of `512` and is not `896`. The startup log line `Setting attention block size to <N> tokens to ensure that attention page size is >= mamba page size.` reports the value for the current configuration (for the default bf16 case, `<N>` is `896`). Check this log line instead of assuming the CLI value took effect.

By default, prefix caching matches whole blocks only, so the resolved block size decides how much of a shared prefix is reused: a prefix aligned to the block boundary (a multiple of the resolved block size) achieves the maximum hit rate, while a prefix just inside a block boundary leaves a residual that must be recomputed on every request. When `--prefix-match-unit` is set, hits can also land inside a physical block, so aligning the shared prefix to that unit is enough and the residual can be reused. When the shared prefix is a system prompt under your control, size it to a multiple of the resolved block size (or of the configured prefix match unit).

The derivation can change between releases (it depends on the mamba state size, the attention page layout, and the alignment rules of each version). When upgrading, compare the `Setting attention block size to ...` value across versions and re-baseline prefix-cache-sensitive benchmarks before drawing performance conclusions — a hit-structure change can mask or offset other optimizations.

#### 9.2.1 General Tuning Reference

Please refer to the [Public Performance Tuning Documentation](../../developer_guide/performance_and_debug/optimization_and_tuning.md) for tuning methods.
Please refer to the [Feature Matrix](../../user_guide/support_matrix/feature_matrix.md) for detailed feature descriptions.

#### 9.2.2 Model-Specific Optimizations

##### Optimizations Enabled by Default

The following optimizations are enabled by default and require no additional configuration:

| Optimization Technique | Technical Principle | Performance Benefit |
| --- | --- | --- |
| Chunked Prefill | The vLLM V1 scheduler splits long prefill inputs into chunks, with each step processing at most `--max-num-batched-tokens` tokens. | Reduces per-step memory peaks, enabling larger batch sizes and higher throughput. |
| Full Decode ACL Graph | Captures and replays the entire decode graph at once using `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`. | Reduces per-step operator dispatch overhead, stabilizing decode latency. |
| CPU Binding | Binds worker threads to dedicated CPU cores via `--additional-config '{"enable_cpu_binding":true}'`. | Reduces CPU scheduling jitter and stabilizes decode latency. |
| Prefix Cache | Reuses cached KV state for repeated prefixes (e.g., shared system prompts, few-shot examples), avoiding redundant prefill computation. | Avoids redundant prefill for repeated prefixes; the benefit depends on the prefix cache hit rate. |

##### Optimizations That Require Explicit Enabling

| Optimization Technique | Applicable Scenarios | Enablement Method | Technical Principle | Precautions |
| --- | --- | --- | --- | --- |
| MTP Speculative Decoding | Decode-heavy workloads with acceptable acceptance rate | `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` | Uses the built-in MTP draft head to speculate multiple tokens per step and verifies them in a single forward pass. | Tune the speculative token count for the target workload; benefit depends on the acceptance rate. |

## 10 FAQ

For common environment, installation, and general parameter issues, refer to the [Public FAQs](../../faqs.md).

### Container Start Fails with a glibc Version Error {: #docker-runtime-glibc-faq }

{% include "getting_started/installation/ascend_docker_runtime_glibc_faq.inc.md" %}
