# Qwen3.5-Dense (Qwen3.5-2B/4B/9B)

## 1 Introduction

Qwen3.5-2B, Qwen3.5-4B, and Qwen3.5-9B are dense hybrid Mamba-Transformer language models in the Qwen3.5 family. They share the same hybrid attention design (GDN + full attention) and are suitable for general-purpose text generation tasks such as dialogue, content creation, and code generation.

This document describes deployment and verification of these models on **Atlas 300I Duo** and **Atlas 200I Pro**, including environment preparation, Docker installation, single-node online deployment, functional verification, and tuning notes.

It is **strongly recommended to use the latest release candidate (rc) version or the latest official version** of `vllm-ascend`. Support for Qwen3.5-2B/4B/9B on Atlas 300I Duo and Atlas 200I Pro starts from `vllm-ascend:v0.23.0rc1`.

## 2 Supported Features

Please refer to the [Supported Features List](../../user_guide/support_matrix/supported_models.md) for the model support matrix.

Please refer to the [Feature Guide](../../user_guide/feature_guide/index.md) for feature configuration information.

## 3 Prerequisites

### 3.1 Model Weight

| Model | Version | Hardware Requirement | Download |
|-------|---------|----------------------|----------|
| Qwen3.5-2B | FP16 | Atlas 300I Duo or Atlas 200I Pro | [ModelScope](https://www.modelscope.cn/models/Qwen/Qwen3.5-2B) |
| Qwen3.5-4B | FP16 | Atlas 300I Duo or Atlas 200I Pro | [ModelScope](https://www.modelscope.cn/models/Qwen/Qwen3.5-4B) |
| Qwen3.5-9B | FP16 | Atlas 300I Duo or Atlas 200I Pro | [ModelScope](https://www.modelscope.cn/models/Qwen/Qwen3.5-9B) |
| Qwen3.5-2B-W8A8-310P | INT8 | Atlas 300I Duo or Atlas 200I Pro | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.5-2B-W8A8-310P) |
| Qwen3.5-4B-W8A8-310P | INT8 | Atlas 300I Duo or Atlas 200I Pro | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.5-4B-W8A8-310P) |
| Qwen3.5-9B-W8A8-310P | INT8 | Atlas 300I Duo or Atlas 200I Pro | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.5-9B-W8A8-310P) |
| Qwen3.5-9B | BF16 | Atlas A3 Series | [ModelScope](https://www.modelscope.cn/models/Qwen/Qwen3.5-9B) |

It is recommended to download the model weight to a local directory such as `/root/.cache/` or `/home/data/`.

> **Path description**: Download the model weights to a directory of your choice and record it. Ensure the model path in the subsequent deployment command matches this directory.

## 4 Installation

### 4.1 Docker Image Installation

{% include "getting_started/installation/ascend_docker_runtime.inc.md" %}

{% include "getting_started/installation/ascend_docker_runtime_glibc_warning.inc.md" %}

Select an image based on your machine type and start the Docker image on your node. Refer to [using Docker](../../getting_started/installation.md#installation-prebuilt-image).

It is **recommended to use the latest release candidate (rc) version or the latest official version** of the `vllm-ascend` image. As a minimum-version requirement, use `vllm-ascend:v0.23.0rc1-310p` (or a later `-310p`) image. For Atlas 200I Pro on openEuler, use the matching `-310p-openeuler` image.

=== "Atlas 300I Duo"

    Start the docker image on each node.

    ```bash
    export IMAGE=m.daocloud.io/quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-310p
    docker run --rm \
        -e ASCEND_VISIBLE_DEVICES=0-7 \
        --name vllm-ascend \
        --shm-size=10g \
        -v /root/.cache:/root/.cache \
        -p 8080:8080 \
        -it $IMAGE bash
    ```

=== "Atlas 200I Pro"

    Start the docker image on each node. Adjust `ASCEND_VISIBLE_DEVICES` according to the NPU ID you want to use.

    The runtime mounts the driver libraries, but its default mount list looks for `npu-smi` at `/usr/local/bin/npu-smi`, while this product installs it at `/usr/local/sbin/npu-smi`, so the commands below mount it explicitly. The commands also pass the `ascend_manager` and `user_config` devices and the Atlas 300I Duo host libraries. Make sure every host path they mount exists.

    === "Ubuntu 24.04"

        ```bash
        export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-310p

        docker run --rm \
        --name vllm-ascend \
        --shm-size=10g \
        -e ASCEND_VISIBLE_DEVICES=0 \
        --device=/dev/ascend_manager \
        --device=/dev/user_config \
        -v /etc/sys_version.conf:/etc/sys_version.conf \
        -v /etc/ld.so.conf.d/mind_so.conf:/etc/ld.so.conf.d/mind_so.conf \
        -v /etc/hdcBasic.cfg:/etc/hdcBasic.cfg \
        -v /var/dmp_daemon:/var/dmp_daemon \
        -v /usr/lib64/libmmpa.so:/usr/lib64/libmmpa.so \
        -v /usr/lib64/libcrypto.so.1.1:/usr/lib64/libcrypto.so.1.1 \
        -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
        -v /usr/lib64/libstackcore.so:/usr/lib64/libstackcore.so \
        -v /usr/lib/aarch64-linux-gnu/libyaml-0.so.2:/usr/lib64/libyaml-0.so.2 \
        -v /etc/slog.conf:/etc/slog.conf \
        -v /var/slogd:/var/slogd \
        -v /usr/lib64/libtensorflow.so:/usr/lib64/libtensorflow.so \
        -v /root/.cache:/root/.cache \
        -p 8080:8080 \
        -it $IMAGE bash
        ```

    === "openEuler 24.03"

        ```bash
        export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-310p-openeuler

        docker run --rm \
        --name vllm-ascend \
        --shm-size=10g \
        -e ASCEND_VISIBLE_DEVICES=0 \
        --device=/dev/ascend_manager \
        --device=/dev/user_config \
        -v /etc/sys_version.conf:/etc/sys_version.conf \
        -v /etc/ld.so.conf.d/mind_so.conf:/etc/ld.so.conf.d/mind_so.conf \
        -v /etc/hdcBasic.cfg:/etc/hdcBasic.cfg \
        -v /var/dmp_daemon:/var/dmp_daemon \
        -v /usr/lib64/libsemanage.so.2:/usr/lib64/libsemanage.so.2 \
        -v /usr/lib64/libmmpa.so:/usr/lib64/libmmpa.so \
        -v /usr/lib64/libcrypto.so.1.1:/usr/lib64/libcrypto.so.1.1 \
        -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
        -v /usr/lib64/libyaml-0.so.2.0.9:/usr/lib64/libyaml-0.so.2 \
        -v /usr/lib64/libstackcore.so:/usr/lib64/libstackcore.so \
        -v /etc/slog.conf:/etc/slog.conf \
        -v /var/slogd:/var/slogd \
        -v /usr/lib64/libtensorflow.so:/usr/lib64/libtensorflow.so \
        -v /root/.cache:/root/.cache \
        -p 8080:8080 \
        -it $IMAGE bash
        ```

=== "Atlas A3 Series"

    The following example starts a container with the two dies of one A3 Series card (`/dev/davinci0` and `/dev/davinci1`). The single-die TP=1 deployment example in [Section 5.2](#atlas-a3-series-deployment) uses only one die; remove `--device /dev/davinci1` for it. Download the model weight to `/root/.cache` in advance, or mount the directory that contains it.

    ```bash
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a3
    export NAME=vllm-ascend-qwen3.5-dense

    docker run -d --init -it --name "$NAME" \
        --platform linux/arm64 \
        --shm-size=10g \
        --device /dev/davinci0 \
        --device /dev/davinci1 \
        --device /dev/davinci_manager \
        --device /dev/devmm_svm \
        --device /dev/hisi_hdc \
        -v /usr/local/dcmi:/usr/local/dcmi \
        -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
        -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
        -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
        -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
        -v /etc/ascend_install.info:/etc/ascend_install.info \
        -v /root/.cache:/root/.cache \
        -p 8080:8080 \
        "$IMAGE" bash
    ```

After a successful docker run, you can verify the running container service by executing the `docker ps` command. The expected result is that the container `vllm-ascend` is listed with status `Up`, confirming the docker installation is successful.

### 4.2 Source Code Installation

If you don't want to use the docker image as above, you can also build all from source:

1. Clone the repository and install `vllm-ascend` from source:

    ```bash
    git clone https://github.com/vllm-project/vllm-ascend.git
    cd vllm-ascend
    pip install -e .
    ```

    For the complete installation steps, refer to [installation](../../getting_started/installation.md).

    !!! note

        On Atlas 300I Duo and Atlas 200I Pro, you may need to uninstall `triton-ascend` and `triton` to avoid dependency conflicts:

        ```bash
        pip uninstall -y triton-ascend triton
        ```

To verify the source code installation, run the following command and confirm the displayed version matches the one you installed:

```bash
pip show vllm-ascend
```

Expected result: The version information of `vllm-ascend` is displayed, confirming a successful installation.

## 5 Online Service Deployment {: #5-online-service-deployment }

### 5.1 Single-Node Online Deployment

Single-node deployment completes both Prefill and Decode within the same node. `Qwen3.5-2B`, `Qwen3.5-4B`, and `Qwen3.5-9B` can be deployed on Atlas 300I Duo or Atlas 200I Pro.

> **Parallelism note**: These platforms currently support the **TP** scenario. Choose **TP=1** or **TP=2** according to the available devices. On Atlas 200I Pro with a single visible NPU, use **TP=1**.

!!! warning "310P (Atlas 300I Duo / Atlas 200I Pro) only"

    The startup commands in this section use 310P FP16 settings; on Atlas 800I A2/A3, use `--dtype bfloat16` and `--mamba-ssm-cache-dtype bfloat16` instead.

The following examples use FP16 weights from ModelScope. Replace `MODEL_PATH` with your local directory if needed.

=== "Qwen3.5-2B"

    Startup Command:

    ```bash
    #!/bin/sh
    # Load model from ModelScope to speed up download
    export VLLM_USE_MODELSCOPE=True

    # Model weight path; can be a ModelScope model id or a local directory path
    # Ensure the model path matches the directory recorded during download
    export MODEL_PATH=Qwen/Qwen3.5-2B

    vllm serve $MODEL_PATH \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --host 127.0.0.1 \
    --port 8080 \
    --tensor-parallel-size 1 \
    --served-model-name qwen3.5 \
    --max-num-seqs 32 \
    --max-model-len 16384 \
    --trust-remote-code \
    --gpu-memory-utilization 0.90 \
    --mamba-ssm-cache-dtype float16 \
    --dtype float16 \
    --speculative-config '{"method": "qwen3_5_mtp","num_speculative_tokens":1}' \
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [2,16]}' \
    --additional-config '{"ascend_compilation_config": {"enable_npugraph_ex": false}}'
    ```

=== "Qwen3.5-4B"

    Startup Command:

    ```bash
    #!/bin/sh
    # Load model from ModelScope to speed up download
    export VLLM_USE_MODELSCOPE=True

    # Model weight path; can be a ModelScope model id or a local directory path
    # Ensure the model path matches the directory recorded during download
    export MODEL_PATH=Qwen/Qwen3.5-4B

    vllm serve $MODEL_PATH \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --host 127.0.0.1 \
    --port 8080 \
    --tensor-parallel-size 1 \
    --served-model-name qwen3.5 \
    --max-num-seqs 32 \
    --max-model-len 16384 \
    --trust-remote-code \
    --gpu-memory-utilization 0.90 \
    --mamba-ssm-cache-dtype float16 \
    --dtype float16 \
    --speculative-config '{"method": "qwen3_5_mtp","num_speculative_tokens":1}' \
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [2,16]}' \
    --additional-config '{"ascend_compilation_config": {"enable_npugraph_ex": false}}'
    ```

=== "Qwen3.5-9B"

    Startup Command:

    ```bash
    #!/bin/sh
    # Load model from ModelScope to speed up download
    export VLLM_USE_MODELSCOPE=True

    # Model weight path; can be a ModelScope model id or a local directory path
    # Ensure the model path matches the directory recorded during download
    export MODEL_PATH=Qwen/Qwen3.5-9B

    vllm serve $MODEL_PATH \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --host 127.0.0.1 \
    --port 8080 \
    --tensor-parallel-size 1 \
    --served-model-name qwen3.5 \
    --max-num-seqs 32 \
    --max-model-len 16384 \
    --trust-remote-code \
    --gpu-memory-utilization 0.90 \
    --mamba-ssm-cache-dtype float16 \
    --dtype float16 \
    --speculative-config '{"method": "qwen3_5_mtp","num_speculative_tokens":1}' \
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [2,16]}' \
    --additional-config '{"ascend_compilation_config": {"enable_npugraph_ex": false}}'
    ```

Key Parameter Descriptions:

- `--tensor-parallel-size` sets the tensor parallel size. Prefer **TP=1** on Atlas 200I Pro. On Atlas 300I Duo, **TP=1** and **TP=2** are both supported; choose according to the available devices.
- `--max-model-len` represents the context length (input plus output for a single request). On Atlas 300I Duo and Atlas 200I Pro, configure this value according to the actual device memory; setting it too high may cause OOM.
- `--max-num-seqs` indicates the maximum number of requests that can be processed concurrently. On Atlas 300I Duo and Atlas 200I Pro, configure this value according to the actual device memory; setting it too high may cause OOM.
- `--gpu-memory-utilization` represents the proportion of HBM that vLLM will use for actual inference. On Atlas 300I Duo and Atlas 200I Pro, configure this value according to the actual device memory; setting it too high may cause OOM. The default value is `0.9`.
- `--dtype` sets the model data type: use `float16` on 310P (Atlas 300I Duo / Atlas 200I Pro) and `bfloat16` on Atlas 800I A2/A3.
- `--mamba-ssm-cache-dtype` sets the Mamba SSM cache dtype: use `float16` on 310P (Atlas 300I Duo / Atlas 200I Pro) and `bfloat16` on Atlas 800I A2/A3.
- `--speculative-config` uses `qwen3_5_mtp` for Qwen3.5 Dense models that include an MTP head. It is recommended to set `num_speculative_tokens` to `1`.
- `--enable-auto-tool-choice` and `--tool-call-parser qwen3_coder` enable automatic tool selection and parse Qwen tool calls into OpenAI-compatible `tool_calls` responses.
- `--compilation-config` contains configurations related to the aclgraph graph mode:
    - `"cudagraph_mode"`: `"FULL_DECODE_ONLY"` is recommended.
    - `"cudagraph_capture_sizes"`: when tensor parallelism (TP) is enabled, hardware event-id constraints allow at most two capture sizes (for example, `[1, 8]`). With MTP, calculate each capture size as `n * (num_speculative_tokens + 1)`, where `n` is a capture size for the deployment without MTP. For example, when `num_speculative_tokens` is `1`, the non-MTP sizes `[1,2,4,8]` become `[2,4,8,16]`.
- `--additional-config` with `"ascend_compilation_config": {"enable_npugraph_ex": false}` is required because `enable_npugraph_ex` is not supported on these platforms.

Common Issues Tip: If you encounter issues, please refer to the [Public FAQs](../../faqs.md) for troubleshooting.

Service Verification:

If the service starts successfully, the following startup log will be displayed:

```output
(APIServer pid=<pid>) INFO:     Started server process [<pid>]
(APIServer pid=<pid>) INFO:     Waiting for application startup.
(APIServer pid=<pid>) INFO:     Application startup complete.
```

### 5.2 Atlas A3 Series Deployment Example (Qwen3.5-9B) {: #atlas-a3-series-deployment }

On the Atlas A3 Series, the native BF16 checkpoint of `Qwen3.5-9B` fits on a single die, which enables a very small deployment footprint:

- **Single die (TP=1)**: minimum-footprint deployment on one die of an A3 Series card.
- **Two dies (DP=2)**: higher aggregate throughput on one A3 Series card.

The following examples were validated end to end on vLLM Ascend `v0.30.0` (CANN 9.2.1).

Environment setup:

```bash
export VLLM_USE_MODELSCOPE=True

# Model weight path; can be a ModelScope model id or a local directory path
export MODEL_PATH=Qwen/Qwen3.5-9B

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export LD_PRELOAD=/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64/libjemalloc.so
export HCCL_OP_EXPANSION_MODE="AIV"
export OMP_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export GE_USE_STATIC_MEMORY=1
export ACLNN_CACHE_LIMIT=100000
export VLLM_USE_V2_MODEL_RUNNER=1
```

=== "Single die (TP=1)"

    Startup Command:

    ```bash
    # One die of an A3 Series card
    export ASCEND_RT_VISIBLE_DEVICES=0

    vllm serve $MODEL_PATH \
    --host 0.0.0.0 \
    --port 8080 \
    --tensor-parallel-size 1 \
    --served-model-name qwen3.5 \
    --dtype bfloat16 \
    --mamba-ssm-cache-dtype bfloat16 \
    --max-model-len 33792 \
    --max-num-seqs 256 \
    --max-num-batched-tokens 32768 \
    --gpu-memory-utilization 0.90 \
    --trust-remote-code \
    --async-scheduling \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1,2,4,8,16,24,32,48,64,96,128,160,192,256]}' \
    --additional-config '{"enable_cpu_binding": true, "ascend_compilation_config": {"enable_npugraph_ex": true, "enable_static_kernel": true, "enable_super_kernel": true}}'
    ```

=== "Two dies (DP=2)"

    Startup Command:

    ```bash
    # Both dies of one A3 Series card
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    # Both DP engines share the rank_0_0 compilation cache, which is bound to the
    # first engine's device. The compilation cache must be disabled for DP=2.
    export VLLM_DISABLE_COMPILE_CACHE=1

    vllm serve $MODEL_PATH \
    --host 0.0.0.0 \
    --port 8080 \
    --tensor-parallel-size 1 \
    --data-parallel-size 2 \
    --api-server-count 2 \
    --served-model-name qwen3.5 \
    --dtype bfloat16 \
    --mamba-ssm-cache-dtype bfloat16 \
    --max-model-len 33792 \
    --max-num-seqs 256 \
    --max-num-batched-tokens 16384 \
    --gpu-memory-utilization 0.90 \
    --trust-remote-code \
    --async-scheduling \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1,2,4,8,16,24,32,48,64,96,128,160,192,256]}' \
    --additional-config '{"enable_cpu_binding": true, "ascend_compilation_config": {"enable_npugraph_ex": true, "enable_static_kernel": true, "enable_super_kernel": true}}'
    ```

Key Parameter Descriptions:

- `ASCEND_RT_VISIBLE_DEVICES` selects the visible dies: `0` for the single-die deployment, `0,1` for both dies of one A3 Series card.
- `--dtype bfloat16` serves the native BF16 checkpoint; `--mamba-ssm-cache-dtype bfloat16` sets the data type of the Mamba SSM cache.
- `--max-model-len` represents the context length (input plus output for a single request). The validated example uses `33792` (a 32768-token prompt plus headroom).
- `--max-num-seqs 256` allows a larger decode batch. Raising it (together with matching cudagraph capture sizes) improves aggregate throughput for short-prompt, high-concurrency workloads.
- `--max-num-batched-tokens` is the prefill token budget per step. The validated configuration uses `32768` for TP=1 and `16384` for DP=2.
- `--async-scheduling` overlaps request scheduling with decode and is enabled in the validated configuration.
- `--speculative-config` enables MTP speculative decoding with 3 draft tokens. On v0.30.0 and later, use `"method": "mtp"`; the legacy `qwen3_5_mtp` name is deprecated and normalized to `mtp`.
- `--compilation-config` enables full decode ACLGraph (`FULL_DECODE_ONLY`) with capture sizes covering the whole `--max-num-seqs` range.
- `--additional-config` enables `enable_npugraph_ex`, `enable_static_kernel`, and `enable_super_kernel`, and sets `enable_cpu_binding` to bind engine threads to CPUs.
- `--api-server-count 2` (DP=2 only) runs one API server per data-parallel rank.
- `VLLM_DISABLE_COMPILE_CACHE=1` (DP=2 only) disables the compilation cache shared by both DP engines, which is bound to the first engine's device.

Common Issues Tip: If you encounter issues, please refer to the [Public FAQs](../../faqs.md) for troubleshooting.

Service verification and accuracy evaluation follow the same steps as described in the previous sections.

## 6 Functional Verification

After the service is started, the model can be invoked by sending a prompt. Two API interfaces are supported: `completions` and `chat.completions`. Use the `--served-model-name` you configured (for example, `qwen3.5`). If you used `--port 8080` or `-p 8080:8080`, adjust the URL accordingly.

**Completions API:**

```bash
curl http://127.0.0.1:8080/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "qwen3.5",
        "prompt": "The future of AI is",
        "max_completion_tokens": 50,
        "temperature": 0
    }'
```

**Chat Completions API:**

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "qwen3.5",
        "messages": [
            {"role": "user", "content": "The future of AI is"}
        ],
        "max_completion_tokens": 1024,
        "temperature": 0.7,
        "top_p": 0.95
    }'
```

Expected Result: The service returns HTTP 200 OK. The JSON response contains the `choices` field with generated text.

## 7 Accuracy Evaluation

### 7.1 Using AISBench

1. Refer to [Using AISBench](../../developer_guide/evaluation/using_ais_bench.md) for details.

2. After execution, you can get the result. Here are the accuracy results of `Qwen3.5-2B`, `Qwen3.5-4B`, and `Qwen3.5-9B` on Atlas 300I Duo for reference only.

**Accuracy Evaluation Config File:**

```python
# Example configuration: benchmarks/ais_bench/benchmark/configs/models/vllm_api/vllm_api_general_chat.py
from ais_bench.benchmark.models import VLLMCustomAPIChat
from ais_bench.benchmark.utils.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChat,
        abbr="vllm-api-general-chat",
        path="your_model_path",
        model="qwen3.5",
        request_rate=0,
        retry=2,
        host_ip="127.0.0.1",
        host_port=8080,
        max_out_len=4096,
        batch_size=16,
        trust_remote_code=False,
        generation_kwargs=dict(
            temperature=0.0,
            ignore_eos=False,
            chat_template_kwargs = {"enable_thinking": False},
        ),
        pred_postprocessor=dict(type=extract_non_reasoning_content)
    )
]
```

| Model | dataset | version | metric | mode | vllm-api-general-chat |
|-------|---------|---------|--------|------|------------------------|
| Qwen3.5-2B | gsm8k | - | accuracy | gen | 77.71 |
| Qwen3.5-2B | textvqa | - | accuracy | gen | 76.09 |
| Qwen3.5-4B | gsm8k | - | accuracy | gen | 93.18 |
| Qwen3.5-4B | textvqa | - | accuracy | gen | 79.08 |
| Qwen3.5-9B | gsm8k | - | accuracy | gen | 95.30 |
| Qwen3.5-9B | textvqa | - | accuracy | gen | 82.33 |

## 8 Performance Evaluation

### 8.1 Using AISBench

Refer to [Using AISBench for performance evaluation](../../developer_guide/evaluation/using_ais_bench.md#execute-performance-evaluation) for details.

## 9 Performance Tuning

### 9.1 Recommended Configurations

> **Note**: The following configurations are for reference only. The optimal configuration depends on model size, maximum input/output length, and actual device memory.
>
> **Atlas 300I Duo / Atlas 200I Pro**: Currently only the TP scenario is supported. Prefer **TP=1** on Atlas 200I Pro. On Atlas 300I Duo, **TP=1** and **TP=2** are both supported; choose according to the available devices. Configure `--max-model-len`, `--max-num-seqs`, and `--gpu-memory-utilization` based on the actual device memory; setting them too high may cause OOM.
>
> **Atlas A3 Series (Qwen3.5-9B, BF16)**: One die with **TP=1** is the minimum-footprint deployment. For higher aggregate throughput on one card, run **DP=2** across both dies. Start from the validated commands in [Section 5.2](#atlas-a3-series-deployment).

### 9.2 Tuning Guidelines

Please refer to the [Public Performance Tuning Documentation](../../developer_guide/performance_and_debug/optimization_and_tuning.md) for tuning methods.

Please refer to the [Feature Matrix](../../user_guide/support_matrix/feature_matrix.md) for detailed feature descriptions.

**Prefix cache retention.** With prefix caching enabled, try adding [`--prefix-cache-retention-interval None`](https://docs.vllm.ai/en/latest/configuration/engine_args/#-prefix-cache-retention-interval) to the serving command
for cold requests that share a long prefix and have different suffixes.
Check HBM usage, since retaining more checkpoints can increase cache use.

## 10 FAQ

For common environment, installation, and general parameter issues, please refer to the [Public FAQs](../../faqs.md).

### Container Start Fails with a glibc Version Error {: #docker-runtime-glibc-faq }

{% include "getting_started/installation/ascend_docker_runtime_glibc_faq.inc.md" %}
