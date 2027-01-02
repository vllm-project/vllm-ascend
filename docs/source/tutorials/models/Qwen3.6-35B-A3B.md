# Qwen3.6-35B-A3B

## 1 Introduction

!!! note

    The "PD Separation Deployment" mentioned in this document is provided only as an example/reference design to demonstrate the basic process of deploying Prefill and Decode in separated mode. It is not recommended for use in the production environment.

    **For the production environment on the customer side, [MindIE Motor](https://www.hiascend.com/document/detail/en/mindie/latest/quickstart/docs/en/user_guide/quick_start.md) + vLLM Ascend is recommended.**

Qwen3.6-35B-A3B is a sparse MoE model in the Qwen3.6 family, with 35B total parameters and about 3B activated parameters per token. It uses the hybrid attention architecture used by Qwen3.5-style models, and is suitable for long-context online serving on Ascend hardware.

This document describes the main validation steps for the model, including supported features, prerequisites, installation, single-node online deployment, functional verification, accuracy and performance evaluation, performance tuning, and FAQs.

vLLM Ascend has supported `Qwen3.6-35B-A3B` since `v0.18.0rc1`. Ascend 950DT Products (A5) require `v0.30.0` or later. Starting with vLLM Ascend `v0.34.0`, the A3 Series and Ascend 950DT Products support Prefill-Decode (PD) disaggregation for this model. The A3 Series also supports the quantized `Qwen3.6-35B-A3B-w4a8c8` checkpoint starting with `v0.34.0`.

The deployment examples in this guide target vLLM Ascend `v0.34.0`. The documentation build system fills in the version placeholder in the examples. If you use a newer version, check its release notes to see whether you need to adjust the configuration.

## 2 Supported Features

Refer to [supported features](../../user_guide/support_matrix/supported_features.md) to get the model's supported feature matrix, including BF16, W8A8 quantization, chunked prefill, automatic prefix caching, asynchronous scheduling, tensor parallelism, expert parallelism, and ACLGraph support.

Refer to [Feature Guide](../../user_guide/feature_guide/index.md) to get feature configuration details.

## 3 Prerequisites

### 3.1 Model Weight

|  Weight Version  | Hardware Requirements (compatible node types) | Download Links |
|------------------|------------------------------------------------|----------------|
| `Qwen3.6-35B-A3B` (BF16 version) | 1 950DT Products (96GB x 8) node, 1 A3 Series (64GB x 16) node, 1 A2 Series (64GB x 8) node, or Atlas 300I Duo | [ModelScope](https://www.modelscope.cn/models/Qwen/Qwen3.6-35B-A3B) |
| `Qwen3.6-35B-A3B-w8a8` (quantized version) | 1 A3 Series (64GB x 16) node, 1 A2 Series (64GB x 8) node, or Atlas 300I Duo | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.6-35B-A3B-w8a8) |
| `Qwen3.6-35B-A3B-w4a8c8` (quantized version) | 1 A3 Series (64GB x 16) node | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.6-35B-A3B-w4a8c8) |
| `Qwen3.6-35B-A3B-w8a8-mxfp8` (quantized version) | 1 950DT Products (96GB x 8) node | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.6-35B-A3B-w8a8-mxfp8) |
| `Qwen3.6-35B-A3B-w8a8c8-mxfp8` (quantized version) | 1 950DT Products (96GB x 8) node | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.6-35B-A3B-w8a8c8-mxfp8) |
| `Qwen3.6-35B-A3B-w4a8-mxfp` (quantized version) | 1 950DT Products (96GB x 8) node | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.6-35B-A3B-w4a8-mxfp) |

!!! note

    The hardware requirements in the table above describe compatible node types, not the number of NPUs that one deployment must occupy. Only the NPUs selected by `ASCEND_RT_VISIBLE_DEVICES` are used.

    - The A2/A3 W8A8 example in [Section 5.1](#51-single-node-online-deployment) uses 2 NPUs with TP=2 and DP=1; it does not require all 8 NPUs of an A2 node or all 16 NPUs of an A3 node.
    - The 950DT Products example uses 1 NPU with TP=1 and DP=1.
    - Remaining NPUs on the node can be used by other model instances or workloads.

It is recommended to download the model weight to the shared directory of multiple nodes, such as `/root/.cache/`.

> **Path description**: Download the model weights to a directory of your choice and record it. Ensure the model path in the subsequent deployment command matches this directory.

## 4 Installation

### 4.1 Docker Image Installation {: #41-docker-image-installation }

{% include "getting_started/installation/ascend_docker_runtime.inc.md" %}

{% include "getting_started/installation/ascend_docker_runtime_glibc_warning.inc.md" %}

Refer to [using Docker](../../getting_started/installation.md#installation-ascend-docker-runtime) for the complete installation guide.

!!! note

    The 950DT Products container command exposes all eight NPU devices on the host to the container so that the examples can select any devices. It does not mean that a deployment must use all eight NPUs. The actual NPUs are selected with `ASCEND_RT_VISIBLE_DEVICES`. The A2 Series command exposes devices 0 and 1, matching the two-NPU example in [Section 5.1](#51-single-node-online-deployment).

=== "950DT Products"

    ```bash
    # Download the model weight to /root/.cache in advance.
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a5
    export NAME=vllm-ascend

    docker run --runtime=runc -u root -it --name $NAME --net=host --privileged=true --shm-size=2g \
      --device=/dev/davinci_manager --device=/dev/hisi_hdc --device=/dev/ummu --device=/dev/uburma \
      --device=/dev/davinci0 \
      --device=/dev/davinci1 \
      --device=/dev/davinci2 \
      --device=/dev/davinci3 \
      --device=/dev/davinci4 \
      --device=/dev/davinci5 \
      --device=/dev/davinci6 \
      --device=/dev/davinci7 \
      --pid=host \
      -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
      -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
      -v /root/host:/root/host  \
      -v /usr/local/sbin:/usr/local/sbin \
      -v /usr/local/dcmi:/usr/local/dcmi \
      -v /var/log/npu/:/usr/slog \
      -v /mnt:/mnt \
      -v /data:/data \
      -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
      -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
      -v /home/:/home/ \
      -v /etc/hixlep:/etc/hixlep \
      -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
      -v /etc/hccn.conf:/etc/hccn.conf \
      -v /lib/route.conf:/lib/route.conf:ro \
      -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
      -v /root/.cache:/root/.cache \
      $IMAGE \
      /bin/bash
    ```

=== "A3 Series"

    ```bash

    # Download the model weight to /root/.cache in advance.
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a3

    docker run -dit -u root \
      --name vllm-ascend \
      --device=/dev/davinci_manager \
      --device=/dev/devmm_svm \
      --device=/dev/hisi_hdc \
      -e ASCEND_RUNTIME_OPTIONS=NODRV \
      --privileged=true \
      -v /usr/local/Ascend/driver/:/usr/local/Ascend/driver/ \
      -v /usr/local/Ascend/firmware/:/usr/local/Ascend/firmware/ \
      -v /root:/root \
      -v /home:/home \
      -v /mnt/:/mnt/ \
      -v /data:/data \
      -v /usr/local/sbin/:/usr/local/sbin \
      -v /etc/ascend_install.info:/etc/ascend_install.info \
      --shm-size=1000g \
      --net=host \
      "$IMAGE" /bin/bash
    ```

=== "A2 Series"

    ```bash

    # Download the model weight to /root/.cache in advance.
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}
    export NAME=vllm-ascend

    docker run --rm \
      -e ASCEND_VISIBLE_DEVICES=0,1 \
      --name $NAME \
      --net=host \
      --shm-size=1g \
      -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
      -v /root/.cache:/root/.cache \
      -it $IMAGE bash
    ```

=== "Atlas 300I Duo"

    #### Standard container

    ```bash

    # Download the model weight to /root/.cache in advance.
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-310p

    docker run --rm \
    -e ASCEND_VISIBLE_DEVICES=0-7 \
    --name vllm-ascend \
    --shm-size=10g \
    -v /root/.cache:/root/.cache \
    -p 8080:8080 \
    -it $IMAGE bash
    ```

Initialize the CANN and ATB environments in each serving shell inside the container.
If the image does not initialize them automatically, source the CANN Toolkit and ATB
`set_env.sh` scripts from their respective installation directories. Then verify that
vLLM and vLLM Ascend can be imported:

```shell
python -c "import vllm, vllm_ascend; print('vllm and vllm_ascend are ready')"
```

### 4.2 Source Code Installation

You can also build and install `vllm-ascend` from source. Refer to [set up using Python](../../getting_started/installation.md#installation-software-environment).

!!! note

    For Atlas 300I Duo, source installation may pull in `triton` and `triton-ascend`. Uninstall them before running vLLM Ascend on Atlas 300I Duo:

    ```bash
    pip uninstall -y triton-ascend triton
    ```

## 5 Online Service Deployment {: #5-online-service-deployment }

### 5.1 Single-Node Online Deployment {: #51-single-node-online-deployment }

Single-node deployment runs both Prefill and Decode on the same node. `Qwen3.6-35B-A3B-w8a8` can be deployed on a node of type A3 Series (64GB x 16), A2 Series (64GB x 8), or Atlas 300I Duo. The A2/A3 example below uses two NPUs with TP=2 and DP=1, not the full node. `Qwen3.6-35B-A3B-w8a8-mxfp8` can be deployed on a single NPU of a 950DT Products (96GB x 8) node. The quantized versions need `--quantization ascend`.

=== "950DT Products"

    Run the following script to execute online inference with up to 135168 context length on a single NPU of a 950DT Products (96GB x 8) node using `Qwen3.6-35B-A3B-w8a8-mxfp8`.

    ```shell
    export VLLM_USE_MODELSCOPE=True
    export ASCEND_RT_VISIBLE_DEVICES=0
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export TASK_QUEUE_ENABLE=1

    vllm serve Eco-Tech/Qwen3.6-35B-A3B-w8a8-mxfp8 \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml \
      --host 0.0.0.0 \
      --port 8000 \
      --distributed-executor-backend mp \
      --served-model-name qwen3.6 \
      --trust-remote-code \
      --quantization ascend \
      --safetensors-load-strategy lazy \
      --tensor-parallel-size 1 \
      --data-parallel-size 1 \
      --max-model-len 135168 \
      --max-num-seqs 128 \
      --max-num-batched-tokens 4096 \
      --gpu-memory-utilization 0.90 \
      --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
      --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
      --additional-config '{"enable_cpu_binding": true, "ascend_compilation_config": {"enable_npugraph_ex": true, "enable_static_kernel": true, "enable_super_kernel":false}}' \
      --enable-prefix-caching
    ```

    !!! note

        When using the C8 weights (`Qwen3.6-35B-A3B-w8a8c8-mxfp8`), add the following option to the `vllm serve` deployment command:

        ```shell
        --kv-cache-dtype mxfp8
        ```

        Enabling static kernel generation can increase compilation time during startup. Wait for the service to finish graph capture and report that it is ready before sending requests.

    **Key parameters:**

    - `ASCEND_RT_VISIBLE_DEVICES=0`, `--tensor-parallel-size 1`, and `--data-parallel-size 1` run a single model instance on the selected NPU without tensor or data parallelism. Adjust the visible device according to the available NPUs.
    - `VLLM_USE_V2_MODEL_RUNNER=1` selects Model Runner V2 for this deployment example.
    - `--quantization ascend` enables Ascend quantization for the W8A8 MXFP8 model.
    - `--safetensors-load-strategy lazy` uses lazy loading for Safetensors model weights.
    - `--max-model-len 135168` sets the maximum input plus output length for a single request. Ensure enough KV cache is available for the required context length.
    - `--max-num-seqs 128` sets the maximum number of active requests scheduled concurrently. Reduce it if KV cache or graph capture memory is insufficient.
    - `--max-num-batched-tokens 4096` limits the number of tokens processed in one scheduler step. Increase it only after checking prefill throughput and activation memory usage.
    - `--gpu-memory-utilization 0.90` sets the fraction of device memory available to the model executor when calculating KV cache capacity. Reduce it if startup or runtime requests report OOM.
    - `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` enables MTP speculative decoding with three draft tokens per step. Tune the number of speculative tokens based on acceptance rate, request concurrency, and measured latency and throughput.
    - `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` enables full decode ACLGraph replay to reduce dispatch overhead.
    - `--additional-config` enables Ascend-native CPU binding with `enable_cpu_binding`. Its `ascend_compilation_config` enables npugraph_ex and static kernel generation; `enable_super_kernel:false` keeps Super Kernel disabled instead of inheriting the static kernel setting.
    - `--enable-prefix-caching` enables reuse of cached KV blocks for requests with shared prefixes. Monitor KV cache usage for long-context workloads.
    - For the C8 weight version, `--kv-cache-dtype mxfp8` selects MXFP8 KV cache storage.
    - `--enable-auto-tool-choice` and `--tool-call-parser qwen3_xml` enable automatic tool selection and parse Qwen tool calls into OpenAI-compatible `tool_calls` responses.

=== "A2 Series"

    ```shell
    # Load model from ModelScope to speed up download.
    export VLLM_USE_MODELSCOPE=True
    export HCCL_BUFFSIZE=1024
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export HCCL_OP_EXPANSION_MODE="AIV"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export TASK_QUEUE_ENABLE=1

    # Reduce memory fragmentation and avoid out-of-memory errors.
    echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
    sysctl -w vm.swappiness=0
    sysctl -w kernel.numa_balancing=0
    # Apply this optional tuning when the kernel exposes a writable setting.
    if [ -w /proc/sys/kernel/sched_migration_cost_ns ]; then
      sysctl -w kernel.sched_migration_cost_ns=50000 || true
    fi

    # Ensure the model path matches the directory recorded during download
    vllm serve Eco-Tech/Qwen3.6-35B-A3B-w8a8 \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml \
      --host 0.0.0.0 \
      --port 8000 \
      --distributed-executor-backend mp \
      --data-parallel-size 1 \
      --tensor-parallel-size 2 \
      --enable-expert-parallel \
      --quantization ascend \
      --served-model-name qwen3.6 \
      --max-num-seqs 128 \
      --max-model-len 135168 \
      --max-num-batched-tokens 16384 \
      --trust-remote-code \
      --safetensors-load-strategy lazy \
      --gpu-memory-utilization 0.90 \
      --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
      --enable-prefix-caching \
      --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}' \
      --additional-config '{"enable_cpu_binding": true, "multistream_overlap_shared_expert": true}'
    ```

    **Key parameters:**

    - `ASCEND_RT_VISIBLE_DEVICES=0,1`, `--tensor-parallel-size 2`, and `--data-parallel-size 1` run one model instance across two selected NPUs with tensor parallelism and one data-parallel group. This example occupies only 2 NPUs on the node; adjust `ASCEND_RT_VISIBLE_DEVICES`, `--tensor-parallel-size`, and `--data-parallel-size` according to the NPUs you want to allocate.
    - `VLLM_USE_V2_MODEL_RUNNER=1` selects Model Runner V2 for this deployment example.
    - `HCCL_BUFFSIZE=1024` sets the HCCL communication buffer size for this example.
    - `--enable-expert-parallel` enables expert parallelism for MoE layers.
    - `--safetensors-load-strategy lazy` uses lazy loading for Safetensors model weights.
    - The example keeps the model's native `bfloat16` dtype (from the model config, no `--dtype` override is needed).
    - `--max-model-len 135168` sets the maximum input plus output length for a single request. Ensure enough KV cache is available for the required context length.
    - `--max-num-seqs 128` sets the maximum number of active requests scheduled concurrently. Reduce it if KV cache or graph capture memory is insufficient.
    - `--max-num-batched-tokens 16384` limits the number of tokens processed in one scheduler step. Increase it only after checking prefill throughput and activation memory usage.
    - `--gpu-memory-utilization 0.90` sets the fraction of device memory available to the model executor when calculating KV cache capacity. Reduce it if startup or runtime requests report OOM.
    - `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` enables MTP speculative decoding with three draft tokens per step.
    - `--additional-config '{"enable_cpu_binding":true, "multistream_overlap_shared_expert": true}'` enables Ascend-native CPU binding and shared-expert computation overlap.
    - `--enable-prefix-caching` enables prefix caching. For long-context serving, monitor memory usage because prefix caching can increase KV cache pressure.
    - `--quantization ascend` enables Ascend quantization for the W8A8 model used in this example.
    - `--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'` enables the hybrid full and piecewise ACLGraph mode.
    - `--enable-auto-tool-choice` and `--tool-call-parser qwen3_xml` enable automatic tool selection and parse Qwen tool calls into OpenAI-compatible `tool_calls` responses.
=== "A3 Series"

    ```shell
    # Load model from ModelScope to speed up download.
    export VLLM_USE_MODELSCOPE=True
    export HCCL_BUFFSIZE=1024
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export HCCL_OP_EXPANSION_MODE="AIV"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export TASK_QUEUE_ENABLE=1

    # Reduce memory fragmentation and avoid out-of-memory errors.
    echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
    sysctl -w vm.swappiness=0
    sysctl -w kernel.numa_balancing=0
    # Apply this optional tuning when the kernel exposes a writable setting.
    if [ -w /proc/sys/kernel/sched_migration_cost_ns ]; then
      sysctl -w kernel.sched_migration_cost_ns=50000 || true
    fi

    # Ensure the model path matches the directory recorded during download
    vllm serve Eco-Tech/Qwen3.6-35B-A3B-w8a8 \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml \
      --host 0.0.0.0 \
      --port 8000 \
      --distributed-executor-backend mp \
      --data-parallel-size 1 \
      --tensor-parallel-size 2 \
      --enable-expert-parallel \
      --quantization ascend \
      --served-model-name qwen3.6 \
      --max-num-seqs 128 \
      --max-model-len 135168 \
      --max-num-batched-tokens 4096 \
      --trust-remote-code \
      --safetensors-load-strategy lazy \
      --gpu-memory-utilization 0.90 \
      --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
      --enable-prefix-caching \
      --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}' \
      --additional-config '{"enable_cpu_binding": true, "multistream_overlap_shared_expert": true}'
    ```

    **Key parameters:**

    - `ASCEND_RT_VISIBLE_DEVICES=0,1`, `--tensor-parallel-size 2`, and `--data-parallel-size 1` run one model instance across two selected NPUs with tensor parallelism and one data-parallel group. This example occupies only 2 NPUs on the node; adjust `ASCEND_RT_VISIBLE_DEVICES`, `--tensor-parallel-size`, and `--data-parallel-size` according to the NPUs you want to allocate.
    - `VLLM_USE_V2_MODEL_RUNNER=1` selects Model Runner V2 for this deployment example.
    - `HCCL_BUFFSIZE=1024` sets the HCCL communication buffer size for this example.
    - `--enable-expert-parallel` enables expert parallelism for MoE layers.
    - `--safetensors-load-strategy lazy` uses lazy loading for Safetensors model weights.
    - The example keeps the model's native `bfloat16` dtype (from the model config, no `--dtype` override is needed). `float16` is required only on Atlas 300I Duo.
    - `--max-model-len 135168` sets the maximum input plus output length for a single request. Ensure enough KV cache is available for the required context length.
    - `--max-num-seqs 128` sets the maximum number of active requests scheduled concurrently. Reduce it if KV cache or graph capture memory is insufficient.
    - `--max-num-batched-tokens 4096` limits the number of tokens processed in one scheduler step. Increase it only after checking prefill throughput and activation memory usage.
    - `--gpu-memory-utilization 0.90` sets the fraction of device memory available to the model executor when calculating KV cache capacity. Reduce it if startup or runtime requests report OOM.
    - `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` enables MTP speculative decoding with three draft tokens per step.
    - `--additional-config '{"enable_cpu_binding":true, "multistream_overlap_shared_expert": true}'` enables Ascend-native CPU binding and shared-expert computation overlap.
    - `--enable-prefix-caching` enables prefix caching. For long-context serving, monitor memory usage because prefix caching can increase KV cache pressure.
    - `--quantization ascend` enables Ascend quantization for the W8A8 model used in this example.
    - `--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'` enables the hybrid full and piecewise ACLGraph mode.
    - `--enable-auto-tool-choice` and `--tool-call-parser qwen3_xml` enable automatic tool selection and parse Qwen tool calls into OpenAI-compatible `tool_calls` responses.

=== "Atlas 300I Duo"

    ```shell
    export VLLM_USE_MODELSCOPE=True
    export ASCEND_RT_VISIBLE_DEVICES=0,1

    # Ensure the model path matches the directory recorded during download
    vllm serve Eco-Tech/Qwen3.6-35B-A3B-w8a8 \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml \
      --host 127.0.0.1 \
      --port 8080 \
      --distributed-executor-backend mp \
      --tensor-parallel-size 2 \
      --gpu-memory-utilization 0.90 \
      --max-num-seqs 16 \
      --served-model-name qwen3.6 \
      --dtype float16 \
      --additional-config '{"ascend_compilation_config": {"enable_npugraph_ex":false}}' \
      --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1,8]}' \
      --quantization ascend \
      --max-model-len 20480 \
      --no-enable-prefix-caching
    ```

    **Key parameters:**

    - `--tensor-parallel-size 2` maps the model across two Atlas inference devices. Adjust it together with `ASCEND_RT_VISIBLE_DEVICES` according to the available devices and memory.
    - `--dtype float16` is used for Atlas 300I Duo to match the Atlas inference execution path.
    - `--max-num-seqs 16` limits concurrent active requests to reduce KV cache and graph capture pressure on Atlas 300I Duo.
    - `--gpu-memory-utilization` controls KV cache capacity. Reduce it if startup or runtime requests report OOM.
    - `--additional-config` with `"ascend_compilation_config": {"enable_npugraph_ex": false}` is required because `enable_npugraph_ex` is not supported on Atlas 300I Duo.
    - `--compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1,8]}'` enables decode ACLGraph replay and explicitly limits capture sizes for Atlas 300I Duo.
    - `--no-enable-prefix-caching` is the default recommendation for this Atlas 300I Duo example to reduce memory pressure.
    - `--quantization ascend` enables Ascend quantization for the W8A8 model. Remove this option when deploying the BF16 model.
    - To enable MTP speculative decoding, use `--speculative-config '{"method": "mtp", "num_speculative_tokens": 1}'`. We recommend setting `num_speculative_tokens` to 1. If your usage scenario involves fewer than two concurrent requests, it is recommended to enable MTP. Otherwise, it is recommended not to enable MTP.
    - `--enable-auto-tool-choice` and `--tool-call-parser qwen3_xml` enable automatic tool selection and parse Qwen tool calls into OpenAI-compatible `tool_calls` responses.

Common Issues Tip: If the service fails to start, HBM is insufficient, or requests are not scheduled as expected, refer to [Public FAQs](../../faqs.md) first, and then check the model-specific FAQ in [Section 11](#11-faq).

**Service Verification:**

Loading the model weights and capturing graphs can take time, especially when static kernel generation is enabled in the 950DT example. Startup duration depends on storage speed and the selected configuration. Use the health check below to confirm that the service is ready.

Use the API port configured in the selected deployment command. For example, check the 950DT deployment from its serving node or container on port `8000`:

```shell
curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/health
```

For other deployments, use their configured API port. The Atlas 300I Duo example listens on `127.0.0.1:8080`, so run its check on the serving node or container. A healthy service returns HTTP `200`. If the check fails, inspect the startup log for errors and wait for initialization to finish. After the health check passes, use [Section 6](#6-functional-verification) to verify that the model generates a response.

### 5.2 Prefill-Decode Disaggregation

=== "950DT Products"

    <a id="52-prefill-decode-disaggregation-950dt-products"></a>
    <a id="52-950dt-products"></a>

    This example deploys one Prefill (P) and one Decode (D) service on two NPUs of a single 950DT host. Each service uses one NPU with TP=1 and DP=1: physical device 0 runs P and device 1 runs D. P processes the prompt and produces the KV cache; D retrieves it through `MooncakeConnectorV2` and generates the output. Clients send requests through the standard Pull proxy.

    | Service | Physical NPU | TP | DP | HTTP port | Mooncake port |
    | ------- | ------------ | -- | -- | --------- | ------------- |
    | Prefill | 0 | 1 | 1 | 30060 | 55440 |
    | Decode | 1 | 1 | 1 | 30050 | 56460 |

    Start two 950DT containers that can access devices 0 and 1, using the container setup in [Section 4.1](#41-docker-image-installation). Run the `docker run` command once for each container with a different `NAME`.

    The P and D scripts below use `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'` for automatic UB endpoint discovery. This requires HIXL 9.1.0 or later and supports the default UB super plane and supported UBG/UBoE fabrics. See the [950PR&950DT communication configuration guide](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/features/pd_disaggregation_mooncake_multi_node.md#950pr950dt-products-communication-configuration) for the CANN prerequisites and protocol configuration.

    For Host RoCE, or if HIXL cannot discover the hardware topology, use the manual configuration in that guide instead. Prepare `/etc/hixlep/ub_endpoint_npu_0.json` and `/etc/hixlep/ub_endpoint_npu_1.json` on the host for physical devices 0 and 1. The Section 4.1 Docker command mounts `/etc/hixlep` into both containers. Remove the `ASCEND_LOCAL_COMM_RES` export from both scripts and add `"ascend_local_comm_res_path": "/etc/hixlep"` to the existing `kv_connector_extra_config` object in each `--kv-transfer-config`, alongside the `prefill` and `decode` topology settings. For Host RoCE, also follow the guide's container device and library requirements.

    Run P and D in separate terminals inside the two containers. Both services use the same service NIC, service IP, and `Eco-Tech/Qwen3.6-35B-A3B-w8a8-mxfp8` model. If using the C8 quantized weights `Eco-Tech/Qwen3.6-35B-A3B-w8a8c8-mxfp8` instead, replace the model ID in both launch commands, add `--kv-cache-dtype mxfp8`, and use the recommended `MooncakeConnectorV2`. Their HTTP and Mooncake ports differ, and their NPU assignments must not overlap. Set `nic_name` and `local_ip` to values for the host. The scripts load the model from ModelScope and use Model Runner V2.

    <a id="521-prefill-service"></a>

    #### Prefill Service {: #52-950dt-prefill-service }

    Create `run_p.sh` inside the Prefill container and set its NIC and IP. This service uses device 0, TP=1, DP=1, and HTTP port `30060`.

    ```bash
    #!/usr/bin/env bash
    set -euo pipefail

    nic_name="<SERVICE_NIC>"
    local_ip="<LOCAL_SERVICE_IP>"

    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_USE_MODELSCOPE=True
    export ASCEND_RT_VISIBLE_DEVICES=0
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export TASK_QUEUE_ENABLE=1

    export IP_ADDRESS="$local_ip"
    export NETWORK_CARD_NAME="$nic_name"
    export HCCL_IF_IP="$local_ip"
    export GLOO_SOCKET_IFNAME="$nic_name"
    export TP_SOCKET_IFNAME="$nic_name"
    export HCCL_SOCKET_IFNAME="$nic_name"
    export HCCL_BUFFSIZE=1024
    export HCCL_EXEC_TIMEOUT=3600
    export HCCL_CONNECT_TIMEOUT=120
    export VLLM_HOST_IP="$local_ip"
    export VLLM_KV_CACHE_LAYOUT=HND
    if ! mooncake_dir="$(python3 -c 'import mooncake; print(mooncake.__path__[0])')" ||
       [ ! -d "$mooncake_dir" ]; then
      printf '%s\n' 'Could not find the installed Mooncake package directory.' >&2
      exit 1
    fi
    export LD_LIBRARY_PATH="${mooncake_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

    vllm serve Eco-Tech/Qwen3.6-35B-A3B-w8a8-mxfp8 \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml \
      --host "$local_ip" \
      --port 30060 \
      --distributed-executor-backend mp \
      --served-model-name qwen3.6 \
      --trust-remote-code \
      --quantization ascend \
      --safetensors-load-strategy lazy \
      --tensor-parallel-size 1 \
      --data-parallel-size 1 \
      --data-parallel-size-local 1 \
      --max-model-len 262144 \
      --max-num-seqs 128 \
      --max-num-batched-tokens 65535 \
      --gpu-memory-utilization 0.90 \
      --seed 1024 \
      --use-replayssm \
      --enable-prefix-caching \
      --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
      --compilation-config '{"mode":3,"cudagraph_mode":"PIECEWISE"}' \
      --additional-config '{
        "enable_cpu_binding": true,
        "ascend_compilation_config": {
          "enable_npugraph_ex": true,
          "enable_static_kernel": false,
          "enable_super_kernel": false
        }
      }' \
      --kv-transfer-config '{
        "kv_connector": "MooncakeConnectorV2",
        "kv_buffer_device": "npu",
        "kv_role": "kv_producer",
        "kv_port": "55440",
        "engine_id": "4",
        "kv_connector_extra_config": {
          "prefill": {"dp_size": 1, "tp_size": 1},
          "decode": {"dp_size": 1, "tp_size": 1}
        }
      }'
    ```

    Run the script in the first terminal:

    ```bash
    bash run_p.sh
    ```

    When the Prefill service starts, its terminal output includes lines similar to these. The process ID varies between runs:

    ```output
    INFO:     Started server process [1817626]
    INFO:     Waiting for application startup.
    INFO:     Application startup complete.
    ```

    <a id="522-decode-service"></a>

    #### Decode Service {: #52-950dt-decode-service }

    Create `run_d.sh` inside the Decode container. Set the same NIC and IP as P. D uses device 1, TP=1, DP=1, and HTTP port `30050`. It is a separate service instance, so no cross-node DP rank or DP RPC port is needed.

    ```bash
    #!/usr/bin/env bash
    set -euo pipefail

    nic_name="<SERVICE_NIC>"
    local_ip="<LOCAL_SERVICE_IP>"

    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_USE_MODELSCOPE=True
    export ASCEND_RT_VISIBLE_DEVICES=1
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export TASK_QUEUE_ENABLE=1

    export IP_ADDRESS="$local_ip"
    export NETWORK_CARD_NAME="$nic_name"
    export HCCL_IF_IP="$local_ip"
    export GLOO_SOCKET_IFNAME="$nic_name"
    export TP_SOCKET_IFNAME="$nic_name"
    export HCCL_SOCKET_IFNAME="$nic_name"
    export HCCL_BUFFSIZE=1024
    export HCCL_EXEC_TIMEOUT=3600
    export HCCL_CONNECT_TIMEOUT=120
    export VLLM_HOST_IP="$local_ip"
    export VLLM_KV_CACHE_LAYOUT=HND
    if ! mooncake_dir="$(python3 -c 'import mooncake; print(mooncake.__path__[0])')" ||
       [ ! -d "$mooncake_dir" ]; then
      printf '%s\n' 'Could not find the installed Mooncake package directory.' >&2
      exit 1
    fi
    export LD_LIBRARY_PATH="${mooncake_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

    vllm serve Eco-Tech/Qwen3.6-35B-A3B-w8a8-mxfp8 \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml \
      --host "$local_ip" \
      --port 30050 \
      --distributed-executor-backend mp \
      --served-model-name qwen3.6 \
      --trust-remote-code \
      --quantization ascend \
      --safetensors-load-strategy lazy \
      --tensor-parallel-size 1 \
      --data-parallel-size 1 \
      --data-parallel-size-local 1 \
      --max-model-len 262144 \
      --max-num-seqs 128 \
      --max-num-batched-tokens 300 \
      --gpu-memory-utilization 0.90 \
      --seed 1024 \
      --use-replayssm \
      --enable-prefix-caching \
      --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
      --additional-config '{
        "enable_cpu_binding": true,
        "ascend_compilation_config": {
          "enable_npugraph_ex": true,
          "enable_static_kernel": false,
          "enable_super_kernel": false
        },
        "scheduler_config": {"recompute_scheduler_enable": true}
      }' \
      --kv-transfer-config '{
        "kv_connector": "MooncakeConnectorV2",
        "kv_buffer_device": "npu",
        "kv_role": "kv_consumer",
        "kv_port": "56460",
        "engine_id": "6",
        "kv_connector_extra_config": {
          "prefill": {"dp_size": 1, "tp_size": 1},
          "decode": {"dp_size": 1, "tp_size": 1}
        }
      }'
    ```

    Run the script in the second terminal:

    ```bash
    bash run_d.sh
    ```

    When the Decode service starts, its terminal output includes lines similar to these. The process ID varies between runs:

    ```output
    INFO:     Started server process [1817724]
    INFO:     Waiting for application startup.
    INFO:     Application startup complete.
    ```

    <a id="523-proxy-and-functional-verification"></a>

    #### Proxy and Functional Verification {: #52-950dt-proxy-and-functional-verification }

    After P and D are ready, run the standard Pull proxy for `MooncakeConnectorV2` in another terminal in the Prefill container. The script is at [`examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py`](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py), relative to the repository root. Enter its directory before starting the proxy. P, D, and the proxy share the service IP and use different HTTP ports:

    ```bash
    #!/usr/bin/env bash
    set -euo pipefail
    cd /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1
    LOCAL_SERVICE_IP="<LOCAL_SERVICE_IP>"

    python3 load_balance_proxy_server_example.py \
      --prefiller-hosts "$LOCAL_SERVICE_IP" \
      --prefiller-ports 30060 \
      --decoder-hosts "$LOCAL_SERVICE_IP" \
      --decoder-ports 30050 \
      --host "$LOCAL_SERVICE_IP" \
      --port 8000
    ```

    Alternatively, use the MindIE-Motor Coordinator as the inference proxy for PD disaggregation.

    ```bash
    LOCAL_SERVICE_IP="<LOCAL_SERVICE_IP>"

    python3 -m coord \
        --host "${LOCAL_SERVICE_IP}" \
        --port 8000 \
        --prefill "${LOCAL_SERVICE_IP}:30060" \
        --decode "${LOCAL_SERVICE_IP}:30050"
    ```

    Send client requests to `http://<LOCAL_SERVICE_IP>:8000`. The proxy backends use the P and D **HTTP ports**, not the Mooncake KV transfer ports.

    Check all three HTTP endpoints, then send a generation request through the proxy:

    ```bash
    curl -f "http://<LOCAL_SERVICE_IP>:30060/health"
    curl -f "http://<LOCAL_SERVICE_IP>:30050/health"
    curl -f "http://<LOCAL_SERVICE_IP>:8000/healthcheck"

    curl "http://<LOCAL_SERVICE_IP>:8000/v1/completions" \
      -H "Content-Type: application/json" \
      -d '{"model":"qwen3.6","prompt":"The future of AI is","max_tokens":50,"temperature":0}'
    ```

    HTTP health checks confirm only that the processes are ready; they do not verify KV transfer. First check that a short, non-streaming request returns nonempty, coherent output. Then test repeated requests, concurrency, streaming, and an accuracy baseline. Inspect the P, D, and proxy logs for transfer errors and the responses for empty results or abnormal repetition.

    **Key settings in this example:**

    - Both services use `--served-model-name qwen3.6` and MTP with three speculative tokens.
    - P and D each use DP=1 and TP=1, so both `kv_connector_extra_config` blocks specify `prefill: DP1/TP1` and `decode: DP1/TP1`. P is the `kv_producer`; D is the `kv_consumer`.
    - P sets `--max-num-batched-tokens 65535` and D sets `300`. Both enable prefix caching. Tune batching against request lengths, concurrency, KV cache use, and TTFT/TPOT.
    - Both set `--max-model-len 262144` and enable `--use-replayssm`.
    - Both use Model Runner V2 and MTP. P uses `PIECEWISE`; D uses `FULL_DECODE_ONLY`.

=== "A2 Series"

    <a id="52-a2-series"></a>

    This example deploys one Prefill (P) and one Decode (D) service on a single A2 host. P runs on one NPU with TP=1 and DP=1; D runs on two NPUs with TP=1 and DP=2. P processes the prompt and produces the KV cache; D retrieves it through `MooncakeConnectorV2` and generates the output. Clients send requests through the standard Pull proxy.

    | Service | Physical NPU | TP | DP | HTTP port | Mooncake port |
    | ------- | ------------ | -- | -- | --------- | ------------- |
    | Prefill | 0 | 1 | 1 | 30080 | 55450 |
    | Decode | 1,2 | 1 | 2 | 30070 | 56470 |

    Use the bundled Mooncake library and prepare A2 communication according to the [Mooncake PD guide](../features/pd_disaggregation_mooncake_multi_node.md). The 950PR/950DT HIXL endpoint files and `ascend_local_comm_res_path` are not needed for this A2 example. Use matching vLLM, vLLM Ascend, CANN, and Mooncake versions on both sides.

    Start an A2 container that can access devices 0,1,2, using the container setup in [Section 4.1](#41-docker-image-installation). To run the proxy inside that container, add the following bind mounts to the `docker run` command, pointing to a host checkout that matches the installed vLLM Ascend version:

    ```bash
    -v /path/to/vllm-ascend:/workspace/vllm-ascend \
    -v /path/to/weights:/mnt/share/weight:ro \
    ```

    Run P and D in separate terminals inside the container. Both services use the same service NIC, service IP, and `/mnt/share/weight/Qwen3.6-35B-A3B-w8a8` model; their HTTP and Mooncake ports differ, and their NPU assignments must not overlap. Set `nic_name` and `local_ip` to values for the host. Download the W8A8 weights from Section 3.1 into the mounted weight directory first. Both services use Model Runner V2. Keep all service ports available.

    #### A2 Prefill Service

    Create `run_p.sh` inside the A2 container and set its NIC and IP. This service uses device 0, TP=1, DP=1, and HTTP port `30080`.

    ```bash
    #!/usr/bin/env bash
    set -eo pipefail

    if command -v conda >/dev/null 2>&1 && [ "${CONDA_SHLVL:-0}" -gt 0 ]; then
      conda deactivate
    fi

    nic_name="<SERVICE_NIC>"
    local_ip="<LOCAL_SERVICE_IP>"

    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_FASTOKENS=1
    export ASCEND_RT_VISIBLE_DEVICES=0
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export TASK_QUEUE_ENABLE=1

    export IP_ADDRESS="$local_ip"
    export NETWORK_CARD_NAME="$nic_name"
    export HCCL_IF_IP="$local_ip"
    export GLOO_SOCKET_IFNAME="$nic_name"
    export TP_SOCKET_IFNAME="$nic_name"
    export HCCL_SOCKET_IFNAME="$nic_name"
    export HCCL_BUFFSIZE=1024
    export HCCL_EXEC_TIMEOUT=3600
    export HCCL_CONNECT_TIMEOUT=120
    export VLLM_HOST_IP="$local_ip"
    export VLLM_KV_CACHE_LAYOUT=HND
    if ! mooncake_dir="$(python3 -c 'import mooncake; print(mooncake.__path__[0])')"; then
      printf '%s\n' 'Could not find the installed Mooncake package directory.' >&2
      exit 1
    fi
    export LD_LIBRARY_PATH="${mooncake_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

    vllm serve /mnt/share/weight/Qwen3.6-35B-A3B-w8a8 \
      --host "$local_ip" \
      --port 30080 \
      --served-model-name qwen3.6 \
      --tokenizer /mnt/share/weight/Qwen3.6-35B-A3B-w8a8 \
      --trust-remote-code \
      --quantization ascend \
      --allowed-local-media-path /mnt/mmmu-pro \
      --tensor-parallel-size 1 \
      --data-parallel-size 1 \
      --max-model-len 262144 \
      --max-num-seqs 128 \
      --max-num-batched-tokens 16384 \
      --gpu-memory-utilization 0.90 \
      --seed 1024 \
      --enable-prefix-caching \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml \
      --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
      --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
      --additional-config '{
        "enable_cpu_binding": true,
        "enable_fused_mc2": 0,
        "enable_flashcomm1": true,
        "multistream_overlap_shared_expert": true,
        "ascend_compilation_config": {
          "enable_npugraph_ex": true,
          "enable_static_kernel": false,
          "enable_super_kernel": false
        }
      }' \
      --distributed-executor-backend mp \
      --no-disable-hybrid-kv-cache-manager \
      --kv-transfer-config '{
      "kv_connector": "MooncakeConnectorV2",
      "kv_buffer_device": "npu",
      "kv_role": "kv_producer",
      "kv_port": "55450",
      "engine_id": "5",
      "kv_connector_extra_config": {
        "prefill": {
          "dp_size": 1,
          "tp_size": 1
        },
        "decode": {
          "dp_size": 2,
          "tp_size": 1
        }
      }
    }'
    ```


    Run the script in the first terminal:

    ```bash
    bash run_p.sh
    ```

    If the Prefill service starts successfully, information similar to the following example is displayed (the process ID varies):

    ```output
    INFO:     Started server process [44611]
    INFO:     Waiting for application startup.
    INFO:     Application startup complete.
    ```

    In another terminal, replace `<LOCAL_SERVICE_IP>` with the configured service IP and check the Prefill HTTP endpoint:

    ```bash
    curl -fsS -o /dev/null -w '%{http_code}\n' "http://<LOCAL_SERVICE_IP>:30080/health"
    ```

    A ready service returns HTTP `200`. This checks process readiness only; verify generation and KV transfer through the proxy in the A2 Proxy and Functional Verification section. If P does not become ready, check the visible NPU, the NIC and `local_ip` mapping, HTTP port `30080`, Mooncake port `55450`, and A2 communication setup.

    #### A2 Decode Service

    Create `run_d.sh` inside the same A2 container. Set the same NIC and IP as P. D uses devices 1,2, TP=1, DP=2, and HTTP port `30070`. It is a separate service instance, so no cross-node DP rank or DP RPC port is needed.

    ```bash
    #!/usr/bin/env bash
    set -eo pipefail

    if command -v conda >/dev/null 2>&1 && [ "${CONDA_SHLVL:-0}" -gt 0 ]; then
      conda deactivate
    fi

    nic_name="<SERVICE_NIC>"
    local_ip="<LOCAL_SERVICE_IP>"

    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_FASTOKENS=1
    export ASCEND_RT_VISIBLE_DEVICES=1,2
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export TASK_QUEUE_ENABLE=1

    export IP_ADDRESS="$local_ip"
    export NETWORK_CARD_NAME="$nic_name"
    export HCCL_IF_IP="$local_ip"
    export GLOO_SOCKET_IFNAME="$nic_name"
    export TP_SOCKET_IFNAME="$nic_name"
    export HCCL_SOCKET_IFNAME="$nic_name"
    export HCCL_BUFFSIZE=1024
    export HCCL_EXEC_TIMEOUT=3600
    export HCCL_CONNECT_TIMEOUT=120
    export VLLM_HOST_IP="$local_ip"
    export VLLM_KV_CACHE_LAYOUT=HND
    if ! mooncake_dir="$(python3 -c 'import mooncake; print(mooncake.__path__[0])')"; then
      printf '%s\n' 'Could not find the installed Mooncake package directory.' >&2
      exit 1
    fi
    export LD_LIBRARY_PATH="${mooncake_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

    vllm serve /mnt/share/weight/Qwen3.6-35B-A3B-w8a8 \
      --data-parallel-size 2 \
      --tensor-parallel-size 1 \
      --host "$local_ip" \
      --port 30070 \
      --served-model-name qwen3.6 \
      --tokenizer /mnt/share/weight/Qwen3.6-35B-A3B-w8a8 \
      --trust-remote-code \
      --quantization ascend \
      --allowed-local-media-path /mnt/mmmu-pro \
      --max-model-len 262144 \
      --max-num-seqs 128 \
      --max-num-batched-tokens 16384 \
      --gpu-memory-utilization 0.90 \
      --seed 1024 \
      --enable-prefix-caching \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml \
      --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
      --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
      --additional-config '{
        "enable_cpu_binding": true,
        "enable_fused_mc2": 0,
        "enable_flashcomm1": true,
        "multistream_overlap_shared_expert": true,
        "ascend_compilation_config": {
          "enable_npugraph_ex": true,
          "enable_static_kernel": false,
          "enable_super_kernel": false
        }
      }' \
      --distributed-executor-backend mp \
      --no-disable-hybrid-kv-cache-manager \
      --kv-transfer-config '{
      "kv_connector": "MooncakeConnectorV2",
      "kv_buffer_device": "npu",
      "kv_role": "kv_consumer",
      "kv_port": "56470",
      "engine_id": "7",
      "kv_connector_extra_config": {
        "prefill": {
          "dp_size": 1,
          "tp_size": 1
        },
        "decode": {
          "dp_size": 2,
          "tp_size": 1
        }
      }
    }'
    ```


    Run the script in the second terminal:

    ```bash
    bash run_d.sh
    ```

    If the Decode service starts successfully, information similar to the following example is displayed (the process ID varies):

    ```output
    INFO:     Started server process [44612]
    INFO:     Waiting for application startup.
    INFO:     Application startup complete.
    ```

    In another terminal, replace `<LOCAL_SERVICE_IP>` with the configured service IP and check the Decode HTTP endpoint:

    ```bash
    curl -fsS -o /dev/null -w '%{http_code}\n' "http://<LOCAL_SERVICE_IP>:30070/health"
    ```

    A ready service returns HTTP `200`. This checks process readiness only; verify generation and KV transfer through the proxy in the A2 Proxy and Functional Verification section. If D does not become ready, check the visible NPU, the NIC and `local_ip` mapping, HTTP port `30070`, Mooncake port `56470`, and A2 communication setup.

    #### A2 Proxy and Functional Verification {: #52-a2-proxy-and-functional-verification }

    After P and D are ready, run the standard Pull proxy for `MooncakeConnectorV2` in a third terminal in the container. The script is at [`examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py`](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py), relative to the repository root. With the bind mount above, enter its directory before starting the proxy. P, D, and the proxy share the service IP and use different HTTP ports:

    ```bash
    cd /workspace/vllm-ascend/examples/disaggregated_prefill_v1
    LOCAL_SERVICE_IP="<LOCAL_SERVICE_IP>"

    python3 load_balance_proxy_server_example.py \
      --prefiller-hosts "$LOCAL_SERVICE_IP" \
      --prefiller-ports 30080 \
      --decoder-hosts "$LOCAL_SERVICE_IP" \
      --decoder-ports 30070 \
      --host "$LOCAL_SERVICE_IP" \
      --port 8000
    ```

    Send client requests to `http://<LOCAL_SERVICE_IP>:8000`. The proxy backends use the P and D **HTTP ports**, not the Mooncake KV transfer ports.

    Check all three HTTP endpoints, then send a generation request through the proxy:

    ```bash
    curl -f "http://<LOCAL_SERVICE_IP>:30080/health"
    curl -f "http://<LOCAL_SERVICE_IP>:30070/health"
    curl -f "http://<LOCAL_SERVICE_IP>:8000/healthcheck"

    curl "http://<LOCAL_SERVICE_IP>:8000/v1/completions" \
      -H "Content-Type: application/json" \
      -d '{"model":"qwen3.6","prompt":"The future of AI is","max_tokens":50,"temperature":0}'
    ```

    HTTP health checks confirm only that the processes are ready; they do not verify KV transfer. First check that a short, non-streaming request returns nonempty, coherent output. Then test repeated requests, concurrency, streaming, and an accuracy baseline. Inspect the P, D, and proxy logs for transfer errors and the responses for empty results or abnormal repetition.

    **Key settings in this example:**

    - Both services use `--served-model-name qwen3.6`, matching the request and evaluation examples in Sections 6 and 7.2. They use `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`, consistent with Section 9.3.
    - P uses DP=1/TP=1 and D uses DP=2/TP=1, so both `kv_connector_extra_config` blocks specify `prefill: DP1/TP1` and `decode: DP2/TP1`. P is the `kv_producer`; D is the `kv_consumer`.
    - Both use `--max-model-len 262144` and `--max-num-batched-tokens 16384` as the initial A2 PD setting. Both PD services enable prefix caching. Tune batching against request lengths, concurrency, KV cache use, and TTFT/TPOT.
    - Both enable FlashComm1 with `enable_flashcomm1: true` and keep expert parallelism disabled.
    - Both use Model Runner V2 and MTP, the `FULL_AND_PIECEWISE` mode with `enable_npugraph_ex=true`, and the hybrid KV cache manager enabled.

=== "A3 Series"

    <a id="53-prefill-decode-disaggregation"></a>
    <a id="52-a3-series"></a>

    This single-host Atlas A3 example serves the [Qwen3.6-35B-A3B W4A8C8 checkpoint](https://www.modelscope.cn/models/Eco-Tech/Qwen3.6-35B-A3B-w4a8c8) with INT8 KV cache. Two independent Prefill instances each use TP1/DP1 on one die. Decode uses TP1 and external-load-balanced DP2, with one die and one HTTP endpoint per rank.

    | Role | Die | TP | DP rank | HTTP port | Mooncake KV base port |
    | --- | --- | --- | --- | --- | --- |
    | Prefill 0 | 0 | 1 | 0 (independent DP1 instance) | 30060 | 55440 |
    | Prefill 1 | 1 | 1 | 0 (independent DP1 instance) | 30061 | 55540 |
    | Decode 0 | 2 | 1 | 0 of 2 | 30050 | 56460 |
    | Decode 1 | 3 | 1 | 1 of 2 | 30051 | 56460 |

    Before starting:

    - Prepare the A3 container and initialize each serving shell as described in [Section 4.1](#41-docker-image-installation). Use an image that supports INT8 KV cache for this checkpoint, and expose dies `0` through `3`.
    - Follow the [Mooncake component setup](../features/pd_disaggregation_mooncake_single_node.md#4-mooncake-component-preparation). Mount a vLLM Ascend checkout matching the installed version for the proxy, for example with `-v /path/to/vllm-ascend:/workspace/vllm-ascend`.
    - Replace `<LOCAL_SERVICE_IP>` with the service IP. In the worker scripts, set `<SERVICE_NETWORK_INTERFACE>` to the interface that owns this IP inside the container.
    - Download the W4A8C8 checkpoint from [Section 3.1](#31-model-weight) and set `<YOUR_MODEL_PATH>` in both launchers to the same checkpoint directory inside the container. For example, download it under `/root/.cache/`, which the A3 Docker command in [Section 4.1](#41-docker-image-installation) mounts into the container. To download from ModelScope at launch, set `model` to `Eco-Tech/Qwen3.6-35B-A3B-w4a8c8` instead and ensure the container can reach ModelScope.

    <a id="531-prefill-service"></a>

    #### Prefill Service {: #52-a3-prefill-service }

    Save the following as `run_p.sh`. Run `bash run_p.sh 0` and `bash run_p.sh 1` in separate terminals. The argument selects a Prefill instance. Each instance has its own HTTP and Mooncake ports and engine ID.

    ```bash
    #!/usr/bin/env bash
    set -eo pipefail

    local_ip="<LOCAL_SERVICE_IP>"
    nic_name="<SERVICE_NETWORK_INTERFACE>"
    # Set this to the local W4A8C8 checkpoint directory downloaded in Section 3.1.
    model="<YOUR_MODEL_PATH>"

    case "${1:-}" in
      0) die=0; http_port=30060; kv_port=55440; engine_id=p0 ;;
      1) die=1; http_port=30061; kv_port=55540; engine_id=p1 ;;
      *) echo "Usage: bash run_p.sh {0|1}" >&2; exit 2 ;;
    esac

    unset http_proxy https_proxy ftp_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY all_proxy
    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_FASTOKENS=1
    export no_proxy="$local_ip,localhost,127.0.0.1"
    export NO_PROXY="$no_proxy"
    export VLLM_USE_MODELSCOPE=True
    export ASCEND_RT_VISIBLE_DEVICES="$die"
    export IP_ADDRESS="$local_ip" VLLM_HOST_IP="$local_ip" HCCL_IF_IP="$local_ip"
    export NETWORK_CARD_NAME="$nic_name" HCCL_SOCKET_IFNAME="$nic_name"
    export GLOO_SOCKET_IFNAME="$nic_name" TP_SOCKET_IFNAME="$nic_name"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib"
    export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_KV_CACHE_LAYOUT=HND
    export VLLM_ENGINE_READY_TIMEOUT_S=36000 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_PROC_BIND=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TASK_QUEUE_ENABLE=1

    kv_config=$(cat <<EOF
    {
      "kv_connector": "MooncakeConnectorV2",
      "kv_role": "kv_producer",
      "kv_buffer_device": "npu",
      "kv_port": $kv_port,
      "engine_id": "$engine_id",
      "kv_connector_extra_config": {
        "use_ascend_direct": true,
        "prefill": {"dp_size": 1, "tp_size": 1},
        "decode": {"dp_size": 2, "tp_size": 1}
      }
    }
    EOF
    )

    vllm serve "$model" \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml \
      --host "$local_ip" \
      --port "$http_port" \
      --served-model-name qwen3.6-35b \
      --trust-remote-code \
      --quantization ascend \
      --tensor-parallel-size 1 \
      --data-parallel-size 1 \
      --max-model-len 262144 \
      --max-num-seqs 128 \
      --max-num-batched-tokens 32768 \
      --gpu-memory-utilization 0.90 \
      --seed 1024 \
      --enable-chunked-prefill \
      --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}' \
      --distributed-executor-backend mp \
      --no-disable-hybrid-kv-cache-manager \
      --kv-cache-dtype int8 \
      --compilation-config '{"cudagraph_mode":"PIECEWISE"}' \
      --kv-transfer-config "$kv_config" \
      --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":0,"enable_flashcomm1":false,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'
    ```

    <a id="532-decode-service"></a>

    #### Decode Service {: #52-a3-decode-service }

    Save the following as `run_d.sh`. Run `bash run_d.sh 0` and `bash run_d.sh 1` in separate terminals to start both ranks in the same DP2 group. Both ranks share the DP RPC address and port `39550`. Mooncake applies the rank offset to the shared KV base port `56460`.

    ```bash
    #!/usr/bin/env bash
    set -eo pipefail

    local_ip="<LOCAL_SERVICE_IP>"
    nic_name="<SERVICE_NETWORK_INTERFACE>"
    # Set this to the local W4A8C8 checkpoint directory downloaded in Section 3.1.
    model="<YOUR_MODEL_PATH>"

    dp_rank="${1:-}"
    dp_rpc_port=39550

    case "$dp_rank" in
      0) die=2; http_port=30050 ;;
      1) die=3; http_port=30051 ;;
      *) echo "Usage: bash run_d.sh {0|1}" >&2; exit 2 ;;
    esac

    unset http_proxy https_proxy ftp_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY all_proxy
    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_FASTOKENS=1
    export no_proxy="$local_ip,localhost,127.0.0.1"
    export NO_PROXY="$no_proxy"
    export VLLM_USE_MODELSCOPE=True
    export ASCEND_RT_VISIBLE_DEVICES="$die"
    export IP_ADDRESS="$local_ip" VLLM_HOST_IP="$local_ip" HCCL_IF_IP="$local_ip"
    export NETWORK_CARD_NAME="$nic_name" HCCL_SOCKET_IFNAME="$nic_name"
    export GLOO_SOCKET_IFNAME="$nic_name" TP_SOCKET_IFNAME="$nic_name"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib"
    export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_KV_CACHE_LAYOUT=HND
    export VLLM_ENGINE_READY_TIMEOUT_S=36000 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_PROC_BIND=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TASK_QUEUE_ENABLE=1

    kv_config=$(cat <<EOF
    {
      "kv_connector": "MooncakeConnectorV2",
      "kv_role": "kv_consumer",
      "kv_buffer_device": "npu",
      "kv_port": 56460,
      "engine_id": "d${dp_rank}",
      "kv_connector_extra_config": {
        "use_ascend_direct": true,
        "prefill": {"dp_size": 1, "tp_size": 1},
        "decode": {"dp_size": 2, "tp_size": 1}
      }
    }
    EOF
    )

    vllm serve "$model" \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml \
      --host "$local_ip" \
      --port "$http_port" \
      --served-model-name qwen3.6-35b \
      --trust-remote-code \
      --quantization ascend \
      --tensor-parallel-size 1 \
      --data-parallel-size 2 \
      --data-parallel-size-local 1 \
      --data-parallel-rank "$dp_rank" \
      --data-parallel-address "$local_ip" \
      --data-parallel-rpc-port "$dp_rpc_port" \
      --api-server-count 1 \
      --max-model-len 262144 \
      --max-num-seqs 128 \
      --max-num-batched-tokens 512 \
      --gpu-memory-utilization 0.90 \
      --seed 1024 \
      --enable-chunked-prefill \
      --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}' \
      --distributed-executor-backend mp \
      --no-disable-hybrid-kv-cache-manager \
      --kv-cache-dtype int8 \
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
      --kv-transfer-config "$kv_config" \
      --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":0,"enable_flashcomm1":false,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'
    ```

    <a id="533-proxy-and-functional-verification"></a>

    #### Proxy and Functional Verification {: #52-a3-proxy-and-functional-verification }

    Save the following as `run_proxy.sh` and run it from the vLLM Ascend repository root in a separate terminal. The script checks that all four HTTP endpoints respond before starting the proxy on port `8000`. Confirm that each response lists `qwen3.6-35b`. If a probe fails, wait for the worker to become ready and rerun the script.

    ```bash
    #!/usr/bin/env bash
    set -eo pipefail

    local_ip="<LOCAL_SERVICE_IP>"

    unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY all_proxy ALL_PROXY
    export no_proxy="localhost,127.0.0.1,${local_ip}"
    export NO_PROXY="${no_proxy}"

    for port in 30060 30061 30050 30051; do
        curl --fail --noproxy '*' "http://${local_ip}:${port}/v1/models" || exit 1
    done

    python3 examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
        --host 0.0.0.0 --port 8000 \
        --prefiller-hosts "${local_ip}" "${local_ip}" \
        --prefiller-ports 30060 30061 \
        --decoder-hosts "${local_ip}" "${local_ip}" \
        --decoder-ports 30050 30051
    ```

    Alternatively, use the MindIE-Motor Coordinator as the inference proxy for PD disaggregation.

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"

    python3 -m coord \
        --host "${local_ip}" \
        --port 8000 \
        --prefill "${local_ip}:30060" \
        --prefill "${local_ip}:30061" \
        --decode "${local_ip}:30050,30051"
    ```

    Send a short request through the proxy:

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    curl --fail --noproxy '*' "http://${local_ip}:8000/v1/completions" \
        -H 'Content-Type: application/json' \
        -d '{"model":"qwen3.6-35b","prompt":"The future of AI is","max_tokens":50,"temperature":0}'
    ```

    Check that the response contains generated text and inspect the Prefill and Decode logs for a successful Mooncake KV transfer.

    **Key settings in this example:**

    - Adjust the ratio of Prefill instances to Decode replicas to suit your workload. Start with DP1 for each independent Prefill instance and DP2 for each Decode group.
    - Use `PIECEWISE` graph mode for Prefill and `FULL_DECODE_ONLY` for Decode.
    - When changing the deployment topology, keep the Mooncake TP and DP settings consistent across both roles and register the serving endpoints with the proxy.

<a id="54-pooled-prefill-decode-disaggregation"></a>

### 5.3 Pooled Prefill-Decode Disaggregation {: #53-pooled-prefill-decode-disaggregation }

Add a shared Memcache DRAM KV cache pool to the ordinary PD deployment for your hardware. Prefill (P) looks up and stores reusable prefixes through AscendStore. Decode (D) pulls the current request's KV from P through `MooncakeConnectorV2`.

<a id="541-prepare-memcache"></a>

#### 5.3.1 Prepare Memcache {: #531-prepare-memcache }

Both examples run on one host. A3 runs P, D, the standalone LocalService, and MetaService in one container. A2 runs P, D, and MetaService in one container and relies on the embedded LocalService of each vLLM worker instead of a standalone process. 950DT uses two host-networked serving containers and runs MetaService in the Prefill container. Prepare the container using the [A3](#52-a3-series), [A2](#52-a2-series), or [950DT](#52-950dt-products) tab in Section 5.2, then check the hardware requirements in the corresponding tab below. Use the same checkpoint revision and tokenizer for P and D. Check that the selected vLLM Ascend image has compatible Memcache and MemFabric packages, each at least version 1.3.0.

If either package is missing, follow the software installation step in the [Memcache deployment guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend) using the Python environment that runs `vllm`. Ensure that `/etc/hccn.conf` and the host Ascend driver directory are available in the container. Check that `/usr/local/Ascend/driver/version.info` is readable and that MemFabric supports the driver.

Choose an absolute `<MEMCACHE_CONFIG_DIR>` inside the container for `memcache-env.sh` and the configuration files in the tab for your hardware. Save the environment settings below as `memcache-env.sh`. Set each library path to the corresponding package's `Location` from `pip show` plus `/memcache_hybrid/lib` or `/memfabric_hybrid/lib`. Source this file when starting MetaService, the A3 standalone pool provider, and the vLLM workers to load the libraries and use the same `PYTHONHASHSEED`.

```bash
python3 -m pip show memcache-hybrid memfabric-hybrid | grep -E '^(Name|Location):'
```

```bash
export MEMCACHE_LIB_DIR="<MEMCACHE_LIBRARY_DIRECTORY>"
export MEMFABRIC_LIB_DIR="<MEMFABRIC_LIBRARY_DIRECTORY>"
export PYTHON_LIB_DIR="$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR") or "")')"
export LD_LIBRARY_PATH="${MEMCACHE_LIB_DIR}:${MEMFABRIC_LIB_DIR}${PYTHON_LIB_DIR:+:${PYTHON_LIB_DIR}}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONHASHSEED=0
```

<a id="542-configure-prefill-and-decode"></a>

#### 5.3.2 Configure Prefill and Decode {: #532-configure-prefill-and-decode }

<a id="532-a3-huge-pages"></a>
<a id="532-pooling-huge-pages"></a>

!!! note "Check host huge pages if pooling stalls"

    On A3 and 950DT products, if Memcache DRAM initialization stalls in the standalone LocalService or in a P/D worker, check the host kernel log for repeated `alloc_contig_range ... PFNs busy` messages. On each affected host, check the reserved 1 GiB HugeTLB pages. The following example assumes NUMA nodes 0–7.

    ```bash
    for n in 0 1 2 3 4 5 6 7; do
        printf 'node%s: ' "$n"
        cat "/sys/devices/system/node/node${n}/hugepages/hugepages-1048576kB/nr_hugepages"
    done
    ```

    To test with preallocated huge pages, run the following command on the host before starting the processes that allocate memory for the Memcache pool. Use root privileges and adjust the node IDs and page count to fit the host. Writing `32` to `nr_hugepages` sets the target total to 32 pages per selected node (32 GiB per node, or 256 GiB across eight nodes). Check the current count first and leave enough memory for the Memcache provider, vLLM, and the operating system. [Linux HugeTLB documentation](https://docs.kernel.org/admin-guide/mm/hugetlbpage.html#per-node-hugepages-attributes)

    ```bash
    for n in 0 1 2 3 4 5 6 7; do
        echo 32 > "/sys/devices/system/node/node${n}/hugepages/hugepages-1048576kB/nr_hugepages"
    done
    ```

    Rerun the read-only check to confirm the actual count on every selected node, and recheck after reboot. Verify LocalService registration, then use the P/D startup logs and [API checks](#533-start-and-verify-the-pooled-service) to confirm readiness. Watchdog dumps and shared-memory broadcast waits can also occur during static kernel compilation. Check the process stack and kernel log before attributing the stall to huge-page allocation.

=== "950DT Products"

    This tab extends the W8A8 MXFP8 950DT deployment in [Section 5.2](#52-950dt-products).

    | Service | Physical NPU | TP | DP | HTTP port | Mooncake KV port | Memcache lookup |
    | ------- | ------------ | -- | -- | --------- | ---------------- | --------------- |
    | Prefill | 0 | 1 | 1 | 30060 | 55440 | Enabled |
    | Decode | 1 | 1 | 1 | 30050 | 56460 | Disabled |

    ##### Start MetaService {: #53-950dt-start-metaservice }

    The two 950DT containers use host networking. Replace `<META_SERVICE_IP>` with `127.0.0.1` in both INI files. For separate network namespaces, use an IP address on the MetaService host that both P and D containers can reach. Apply it in `mmc-meta.conf`, every `mmc-local.conf`, and the readiness check below. See the [Memcache deployment guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend) for network and transport requirements. Use free ports for MetaService (`55037`), ConfigStore (`56037`), and metrics (`58037`). If you change a port, update the corresponding endpoint in the INI files and the readiness check.

    Save the following as `mmc-meta.conf` in `<MEMCACHE_CONFIG_DIR>` on the MetaService side.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:55037
    ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:56037
    ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:58037
    ock.mmc.log_level = info
    ```

    Start one MetaService in its own terminal in the Prefill container and leave it running.

    ```bash
    source "<MEMCACHE_CONFIG_DIR>/memcache-env.sh"
    export MMC_META_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-meta.conf"
    python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'
    ```

    Before starting P and D, verify that both TCP endpoints accept connections and that the metrics endpoint responds. Run the checks from both serving containers. Set `META_SERVICE_IP` to the address used in the INI files.

    ```bash
    export META_SERVICE_IP=127.0.0.1
    python3 - <<'PY'
    import os
    import socket

    host = os.environ["META_SERVICE_IP"]
    for port in (55037, 56037):
        with socket.create_connection((host, port), timeout=5):
            print(f"TCP {host}:{port} is reachable")
    PY
    curl --noproxy '*' --fail --silent --show-error --max-time 5 "http://${META_SERVICE_IP}:58037/metrics"
    ```

    ##### Prepare LocalService

    Prepare the Prefill and Decode containers, service NIC and IP, and Pull proxy as described in the [950DT tab of Section 5.2](#52-950dt-products). Place the configuration files and `memcache-env.sh` in a host directory mounted at the same path in both containers. Use the same `Eco-Tech/Qwen3.6-35B-A3B-w8a8-mxfp8` checkpoint and tokenizer on both sides.

    This example uses `device_urma` for UB. Follow the 950DT container and UB prerequisites in the [Memcache deployment guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend). These include exposing `/dev/ummu` and `/dev/uburma` and mounting `/usr/bin/urma_admin`, `/lib/route.conf`, and `/etc/hccl_rootinfo.json`.

    Save the following as `mmc-local.conf` in the configuration directory for both P and D. Replace `<META_SERVICE_IP>` with the address chosen in [Start MetaService](#53-950dt-start-metaservice) above. The AscendStore workers initialize LocalService inside vLLM.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:55037
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:56037
    ock.mmc.log_level = info
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_urma
    ock.mmc.local_service.dram.size = 128GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ock.mmc.local_service.storage.enabled = false
    ```

    This example allocates `128GB` of host DRAM per LocalService instance. Size the pool for the prefix lengths under test and the total host memory available after reserving memory for both serving processes.

    ##### Update the P and D launchers

    Reuse `run_p.sh` and `run_d.sh` from Section 5.2, including their device assignments, parallelism, service endpoints, and local prefix caching. Keep `VLLM_SERVER_DEV_MODE=1` and `VLLM_USE_FASTOKENS=1` in both scripts. Remove `--use-replayssm` from both scripts before replacing `--kv-transfer-config` with `MultiConnector`. In both scripts, add the following after the existing runtime and library setup and before `vllm serve`:

    ```bash
    source "<MEMCACHE_CONFIG_DIR>/memcache-env.sh"
    export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-local.conf"
    ```

    Replace each existing `--kv-transfer-config` value with its JSON object below, enclosed in single quotes. `MultiConnector` groups Mooncake V2 and AscendStore. The JSON below uses the automatic UB discovery setting from the launchers. For manual HIXL configuration, follow Section 5.2 to remove `ASCEND_LOCAL_COMM_RES` and add `"ascend_local_comm_res_path": "/etc/hixlep"` to the outer `MultiConnector` object's `kv_connector_extra_config`, alongside `connectors`, in both JSON configs. `lookup_rpc_port` identifies a local IPC socket. Use different identifiers for services sharing `VLLM_RPC_BASE_PATH` and the same DP index.

    **Prefill (`run_p.sh`)**

    ```json
    {
      "kv_connector": "MultiConnector",
      "kv_role": "kv_producer",
      "kv_port": "55440",
      "engine_id": "4",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_buffer_device": "npu",
            "kv_role": "kv_producer",
            "kv_port": "55440",
            "kv_connector_extra_config": {
              "prefill": {
                "dp_size": 1,
                "tp_size": 1
              },
              "decode": {
                "dp_size": 1,
                "tp_size": 1
              }
            }
          },
          {
            "kv_connector": "AscendStoreConnector",
            "kv_role": "kv_producer",
            "kv_connector_extra_config": {
              "backend": "memcache",
              "lookup_rpc_port": "0",
              "use_layerwise": true,
              "layerwise_prefetch_layers": 3
            }
          }
        ]
      }
    }
    ```

    **Decode (`run_d.sh`)**

    ```json
    {
      "kv_connector": "MultiConnector",
      "kv_role": "kv_consumer",
      "kv_port": "56460",
      "engine_id": "6",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_buffer_device": "npu",
            "kv_role": "kv_consumer",
            "kv_port": "56460",
            "kv_connector_extra_config": {
              "prefill": {
                "dp_size": 1,
                "tp_size": 1
              },
              "decode": {
                "dp_size": 1,
                "tp_size": 1
              }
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

=== "A3 Series"

    <a id="542-a3-series"></a>
    <a id="532-a3-series"></a>

    Reuse the [A3 deployment in Section 5.2](#52-a3-series), including the W4A8C8 checkpoint, INT8 KV cache, device assignments, parallelism, and proxy. The two independent Prefill instances each use TP1/DP1. The two Decode ranks form one TP1/DP2 group and share DP RPC port `39550`.

    | Role | Die | TP | DP rank | HTTP port | Mooncake KV base port | Memcache lookup |
    | --- | --- | --- | --- | --- | --- | --- |
    | Prefill 0 | 0 | 1 | 0 (independent DP1 instance) | 30060 | 55440 | Enabled |
    | Prefill 1 | 1 | 1 | 0 (independent DP1 instance) | 30061 | 55540 | Enabled |
    | Decode 0 | 2 | 1 | 0 of 2 | 30050 | 56460 | Disabled |
    | Decode 1 | 3 | 1 | 1 of 2 | 30051 | 56460 | Disabled |

    ##### Configure the Memcache processes

    Prepare the container and initialize the serving shells as described in Section 5.2. Expose dies `0` through `3` and reserve enough host DRAM for the four workers and the pool. This example uses `device_sdma` for HCCS and requires LingQu Computing Network 1.5 or later. See the [Memcache deployment guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend) for A3 requirements.

    Save the following three files in `<MEMCACHE_CONFIG_DIR>`. Replace `<META_SERVICE_IP>` with the actual IP address of the host running MetaService. Use an address that the standalone LocalService and all Prefill and Decode workers can reach. Use the same address in all three files and the readiness check.

    **`mmc-meta.conf` — MetaService**

    MetaService coordinates pool membership and serves metadata on port `32100`. ConfigStore uses `32200`, and the metrics endpoint uses `32300`. The two eviction thresholds start eviction when pool usage exceeds 90% and stop it at 60%.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:32100
    ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:32200
    ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:32300
    ock.mmc.log_level = info
    ock.mmc.evict_threshold_high = 90
    ock.mmc.evict_threshold_low = 60
    ```

    **`mmc-standalone.conf` — standalone LocalService process**

    This process contributes `30GB` of host DRAM to the shared Memcache pool. Adjust this capacity to the available host memory, leaving room for vLLM and the operating system.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:32100
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:32200
    ock.mmc.log_level = info
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_sdma
    ock.mmc.local_service.dram.size = 30GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ock.mmc.local_service.storage.enabled = false
    ```

    **`mmc-local.conf` — P and D vLLM workers**

    All four workers use this file to connect to the shared pool. `dram.size = 0GB` means each worker contributes zero host DRAM to the pool.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:32100
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:32200
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_sdma
    ock.mmc.local_service.dram.size = 0GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ock.mmc.local_service.storage.enabled = false
    ock.mmc.log_level = info
    ```

    ##### Start MetaService and the pool provider

    Start MetaService first and leave it running in its own terminal.

    ```bash
    source "<MEMCACHE_CONFIG_DIR>/memcache-env.sh"
    export MMC_META_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-meta.conf"
    python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'
    ```

    In another terminal, check that both TCP endpoints and the metrics endpoint respond.

    ```bash
    export META_SERVICE_IP="<META_SERVICE_IP>"
    python3 - <<'PY'
    import os
    import socket

    host = os.environ["META_SERVICE_IP"]
    for port in (32100, 32200):
        with socket.create_connection((host, port), timeout=5):
            print(f"TCP {host}:{port} is reachable")
    PY
    curl --noproxy '*' --fail --silent --show-error --max-time 5 "http://${META_SERVICE_IP}:32300/metrics"
    ```

    After those checks pass, start one standalone LocalService in another terminal and leave it running. The device argument `0` is the NPU device ID visible to this process. Wait for successful initialization and confirm that the provider has registered its DRAM capacity before starting the vLLM workers.

    ```bash
    source "<MEMCACHE_CONFIG_DIR>/memcache-env.sh"
    export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-standalone.conf"
    python3 - <<'PY'
    import time

    from memcache_hybrid import DistributedObjectStore

    store = DistributedObjectStore()
    result = store.init(0)
    if result != 0:
        raise RuntimeError(f"Failed to initialize MemCache: {result}")
    print("Successfully initialized MemCache", flush=True)

    while True:
        time.sleep(1)
    PY
    ```

    ##### Update the P and D launchers

    Use the complete Prefill and Decode launchers below, or apply the pooling fragment to both `run_p.sh` and `run_d.sh` from Section 5.2. Insert the fragment after the existing `kv_config` assignment and before `vllm serve`. Keep `--kv-transfer-config "$kv_config"`.

    This wraps the original Mooncake configuration in `MultiConnector`, keeping the engine ID only on the outer config and preserving the KV port and TP/DP layout. Prefill uses layerwise Memcache access and prefetches three layers. Decode keeps `use_layerwise=false` and uses the Memcache defaults for `kv_consumer`. Keep the `PIECEWISE` Prefill and `FULL_DECODE_ONLY` Decode graph modes from Section 5.2. `lookup_rpc_port` is a local IPC identifier assigned here from each launcher's `die` value.

    ```bash
    memcache_config_dir="<MEMCACHE_CONFIG_DIR>"
    source "$memcache_config_dir/memcache-env.sh"
    export MMC_LOCAL_CONFIG_PATH="$memcache_config_dir/mmc-local.conf"
    export ACL_OP_INIT_MODE=1
    export ASCEND_ENABLE_USE_FABRIC_MEM=1

    kv_config=$(python3 - "$kv_config" "$((47 + die))" <<'PY'
    import json
    import sys

    mooncake = json.loads(sys.argv[1])
    engine_id = mooncake.pop("engine_id")
    role = mooncake["kv_role"]
    is_prefill = role == "kv_producer"
    store_config = {
        "backend": "memcache",
        "lookup_rpc_port": sys.argv[2],
        "use_layerwise": is_prefill,
    }
    if is_prefill:
        store_config["layerwise_prefetch_layers"] = 3

    store = {
        "kv_connector": "AscendStoreConnector",
        "kv_role": role,
        "kv_connector_extra_config": store_config,
    }
    config = {
        "kv_connector": "MultiConnector",
        "kv_role": role,
        "kv_load_failure_policy": "fail",
        "kv_port": mooncake["kv_port"],
        "engine_id": engine_id,
        "kv_connector_extra_config": {"connectors": [mooncake, store]},
    }
    print(json.dumps(config))
    PY
    )
    ```

    ##### Complete Prefill launcher {: #53-a3-pooled-prefill-launcher }

    Save the following as `run_p_pool.sh`. In both launchers, set `<LOCAL_SERVICE_IP>`, `<SERVICE_NETWORK_INTERFACE>`, and `<YOUR_MODEL_PATH>` as in Section 5.2. Set `<MEMCACHE_CONFIG_DIR>` to the directory containing your Memcache configuration files and `memcache-env.sh`.

    ```bash
    #!/usr/bin/env bash
    set -eo pipefail

    local_ip="<LOCAL_SERVICE_IP>"
    nic_name="<SERVICE_NETWORK_INTERFACE>"
    # Set this to the local W4A8C8 checkpoint directory downloaded in Section 3.1.
    model="<YOUR_MODEL_PATH>"

    case "${1:-}" in
      0) die=0; http_port=30060; kv_port=55440; engine_id=p0 ;;
      1) die=1; http_port=30061; kv_port=55540; engine_id=p1 ;;
      *) echo "Usage: bash run_p_pool.sh {0|1}" >&2; exit 2 ;;
    esac

    unset http_proxy https_proxy ftp_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY all_proxy
    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_FASTOKENS=1
    export no_proxy="$local_ip,localhost,127.0.0.1"
    export NO_PROXY="$no_proxy"
    export VLLM_USE_MODELSCOPE=True
    export ASCEND_RT_VISIBLE_DEVICES="$die"
    export IP_ADDRESS="$local_ip" VLLM_HOST_IP="$local_ip" HCCL_IF_IP="$local_ip"
    export NETWORK_CARD_NAME="$nic_name" HCCL_SOCKET_IFNAME="$nic_name"
    export GLOO_SOCKET_IFNAME="$nic_name" TP_SOCKET_IFNAME="$nic_name"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib"
    export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_KV_CACHE_LAYOUT=HND
    export VLLM_ENGINE_READY_TIMEOUT_S=36000 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_PROC_BIND=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TASK_QUEUE_ENABLE=1

    kv_config=$(cat <<EOF
    {
      "kv_connector": "MooncakeConnectorV2",
      "kv_role": "kv_producer",
      "kv_buffer_device": "npu",
      "kv_port": $kv_port,
      "engine_id": "$engine_id",
      "kv_connector_extra_config": {
        "use_ascend_direct": true,
        "prefill": {"dp_size": 1, "tp_size": 1},
        "decode": {"dp_size": 2, "tp_size": 1}
      }
    }
    EOF
    )

    # Configure Memcache pooling.
    memcache_config_dir="<MEMCACHE_CONFIG_DIR>"
    source "$memcache_config_dir/memcache-env.sh"
    export MMC_LOCAL_CONFIG_PATH="$memcache_config_dir/mmc-local.conf"
    export ACL_OP_INIT_MODE=1
    export ASCEND_ENABLE_USE_FABRIC_MEM=1

    kv_config=$(python3 - "$kv_config" "$((47 + die))" <<'PY'
    import json
    import sys

    mooncake = json.loads(sys.argv[1])
    engine_id = mooncake.pop("engine_id")
    role = mooncake["kv_role"]
    is_prefill = role == "kv_producer"
    store_config = {
        "backend": "memcache",
        "lookup_rpc_port": sys.argv[2],
        "use_layerwise": is_prefill,
    }
    if is_prefill:
        store_config["layerwise_prefetch_layers"] = 3

    store = {
        "kv_connector": "AscendStoreConnector",
        "kv_role": role,
        "kv_connector_extra_config": store_config,
    }
    config = {
        "kv_connector": "MultiConnector",
        "kv_role": role,
        "kv_load_failure_policy": "fail",
        "kv_port": mooncake["kv_port"],
        "engine_id": engine_id,
        "kv_connector_extra_config": {"connectors": [mooncake, store]},
    }
    print(json.dumps(config))
    PY
    )

    # Start the Prefill server.
    vllm serve "$model" \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml \
      --host "$local_ip" \
      --port "$http_port" \
      --served-model-name qwen3.6-35b \
      --trust-remote-code \
      --quantization ascend \
      --tensor-parallel-size 1 \
      --data-parallel-size 1 \
      --max-model-len 262144 \
      --max-num-seqs 128 \
      --max-num-batched-tokens 32768 \
      --gpu-memory-utilization 0.90 \
      --seed 1024 \
      --enable-chunked-prefill \
      --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}' \
      --distributed-executor-backend mp \
      --no-disable-hybrid-kv-cache-manager \
      --kv-cache-dtype int8 \
      --compilation-config '{"cudagraph_mode":"PIECEWISE"}' \
      --kv-transfer-config "$kv_config" \
      --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":0,"enable_flashcomm1":false,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'
    ```

    ##### Complete Decode launcher {: #53-a3-pooled-decode-launcher }

    Save the following as `run_d_pool.sh`. Start both Decode ranks before waiting for either rank to become ready. They share DP RPC port `39550` and Mooncake KV base port `56460`.

    ```bash
    #!/usr/bin/env bash
    set -eo pipefail

    local_ip="<LOCAL_SERVICE_IP>"
    nic_name="<SERVICE_NETWORK_INTERFACE>"
    # Set this to the local W4A8C8 checkpoint directory downloaded in Section 3.1.
    model="<YOUR_MODEL_PATH>"

    dp_rank="${1:-}"
    dp_rpc_port=39550

    case "$dp_rank" in
      0) die=2; http_port=30050 ;;
      1) die=3; http_port=30051 ;;
      *) echo "Usage: bash run_d_pool.sh {0|1}" >&2; exit 2 ;;
    esac

    unset http_proxy https_proxy ftp_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY all_proxy
    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_FASTOKENS=1
    export no_proxy="$local_ip,localhost,127.0.0.1"
    export NO_PROXY="$no_proxy"
    export VLLM_USE_MODELSCOPE=True
    export ASCEND_RT_VISIBLE_DEVICES="$die"
    export IP_ADDRESS="$local_ip" VLLM_HOST_IP="$local_ip" HCCL_IF_IP="$local_ip"
    export NETWORK_CARD_NAME="$nic_name" HCCL_SOCKET_IFNAME="$nic_name"
    export GLOO_SOCKET_IFNAME="$nic_name" TP_SOCKET_IFNAME="$nic_name"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib"
    export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_KV_CACHE_LAYOUT=HND
    export VLLM_ENGINE_READY_TIMEOUT_S=36000 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_PROC_BIND=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TASK_QUEUE_ENABLE=1

    kv_config=$(cat <<EOF
    {
      "kv_connector": "MooncakeConnectorV2",
      "kv_role": "kv_consumer",
      "kv_buffer_device": "npu",
      "kv_port": 56460,
      "engine_id": "d${dp_rank}",
      "kv_connector_extra_config": {
        "use_ascend_direct": true,
        "prefill": {"dp_size": 1, "tp_size": 1},
        "decode": {"dp_size": 2, "tp_size": 1}
      }
    }
    EOF
    )

    # Configure Memcache pooling.
    memcache_config_dir="<MEMCACHE_CONFIG_DIR>"
    source "$memcache_config_dir/memcache-env.sh"
    export MMC_LOCAL_CONFIG_PATH="$memcache_config_dir/mmc-local.conf"
    export ACL_OP_INIT_MODE=1
    export ASCEND_ENABLE_USE_FABRIC_MEM=1

    kv_config=$(python3 - "$kv_config" "$((47 + die))" <<'PY'
    import json
    import sys

    mooncake = json.loads(sys.argv[1])
    engine_id = mooncake.pop("engine_id")
    role = mooncake["kv_role"]
    is_prefill = role == "kv_producer"
    store_config = {
        "backend": "memcache",
        "lookup_rpc_port": sys.argv[2],
        "use_layerwise": is_prefill,
    }
    if is_prefill:
        store_config["layerwise_prefetch_layers"] = 3

    store = {
        "kv_connector": "AscendStoreConnector",
        "kv_role": role,
        "kv_connector_extra_config": store_config,
    }
    config = {
        "kv_connector": "MultiConnector",
        "kv_role": role,
        "kv_load_failure_policy": "fail",
        "kv_port": mooncake["kv_port"],
        "engine_id": engine_id,
        "kv_connector_extra_config": {"connectors": [mooncake, store]},
    }
    print(json.dumps(config))
    PY
    )

    # Start the Decode server.
    vllm serve "$model" \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml \
      --host "$local_ip" \
      --port "$http_port" \
      --served-model-name qwen3.6-35b \
      --trust-remote-code \
      --quantization ascend \
      --tensor-parallel-size 1 \
      --data-parallel-size 2 \
      --data-parallel-size-local 1 \
      --data-parallel-rank "$dp_rank" \
      --data-parallel-address "$local_ip" \
      --data-parallel-rpc-port "$dp_rpc_port" \
      --api-server-count 1 \
      --max-model-len 262144 \
      --max-num-seqs 128 \
      --max-num-batched-tokens 512 \
      --gpu-memory-utilization 0.90 \
      --seed 1024 \
      --enable-chunked-prefill \
      --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}' \
      --distributed-executor-backend mp \
      --no-disable-hybrid-kv-cache-manager \
      --kv-cache-dtype int8 \
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
      --kv-transfer-config "$kv_config" \
      --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":0,"enable_flashcomm1":false,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'
    ```

=== "A2 Series"

    This tab extends the single-host A2 deployment in [Section 5.2](#52-a2-series) with a shared Memcache DRAM KV cache pool. On A2 no standalone LocalService process is needed: every vLLM worker starts an embedded LocalService and contributes its configured `dram.size` of host DRAM to the pool, so size `dram.size` per worker.

    The example uses four Prefill instances and one Decode instance (`4P1D`) over six NPUs, which matches the production A2 PD shape used for long-context serving. Two independent Prefill instances are also valid; keep the port and rank tables consistent with the number of instances you start.

    | Service | Physical NPU | TP | DP | HTTP port | Mooncake KV port | Memcache lookup |
    | ------- | ------------ | -- | -- | --------- | ---------------- | --------------- |
    | Prefill 0 | 0 | 1 | 1 | 30080 | 55440 | Enabled |
    | Prefill 1 | 1 | 1 | 1 | 30180 | 55540 | Enabled |
    | Prefill 2 | 2 | 1 | 1 | 30280 | 55640 | Enabled |
    | Prefill 3 | 3 | 1 | 1 | 30380 | 55740 | Enabled |
    | Decode | 4,5 | 1 | 2 | 30570 | 56960 | Disabled |

    The Prefill launcher takes the instance index as its first argument, so a single script starts all four instances; the port, Mooncake KV port, and lookup RPC port are derived from that index. The Decode instance is one DP2 group with two ranks behind one HTTP endpoint. A proxy in front of the four Prefill endpoints distributes prefill work, as described in [Section 5.2](#52-a2-proxy-and-functional-verification).

    ##### Prepare the A2 container

    Use the A2 container from [Section 5.2](#52-a2-series), but expose six devices instead of the three that the single-P example uses: start the container with `ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5` so that Prefill 0 to Prefill 3 can run on devices 0 to 3 and Decode on devices 4 and 5. Reserve host DRAM for the pool, and keep `/etc/hccn.conf` and `/usr/local/Ascend/driver` available inside the container so that MemFabric can initialize.

    A2 uses `device_rdma` over RoCE, not `device_sdma` or `device_urma`. Confirm that the RoCE ports used by the workers are active:

    ```bash
    for dev in mlx5_0 mlx5_1 mlx5_2 mlx5_3; do
        printf '%s: ' "$dev"
        cat "/sys/class/infiniband/${dev}/ports/1/state" 2>/dev/null || echo "not present"
    done
    ```

    Each listed port should report `4: ACTIVE`.

    !!! note "MemFabric driver requirement on A2"

        A2 KV pooling requires a driver that MemFabric accepts. Check the reported innerversion before starting the pool:

        ```bash
        grep -i innerversion /usr/local/Ascend/driver/version.info
        ```

        If the Memcache store fails to initialize and the log reports a detected innerversion below what MemFabric requires, upgrade the NPU driver on the host. The pool cannot start on an older driver even when the CANN version is new enough.

    Save the following two files in `<MEMCACHE_CONFIG_DIR>`. Replace `<META_SERVICE_IP>` with the IP address of the host running MetaService. On A2 the host runs P, D, and MetaService together, so this is normally the service IP of the host, or `127.0.0.1` when all processes share one network namespace.

    **`mmc-meta.conf` — MetaService**

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5110
    ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:6110
    ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:8110
    ock.mmc.log_level = info
    ```

    **`mmc-local.conf` — P and D vLLM workers**

    All A2 workers use this file. Every vLLM worker starts an embedded LocalService and contributes its configured `dram.size` of host DRAM, so with `64GB` each of the four Prefill instances and the Decode worker reserves `64GB`. Set `dram.size` to the host memory that each worker can spare after reserving memory for vLLM and the operating system, or set `dram.size = 0GB` in a separate `mmc-local.conf` for Decode so that only Prefill contributes.

    With `64GB` per worker on a five-process 4P1D deployment, the pool reserves `320GB` of host DRAM. Lower the value if the host has less memory to spare.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5110
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:6110
    ock.mmc.log_level = info
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_rdma
    ock.mmc.local_service.dram.size = 64GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ock.mmc.local_service.storage.enabled = false
    ```

    ##### Start MetaService

    Start MetaService first and leave it running in its own terminal.

    ```bash
    source "<MEMCACHE_CONFIG_DIR>/memcache-env.sh"
    export MMC_META_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-meta.conf"
    python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'
    ```

    In another terminal, check that both TCP endpoints and the metrics endpoint respond.

    ```bash
    export META_SERVICE_IP="<META_SERVICE_IP>"
    python3 - <<'PY'
    import os
    import socket

    host = os.environ["META_SERVICE_IP"]
    for port in (5110, 6110):
        with socket.create_connection((host, port), timeout=5):
            print(f"TCP {host}:{port} is reachable")
    PY
    curl --noproxy '*' --fail --silent --show-error --max-time 5 "http://${META_SERVICE_IP}:8110/metrics/summary"
    ```

    ##### Update the P and D launchers

    The Section 5.2 A2 launchers pass the Mooncake JSON inline to `--kv-transfer-config` and never define `kv_config`, unlike the A3 launchers. To apply the pooling fragment to `run_p.sh` and `run_d.sh` from Section 5.2, first store that inline JSON in `kv_config`, for example `kv_config='{"kv_connector": "MooncakeConnectorV2", ...}'` with the same body, and change the flag to `--kv-transfer-config "$kv_config"`. Then insert the fragment after the environment exports and before `vllm serve`, and replace `<LOOKUP_RPC_PORT>` with the per-worker port. Alternatively, skip the fragment and use the complete `run_p_pool.sh` and `run_d_pool.sh` launchers below, which already contain the pooled configuration. This wraps the existing Mooncake configuration in `MultiConnector`, keeps the engine ID on the outer config, and adds `AscendStoreConnector` as the second connector.

    Two A2-specific settings are required:

    - `VLLM_KV_CACHE_LAYOUT`. `Qwen3.6-35B-A3B-w8a8` has two KV heads. With `TP=1`, Mooncake's default `NHD` handling rejects the block shape and the worker aborts during KV cache registration with `MooncakeConnector NHD requires exactly one KV head per TP rank`. Set `HND` to match the PD example in Section 5.2; it produces a four-dimensional block shape and skips that check. If your Mooncake build still rejects `HND`, fall back to `BLHNC`.
    - A distinct `lookup_rpc_port` per worker. All A2 workers share one container, so each worker needs its own IPC name. Derive it from the instance index rather than hard-coding a list.

    ```bash
    memcache_config_dir="<MEMCACHE_CONFIG_DIR>"
    source "$memcache_config_dir/memcache-env.sh"
    export MMC_LOCAL_CONFIG_PATH="$memcache_config_dir/mmc-local.conf"
    export PYTHONHASHSEED=0
    export VLLM_KV_CACHE_LAYOUT=HND

    kv_config=$(python3 - "$kv_config" "<LOOKUP_RPC_PORT>" <<'PY'
    import json
    import sys

    mooncake = json.loads(sys.argv[1])
    engine_id = mooncake.pop("engine_id")
    role = mooncake["kv_role"]

    store = {
        "kv_connector": "AscendStoreConnector",
        "kv_role": role,
        "kv_connector_extra_config": {
            "backend": "memcache",
            "lookup_rpc_port": sys.argv[2],
            "use_layerwise": False,
        },
    }
    config = {
        "kv_connector": "MultiConnector",
        "kv_role": role,
        "kv_load_failure_policy": "fail",
        "kv_port": mooncake["kv_port"],
        "engine_id": engine_id,
        "kv_connector_extra_config": {"connectors": [mooncake, store]},
    }
    print(json.dumps(config))
    PY
    )
    ```

    With four Prefill instances and one Decode group, use `47` through `50` for Prefill 0 through Prefill 3 and `51` for the Decode worker — `lookup_rpc_port=$((47 + die))` in the Prefill launcher derives the same values. Each Prefill takes its own `engine_id` (`p0` to `p3`) so that `MooncakeConnectorV2` can identify the source Prefill engine; the Memcache pool distinguishes the LocalServices by registration and rank instead. Keep the `engine_id` only on the outer `MultiConnector` and drop it from the inner `MooncakeConnectorV2` entry, because a second copy raises `TypeError: got multiple values for keyword argument 'engine_id'`.

    ##### Complete Prefill launcher {: #53-a2-pooled-prefill-launcher }

    Save the following as `run_p_pool.sh`. It replaces `run_p.sh` from Section 5.2. The first argument selects the Prefill instance, so run `bash run_p_pool.sh 0` through `bash run_p_pool.sh 3` in four separate terminals. Each instance derives its own NPU, HTTP port, Mooncake KV port, and lookup RPC port from that index.

    ```bash
    #!/usr/bin/env bash
    set -eo pipefail

    if command -v conda >/dev/null 2>&1 && [ "${CONDA_SHLVL:-0}" -gt 0 ]; then
      conda deactivate
    fi

    nic_name="<SERVICE_NIC>"
    local_ip="<LOCAL_SERVICE_IP>"
    memcache_config_dir="<MEMCACHE_CONFIG_DIR>"
    # Set this to the local W8A8 checkpoint directory downloaded in Section 3.1.
    model="<YOUR_MODEL_PATH>"

    # Instance layout: NPUs 0-3 run Prefill, NPUs 4-5 run Decode.
    case "${1:-}" in
      0) die=0; http_port=30080; kv_port=55440; engine_id=p0 ;;
      1) die=1; http_port=30180; kv_port=55540; engine_id=p1 ;;
      2) die=2; http_port=30280; kv_port=55640; engine_id=p2 ;;
      3) die=3; http_port=30380; kv_port=55740; engine_id=p3 ;;
      *) echo "Usage: bash run_p_pool.sh {0|1|2|3}" >&2; exit 2 ;;
    esac

    lookup_rpc_port=$((47 + die))

    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_FASTOKENS=1
    export ASCEND_RT_VISIBLE_DEVICES="$die"
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export TASK_QUEUE_ENABLE=1

    export IP_ADDRESS="$local_ip"
    export NETWORK_CARD_NAME="$nic_name"
    export HCCL_IF_IP="$local_ip"
    export GLOO_SOCKET_IFNAME="$nic_name"
    export TP_SOCKET_IFNAME="$nic_name"
    export HCCL_SOCKET_IFNAME="$nic_name"
    export HCCL_BUFFSIZE=1024
    export HCCL_EXEC_TIMEOUT=204
    export HCCL_CONNECT_TIMEOUT=120
    export VLLM_HOST_IP="$local_ip"
    if ! mooncake_dir="$(python3 -c 'import mooncake; print(mooncake.__path__[0])')"; then
      printf '%s\n' 'Could not find the installed Mooncake package directory.' >&2
      exit 1
    fi
    export LD_LIBRARY_PATH="${mooncake_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

    # HND is required for pooled A2: the W8A8 checkpoint has two KV heads and
    # Mooncake rejects the default NHD block shape when TP=1.
    export VLLM_KV_CACHE_LAYOUT=HND

    kv_config=$(cat <<EOF
    {
      "kv_connector": "MooncakeConnectorV2",
      "kv_buffer_device": "npu",
      "kv_role": "kv_producer",
      "kv_port": "$kv_port",
      "engine_id": "$engine_id",
      "kv_connector_extra_config": {
        "prefill": {"dp_size": 1, "tp_size": 1},
        "decode": {"dp_size": 2, "tp_size": 1}
      }
    }
    EOF
    )

    # Configure Memcache pooling.
    source "$memcache_config_dir/memcache-env.sh"
    export MMC_LOCAL_CONFIG_PATH="$memcache_config_dir/mmc-local.conf"
    export PYTHONHASHSEED=0

    kv_config=$(python3 - "$kv_config" "$lookup_rpc_port" <<'PY'
    import json
    import sys

    mooncake = json.loads(sys.argv[1])
    engine_id = mooncake.pop("engine_id")
    role = mooncake["kv_role"]

    store = {
        "kv_connector": "AscendStoreConnector",
        "kv_role": role,
        "kv_connector_extra_config": {
            "backend": "memcache",
            "lookup_rpc_port": sys.argv[2],
            "use_layerwise": False,
            "enable_lookup": True,
        },
    }
    config = {
        "kv_connector": "MultiConnector",
        "kv_role": role,
        "kv_load_failure_policy": "fail",
        "kv_port": mooncake["kv_port"],
        "engine_id": engine_id,
        "kv_connector_extra_config": {"connectors": [mooncake, store]},
    }
    print(json.dumps(config))
    PY
    )

    vllm serve "$model" \
      --host "$local_ip" \
      --port "$http_port" \
      --served-model-name qwen3.6 \
      --tokenizer "$model" \
      --trust-remote-code \
      --quantization ascend \
      --allowed-local-media-path /mnt/mmmu-pro \
      --tensor-parallel-size 1 \
      --data-parallel-size 1 \
      --max-model-len 262144 \
      --max-num-seqs 128 \
      --max-num-batched-tokens 16384 \
      --gpu-memory-utilization 0.90 \
      --seed 1024 \
      --enable-prefix-caching \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml \
      --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
      --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
      --additional-config '{
        "enable_cpu_binding": true,
        "enable_fused_mc2": 0,
        "enable_flashcomm1": false,
        "multistream_overlap_shared_expert": true,
        "ascend_compilation_config": {
          "enable_npugraph_ex": true,
          "enable_static_kernel": false,
          "enable_super_kernel": false
        }
      }' \
      --distributed-executor-backend mp \
      --no-disable-hybrid-kv-cache-manager \
      --kv-transfer-config "$kv_config"
    ```

    FlashComm1 stays disabled here, matching the A3 PD example. Enabling it in a disaggregated deployment can abort startup during the memory-profiling pass.

    ##### Complete Decode launcher {: #53-a2-pooled-decode-launcher }

    Save the following as `run_d_pool.sh`. It replaces `run_d.sh` from Section 5.2. Decode keeps Memcache lookups disabled: it reads through its own local prefix cache and receives pooled prefixes from Prefill, so it does not query the store. Both DP ranks share one HTTP endpoint and one KV base port; the rank offset is applied by Mooncake.

    ```bash
    #!/usr/bin/env bash
    set -eo pipefail

    if command -v conda >/dev/null 2>&1 && [ "${CONDA_SHLVL:-0}" -gt 0 ]; then
      conda deactivate
    fi

    nic_name="<SERVICE_NIC>"
    local_ip="<LOCAL_SERVICE_IP>"
    memcache_config_dir="<MEMCACHE_CONFIG_DIR>"
    # Set this to the local W8A8 checkpoint directory downloaded in Section 3.1.
    model="<YOUR_MODEL_PATH>"

    # Decode owns NPUs 4 and 5 as one DP2 group, so its lookup port follows the
    # four Prefill instances.
    lookup_rpc_port=51
    kv_port=56960
    http_port=30570

    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_FASTOKENS=1
    export ASCEND_RT_VISIBLE_DEVICES=4,5
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export TASK_QUEUE_ENABLE=1

    export IP_ADDRESS="$local_ip"
    export NETWORK_CARD_NAME="$nic_name"
    export HCCL_IF_IP="$local_ip"
    export GLOO_SOCKET_IFNAME="$nic_name"
    export TP_SOCKET_IFNAME="$nic_name"
    export HCCL_SOCKET_IFNAME="$nic_name"
    export HCCL_BUFFSIZE=1024
    export HCCL_EXEC_TIMEOUT=204
    export HCCL_CONNECT_TIMEOUT=120
    export VLLM_HOST_IP="$local_ip"
    if ! mooncake_dir="$(python3 -c 'import mooncake; print(mooncake.__path__[0])')"; then
      printf '%s\n' 'Could not find the installed Mooncake package directory.' >&2
      exit 1
    fi
    export LD_LIBRARY_PATH="${mooncake_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

    # HND is required for pooled A2: the W8A8 checkpoint has two KV heads and
    # Mooncake rejects the default NHD block shape when TP=1.
    export VLLM_KV_CACHE_LAYOUT=HND

    kv_config=$(cat <<EOF
    {
      "kv_connector": "MooncakeConnectorV2",
      "kv_buffer_device": "npu",
      "kv_role": "kv_consumer",
      "kv_port": "$kv_port",
      "engine_id": "100",
      "kv_connector_extra_config": {
        "prefill": {"dp_size": 1, "tp_size": 1},
        "decode": {"dp_size": 2, "tp_size": 1}
      }
    }
    EOF
    )

    # Configure Memcache pooling.
    source "$memcache_config_dir/memcache-env.sh"
    export MMC_LOCAL_CONFIG_PATH="$memcache_config_dir/mmc-local.conf"
    export PYTHONHASHSEED=0

    kv_config=$(python3 - "$kv_config" "$lookup_rpc_port" <<'PY'
    import json
    import sys

    mooncake = json.loads(sys.argv[1])
    engine_id = mooncake.pop("engine_id")
    role = mooncake["kv_role"]

    store = {
        "kv_connector": "AscendStoreConnector",
        "kv_role": role,
        "kv_connector_extra_config": {
            "backend": "memcache",
            "lookup_rpc_port": sys.argv[2],
            "use_layerwise": False,
            "enable_lookup": False,
        },
    }
    config = {
        "kv_connector": "MultiConnector",
        "kv_role": role,
        "kv_load_failure_policy": "fail",
        "kv_port": mooncake["kv_port"],
        "engine_id": engine_id,
        "kv_connector_extra_config": {"connectors": [mooncake, store]},
    }
    print(json.dumps(config))
    PY
    )

    vllm serve "$model" \
      --data-parallel-size 2 \
      --data-parallel-size-local 2 \
      --tensor-parallel-size 1 \
      --host "$local_ip" \
      --port "$http_port" \
      --served-model-name qwen3.6 \
      --tokenizer "$model" \
      --trust-remote-code \
      --quantization ascend \
      --allowed-local-media-path /mnt/mmmu-pro \
      --max-model-len 262144 \
      --max-num-seqs 128 \
      --max-num-batched-tokens 16384 \
      --gpu-memory-utilization 0.90 \
      --seed 1024 \
      --enable-prefix-caching \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml \
      --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
      --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
      --additional-config '{
        "enable_cpu_binding": true,
        "enable_fused_mc2": 0,
        "enable_flashcomm1": false,
        "multistream_overlap_shared_expert": true,
        "ascend_compilation_config": {
          "enable_npugraph_ex": true,
          "enable_static_kernel": false,
          "enable_super_kernel": false
        }
      }' \
      --distributed-executor-backend mp \
      --no-disable-hybrid-kv-cache-manager \
      --kv-transfer-config "$kv_config"
    ```

<a id="543-start-and-verify-the-pooled-service"></a>

#### 5.3.3 Start and verify the pooled service {: #533-start-and-verify-the-pooled-service }

1. Complete the startup and readiness checks in the tab for your hardware. On A3, start the workers only after the standalone LocalService has registered its DRAM.

    - **A3:** Run `bash run_p_pool.sh 0`, `bash run_p_pool.sh 1`, `bash run_d_pool.sh 0`, and `bash run_d_pool.sh 1` in four separate terminals. If you applied the pooling fragment directly to `run_p.sh` and `run_d.sh`, use those filenames with the same arguments.
    - **A2:** Start MetaService first, then run `bash run_p_pool.sh 0` through `bash run_p_pool.sh 3` in four separate terminals, and finally `bash run_d_pool.sh` in a fifth. All five share one container and one network namespace. Starting the Prefill instances first keeps the pool provider registration deterministic.
    - **950DT:** Run `bash run_p.sh` in the Prefill container and `bash run_d.sh` in the Decode container.

    Verify LocalService registration and DRAM capacity in the Memcache logs or at the configured MetaService metrics endpoint.

2. Follow the proxy and functional verification steps in the [A2 tab](#52-a2-proxy-and-functional-verification), [A3 tab](#52-a3-proxy-and-functional-verification), or [950DT tab](#52-950dt-proxy-and-functional-verification) of Section 5.2. Wait for the serving endpoints to respond before starting the proxy: the four A2 Prefill endpoints (`30080`, `30180`, `30280`, `30380`) and the A2 Decode endpoint (`30570`), all four A3 HTTP endpoints, or both 950DT HTTP endpoints. Check that a short request returns generated text and that the P and D logs show a successful Mooncake KV transfer.

    For A2, the pooled 4P1D layout starts the proxy in front of the four Prefill endpoints. The single-Prepfill proxy command in the A2 tab registers only one Prefill; set all four hosts and ports instead, for example:

    ```bash
    python3 load_balance_proxy_server_example.py \
      --prefiller-hosts "$LOCAL_SERVICE_IP" "$LOCAL_SERVICE_IP" "$LOCAL_SERVICE_IP" "$LOCAL_SERVICE_IP" \
      --prefiller-ports 30080 30180 30280 30380 \
      --decoder-hosts "$LOCAL_SERVICE_IP" \
      --decoder-ports 30570 \
      --host "$LOCAL_SERVICE_IP" \
      --port 8000
    ```

    An A2 request may be served by any of the four Prefill instances. After a few requests, confirm that each Prefill endpoint has received prefill work.
3. Send a long prompt through the proxy to model `qwen3.6-35b` on A3 or `qwen3.6` on A2 and 950DT. After Prefill saves the prefix to MemCache, send another request with the same token prefix and a different suffix.
4. Use Prefill logs or metrics to correlate the repeat request with external cache lookup and load activity. Confirm that the proxy returns a valid response. A faster repeat request can also result from a local prefix-cache hit, so use external cache logs or metrics to confirm Memcache reuse.

## 6 Functional Verification

After the server is started, send a request to verify basic model functionality. Replace `<SERVED_MODEL_NAME>` with the value of `--served-model-name` from your launcher (`qwen3.6-35b` for the A3 PD example, `qwen3.6` for the A2 and 950DT PD examples).

```shell
curl http://<server_ip>:<port>/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<SERVED_MODEL_NAME>",
    "prompt": "The future of AI is",
    "max_tokens": 50,
    "temperature": 0
  }'
```

Expected result: the HTTP status is 200 and the JSON response contains a `choices` field with generated text.

## 7 Accuracy Evaluation

### 7.1 Using AISBench

Refer to [Using AISBench](../../developer_guide/evaluation/using_ais_bench.md) for details. After execution, you can get the accuracy result of `Qwen3.6-35B-A3B-w8a8`.

For MMMU, follow the [AISBench MMMU dataset guide](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/datasets/mmmu/README_en.md)
to download [AI-ModelScope/MMMU](https://modelscope.cn/datasets/AI-ModelScope/MMMU/summary) into `ais_bench/datasets/mmmu`.

| dataset | metric | mode | hardware | vllm-api-general-chat |
| ------- | ------ | ---- | -------- | --------------------- |
| mmmu | accuracy | gen | 1 A3 Series (64GB x 16) node | 83.3 |
| gpqa | accuracy | gen | 1 A3 Series (64GB x 16) node | 83.3 |

### 7.2 Using Language Model Evaluation Harness

Refer to [Using lm_eval](../../developer_guide/evaluation/using_lm_eval.md) for installation and usage details. When using online serving, set `base_url` to the endpoint started in [Section 5](#5-online-service-deployment).

Set `SERVED_MODEL_NAME` to the value of the server's `--served-model-name`. Set `TOKENIZER_PATH` to the local directory on the machine running `lm_eval` that contains the tokenizer files for the served checkpoint from [Section 3.1](#31-model-weight).

The example below uses the W4A8C8 deployment in the [A3 tab of Section 5.2](#52-a3-series). If `lm_eval` runs in the serving container, reuse the local W4A8C8 checkpoint directory from the launchers. If the launchers use a ModelScope ID, set `TOKENIZER_PATH` to a local directory containing the tokenizer files for the same checkpoint. If `lm_eval` runs outside the serving container, set `BASE_URL` to the proxy address reachable from that machine.

```shell
SERVED_MODEL_NAME="qwen3.6-35b"
TOKENIZER_PATH="<YOUR_MODEL_PATH>"
BASE_URL="http://127.0.0.1:8000/v1/completions"

lm_eval \
  --model local-completions \
  --model_args "model=${SERVED_MODEL_NAME},tokenizer=${TOKENIZER_PATH},tokenizer_backend=huggingface,base_url=${BASE_URL},tokenized_requests=False,trust_remote_code=True" \
  --tasks gsm8k \
  --output_path ./
```

## 8 Performance Evaluation

### 8.1 Using AISBench

Refer to [Using AISBench for performance evaluation](../../developer_guide/evaluation/using_ais_bench.md#execute-performance-evaluation) for details.

### 8.2 Using vLLM Benchmark

Refer to [vLLM benchmark](https://docs.vllm.ai/en/latest/benchmarking/) for more details.

## 9 Performance Tuning

### 9.1 Recommended Configurations

The following configurations are for reference only. The optimal configuration depends on hardware type, maximum input/output length, request concurrency, prefix cache hit rate, and quantization. Tune the parameters in [Section 9.2](#92-tuning-guidelines) based on your actual workload.

The 950DT Products and A2/A3 Series configurations below follow their deployment examples in [Section 5.1](#51-single-node-online-deployment). The NPU count is the number used by the service, rather than the total number available on the node.

For each workload, benchmark Prefill and Decode separately and use the results to tune the Prefill-to-Decode ratio.

| Scenario | Deployment Mode | Total NPUs | Weight Version | Key Considerations |
| -------- | --------------- | ---------- | -------------- | ------------------ |
| Long context | Single-node online serving | 2 or more NPUs | W8A8 | Use larger `--max-model-len` and reserve enough KV cache. Lower `--max-num-seqs` if OOM occurs. |
| Long context | Single-node online serving | 1 950DT Products NPU | W8A8 MXFP8 | [Section 5.1](#51-single-node-online-deployment) uses TP=1, DP=1, `--max-model-len 135168`, `--max-num-batched-tokens 4096`, static kernel generation, and MTP with 3 speculative tokens. |
| Long context | Single-node online serving | 2 A2 Series NPUs | W8A8 | [Section 5.1](#51-single-node-online-deployment) uses TP=2, DP=1, `--max-model-len 135168`, `--max-num-batched-tokens 16384`, and MTP with 3 speculative tokens. |
| Long context | Single-node online serving | 2 A3 Series NPUs | W8A8 | [Section 5.1](#51-single-node-online-deployment) uses TP=2, DP=1, `--max-model-len 135168`, `--max-num-batched-tokens 4096`, and MTP with 3 speculative tokens. |
| High throughput | Single-node online serving | 8 or more NPUs | W8A8 | Increase local DP groups within one node and tune `--max-num-batched-tokens`. |
| Low latency | Single-node online serving | 2 or more NPUs | W8A8 | Use smaller `--max-num-batched-tokens`, full decode ACLGraph, and disable speculative decoding by default. |

| Scenario | Node Role | NPUs | TP | DP | Max Num Seqs | Max Model Len | Max Num Batched Tokens | Prefix Cache | Main Optimizations |
| -------- | --------- | ---- | -- | -- | ------------ | ------------- | ---------------------- | ------------ | ------------------ |
| Long context | Single node | 2 or more | 2 | 1 | 128 | 262144 | 16384 | On | FullGraph, sequence parallelism, shared expert overlap, CPU binding |
| Long context (950DT Products) | Single node | 1 | 1 | 1 | 128 | 135168 | 4096 | On | Model Runner V2, full decode ACLGraph, static kernel, MTP, CPU binding |
| Long context (A2 Series) | Single node | 2 | 2 | 1 | 128 | 135168 | 16384 | On | Model Runner V2, `FULL_AND_PIECEWISE` ACLGraph, expert parallelism, shared expert overlap, MTP, CPU binding |
| Long context (A3 Series) | Single node | 2 | 2 | 1 | 128 | 135168 | 4096 | On | Model Runner V2, `FULL_AND_PIECEWISE` ACLGraph, expert parallelism, shared expert overlap, MTP, CPU binding |
| High throughput | Single node | 8 or more | 2 | 4 or more | 32 per DP | 65536 | 8192 | On | FullGraph, sequence parallelism, async scheduling, shared expert overlap |
| Low latency | Single node | 2 or more | 2 | 1 | Tune by concurrency | 32768 or 65536 | 1024 to 4096 | Workload dependent | FullGraph, CPU binding, speculative decoding disabled |

### 9.2 Tuning Guidelines

Refer to [Public Performance Tuning Documentation](../../developer_guide/performance_and_debug/optimization_and_tuning.md) for general tuning methods, and refer to [Feature Matrix](../../user_guide/support_matrix/feature_matrix.md) for feature descriptions.

Recommended tuning order:

1. Use single-node deployment. If more throughput is required, increase local DP groups within the same node.
2. Choose the maximum context length with `--max-model-len`. Long context increases KV cache usage, so reduce `--max-num-seqs` or `--gpu-memory-utilization` if OOM occurs.
3. Tune `--max-num-batched-tokens`. Larger values usually improve prefill throughput but increase activation memory. Decode-heavy workloads usually need smaller values.
4. Tune `--max-num-seqs` according to service concurrency. Requests above this value wait in the queue and the waiting time is counted in TTFT and TPOT.
5. Tune `--gpu-memory-utilization`. Increase it to provide more KV cache, but leave headroom for runtime memory fluctuation and expert imbalance.
6. Tune ACLGraph capture. `FULL_DECODE_ONLY` is recommended for decode. If you set `cudagraph_capture_sizes` manually, include common decode batch sizes. With sequence parallelism, use capture sizes that are multiples of TP size.

**Prefix cache retention.** With prefix caching enabled, try adding [`--prefix-cache-retention-interval None`](https://docs.vllm.ai/en/latest/configuration/engine_args/#-prefix-cache-retention-interval) to the serving command (Prefill in PD)
for cold requests that share a long prefix and have different suffixes.
Check HBM usage, since retaining more checkpoints can increase cache use.

**Hybrid block size and prefix-cache hit rate.** Qwen3.6-35B-A3B uses a hybrid attention architecture, so the effective block size is derived at startup so that one attention page can index the recurrent-state cache page: it is computed from the per-NPU recurrent state size and the per-token attention KV size, and the `--block-size` CLI value acts only as a lower bound. For Qwen3.6-35B-A3B the resolved value is `1152` when the KV cache uses the default bf16 dtype; with `--kv-cache-dtype mxfp8` the C8 kernel block is `512` tokens, so the value is a multiple of `512` and is not `1152`. The startup log line containing `Setting attention block size to <N> tokens` reports the value for the current configuration (for the default bf16 case, `<N>` is `1152`). Check this log line instead of assuming the CLI value took effect, and compare that value across releases when upgrading (the derivation depends on the recurrent state size and the alignment rules of each version), re-baselining prefix-cache-sensitive benchmarks before drawing performance conclusions.

By default, prefix caching matches whole blocks only, so a shared prefix aligned to the block boundary (a multiple of the resolved block size) achieves the maximum hit rate, while a prefix just inside a block boundary leaves a residual that must be recomputed on every request. When `--prefix-match-unit` is set, hits can also land inside a physical block, so aligning the shared prefix to that unit is enough and the residual can be reused (see the [Qwen3.8-27B tutorial](./Qwen3.8-27B.md) for the trade-offs). When the shared prefix is a system prompt under your control, size it to a multiple of the resolved block size (or of the configured prefix match unit).

### 9.3 Model-Specific Optimizations

| Optimization | Enablement | Benefit | Notes |
| ------------ | ---------- | ------- | ----- |
| Hybrid attention support | Enabled by model implementation | Supports Qwen3.6 long-context inference. | Tune context length based on KV cache capacity. |
| Full decode ACLGraph | `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` | Reduces operator dispatch overhead and stabilizes decode performance. | Recommended for decode-heavy serving. |
| Shared expert overlap | `--additional-config '{"multistream_overlap_shared_expert": true}'` | Overlaps shared expert computation in MoE workloads. | Recommended for throughput scenarios. |
| Prefix caching | `--enable-prefix-caching` | Improves repeated-prefix workloads. | Monitor HBM usage for long-context workloads; keep prefix caching disabled on Atlas 300I Duo (see [Section 5.1](#51-single-node-online-deployment)). |
| Qwen3.6 MTP speculative decoding | `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3, "enforce_eager": true}'` | Can improve decode throughput when stable and accepted tokens are high. | In [Section 5.1](#51-single-node-online-deployment), 950DT Products and A2/A3 Series use 3 speculative tokens; the optional Atlas 300I Duo configuration uses 1. Validate stability, TTFT, TPOT, and throughput for your workload. |

## 10 Known Issues on Model Runner V2

Model Runner V2 is the only runner in vLLM-Ascend; the two items below are open and affect batched serving.

### 10.1 Host-side prefill overhead when speculative decoding and ACL Graph are both enabled

**Phenomenon:** prefill TTFT is tens of percent higher than the previous runner while NPU kernel time is flat or slightly lower.

**Candidate cause:** CANN keeps single-operator ACLNN descriptors in a per-thread cache whose ceiling is `ACLNN_CACHE_LIMIT` (default `10000`), and keeps a separate process-wide pool for large fused operators. Speculative decoding with ACL Graph captures extra prefill and decode graphs, so the operator/shape working set grows; a worker has been observed holding about 9900 descriptor entries in aggregate right after startup, but that count is worker-wide and does not by itself show that a thread reached the per-thread ceiling. A torch profile of the affected configuration shows a large `aclnn*GetWorkspaceSize` and `*_Tiling` share; some operators keep the same call count but cost about 13x per call. Treat the cache as a hypothesis that the profile has to confirm, not as an established cause.

**Diagnosis and mitigation:** the per-thread ceiling is configurable. If a profile identifies a cache that is full, export a larger limit in the worker environment before startup, then re-measure the same workload:

```bash
export ACLNN_CACHE_LIMIT=100000
```

`ACLNN_CACHE_LIMIT` is a diagnostic knob rather than a guaranteed fix: in our own A/B runs on
vLLM-Ascend `v0.30.0` (Qwen3.6-35B-A3B-w8a8, TP=2, MTP=3, 12-wave prefill at 2048 and 8192 tokens)
raising it did not change the prefill wave time beyond run-to-run noise. Raising it also increases
host memory usage, because more operator descriptors are retained per worker. Keep the larger value
only if your own before/after comparison shows a reproducible gain. See
[#21741](https://github.com/vllm-project/vllm-ascend/issues/21741) for the profile signature and the
discussion.

### 10.2 Batched speculative decoding is not self-consistent yet

**Phenomenon:** with more than one sequence in a scheduler batch, two identical prompts can produce different final token sequences. The first divergent token is not fixed; it has been observed anywhere between index 10 and index 22 depending on scheduling and prefix-cache settings.

**Additional observation:** token equality is not sufficient as a pass criterion. Even the request whose token ids do match shows same-token logprob differences of up to `0.57` nats against a single-request run, i.e. several decode steps fall outside the repository decode tolerance (`0.1378`).

**Affected scope:** the batched speculative-decoding path. With one request at a time, or with speculative decoding disabled, the outputs are reproducible. Chunked prefill is mandatory for the `align` mamba cache mode, so a batch always mixes prefill and decode; this cannot be avoided by disabling chunked prefill.

**Solution:** for accuracy validation, submit one request per `generate()` call and compare token ids together with same-token logprobs against the frozen reference (Model Runner V1 on vLLM-Ascend v0.30.0). Track progress in [#21742](https://github.com/vllm-project/vllm-ascend/issues/21742).

## 11 FAQ

For common environment, installation, and general parameter issues, refer to [Public FAQs](../../faqs.md). This section covers model-specific issues for Qwen3.6-35B-A3B and the container startup error described under [glibc version error when starting the container](#docker-runtime-glibc-faq).

### 11.1 Why does the service report OOM during startup or soon after accepting requests?

**Phenomenon:** The service fails during profile run, or it starts successfully but reports OOM when real traffic arrives.

**Cause:** Qwen3.6 long-context serving consumes a large KV cache. Large `--max-model-len`, large `--max-num-seqs`, large `--max-num-batched-tokens`, or high `--gpu-memory-utilization` can leave insufficient HBM headroom.

**Solution:** Use the W8A8 model with `--quantization ascend` when possible, lower `--max-model-len`, lower `--max-num-seqs`, lower `--max-num-batched-tokens`, or reduce `--gpu-memory-utilization`. Keep `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`.

### 11.2 Why does enabling prefix caching not improve performance?

**Phenomenon:** Prefix caching is enabled, but throughput or latency does not improve.

**Cause:** Prefix caching only helps when requests share reusable prefixes. For random prompts or low cache hit rates, it may add memory pressure without visible gains.

**Solution:** Enable prefix caching for repeated-prefix workloads. For random benchmark datasets or memory-constrained long-context workloads, compare with `--no-enable-prefix-caching`.

### 10.3 Container Start Fails with a glibc Version Error {: #docker-runtime-glibc-faq }

{% include "getting_started/installation/ascend_docker_runtime_glibc_faq.inc.md" %}

### 10.4 Does Qwen3.6-35B-A3B require a full 8-card or 16-card node?

**Phenomenon:** The hardware table lists an A2 node with 8 NPUs or an A3 node with 16 NPUs, which may look like all NPUs are required.

**Cause:** The table describes supported node types, not the minimum number of NPUs that must be allocated to one service instance.

**Solution:** No. On A2/A3, the W8A8 example uses 2 NPUs with TP=2 and DP=1; on 950DT Products, the W8A8 MXFP8 example uses 1 NPU with TP=1 and DP=1. Select the devices with `ASCEND_RT_VISIBLE_DEVICES` and adjust TP/DP as needed. Other NPUs on the node remain available for additional instances or workloads.
