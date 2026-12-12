# Qwen3.6-35B-A3B

## 1 Introduction

!!! note

    The "PD Separation Deployment" mentioned in this document is provided only as an example/reference design to demonstrate the basic process of deploying Prefill and Decode in separated mode. It is not recommended for use in the production environment.

    **For the production environment on the customer side, [MindIE Motor](https://www.hiascend.com/document/detail/en/mindie/latest/quickstart/docs/en/user_guide/quick_start.md) + vLLM-Ascend is recommended.**

Qwen3.6-35B-A3B is a sparse MoE model in the Qwen3.6 family, with 35B total parameters and about 3B activated parameters per token. It uses the hybrid attention architecture used by Qwen3.5-style models, and is suitable for long-context online serving on Ascend hardware.

This document describes the main validation steps for the model, including supported features, prerequisites, installation, single-node online deployment, functional verification, accuracy and performance evaluation, performance tuning, and FAQs.

The `Qwen3.6-35B-A3B` model has been supported since vLLM-Ascend `v0.18.0rc1`. For 950DT Products, use `v0.30.0` or later. This guide's deployment examples target vLLM-Ascend `v0.30.0`; when using a newer version, check its release notes for configuration changes. The examples below use the version placeholder configured by the documentation build system.

## 2 Supported Features

Refer to [supported features](../../user_guide/support_matrix/supported_features.md) to get the model's supported feature matrix, including BF16, W8A8 quantization, chunked prefill, automatic prefix caching, asynchronous scheduling, tensor parallelism, expert parallelism, and ACLGraph support.

Refer to [Feature Guide](../../user_guide/feature_guide/index.md) to get feature configuration details.

## 3 Prerequisites

### 3.1 Model Weight

|  Weight Version  | Hardware Requirements | Download Links |
|------------------|-----------------------|----------------|
| `Qwen3.6-35B-A3B` (BF16 version) | 1 950DT Products (96GB x 8) node, 1 A3 series (64GB x 16) node, 1 A2 series (64GB x 8) node, or Atlas 300I Duo | [ModelScope](https://www.modelscope.cn/models/Qwen/Qwen3.6-35B-A3B) |
| `Qwen3.6-35B-A3B-w8a8` (quantized version) | 1 A3 series (64GB x 16) node, 1 A2 series (64GB x 8) node, or Atlas 300I Duo | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.6-35B-A3B-w8a8) |
| `Qwen3.6-35B-A3B-w8a8-mxfp8` (quantized version) | 1 950DT Products (96GB x 8) node | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.6-35B-A3B-w8a8-mxfp8) |
| `Qwen3.6-35B-A3B-w8a8c8-mxfp8` (quantized version) | 1 950DT Products (96GB x 8) node | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.6-35B-A3B-w8a8c8-mxfp8) |
| `Qwen3.6-35B-A3B-w4a8-mxfp` (quantized version) | 1 950DT Products (96GB x 8) node | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen3.6-35B-A3B-w4a8-mxfp) |

It is recommended to download the model weight to the shared directory of multiple nodes, such as `/root/.cache/`.

> **Path description**: Download the model weights to a directory of your choice and record it. Ensure the model path in the subsequent deployment command matches this directory.

## 4 Installation

### 4.1 Docker Image Installation {: #41-docker-image-installation }

{% include "getting_started/installation/ascend_docker_runtime.inc.md" %}

{% include "getting_started/installation/ascend_docker_runtime_glibc_warning.inc.md" %}

Refer to [using docker](../../getting_started/installation.md#installation-prebuilt-image) for the complete installation guide.

=== "950DT Products"

    ```bash
    # Download the model weight to /root/.cache in advance.
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a5
    export NAME=vllm-ascend

    docker run --rm \
      -e ASCEND_VISIBLE_DEVICES=0-7 \
      --name $NAME \
      --net=host \
      --shm-size=500g \
      -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
      -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
      -v /root/host:/root/host  \
      -v /usr/local/sbin:/usr/local/sbin \
      -v /var/log/npu:/usr/slog \
      -v /etc/hixlep:/etc/hixlep \
      -v /root/.cache:/root/.cache \
      -it $IMAGE bash
    ```

=== "A3 Series"

    ```bash

    # Download the model weight to /root/.cache in advance.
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

=== "A2 Series"

    ```bash

    # Download the model weight to /root/.cache in advance.
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}
    export NAME=vllm-ascend

    docker run --rm \
      -e ASCEND_VISIBLE_DEVICES=0-7 \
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

After entering the container, verify that vLLM and vLLM-Ascend can be imported:

```shell
python -c "import vllm, vllm_ascend; print('vllm and vllm_ascend are ready')"
```

### 4.2 Source Code Installation

You can also build and install `vllm-ascend` from source. Refer to [set up using python](../../getting_started/installation.md#installation-existing-cann-install).

!!! note

    For Atlas 300I Duo, source installation may pull in `triton` and `triton-ascend`. Uninstall them before running vLLM-Ascend on Atlas 300I Duo:

    ```bash
    pip uninstall -y triton-ascend triton
    ```

## 5 Online Service Deployment {: #5-online-service-deployment }

### 5.1 Single-Node Online Deployment

Single-node deployment runs both Prefill and Decode on the same node. `Qwen3.6-35B-A3B-w8a8` can be deployed on 1 A3 series (64GB x 16) or 1 A2 series (64GB x 8), or Atlas 300I Duo. `Qwen3.6-35B-A3B-w8a8-mxfp8` can be deployed on a single NPU of a 950DT Products (96GB x 8) node. The quantized versions need `--quantization ascend`.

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

=== "A2 Series / A3 Series"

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
    sysctl kernel.sched_migration_cost_ns=50000

    # Ensure the model path matches the directory recorded during download
    vllm serve Eco-Tech/Qwen3.6-35B-A3B-w8a8 \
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

    - `ASCEND_RT_VISIBLE_DEVICES=0,1`, `--tensor-parallel-size 2`, and `--data-parallel-size 1` run one model instance across the two selected NPUs with tensor parallelism and one data-parallel group.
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

=== "Atlas 300I Duo"

    ```shell
    export VLLM_USE_MODELSCOPE=True
    export ASCEND_RT_VISIBLE_DEVICES=0,1

    # Ensure the model path matches the directory recorded during download
    vllm serve Eco-Tech/Qwen3.6-35B-A3B-w8a8 \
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

Common Issues Tip: If the service fails to start, HBM is insufficient, or requests are not scheduled as expected, refer to [Public FAQs](../../faqs.md) first, and then check the model-specific FAQ in [Section 11](#11-faq).

**Service Verification:**

Loading the model weights and capturing graphs can take time, especially when static kernel generation is enabled in the 950DT example. Startup duration depends on storage speed and the selected configuration. Use the health check below to confirm that the service is ready.

Use the API port configured in the selected deployment command. For example, check the 950DT deployment from its serving node or container on port `8000`:

```shell
curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/health
```

For other deployments, use their configured API port. The Atlas 300I Duo example listens on `127.0.0.1:8080`, so run its check on the serving node or container. A healthy service returns HTTP `200`. If the check fails, inspect the startup log for errors and wait for initialization to finish. After the health check passes, use [Section 6](#6-functional-verification) to verify that the model generates a response.

### 5.2 Prefill-Decode Disaggregation (950DT Products)

This example deploys one Prefill (P) and one Decode (D) service on two NPUs of a single 950DT host. Each service uses one NPU with TP=1 and DP=1: physical device 0 runs P and device 1 runs D. P processes the prompt and produces the KV cache; D retrieves it through `MooncakeConnectorV2` and generates the output. Clients send requests through the standard Pull proxy.

| Service | Physical NPU | TP | DP | HTTP port | Mooncake port |
| ------- | ------------ | -- | -- | --------- | ------------- |
| Prefill | 0 | 1 | 1 | 30060 | 55440 |
| Decode | 1 | 1 | 1 | 30050 | 56460 |

The `MooncakeConnectorV2` configuration below uses `ascend_local_comm_res_path=/etc/hixlep`. Follow the [950PR&950DT communication configuration guide](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/features/pd_disaggregation_mooncake_multi_node.md#950pr950dt-products-communication-configuration) to prepare HIXL endpoint files for physical devices 0 and 1, and mount the directory into the container at `/etc/hixlep`. Use the same vLLM-Ascend version on both sides and keep their KV transfer topology settings consistent.

Start a 950DT container that can access devices 0 and 1, using the container setup in [Section 4.1](#41-docker-image-installation). To run the proxy inside that container, add the following bind mount to the `docker run` command, pointing to a host checkout that matches the installed vLLM-Ascend version:

```bash
-v /path/to/vllm-ascend:/workspace/vllm-ascend \
```

Run P and D in separate terminals inside the container. Both services use the same service NIC, service IP, and `Eco-Tech/Qwen3.6-35B-A3B-w8a8-mxfp8` model; their HTTP and Mooncake ports differ, and their NPU assignments must not overlap. Set `nic_name` and `local_ip` to values for the host. The scripts load the model from ModelScope and use Model Runner V2.

#### 5.2.1 Prefill Service

Create `run_p.sh` inside the 950DT container and set its NIC and IP. This service uses device 0, TP=1, DP=1, and HTTP port `30060`.

```bash
#!/usr/bin/env bash
set -euo pipefail

nic_name="<SERVICE_NIC>"
local_ip="<LOCAL_SERVICE_IP>"

export VLLM_USE_MODELSCOPE=True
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
export HCCL_EXEC_TIMEOUT=204
export HCCL_CONNECT_TIMEOUT=120
export VLLM_HOST_IP="$local_ip"
export VLLM_KV_CACHE_LAYOUT=HND
export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"

vllm serve Eco-Tech/Qwen3.6-35B-A3B-w8a8-mxfp8 \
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
  --max-model-len 135168 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 65535 \
  --gpu-memory-utilization 0.90 \
  --seed 1024 \
  --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --compilation-config '{"cudagraph_mode":"PIECEWISE"}' \
  --additional-config '{
    "enable_cpu_binding": true,
    "ascend_compilation_config": {
      "enable_npugraph_ex": false,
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
      "ascend_local_comm_res_path": "/etc/hixlep",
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

```text
INFO:     Started server process [1817626]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
```

If P does not become ready, check the visible NPU, the NIC and `local_ip` mapping, HTTP port `30060`, Mooncake port `55440`, and the `/etc/hixlep` resources.

#### 5.2.2 Decode Service

Create `run_d.sh` inside the same 950DT container. Set the same NIC and IP as P. D uses device 1, TP=1, DP=1, and HTTP port `30050`. It is a separate service instance, so no cross-node DP rank or DP RPC port is needed.

```bash
#!/usr/bin/env bash
set -euo pipefail

nic_name="<SERVICE_NIC>"
local_ip="<LOCAL_SERVICE_IP>"

export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=1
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
export VLLM_KV_CACHE_LAYOUT=HND
export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"

vllm serve Eco-Tech/Qwen3.6-35B-A3B-w8a8-mxfp8 \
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
  --max-model-len 135168 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 300 \
  --gpu-memory-utilization 0.90 \
  --seed 1024 \
  --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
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
    "kv_role": "kv_consumer",
    "kv_port": "56460",
    "engine_id": "6",
    "kv_connector_extra_config": {
      "ascend_local_comm_res_path": "/etc/hixlep",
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

```text
INFO:     Started server process [1817724]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
```

If D does not become ready, check the visible NPU, the NIC and `local_ip` mapping, HTTP port `30050`, Mooncake port `56460`, and the `/etc/hixlep` resources.

#### 5.2.3 Proxy and Functional Verification

After P and D are ready, run the standard Pull proxy for `MooncakeConnectorV2` in a third terminal in the container. The script is at [`examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py`](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py), relative to the repository root. With the bind mount above, enter its directory before starting the proxy. P, D, and the proxy share the service IP and use different HTTP ports:

```bash
cd /workspace/vllm-ascend/examples/disaggregated_prefill_v1
LOCAL_SERVICE_IP="<LOCAL_SERVICE_IP>"

python3 load_balance_proxy_server_example.py \
  --prefiller-hosts "$LOCAL_SERVICE_IP" \
  --prefiller-ports 30060 \
  --decoder-hosts "$LOCAL_SERVICE_IP" \
  --decoder-ports 30050 \
  --host "$LOCAL_SERVICE_IP" \
  --port 8000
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
- Both use Model Runner V2 and MTP. P uses `PIECEWISE` with `npugraph_ex` disabled; D uses `FULL_DECODE_ONLY` with `npugraph_ex` enabled.

### 5.3 Prefill-Decode Disaggregation

=== "A3 Series"

    This example deploys one Prefill (P) and one Decode (D) service on four NPUs of a single A3 host. Each service uses two NPUs with TP=2 and DP=1: physical devices 4,5 run P and devices 6,7 run D. P processes the prompt and produces the KV cache; D retrieves it through `MooncakeConnectorV2` and generates the output. Clients send requests through the standard Pull proxy.

    | Service | Physical NPU | TP | DP | HTTP port | Mooncake port |
    | ------- | ------------ | -- | -- | --------- | ------------- |
    | Prefill | 4,5 | 2 | 1 | 30060 | 55440 |
    | Decode | 6,7 | 2 | 1 | 30050 | 56460 |

    Use the bundled Mooncake library and prepare A3 communication according to the [Mooncake PD guide](../features/pd_disaggregation_mooncake_multi_node.md). The 950PR/950DT HIXL endpoint files and `ascend_local_comm_res_path` are not needed for this A3 example. Use matching vLLM, vLLM-Ascend, CANN, and Mooncake versions on both sides.

    Start an A3 container that can access devices 4,5,6,7, using the container setup in [Section 4.1](#41-docker-image-installation). To run the proxy inside that container, add the following bind mounts to the `docker run` command, pointing to a host checkout that matches the installed vLLM-Ascend version:

    ```bash
    -v /path/to/vllm-ascend:/workspace/vllm-ascend \
    -v /path/to/weights:/mnt/weight:ro \
    ```

    Run P and D in separate terminals inside the container. Both services use the same service NIC, service IP, and `/mnt/weight/Qwen3.6-35B-A3B-w8a8` model; their HTTP and Mooncake ports differ, and their NPU assignments must not overlap. Set `nic_name` and `local_ip` to values for the host. Download the W8A8 weights from Section 3.1 into the mounted weight directory first. Both services use Model Runner V2. Keep all service ports available; the Mooncake base ports are above the reserved A3 transport range `20000-35999`.

    #### 5.3.1 Prefill Service

    Create `run_p.sh` inside the A3 container and set its NIC and IP. This service uses devices 4,5, TP=2, DP=1, and HTTP port `30060`.

    ```bash
    #!/usr/bin/env bash
    set -eo pipefail

    if command -v conda >/dev/null 2>&1 && [ "${CONDA_SHLVL:-0}" -gt 0 ]; then
      conda deactivate
    fi

    nic_name="<SERVICE_NIC>"
    local_ip="<LOCAL_SERVICE_IP>"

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
    export VLLM_KV_CACHE_LAYOUT=HND
    export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"

    vllm serve /mnt/weight/Qwen3.6-35B-A3B-w8a8 \
      --host "$local_ip" \
      --port 30060 \
      --served-model-name qwen3.6 \
      --tokenizer /mnt/weight/Qwen3.6-35B-A3B-w8a8 \
      --trust-remote-code \
      --quantization ascend \
      --tensor-parallel-size 2 \
      --data-parallel-size 1 \
      --max-model-len 135168 \
      --max-num-seqs 128 \
      --max-num-batched-tokens 16384 \
      --gpu-memory-utilization 0.90 \
      --seed 1024 \
      --enable-prefix-caching \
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
        "kv_port": "55440",
        "engine_id": "4",
        "kv_connector_extra_config": {
          "prefill": {"dp_size": 1, "tp_size": 2},
          "decode": {"dp_size": 1, "tp_size": 2}
        }
      }'
    ```

    Run the script in the first terminal:

    ```bash
    bash run_p.sh
    ```

    If the Prefill service starts successfully, information similar to the following example is displayed (the process ID varies):

    ```text
    INFO:     Started server process [44611]
    INFO:     Waiting for application startup.
    INFO:     Application startup complete.
    ```

    In another terminal, replace `<LOCAL_SERVICE_IP>` with the configured service IP and check the Prefill HTTP endpoint:

    ```bash
    curl -fsS -o /dev/null -w '%{http_code}\n' "http://<LOCAL_SERVICE_IP>:30060/health"
    ```

    A ready service returns HTTP `200`. This checks process readiness only; verify generation and KV transfer through the proxy in Section 5.3.3. If P does not become ready, check the visible NPU, the NIC and `local_ip` mapping, HTTP port `30060`, Mooncake port `55440`, and A3 communication setup.

    #### 5.3.2 Decode Service

    Create `run_d.sh` inside the same A3 container. Set the same NIC and IP as P. D uses devices 6,7, TP=2, DP=1, and HTTP port `30050`. It is a separate service instance, so no cross-node DP rank or DP RPC port is needed.

    ```bash
    #!/usr/bin/env bash
    set -eo pipefail

    if command -v conda >/dev/null 2>&1 && [ "${CONDA_SHLVL:-0}" -gt 0 ]; then
      conda deactivate
    fi

    nic_name="<SERVICE_NIC>"
    local_ip="<LOCAL_SERVICE_IP>"

    export VLLM_USE_FASTOKENS=1
    export ASCEND_RT_VISIBLE_DEVICES=6,7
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
    export VLLM_KV_CACHE_LAYOUT=HND
    export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"

    vllm serve /mnt/weight/Qwen3.6-35B-A3B-w8a8 \
      --host "$local_ip" \
      --port 30050 \
      --served-model-name qwen3.6 \
      --tokenizer /mnt/weight/Qwen3.6-35B-A3B-w8a8 \
      --trust-remote-code \
      --quantization ascend \
      --tensor-parallel-size 2 \
      --data-parallel-size 1 \
      --max-model-len 135168 \
      --max-num-seqs 128 \
      --max-num-batched-tokens 16384 \
      --gpu-memory-utilization 0.90 \
      --seed 1024 \
      --enable-prefix-caching \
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
        "kv_port": "56460",
        "engine_id": "6",
        "kv_connector_extra_config": {
          "prefill": {"dp_size": 1, "tp_size": 2},
          "decode": {"dp_size": 1, "tp_size": 2}
        }
      }'
    ```

    Run the script in the second terminal:

    ```bash
    bash run_d.sh
    ```

    If the Decode service starts successfully, information similar to the following example is displayed (the process ID varies):

    ```text
    INFO:     Started server process [44612]
    INFO:     Waiting for application startup.
    INFO:     Application startup complete.
    ```

    In another terminal, replace `<LOCAL_SERVICE_IP>` with the configured service IP and check the Decode HTTP endpoint:

    ```bash
    curl -fsS -o /dev/null -w '%{http_code}\n' "http://<LOCAL_SERVICE_IP>:30050/health"
    ```

    A ready service returns HTTP `200`. This checks process readiness only; verify generation and KV transfer through the proxy in Section 5.3.3. If D does not become ready, check the visible NPU, the NIC and `local_ip` mapping, HTTP port `30050`, Mooncake port `56460`, and A3 communication setup.

    #### 5.3.3 Proxy and Functional Verification

    After P and D are ready, run the standard Pull proxy for `MooncakeConnectorV2` in a third terminal in the container. The script is at [`examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py`](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py), relative to the repository root. With the bind mount above, enter its directory before starting the proxy. P, D, and the proxy share the service IP and use different HTTP ports:

    ```bash
    cd /workspace/vllm-ascend/examples/disaggregated_prefill_v1
    LOCAL_SERVICE_IP="<LOCAL_SERVICE_IP>"

    python3 load_balance_proxy_server_example.py \
      --prefiller-hosts "$LOCAL_SERVICE_IP" \
      --prefiller-ports 30060 \
      --decoder-hosts "$LOCAL_SERVICE_IP" \
      --decoder-ports 30050 \
      --host "$LOCAL_SERVICE_IP" \
      --port 8000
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

    - Both services use `--served-model-name qwen3.6`, matching the request and evaluation examples in Sections 6 and 7.2. They use `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`, consistent with Sections 5.1 and 9.3.
    - P and D each use DP=1 and TP=2, so both `kv_connector_extra_config` blocks specify `prefill: DP1/TP2` and `decode: DP1/TP2`. P is the `kv_producer`; D is the `kv_consumer`.
    - Both use `--max-num-batched-tokens 16384` as a starting point inherited from the colocated configuration, not a measured PD optimum. Both enable prefix caching. Tune batching against request lengths, concurrency, KV cache use, and TTFT/TPOT.
    - Both use Model Runner V2 and MTP. Both retain the colocated `FULL_AND_PIECEWISE` mode with `enable_npugraph_ex=true` and the hybrid KV cache manager enabled.

    Profiling is optional. To collect traces, export `VLLM_SERVER_DEV_MODE=1` and add `--profiler-config` to the relevant service command with a writable, service-specific `torch_profiler_dir`. Mount that output directory into the container. Validate this example on A3 hardware before relying on it; no PD performance result is implied by the starting parameters.

### 5.4 Pooled Prefill-Decode Disaggregation

!!! warning "Validation only"

    The [model support matrix](../../user_guide/support_matrix/supported_models.md) lists non-layerwise MemCache KV pooling as unsupported for Qwen3.6-35B-A3B on A3 and 950DT. Use the examples in this section to validate the configurations.

Add a shared MemCache DRAM KV cache pool to the ordinary PD deployment for your hardware. Prefill (P) looks up and stores reusable prefixes through AscendStore. Decode (D) pulls the current request's KV from P through `MooncakeConnectorV2`.

#### 5.4.1 Prepare MemCache

Both examples run P, D, and one MetaService in a single container on one host. Prepare the container from [Section 5.3](#53-prefill-decode-disaggregation) for A3 or [Section 5.2](#52-prefill-decode-disaggregation-950dt-products) for 950DT, and check the hardware requirements in the corresponding tab below. Use the same checkpoint revision and tokenizer for P and D. Check that the selected vLLM Ascend image has compatible MemCache and MemFabric packages, each at least version 1.3.0.

```bash
python3 -m pip show memcache-hybrid memfabric-hybrid
```

If either package is missing, follow the software installation step in the [MemCache deployment guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend) using the Python environment that runs `vllm`. Ensure that `/etc/hccn.conf` and the host Ascend driver directory are available in the container. Check that `/usr/local/Ascend/driver/version.info` is readable and that MemFabric supports the driver.

Choose an absolute `<MEMCACHE_CONFIG_DIR>` inside the container for `memcache-env.sh`, `mmc-meta.conf`, and the hardware-specific `mmc-local.conf`. Save the following block as `memcache-env.sh`. Set each library path to the corresponding package's `Location` from `pip show` plus `/memcache_hybrid/lib` or `/memfabric_hybrid/lib`. Source this file for MetaService and both launchers to load the libraries and use the same `PYTHONHASHSEED`.

```bash
export MEMCACHE_LIB_DIR="<MEMCACHE_LIBRARY_DIRECTORY>"
export MEMFABRIC_LIB_DIR="<MEMFABRIC_LIBRARY_DIRECTORY>"
export PYTHON_LIB_DIR="$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR") or "")')"
export LD_LIBRARY_PATH="${MEMCACHE_LIB_DIR}:${MEMFABRIC_LIB_DIR}${PYTHON_LIB_DIR:+:${PYTHON_LIB_DIR}}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONHASHSEED=0
```

For the single-container examples, replace `<META_SERVICE_IP>` with `127.0.0.1` in both INI files. For separate network namespaces, use an IP address on the MetaService host that both P and D containers can reach. Apply it in `mmc-meta.conf`, every `mmc-local.conf`, and the readiness check below. See the [MemCache deployment guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend) for network and transport requirements. Use free ports for MetaService (`55037`), ConfigStore (`56037`), and metrics (`58037`). If you change a port, update the corresponding endpoint in the INI files and the readiness check.

Save the following as `mmc-meta.conf` in `<MEMCACHE_CONFIG_DIR>` on the MetaService side.

```ini
ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:55037
ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:56037
ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:58037
ock.mmc.log_level = info
```

Start one MetaService in its own terminal and leave it running.

```bash
source "<MEMCACHE_CONFIG_DIR>/memcache-env.sh"
export MMC_META_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-meta.conf"
python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'
```

Before starting P and D, verify that both TCP endpoints accept connections and that the metrics endpoint responds. Run these checks from another terminal in the serving container. With separate network namespaces, run them from both serving containers and set `META_SERVICE_IP` to the address used in the INI files.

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

#### 5.4.2 Configure Prefill and Decode

=== "950DT Products"

    This tab extends the W8A8 MXFP8 950DT deployment in [Section 5.2](#52-prefill-decode-disaggregation-950dt-products).

    | Service | Physical NPU | TP | DP | HTTP port | Mooncake KV port | MemCache lookup |
    | ------- | ------------ | -- | -- | --------- | ---------------- | --------------- |
    | Prefill | 0 | 1 | 1 | 30060 | 55440 | Enabled |
    | Decode | 1 | 1 | 1 | 30050 | 56460 | Disabled |

    ##### Prepare LocalService

    Prepare the container, service NIC and IP, and Pull proxy as described in Section 5.2. Use the same `Eco-Tech/Qwen3.6-35B-A3B-w8a8-mxfp8` checkpoint and tokenizer on both sides. Prepare and mount the HIXL endpoint resources at `/etc/hixlep` for physical NPUs `0` and `1`.

    This example uses `device_urma` for UB. Follow the 950DT container and UB prerequisites in the [MemCache deployment guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend). These include exposing `/dev/ummu` and `/dev/uburma` and mounting `/usr/bin/urma_admin`, `/lib/route.conf`, and `/etc/hccl_rootinfo.json`.

    Save the following as `mmc-local.conf` in the configuration directory for both P and D. Replace `<META_SERVICE_IP>` with the address chosen in [Section 5.4.1](#541-prepare-memcache). The AscendStore workers initialize LocalService inside vLLM.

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

    This example allocates `1GB` of host DRAM per LocalService instance. Size the pool for the prefix lengths under test and the total host memory available after reserving memory for both serving processes.

    ##### Update the P and D launchers

    Reuse `run_p.sh` and `run_d.sh` from Section 5.2, including their device assignments, parallelism, service endpoints, and local prefix caching. In both scripts, add the following after the existing runtime and library setup and before `vllm serve`:

    ```bash
    source "<MEMCACHE_CONFIG_DIR>/memcache-env.sh"
    export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-local.conf"
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    ```

    Replace each existing `--kv-transfer-config` value with its JSON object below, enclosed in single quotes. `MultiConnector` groups Mooncake V2 and AscendStore. Both sides use non-layerwise MemCache operation. `lookup_rpc_port` identifies a local IPC socket. Use different identifiers for services sharing `VLLM_RPC_BASE_PATH` and the same DP index.

    **Prefill (`run_p.sh`)**

    ```json
    {
      "kv_connector": "MultiConnector",
      "kv_role": "kv_producer",
      "kv_load_failure_policy": "fail",
      "kv_port": "55440",
      "engine_id": "4",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_buffer_device": "npu",
            "kv_role": "kv_producer",
            "kv_port": "55440",
            "engine_id": "4",
            "kv_connector_extra_config": {
              "ascend_local_comm_res_path": "/etc/hixlep",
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
              "use_layerwise": false,
              "enable_lookup": true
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
      "kv_load_failure_policy": "fail",
      "kv_port": "56460",
      "engine_id": "6",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_buffer_device": "npu",
            "kv_role": "kv_consumer",
            "kv_port": "56460",
            "engine_id": "6",
            "kv_connector_extra_config": {
              "ascend_local_comm_res_path": "/etc/hixlep",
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
              "use_layerwise": false,
              "enable_lookup": false
            }
          }
        ]
      }
    }
    ```

=== "A3 Series"

    This tab extends the W8A8 A3 deployment in [Section 5.3](#53-prefill-decode-disaggregation).

    | Service | Physical NPUs | TP | DP | HTTP port | Mooncake KV port | MemCache lookup |
    | ------- | ------------- | -- | -- | --------- | ---------------- | --------------- |
    | Prefill | 4,5 | 2 | 1 | 30060 | 55440 | Enabled |
    | Decode | 6,7 | 2 | 1 | 30050 | 56460 | Disabled |

    ##### Prepare LocalService

    Prepare the container, W8A8 weights, service NIC and IP, and Pull proxy as described in the linked A3 PD deployment example. The container needs access to physical NPUs `4,5,6,7` and enough host DRAM for both serving processes and the pool.

    This example uses `device_sdma` for HCCS and requires LingQu Computing Network 1.5 or later. See the [MemCache deployment guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend) for A3 requirements.

    Save the following as `mmc-local.conf` in the configuration directory for both P and D. Replace `<META_SERVICE_IP>` with the address chosen in [Section 5.4.1](#541-prepare-memcache). AscendStore workers in vLLM connect to the pool without contributing memory. The standalone LocalService on each A3 host provides the pool DRAM.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:55037
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:56037
    ock.mmc.log_level = info
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_sdma
    ock.mmc.local_service.dram.size = 0GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ock.mmc.local_service.storage.enabled = false
    ```

    Copy the file to `mmc-local-standalone.conf` and set the copy's `dram.size` to the desired pool capacity on this host, for example `160GB`. Check available host memory with `free -h` and leave memory for vLLM and the operating system. Source `memcache-env.sh` and follow the [standalone deployment instructions](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#Memcache-and-vLLM-Separated-Deployment) to start the provider after MetaService and before P and D.

    ##### Update the P and D launchers

    Reuse `run_p.sh` and `run_d.sh` from [Section 5.3](#53-prefill-decode-disaggregation). Keep the model settings, device assignments, service endpoints, and local prefix caching from those launchers. In both scripts, add the following after the existing runtime and library setup and before `vllm serve`:

    ```bash
    source "<MEMCACHE_CONFIG_DIR>/memcache-env.sh"
    export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-local.conf"
    export ACL_OP_INIT_MODE=1
    export ASCEND_ENABLE_USE_FABRIC_MEM=1
    ```

    Replace the existing `--kv-transfer-config` argument in each launcher with the corresponding JSON object below, enclosed in single quotes. `MultiConnector` groups the original Mooncake configuration with AscendStore. `lookup_rpc_port` identifies a local IPC socket. Use different identifiers for services sharing `VLLM_RPC_BASE_PATH` and the same DP index.

    **Prefill (`run_p.sh`)**

    ```json
    {
      "kv_connector": "MultiConnector",
      "kv_role": "kv_producer",
      "kv_load_failure_policy": "fail",
      "kv_port": "55440",
      "engine_id": "4",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_buffer_device": "npu",
            "kv_role": "kv_producer",
            "kv_port": "55440",
            "engine_id": "4",
            "kv_connector_extra_config": {
              "prefill": {
                "dp_size": 1,
                "tp_size": 2
              },
              "decode": {
                "dp_size": 1,
                "tp_size": 2
              }
            }
          },
          {
            "kv_connector": "AscendStoreConnector",
            "kv_role": "kv_producer",
            "kv_connector_extra_config": {
              "backend": "memcache",
              "lookup_rpc_port": "47",
              "use_layerwise": false,
              "enable_lookup": true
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
      "kv_load_failure_policy": "fail",
      "kv_port": "56460",
      "engine_id": "6",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_buffer_device": "npu",
            "kv_role": "kv_consumer",
            "kv_port": "56460",
            "engine_id": "6",
            "kv_connector_extra_config": {
              "prefill": {
                "dp_size": 1,
                "tp_size": 2
              },
              "decode": {
                "dp_size": 1,
                "tp_size": 2
              }
            }
          },
          {
            "kv_connector": "AscendStoreConnector",
            "kv_role": "kv_consumer",
            "kv_connector_extra_config": {
              "backend": "memcache",
              "lookup_rpc_port": "48",
              "use_layerwise": false,
              "enable_lookup": false
            }
          }
        ]
      }
    }
    ```

#### 5.4.3 Start and verify the pooled service

1. For this verification, export `VLLM_SERVER_DEV_MODE=1` in the Prefill terminal before starting Prefill. Wait for MetaService to be ready.

    For MemCache deployments on A3, also wait for the standalone provider to register its DRAM.

    Run `bash run_p.sh` and `bash run_d.sh` in separate terminals. Verify LocalService registration and DRAM capacity in the MemCache logs or at the configured MetaService metrics endpoint.

2. Check both P and D `/health` endpoints on the service IP and HTTP ports `30060` and `30050`. Once both respond successfully, follow [Section 5.3.3](#533-proxy-and-functional-verification) for A3 or [Section 5.2.3](#523-proxy-and-functional-verification) for 950DT to start the Pull proxy and send a short generation request. Check that the request returns generated text and that the P and D logs show a successful Mooncake KV transfer.
3. Send a long prompt to model `qwen3.6` through the proxy. Wait for the Prefill logs to confirm that the prefix has been saved to MemCache.
4. Clear the local NPU prefix cache by sending the following request directly to Prefill. Replace `<PREFILL_IP>` with the Prefill service IP. `reset_external=false` preserves the stored prefix in the shared DRAM pool.

    ```bash
    curl --noproxy '*' --fail --silent --show-error -X POST \
      'http://<PREFILL_IP>:30060/reset_prefix_cache?reset_external=false'
    ```

5. After the reset succeeds, send another request through the proxy with the same long token prefix and a different suffix. Verify that the request returns generated text, the Prefill logs report positive `kvpool hit tokens` and `need to load` counts, and the MemCache logs show a successful read.

## 6 Functional Verification

After the server is started, send a request to verify basic model functionality.

```shell
curl http://<server_ip>:<port>/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6",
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
| mmmu | accuracy | gen | 1 A3 series (64GB x 16) node | 83.3 |
| gpqa | accuracy | gen | 1 A3 series (64GB x 16) node | 83.3 |

### 7.2 Using Language Model Evaluation Harness

Refer to [Using lm_eval](../../developer_guide/evaluation/using_lm_eval.md) for installation and usage details. When using online serving, set `base_url` to the endpoint started in [Section 5](#5-online-service-deployment).

```shell
lm_eval \
  --model local-completions \
  --model_args model=qwen3.6,base_url=http://127.0.0.1:8000/v1/completions,tokenized_requests=False,trust_remote_code=True \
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

For A3 and 950DT PD deployments with a MemCache DRAM pool, see the P and D configuration tables in [Section 5.4](#54-pooled-prefill-decode-disaggregation).

| Scenario | Deployment Mode | Total NPUs | Weight Version | Key Considerations |
| -------- | --------------- | ---------- | -------------- | ------------------ |
| Long context | Single-node online serving | 2 or more NPUs | W8A8 | Use larger `--max-model-len` and reserve enough KV cache. Lower `--max-num-seqs` if OOM occurs. |
| Long context | Single-node online serving | 1 950DT Products NPU | W8A8 MXFP8 | [Section 5.1](#51-single-node-online-deployment) uses TP=1, DP=1, `--max-model-len 135168`, `--max-num-batched-tokens 4096`, static kernel generation, and MTP with 3 speculative tokens. |
| Long context | Single-node online serving | 2 A2/A3 Series NPUs | W8A8 | [Section 5.1](#51-single-node-online-deployment) uses TP=2, DP=1, `--max-model-len 135168`, `--max-num-batched-tokens 4096`, and MTP with 3 speculative tokens. |
| High throughput | Single-node online serving | 8 or more NPUs | W8A8 | Increase local DP groups within one node and tune `--max-num-batched-tokens`. |
| Low latency | Single-node online serving | 2 or more NPUs | W8A8 | Use smaller `--max-num-batched-tokens`, full decode ACLGraph, and disable speculative decoding by default. |

| Scenario | Node Role | NPUs | TP | DP | Max Num Seqs | Max Model Len | Max Num Batched Tokens | Prefix Cache | Main Optimizations |
| -------- | --------- | ---- | -- | -- | ------------ | ------------- | ---------------------- | ------------ | ------------------ |
| Long context | Single node | 2 or more | 2 | 1 | 128 | 262144 | 16384 | On | FullGraph, sequence parallelism, shared expert overlap, CPU binding |
| Long context (950DT Products) | Single node | 1 | 1 | 1 | 128 | 135168 | 4096 | On | Model Runner V2, full decode ACLGraph, static kernel, MTP, CPU binding |
| Long context (A2/A3 Series) | Single node | 2 | 2 | 1 | 128 | 135168 | 4096 | On | Model Runner V2, `FULL_AND_PIECEWISE` ACLGraph, expert parallelism, shared expert overlap, MTP, CPU binding |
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

For common environment, installation, and general parameter issues, refer to [Public FAQs](../../faqs.md). This section covers model-specific issues for Qwen3.6-35B-A3B and the container startup error described under [GLIBC version error when starting the container](#docker-runtime-glibc-faq).

### 11.1 Why does the service report OOM during startup or soon after accepting requests?

**Phenomenon:** The service fails during profile run, or it starts successfully but reports OOM when real traffic arrives.

**Cause:** Qwen3.6 long-context serving consumes a large KV cache. Large `--max-model-len`, large `--max-num-seqs`, large `--max-num-batched-tokens`, or high `--gpu-memory-utilization` can leave insufficient HBM headroom.

**Solution:** Use the W8A8 model with `--quantization ascend` when possible, lower `--max-model-len`, lower `--max-num-seqs`, lower `--max-num-batched-tokens`, or reduce `--gpu-memory-utilization`. Keep `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`.

### 11.2 Why does enabling prefix caching not improve performance?

**Phenomenon:** Prefix caching is enabled, but throughput or latency does not improve.

**Cause:** Prefix caching only helps when requests share reusable prefixes. For random prompts or low cache hit rates, it may add memory pressure without visible gains.

**Solution:** Enable prefix caching for repeated-prefix workloads. For random benchmark datasets or memory-constrained long-context workloads, compare with `--no-enable-prefix-caching`.

### 10.3 Container Start Fails with a GLIBC Version Error {: #docker-runtime-glibc-faq }

{% include "getting_started/installation/ascend_docker_runtime_glibc_faq.inc.md" %}
