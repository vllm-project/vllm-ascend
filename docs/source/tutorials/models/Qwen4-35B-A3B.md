# Qwen4-35B-A3B (Experimental)

## 1 Introduction

!!! note

    The "PD Separation Deployment" mentioned in this document is provided only as an example/reference design to demonstrate the basic process of deploying Prefill and Decode in separated mode. It is not recommended for use in the production environment.

    **For the production environment on the customer side, [MindIE Motor](https://www.hiascend.com/document/detail/en/mindie/latest/quickstart/docs/en/user_guide/quick_start.md) + vLLM-Ascend is recommended.**

Qwen4-35B-A3B is a multimodal Mixture-of-Experts (MoE) model in the Qwen4 series. Its language model combines Gated DeltaNet (GDN) and Qwen Sparse Attention (QSA), gated residual connections, Position Learning Enhancement (PLE), and a native Multi-Token Prediction (MTP) head, supporting a native 1,048,576-token context window.

This tutorial covers preparation, deployment, verification, and evaluation on A2 series, A3 series, and 950DT products, including colocated and PD separation deployment.

`Qwen4-35B-A3B` is currently provided as an initial 0-day experimental adaptation for evaluation and validation rather than a production support commitment. Use the dedicated Qwen4 0-day container images and matching software versions listed in [Section 4.1](#41-docker-image-installation).

## 2 Supported Features

See [supported features](../../user_guide/support_matrix/supported_features.md) for feature availability and the [Feature Guide](../../user_guide/feature_guide/index.md) for configuration details.

## 3 Prerequisites

### 3.1 Model Weight

| Weight Version | Hardware Requirements | Download Links |
| --- | --- | --- |
| `Qwen4-35B-A3B-w4a8` (quantized version) | A2 series / A3 series | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8) |
| `Qwen4-35B-A3B-w4a8-mxfp` (quantized version) | 950DT products | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp) |

The examples use ModelScope model IDs with `VLLM_USE_MODELSCOPE=True`. If the checkpoint is pre-downloaded or accessed in an offline environment, replace the ModelScope ID in `vllm serve` with its local directory path. Both PD roles must load the same checkpoint.

## 4 Installation

### 4.1 Docker Image Installation

{% include "getting_started/installation/ascend_docker_runtime.inc.md" %}

{% include "getting_started/installation/ascend_docker_runtime_glibc_warning.inc.md" %}

Use the dedicated Qwen4 0-day container image for your target hardware rather than an older commercial release tag. The deployments in this guide were validated with the following software stack:

| Hardware | Image Tag | Ascend HDK | CANN version | TorchNPU version | vLLM | vLLM-Ascend version |
| --- | --- | --- | --- | --- | --- | --- |
| A2 series | `quay.io/ascend/vllm-ascend:qwen4-35b-a3b` | 26.2.RC1 | CANN 9.3.0 | 2.10.0.post7 | v0.34.0 (`65ada0c4`) | Based on v0.34.0rc1 |
| A3 series | `quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3` | 26.2.RC1 | CANN 9.3.0 | 2.10.0.post7 | v0.34.0 (`65ada0c4`) | Based on v0.34.0rc1 |
| 950DT products | `quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a5` | 25.6.RC3.1 | CANN 9.3.0 | 2.10.0.post7 | v0.34.0 (`65ada0c4`) | Based on v0.34.0rc1 |

Refer to [using Docker](../../getting_started/installation.md#installation-prebuilt-image) for additional container options.

!!! note

    Run Docker on the host. `IMAGE` selects the validated 0-day image; `NAME` is the container name used by `docker exec`. Use matching vLLM, vLLM-Ascend, CANN, and `torch_npu` versions across all participating hosts.

=== "A2 series"

    ```bash
    # Reuse the host model cache at /root/.cache.
    export IMAGE=quay.io/ascend/vllm-ascend:qwen4-35b-a3b
    export NAME=vllm-ascend

    docker run --rm \
      -e ASCEND_VISIBLE_DEVICES=0-7 \
      --name $NAME \
      --net=host \
      --shm-size=128g \
      -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
      -v /etc/hccn.conf:/etc/hccn.conf:ro \
      -v /root/.cache:/root/.cache \
      -it $IMAGE bash
    ```

=== "A3 series"

    ```bash
    # Reuse the host model cache at /root/.cache.
    export IMAGE=quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3
    export NAME=vllm-ascend

    docker run --rm \
      -e ASCEND_VISIBLE_DEVICES=0-15 \
      --name $NAME \
      --net=host \
      --shm-size=128g \
      -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
      -v /etc/hccn.conf:/etc/hccn.conf:ro \
      -v /root/.cache:/root/.cache \
      -it $IMAGE bash
    ```

=== "950DT products"

    ```bash
    # Reuse the host model cache at /root/.cache.
    export IMAGE=quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a5
    export NAME=vllm-ascend

    docker run --rm \
      --privileged \
      -e ASCEND_VISIBLE_DEVICES=0-7 \
      --name $NAME \
      --net=host \
      --shm-size=500g \
      -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
      -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
      -v /root/host:/root/host \
      -v /usr/local/sbin:/usr/local/sbin \
      -v /var/log/npu:/usr/slog \
      -v /etc/hixlep:/etc/hixlep \
      -v /root/.cache:/root/.cache \
      -it $IMAGE bash
    ```

The A2/A3 `/etc/hccn.conf` mount is optional if running only colocated deployment.

Ensure the CANN and ATB environments are initialized in the serving shell. If the image does not initialize them automatically, source the corresponding `set_env.sh` scripts from their installation directories. Then verify that vLLM and vLLM-Ascend can be imported:

```bash
python -c "import vllm, vllm_ascend; print('vllm and vllm-ascend are ready')"
```

### 4.2 Source Code Installation

For source installation on A2 series, A3 series, or 950DT products, follow the [installation guide](../../getting_started/installation.md#installation-existing-cann-install).

Initialize the CANN and ATB environments in the serving shell as described in the installation guide. For multi-node deployment, set up the environment on each node.

### 4.3 Verify the QSA / GBSA operators

Qwen4-35B-A3B uses `cann_ops_transformer` and `vllm_ascend.ops.gbsa` for QSA indexing and block-sparse attention. After installing the CANN ops package for your device and initializing the CANN and ATB environments, run this check in the same shell you will use to start `vllm serve` (inside the serving container for Docker installations):

```bash
python -c "import cann_ops_transformer; from vllm_ascend.ops.gbsa import generic_block_sparse_attention; print('QSA/GBSA Python modules imported')"
```

## 5 Online Service Deployment {: #5-online-service-deployment }

### 5.1 Single-Node Online Deployment

Prefill and Decode run in the same service. Select the hardware tab below.

Before starting:

- Ensure the serving environment can access ModelScope (or Hugging Face) to download the checkpoint.
- Verify available NPU memory before changing context length, concurrency, or memory utilization.

**Common settings:**

- All three examples use Ascend quantized checkpoints (`--quantization ascend`), `--trust-remote-code`, prefix caching (`--enable-prefix-caching`), decode graph capture (`FULL_DECODE_ONLY`), three-token MTP (`--speculative-config`), Engram CPU offload (`--engram-config`), tool calling (`--tool-call-parser qwen4`), and reasoning parsing (`--reasoning-parser qwen4`).
- `cpu_offload=true` in `--engram-config` places the n-gram embedding table in host memory; ensure sufficient host RAM.
- Multimodal requests require a vision encoder; add `--language-model-only` for text-only serving.

=== "A2 series"

    This W4A8 deployment uses TP2 × DP1, a maximum context length of 1048576 tokens, and up to 32 active sequences.

    ```bash
    export VLLM_USE_MODELSCOPE=True
    export HCCL_BUFFSIZE=1024
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export HCCL_OP_EXPANSION_MODE="AIV"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export TASK_QUEUE_ENABLE=1

    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8 \
        --host 0.0.0.0 \
        --port 8000 \
        --served-model-name qwen4-35B \
        --trust-remote-code \
        --quantization ascend \
        --data-parallel-size 1 \
        --tensor-parallel-size 2 \
        --enable-expert-parallel \
        --max-model-len 1048576 \
        --max-num-seqs 32 \
        --max-num-batched-tokens 4096 \
        --gpu-memory-utilization 0.90 \
        --enable-prefix-caching \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
        --additional-config '{"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true}'
    ```

    **Key parameters:**

    - TP2 × DP1 uses two devices (`0,1`) with a native `1048576`-token context length and up to `32` concurrent sequences.
    - Enables prefix caching, `FULL_DECODE_ONLY` graph capture, three-token MTP, Engram CPU offload (`dp_shared_memory=false`), CPU binding, and shared expert DP. Shared expert multistream overlap is left disabled on A2 series.

=== "A3 series"

    This W4A8 colocated deployment uses one A3 physical card (two visible dies `0,1`) with TP2 × PP1 × DP1 and expert parallelism, a maximum context length of 1048576 tokens, up to 8 active sequences (smoke-tested up to 64), and 8192 batched tokens. Set `local_ip` to the serving host IP and `nic_name` to its network interface.

    **Validated scope note:** This profile binds the HTTP endpoint to `127.0.0.1:18440` and sets `--limit-mm-per-prompt '{"image":{"count":1,"width":448,"height":448},"video":0}'` (validated for text and single `448×448` image inputs per prompt with video input disabled).

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    nic_name="<SERVICE_NETWORK_INTERFACE>"

    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

    export VLLM_USE_MODELSCOPE=True
    export PYTHONHASHSEED=0
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export VLLM_HOST_IP="${local_ip}"
    export HCCL_IF_IP="${local_ip}"
    export GLOO_SOCKET_IFNAME="${nic_name}"
    export TP_SOCKET_IFNAME="${nic_name}"
    export HCCL_SOCKET_IFNAME="${nic_name}"
    export HCCL_NPU_SOCKET_PORT_RANGE=61300-61399
    export ASCEND_ENABLE_USE_FABRIC_MEM=1
    export HCCL_BUFFSIZE=768
    export HCCL_BUFFSIZE_EP=768
    export VLLM_USE_V2_MODEL_RUNNER=1
    export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
    export VLLM_ENGINE_READY_TIMEOUT_S=2400
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800

    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8 \
        --host 127.0.0.1 \
        --port 18440 \
        --served-model-name Qwen4-35B-A3B \
        --trust-remote-code \
        --quantization ascend \
        --dtype bfloat16 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --limit-mm-per-prompt '{"image":{"count":1,"width":448,"height":448},"video":0}' \
        --data-parallel-size 1 \
        --tensor-parallel-size 2 \
        --pipeline-parallel-size 1 \
        --enable-expert-parallel \
        --data-parallel-address "${local_ip}" \
        --data-parallel-rpc-port 19850 \
        --master-addr "${local_ip}" \
        --master-port 29950 \
        --block-size 1024 \
        --max-model-len 1048576 \
        --max-num-seqs 8 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.9 \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,32,64]}' \
        --additional-config '{"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"enable_fused_mc2":0,"ascend_compilation_config":{"enable_static_kernel":false,"enable_super_kernel":false}}'
    ```

    **Key parameters:**

    - TP2 × PP1 × DP1 uses two dies (`0,1`) with `--block-size 1024`, Model Runner V2, chunked prefill, prefix caching, Engram CPU offload (`dp_shared_memory=false`), shared expert DP, and shared expert multistream overlap (`enable_fused_mc2=0`).
    - Uses `FULL_DECODE_ONLY` with `decode_cudagraph_capture_request_sizes=[1,2,4,8,16,32,64]` and three-token MTP; static kernels and super kernels are disabled.

=== "950DT products"

    This W4A8-MXFP deployment uses TP1 × DP1 on a single device (`2`), a maximum context length of 131072 tokens, and up to 8 active sequences.

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"

    export VLLM_USE_MODELSCOPE=True
    export ASCEND_RT_VISIBLE_DEVICES=2
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export VLLM_HOST_IP="${local_ip}"
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export VLLM_ENGINE_READY_TIMEOUT_S=2400

    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp \
        --host 0.0.0.0 \
        --port 8062 \
        --master-port 29762 \
        --served-model-name Qwen4-35B-A3B-W4A8-PLE-MXFP8 \
        --tokenizer-mode qwen4 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --tensor-parallel-size 1 \
        --quantization ascend \
        --dtype bfloat16 \
        --trust-remote-code \
        --mamba-ssm-cache-dtype bfloat16 \
        --max-model-len 131072 \
        --max-num-seqs 8 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.9 \
        --engram-config '{"cpu_offload":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --enable-prefix-caching \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
    ```

    **Key parameters:**

    - TP1 × DP1 runs on a single 950DT device (`2`) with the `Qwen4-35B-A3B-W4A8-PLE-MXFP8` checkpoint (`--quantization ascend --dtype bfloat16`).
    - Enables `--tokenizer-mode qwen4`, `--mamba-ssm-cache-dtype bfloat16`, Engram CPU offload (`--engram-config '{"cpu_offload":true}'`), prefix caching, `FULL_DECODE_ONLY` graph capture, and three-token MTP.

**Service Verification:**

Wait for model loading and graph capture to complete, then check the service from the serving host. Use port `8000` for A2 series, `18440` for A3 series, or `8062` for 950DT:

```bash
# Use 8000 for A2, 18440 for A3, or 8062 for 950DT.
curl --fail "http://127.0.0.1:18440/v1/models"
```

The response should list the configured model name. After startup, use [Section 6](#6-functional-verification) to verify generation.

### 5.2 Basic PD Separation Deployment

Prepare the runtime from Section 4 and follow the [Mooncake installation guide](../features/pd_disaggregation_mooncake_single_node.md). Run Prefill and Decode commands in separate terminals, then start the proxy after both APIs are ready.

=== "A2 series"

    | Parameter | Prefill | Decode |
    | --- | --- | --- |
    | Visible devices | 0,1 | 2,3 |
    | TP × PP × DP | 1 × 2 × 1 | 1 × 1 × 2 |
    | API port | 18511 | 18513 |
    | DP RPC port | 19511 | 19513 |
    | Master port | 29610 | 29630 |
    | Mooncake role / KV port | `kv_producer` / 33610 | `kv_consumer` / 33630 |
    | Maximum context / sequences / batched tokens | 1048576 / 64 / 8192 | 1048576 / 32 / 8192 |

    Both roles load `Eco-Tech/Qwen4-35B-A3B-w4a8`. Set `local_ip` to the serving host address and `nic_name` to its network interface in each command block. Provide sufficient host memory for Engram CPU offload.

    **Prefill:**

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    nic_name="<SERVICE_NETWORK_INTERFACE>"

    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

    export VLLM_USE_MODELSCOPE=True
    export PYTHONHASHSEED=0
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export VLLM_HOST_IP="${local_ip}"
    export HCCL_IF_IP="${local_ip}"
    export GLOO_SOCKET_IFNAME="${nic_name}"
    export TP_SOCKET_IFNAME="${nic_name}"
    export HCCL_SOCKET_IFNAME="${nic_name}"
    export HCCL_NPU_SOCKET_PORT_RANGE=63000-63099
    export ASCEND_ENABLE_USE_FABRIC_MEM=1
    export HCCL_BUFFSIZE=512
    export HCCL_BUFFSIZE_EP=512
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_KV_CACHE_LAYOUT=BLHNC
    export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
    export VLLM_ENGINE_READY_TIMEOUT_S=2400
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export LD_LIBRARY_PATH="$(python -c 'import mooncake; print(next(iter(mooncake.__path__)))'):${LD_LIBRARY_PATH:-}"

    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8 \
        --host 127.0.0.1 \
        --port 18511 \
        --served-model-name Qwen4-35B-A3B \
        --trust-remote-code \
        --quantization ascend \
        --dtype bfloat16 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --limit-mm-per-prompt '{"image":{"count":35,"width":448,"height":448},"video":0}' \
        --data-parallel-size 1 \
        --tensor-parallel-size 1 \
        --pipeline-parallel-size 2 \
        --enable-expert-parallel \
        --data-parallel-address "${local_ip}" \
        --data-parallel-rpc-port 19511 \
        --master-addr "${local_ip}" \
        --master-port 29610 \
        --max-model-len 1048576 \
        --max-num-seqs 64 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.9 \
        --enforce-eager \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
        --additional-config '{"multistream_overlap_shared_expert":true,"enable_fused_mc2":0,"ascend_compilation_config":{"enable_static_kernel":true,"enable_super_kernel":false}}' \
        --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":33610,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2},"decode":{"dp_size":2,"tp_size":1,"pp_size":1}}}'
    ```

    **Decode:**

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    nic_name="<SERVICE_NETWORK_INTERFACE>"

    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

    export VLLM_USE_MODELSCOPE=True
    export PYTHONHASHSEED=0
    export ASCEND_RT_VISIBLE_DEVICES=2,3
    export VLLM_HOST_IP="${local_ip}"
    export HCCL_IF_IP="${local_ip}"
    export GLOO_SOCKET_IFNAME="${nic_name}"
    export TP_SOCKET_IFNAME="${nic_name}"
    export HCCL_SOCKET_IFNAME="${nic_name}"
    export HCCL_NPU_SOCKET_PORT_RANGE=63100-63199
    export ASCEND_ENABLE_USE_FABRIC_MEM=1
    export HCCL_BUFFSIZE=768
    export HCCL_BUFFSIZE_EP=768
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_KV_CACHE_LAYOUT=BLHNC
    export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
    export VLLM_ENGINE_READY_TIMEOUT_S=2400
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export LD_LIBRARY_PATH="$(python -c 'import mooncake; print(next(iter(mooncake.__path__)))'):${LD_LIBRARY_PATH:-}"

    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8 \
        --host 127.0.0.1 \
        --port 18513 \
        --served-model-name Qwen4-35B-A3B \
        --trust-remote-code \
        --quantization ascend \
        --dtype bfloat16 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --limit-mm-per-prompt '{"image":{"count":35,"width":448,"height":448},"video":0}' \
        --data-parallel-size 2 \
        --tensor-parallel-size 1 \
        --pipeline-parallel-size 1 \
        --enable-expert-parallel \
        --data-parallel-address "${local_ip}" \
        --data-parallel-rpc-port 19513 \
        --master-addr "${local_ip}" \
        --master-port 29630 \
        --max-model-len 1048576 \
        --max-num-seqs 32 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.9 \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --additional-config '{"multistream_overlap_shared_expert":true,"enable_fused_mc2":0,"ascend_compilation_config":{"enable_static_kernel":true,"enable_super_kernel":false}}' \
        --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33630,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2},"decode":{"dp_size":2,"tp_size":1,"pp_size":1}}}'
    ```

    **Proxy:**

    Run the following command from the vLLM-Ascend repository root after both model APIs are ready:

    ```bash
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

    python examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
        --host 127.0.0.1 \
        --port 18510 \
        --prefiller-hosts 127.0.0.1 \
        --prefiller-ports 18511 \
        --decoder-hosts 127.0.0.1 \
        --decoder-ports 18513
    ```

    **Service Verification:**

    Check that both APIs list `Qwen4-35B-A3B` before starting the proxy:

    ```bash
    curl --fail "http://127.0.0.1:18511/v1/models"
    curl --fail "http://127.0.0.1:18513/v1/models"
    ```

    Once the proxy is listening, verify the complete PD path:

    ```bash
    curl --fail "http://127.0.0.1:18510/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Who are you?"}],"max_tokens":1024,"temperature":0}'
    ```

=== "A3 series"

    | Parameter | Prefill | Decode |
    | --- | --- | --- |
    | Visible devices | 0,1 | 2,3 |
    | TP × PP × DP | 1 × 2 × 1 | 1 × 1 × 2 |
    | API port | 18911 | 18913 |
    | DP RPC port | 19511 | 19513 |
    | Master port | 29610 | 29630 |
    | Mooncake role / KV port | `kv_producer` / 33610 | `kv_consumer` / 33630 |
    | Maximum context / sequences / batched tokens | 1048576 / 32 / 8192 | 1048576 / 32 / 8192 |

    Both roles load `Eco-Tech/Qwen4-35B-A3B-w4a8`. Set `local_ip` to the serving host address and `nic_name` to its network interface in each command block. Provide sufficient host memory for Engram CPU offload.

    **Prefill:**

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    nic_name="<SERVICE_NETWORK_INTERFACE>"

    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

    export VLLM_USE_MODELSCOPE=True
    export PYTHONHASHSEED=0
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export VLLM_HOST_IP="${local_ip}"
    export HCCL_IF_IP="${local_ip}"
    export GLOO_SOCKET_IFNAME="${nic_name}"
    export TP_SOCKET_IFNAME="${nic_name}"
    export HCCL_SOCKET_IFNAME="${nic_name}"
    export HCCL_NPU_SOCKET_PORT_RANGE=63000-63099
    export ASCEND_ENABLE_USE_FABRIC_MEM=1
    export HCCL_BUFFSIZE=512
    export HCCL_BUFFSIZE_EP=512
    export VLLM_USE_V2_MODEL_RUNNER=1
    export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
    export VLLM_ENGINE_READY_TIMEOUT_S=2400
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
    export LD_LIBRARY_PATH="$(python -c 'import mooncake; print(next(iter(mooncake.__path__)))'):${LD_LIBRARY_PATH:-}"

    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8 \
        --host 127.0.0.1 \
        --port 18911 \
        --served-model-name Qwen4-35B-A3B \
        --trust-remote-code \
        --quantization ascend \
        --dtype bfloat16 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --limit-mm-per-prompt '{"image":{"count":1,"width":448,"height":448},"video":0}' \
        --data-parallel-size 1 \
        --tensor-parallel-size 1 \
        --pipeline-parallel-size 2 \
        --enable-expert-parallel \
        --data-parallel-address "${local_ip}" \
        --data-parallel-rpc-port 19511 \
        --master-addr "${local_ip}" \
        --master-port 29610 \
        --block-size 1024 \
        --max-model-len 1048576 \
        --max-num-seqs 32 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.9 \
        --enforce-eager \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
        --additional-config '{"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"enable_fused_mc2":0,"ascend_compilation_config":{"enable_static_kernel":false,"enable_super_kernel":false}}' \
        --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":33610,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2},"decode":{"dp_size":2,"tp_size":1,"pp_size":1}}}'
    ```

    **Decode:**

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    nic_name="<SERVICE_NETWORK_INTERFACE>"

    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

    export VLLM_USE_MODELSCOPE=True
    export PYTHONHASHSEED=0
    export ASCEND_RT_VISIBLE_DEVICES=2,3
    export VLLM_HOST_IP="${local_ip}"
    export HCCL_IF_IP="${local_ip}"
    export GLOO_SOCKET_IFNAME="${nic_name}"
    export TP_SOCKET_IFNAME="${nic_name}"
    export HCCL_SOCKET_IFNAME="${nic_name}"
    export HCCL_NPU_SOCKET_PORT_RANGE=63100-63199
    export ASCEND_ENABLE_USE_FABRIC_MEM=1
    export HCCL_BUFFSIZE=768
    export HCCL_BUFFSIZE_EP=768
    export VLLM_USE_V2_MODEL_RUNNER=1
    export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
    export VLLM_ENGINE_READY_TIMEOUT_S=2400
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
    export LD_LIBRARY_PATH="$(python -c 'import mooncake; print(next(iter(mooncake.__path__)))'):${LD_LIBRARY_PATH:-}"

    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8 \
        --host 127.0.0.1 \
        --port 18913 \
        --served-model-name Qwen4-35B-A3B \
        --trust-remote-code \
        --quantization ascend \
        --dtype bfloat16 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --limit-mm-per-prompt '{"image":{"count":1,"width":448,"height":448},"video":0}' \
        --data-parallel-size 2 \
        --tensor-parallel-size 1 \
        --pipeline-parallel-size 1 \
        --enable-expert-parallel \
        --data-parallel-address "${local_ip}" \
        --data-parallel-rpc-port 19513 \
        --master-addr "${local_ip}" \
        --master-port 29630 \
        --block-size 1024 \
        --max-model-len 1048576 \
        --max-num-seqs 32 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.9 \
        --no-enable-prefix-caching \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,32]}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --additional-config '{"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"enable_fused_mc2":0,"ascend_compilation_config":{"enable_static_kernel":false,"enable_super_kernel":false}}' \
        --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33630,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2},"decode":{"dp_size":2,"tp_size":1,"pp_size":1}}}'
    ```

    **Proxy:**

    Run the following command from the vLLM-Ascend repository root after both model APIs are ready:

    ```bash
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

    python examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
        --host 127.0.0.1 \
        --port 18510 \
        --prefiller-hosts 127.0.0.1 \
        --prefiller-ports 18911 \
        --decoder-hosts 127.0.0.1 \
        --decoder-ports 18913
    ```

    **Service Verification:**

    Check that both APIs list `Qwen4-35B-A3B` before starting the proxy:

    ```bash
    curl --fail "http://127.0.0.1:18911/v1/models"
    curl --fail "http://127.0.0.1:18913/v1/models"
    ```

    Once the proxy is listening, verify the complete PD path:

    ```bash
    curl --fail "http://127.0.0.1:18510/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Who are you?"}],"max_tokens":1024,"temperature":0}'
    ```

=== "950DT products"

    | Parameter | Prefill | Decode |
    | --- | --- | --- |
    | Visible devices | 2 | 3 |
    | TP × PP × DP | 1 × 1 × 1 | 1 × 1 × 1 |
    | API port | 8111 | 8112 |
    | Master port | 29612 | 29613 |
    | Mooncake role / KV port | `kv_producer` / 32000 | `kv_consumer` / 32100 |
    | Maximum context / sequences / batched tokens | 1010000 / 8 / 8192 | 1010000 / 8 / 8192 |

    Both roles load `Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp`. Set `local_ip` to the serving host address and `<HIXL_LOCAL_COMM_RES_PATH>` to the local HIXL communication resource directory (when using physical devices `2` and `3` as shown below, confirm that `ub_endpoint_npu_2.json` and `ub_endpoint_npu_3.json` are readable under `<HIXL_LOCAL_COMM_RES_PATH>`). Provide sufficient host memory for Engram CPU offload.

    Run Prefill and Decode in separate terminals. Start the proxy on port `8110` after both APIs are ready.

    **Prefill:**

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"

    export VLLM_USE_MODELSCOPE=True
    export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
    export ASCEND_RT_VISIBLE_DEVICES=2
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export VLLM_HOST_IP="${local_ip}"
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export VLLM_ENGINE_READY_TIMEOUT_S=2400
    export LD_LIBRARY_PATH="$(python -c 'import mooncake; print(next(iter(mooncake.__path__)))'):${LD_LIBRARY_PATH:-}"

    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp \
        --host 0.0.0.0 \
        --port 8111 \
        --master-port 29612 \
        --served-model-name Qwen4-35B-A3B-W4A8-PLE-MXFP8 \
        --tokenizer-mode qwen4 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --tensor-parallel-size 1 \
        --quantization ascend \
        --dtype bfloat16 \
        --trust-remote-code \
        --hf-overrides '{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":4.0,"original_max_position_embeddings":262144}}}' \
        --mamba-ssm-cache-dtype bfloat16 \
        --max-model-len 1010000 \
        --max-num-seqs 8 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.9 \
        --engram-config '{"cpu_offload":true}' \
        --enforce-eager \
        --enable-prefix-caching \
        --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":32000,"kv_connector_extra_config":{"ascend_local_comm_res_path":"<HIXL_LOCAL_COMM_RES_PATH>","prefill":{"dp_size":1,"tp_size":1,"pp_size":1},"decode":{"dp_size":1,"tp_size":1,"pp_size":1}}}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
    ```

    **Decode:**

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"

    export VLLM_USE_MODELSCOPE=True
    export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
    export ASCEND_RT_VISIBLE_DEVICES=3
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export VLLM_HOST_IP="${local_ip}"
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export VLLM_ENGINE_READY_TIMEOUT_S=2400
    export LD_LIBRARY_PATH="$(python -c 'import mooncake; print(next(iter(mooncake.__path__)))'):${LD_LIBRARY_PATH:-}"

    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp \
        --host 0.0.0.0 \
        --port 8112 \
        --master-port 29613 \
        --served-model-name Qwen4-35B-A3B-W4A8-PLE-MXFP8 \
        --tokenizer-mode qwen4 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --tensor-parallel-size 1 \
        --quantization ascend \
        --dtype bfloat16 \
        --trust-remote-code \
        --hf-overrides '{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":4.0,"original_max_position_embeddings":262144}}}' \
        --mamba-ssm-cache-dtype bfloat16 \
        --max-model-len 1010000 \
        --max-num-seqs 8 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.9 \
        --engram-config '{"cpu_offload":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --enable-prefix-caching \
        --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":32100,"kv_connector_extra_config":{"ascend_local_comm_res_path":"<HIXL_LOCAL_COMM_RES_PATH>","prefill":{"dp_size":1,"tp_size":1,"pp_size":1},"decode":{"dp_size":1,"tp_size":1,"pp_size":1}}}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
    ```

    **Proxy:**

    Run the following command from the vLLM-Ascend repository root after both model APIs are ready:

    ```bash
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
    local_ip="<LOCAL_SERVICE_IP>"

    python examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
        --host "${local_ip}" \
        --port 8110 \
        --prefiller-hosts "${local_ip}" \
        --prefiller-ports 8111 \
        --decoder-hosts "${local_ip}" \
        --decoder-ports 8112
    ```

    **Service Verification:**

    Check that both APIs list `Qwen4-35B-A3B-W4A8-PLE-MXFP8` before starting the proxy:

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"

    curl --fail "http://${local_ip}:8111/v1/models"
    curl --fail "http://${local_ip}:8112/v1/models"
    ```

    Once the proxy is listening, verify the complete PD path:

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"

    curl --fail "http://${local_ip}:8110/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"model":"Qwen4-35B-A3B-W4A8-PLE-MXFP8","messages":[{"role":"user","content":"Who are you?"}],"max_tokens":1024,"temperature":0}'
    ```

**A2 series key parameters:**

- Prefill runs TP1 × PP2 × DP1 on devices `0,1` (`--max-num-seqs 64`), and Decode runs TP1 × PP1 × DP2 on devices `2,3` (`--max-num-seqs 32`), both with `--enable-expert-parallel`, `--max-model-len 1048576`, and `--max-num-batched-tokens 8192`.
- Prefill uses `--enforce-eager`; Decode uses `FULL_DECODE_ONLY`.
- Both roles enable Model Runner V2, `VLLM_KV_CACHE_LAYOUT=BLHNC` (for per-head Mooncake transfer at TP1), `PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True`, Engram CPU offload (`dp_shared_memory=false` for Prefill and `true` for Decode), three-token MTP, shared expert multistream overlap (`multistream_overlap_shared_expert=true`), `enable_fused_mc2=0`, and `enable_static_kernel=true` (`enable_super_kernel=false`), with separate HCCL socket ranges (`63000-63099` / `63100-63199`) and buffer sizes (`512` / `768`). Both roles set `--limit-mm-per-prompt '{"image":{"count":35,"width":448,"height":448},"video":0}'`.
- Mooncake connects Prefill (`kv_producer`, port `33610`) and Decode (`kv_consumer`, port `33630`) via `MooncakeConnectorV2`.

**A3 series key parameters:**

- Prefill runs TP1 × PP2 × DP1 on devices `0,1`. Decode runs TP1 × PP1 × DP2 on devices `2,3`. Both roles use `--enable-expert-parallel`, `--block-size 1024`, `--max-model-len 1048576`, `--max-num-seqs 32`, and `--max-num-batched-tokens 8192`.
- Prefill uses `--enforce-eager`, `--enable-chunked-prefill`, and `--enable-prefix-caching`; Decode disables prefix caching and uses `FULL_DECODE_ONLY` with `decode_cudagraph_capture_request_sizes=[1,2,4,8,16,32]`.
- Both roles enable Model Runner V2, Engram CPU offload (`dp_shared_memory=false` for Prefill and `true` for Decode), three-token MTP, and shared expert multistream overlap. Both set `enable_shared_expert_dp=true` and `enable_fused_mc2=0`, with separate HCCL socket ranges (`63000-63099` / `63100-63199`) and buffer sizes (`512` / `768`). Both roles set `--limit-mm-per-prompt '{"image":{"count":1,"width":448,"height":448},"video":0}'` (validated for text and single `448×448` image inputs per prompt).
- Mooncake connects Prefill (`kv_producer`, port `33610`) and Decode (`kv_consumer`, port `33630`) via `MooncakeConnectorV2`.

**950DT products key parameters:**

- Each role runs TP1 × PP1 × DP1 on a single device (`2` for Prefill, `3` for Decode) with the `Qwen4-35B-A3B-W4A8-PLE-MXFP8` checkpoint (`--quantization ascend --dtype bfloat16`).
- Both roles enable `--tokenizer-mode qwen4`, `--enable-auto-tool-choice`, `--tool-call-parser qwen4`, `--reasoning-parser qwen4`, `--enable-prefix-caching`, `--mamba-ssm-cache-dtype bfloat16`, Engram CPU offload (`--engram-config '{"cpu_offload":true}'`), and three-token MTP (`--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`).
- Prefill uses `--enforce-eager`; Decode uses `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`.
- Both roles configure `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` with YaRN RoPE `--hf-overrides` and `--max-model-len 1010000`.
- Mooncake connects Prefill (`kv_producer`, port `32000`) and Decode (`kv_consumer`, port `32100`) using `MooncakeConnectorV2` with `ascend_local_comm_res_path`. The proxy listens on port `8110` and forwards to Prefill (`8111`) and Decode (`8112`).

### 5.3 PD Separation with 3-Tier KV Cache Pool (A2 Series) {: #53-pd-separation-with-kv-cache-pool }

This section extends the A2 series PD separation deployment in [Section 5.2](#52-basic-pd-separation-deployment) with a 3-tier KV cache pool (HBM + DRAM + local SSD / loop disk) backed by MemCache. Each engine uses `MultiConnector` combining `MooncakeConnectorV2` (direct Prefill-to-Decode transfer) and `AscendStoreConnector` (`backend: memcache`).

#### 5.3.1 Configure MemCache Metadata and Local Services

Create `mmc-meta.conf` and `mmc-local.conf` in a directory readable inside the container (`<MEMCACHE_CONFIG_DIR>`). Replace `<LOCAL_SERVICE_IP>` with the host IP, `<LOOP_DEVICE>` with the dedicated block or loop device backing the third-tier storage (60 GiB per pooled NPU), and `<WORKERS>` with the number of pooled worker devices.

**`mmc-meta.conf`:**

```ini
ock.mmc.meta_service_url = tcp://<LOCAL_SERVICE_IP>:25580
ock.mmc.local_service.config_store_url = tcp://<LOCAL_SERVICE_IP>:25581
ock.mmc.meta_service.metrics_url = http://<LOCAL_SERVICE_IP>:25582
ock.mmc.log_level = info
ock.mmc.evict_threshold_high = 70
ock.mmc.evict_threshold_low = 60
```

**`mmc-local.conf`:**

```ini
# A2 RoCE: each pooled vLLM worker embeds an in-process LocalService.
ock.mmc.meta_service_url = tcp://<LOCAL_SERVICE_IP>:25580
ock.mmc.local_service.config_store_url = tcp://<LOCAL_SERVICE_IP>:25581
ock.mmc.log_level = info
ock.mmc.local_service.world_size = 256
ock.mmc.local_service.protocol = device_rdma
ock.mmc.local_service.deployment_mode = in_process
ock.mmc.local_service.dram.size = 50GB
ock.mmc.local_service.max.dram.size = 1024GB
ock.mmc.local_service.storage.enabled = true

# Dedicated block/loop disk (60 GiB per pooled NPU); re-initialized on startup.
ubsio.disk.path = <LOOP_DEVICE>
ubsio.mem.size_in_gb = 10
ubsio.standalone.device_count = <WORKERS>
ubsio.standalone.force_new_disk = true
# Synchronous disk I/O for compatibility with default Docker seccomp profiles.
ubsio.bdm.io_engine = sync
```

#### 5.3.2 Start MetaService, Prefill, Decode, and Proxy

Start `MetaService` first, then launch Prefill and Decode in separate terminals, and finally start the proxy from [Section 5.2](#52-basic-pd-separation-deployment) on port `18510`.

**MetaService:**

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export MMC_META_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-meta.conf"
export LD_LIBRARY_PATH="$(python -c 'import memcache_hybrid, memfabric_hybrid, pathlib; print(":".join(str(pathlib.Path(next(iter(m.__path__))) / "lib") for m in (memcache_hybrid, memfabric_hybrid)))'):${LD_LIBRARY_PATH:-}"

python -u -c 'from memcache_hybrid import MetaService; MetaService.main()'
```

**Prefill (A2, devices `0,1`, TP1 × PP2 × DP1):**

```bash
local_ip="<LOCAL_SERVICE_IP>"
nic_name="<SERVICE_NETWORK_INTERFACE>"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
unset ASCEND_ENABLE_USE_FABRIC_MEM ASCEND_GLOBAL_RESOURCE_CONFIG ASCEND_LOCAL_COMM_RES

export VLLM_USE_MODELSCOPE=True
export PYTHONHASHSEED=0
export ASCEND_RT_VISIBLE_DEVICES=0,1
export VLLM_HOST_IP="${local_ip}"
export HCCL_IF_IP="${local_ip}"
export GLOO_SOCKET_IFNAME="${nic_name}"
export TP_SOCKET_IFNAME="${nic_name}"
export HCCL_SOCKET_IFNAME="${nic_name}"
export HCCL_NPU_SOCKET_PORT_RANGE=63000-63099
export HCCL_INTRA_ROCE_ENABLE=1
export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-local.conf"
export HCCL_BUFFSIZE=512
export HCCL_BUFFSIZE_EP=512
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_KV_CACHE_LAYOUT=BLHNC
export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
export VLLM_ENGINE_READY_TIMEOUT_S=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export LD_LIBRARY_PATH="$(python -c 'import memcache_hybrid, memfabric_hybrid, mooncake, pathlib; print(":".join([str(pathlib.Path(next(iter(memcache_hybrid.__path__))) / "lib"), str(pathlib.Path(next(iter(memfabric_hybrid.__path__))) / "lib"), str(next(iter(mooncake.__path__)))]))'):${LD_LIBRARY_PATH:-}"

vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8 \
    --host 127.0.0.1 \
    --port 18511 \
    --served-model-name Qwen4-35B-A3B \
    --trust-remote-code \
    --quantization ascend \
    --dtype bfloat16 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --limit-mm-per-prompt '{"image":{"count":35,"width":448,"height":448},"video":0}' \
    --data-parallel-size 1 \
    --tensor-parallel-size 1 \
    --pipeline-parallel-size 2 \
    --enable-expert-parallel \
    --data-parallel-address "${local_ip}" \
    --data-parallel-rpc-port 19511 \
    --master-addr "${local_ip}" \
    --master-port 29610 \
    --max-model-len 1048576 \
    --max-num-seqs 64 \
    --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.9 \
    --enforce-eager \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
    --additional-config '{"multistream_overlap_shared_expert":true,"enable_fused_mc2":0,"ascend_compilation_config":{"enable_static_kernel":false,"enable_super_kernel":false}}' \
    --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":33610,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2},"decode":{"dp_size":2,"tp_size":1,"pp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"qwen4_35b_pool_p","use_layerwise":true}}]}}'
```

**Decode (A2, devices `2,3`, TP1 × PP1 × DP2):**

```bash
local_ip="<LOCAL_SERVICE_IP>"
nic_name="<SERVICE_NETWORK_INTERFACE>"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
unset ASCEND_ENABLE_USE_FABRIC_MEM ASCEND_GLOBAL_RESOURCE_CONFIG ASCEND_LOCAL_COMM_RES

export VLLM_USE_MODELSCOPE=True
export PYTHONHASHSEED=0
export ASCEND_RT_VISIBLE_DEVICES=2,3
export VLLM_HOST_IP="${local_ip}"
export HCCL_IF_IP="${local_ip}"
export GLOO_SOCKET_IFNAME="${nic_name}"
export TP_SOCKET_IFNAME="${nic_name}"
export HCCL_SOCKET_IFNAME="${nic_name}"
export HCCL_NPU_SOCKET_PORT_RANGE=63100-63199
export HCCL_INTRA_ROCE_ENABLE=1
export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-local.conf"
export HCCL_BUFFSIZE=768
export HCCL_BUFFSIZE_EP=768
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_KV_CACHE_LAYOUT=BLHNC
export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
export VLLM_ENGINE_READY_TIMEOUT_S=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export LD_LIBRARY_PATH="$(python -c 'import memcache_hybrid, memfabric_hybrid, mooncake, pathlib; print(":".join([str(pathlib.Path(next(iter(memcache_hybrid.__path__))) / "lib"), str(pathlib.Path(next(iter(memfabric_hybrid.__path__))) / "lib"), str(next(iter(mooncake.__path__)))]))'):${LD_LIBRARY_PATH:-}"

vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8 \
    --host 127.0.0.1 \
    --port 18513 \
    --served-model-name Qwen4-35B-A3B \
    --trust-remote-code \
    --quantization ascend \
    --dtype bfloat16 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --limit-mm-per-prompt '{"image":{"count":35,"width":448,"height":448},"video":0}' \
    --data-parallel-size 2 \
    --tensor-parallel-size 1 \
    --pipeline-parallel-size 1 \
    --enable-expert-parallel \
    --data-parallel-address "${local_ip}" \
    --data-parallel-rpc-port 19513 \
    --master-addr "${local_ip}" \
    --master-port 29630 \
    --max-model-len 1048576 \
    --max-num-seqs 32 \
    --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.9 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --additional-config '{"multistream_overlap_shared_expert":true,"enable_fused_mc2":0,"ascend_compilation_config":{"enable_static_kernel":false,"enable_super_kernel":false}}' \
    --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33630,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2},"decode":{"dp_size":2,"tp_size":1,"pp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"qwen4_35b_pool_d","use_layerwise":false,"save_decode_cache":true,"prefill_pp_size":2}}]}}'
```

**Key differences from basic PD:**

- Uses RoCE (`HCCL_INTRA_ROCE_ENABLE=1`) and unsets `ASCEND_ENABLE_USE_FABRIC_MEM`, `ASCEND_GLOBAL_RESOURCE_CONFIG`, and `ASCEND_LOCAL_COMM_RES`.
- Loads `memcache_hybrid` and `memfabric_hybrid` libraries via `LD_LIBRARY_PATH` and points `MMC_LOCAL_CONFIG_PATH` to `mmc-local.conf`.
- Prefill enables layerwise pool access (`use_layerwise: true`, `lookup_rpc_port: "qwen4_35b_pool_p"`); Decode writes decode cache back to the pool (`use_layerwise: false`, `save_decode_cache: true`, `prefill_pp_size: 2`, `lookup_rpc_port: "qwen4_35b_pool_d"`).
- Leaves `enable_static_kernel` set to `false` on both roles.

After both APIs are ready, start the A2 proxy (`18510`) and run the verification `curl` commands from [Section 5.2](#52-basic-pd-separation-deployment).

## 6 Functional Verification

After the service is started, the model can be invoked by sending a prompt.

**Chat Completions API:**

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "qwen4-35B",
        "messages": [
            {"role": "user", "content": "Give me a short introduction to large language models."}
        ],
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "max_completion_tokens": 4096
    }'
```

**Image Request:**

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "qwen4-35B",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "<IMAGE_URL>"}},
                    {"type": "text", "text": "Describe this image."}
                ]
            }
        ],
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "max_completion_tokens": 4096
    }'
```

!!! note

    Adjust the following fields based on your deployment:

    - **URL** (`http://localhost:8000`): Replace `localhost` and `8000` with your server IP and the `--port` value from the `vllm serve` (or PD proxy) command.
    - **`model`**: Must match the `--served-model-name` value from the `vllm serve` command (e.g., `qwen4-35B` or `Qwen4-35B-A3B`).

Expected result: HTTP 200 with a JSON response containing the `choices` field with generated text.

## 7 Accuracy Evaluation

### 7.1 Using AISBench

Follow [Using AISBench](../../developer_guide/evaluation/using_ais_bench.md) for evaluation. The results below are for reference; validate accuracy for the checkpoint and deployment configuration you use.

| Hardware | Dataset | Metric | Score |
| --- | --- | --- | --- |
| A2 series | GPQA Diamond | Accuracy | 84.85 |
| A3 series | GPQA Diamond | Accuracy | 87.88 |
| 950DT products | GPQA Diamond | Accuracy | 84.85 |

## 8 Performance Evaluation

Use the endpoint and served model name for the deployment under test. Record request throughput, output token throughput, time to first token (TTFT), and time per output token (TPOT). Compare configurations using the same input/output lengths and request concurrency.

### 8.1 Using AISBench

Refer to [Using AISBench for performance evaluation](../../developer_guide/evaluation/using_ais_bench.md#execute-performance-evaluation) for details.

### 8.2 Using vLLM Benchmark

After the service is ready, run this basic text benchmark in a separate terminal. Adjust `--base-url`, `--model`, and `--served-model-name` to match your deployment in [Section 5](#5-online-service-deployment).

```bash
export VLLM_USE_MODELSCOPE=True
vllm bench serve \
    --backend openai-chat \
    --base-url http://127.0.0.1:18440 \
    --endpoint /v1/chat/completions \
    --model Eco-Tech/Qwen4-35B-A3B-w4a8 \
    --served-model-name Qwen4-35B-A3B \
    --dataset-name random \
    --random-input-len 1024 \
    --random-output-len 128 \
    --num-prompts 100 \
    --max-concurrency 8 \
    --ignore-eos
```

Confirm that all requests succeed, then record throughput, TTFT, and TPOT from the benchmark summary. These request lengths and concurrency are a starting example; use the same workload when comparing deployments. Refer to [vLLM benchmark](https://docs.vllm.ai/en/latest/benchmarking/) for more details.

## 9 Performance Tuning

### 9.1 Recommended Configurations

Use the configuration for your hardware. The table summarizes the deployment configurations in [Section 5](#5-online-service-deployment); tune context length, concurrency, and memory utilization for the target workload.

| Hardware | Deployment / role | Devices | TP × PP × DP | Max model length | Max sequences | Batch tokens |
| --- | --- | --- | --- | --- | --- | --- |
| A2 series | Colocated | 0–1 | 2 × 1 × 1 | 1048576 | 32 | 4096 |
| A3 series | Colocated | 0–1 | 2 × 1 × 1 | 1048576 | 8 | 8192 |
| 950DT products | Colocated | 2 | 1 × 1 × 1 | 131072 | 8 | 8192 |
| A2 series | Prefill (basic PD) | 0–1 | 1 × 2 × 1 | 1048576 | 64 | 8192 |
| A2 series | Decode (basic PD) | 2–3 | 1 × 1 × 2 | 1048576 | 32 | 8192 |
| A3 series | Prefill (basic PD) | 0–1 | 1 × 2 × 1 | 1048576 | 32 | 8192 |
| A3 series | Decode (basic PD) | 2–3 | 1 × 1 × 2 | 1048576 | 32 | 8192 |
| 950DT products | Prefill (basic PD) | 2 | 1 × 1 × 1 | 1010000 | 8 | 8192 |
| 950DT products | Decode (basic PD) | 3 | 1 × 1 × 1 | 1010000 | 8 | 8192 |

### 9.2 Tuning Guidelines

Refer to the [Public Performance Tuning Documentation](../../developer_guide/performance_and_debug/optimization_and_tuning.md) for tuning methods and the [Feature Matrix](../../user_guide/support_matrix/feature_matrix.md) for feature descriptions.

**Prefix cache retention.** With prefix caching enabled, try adding [`--prefix-cache-retention-interval None`](https://docs.vllm.ai/en/latest/configuration/engine_args/#-prefix-cache-retention-interval) to the serving command for cold requests that share a long prefix and have different suffixes. Check HBM usage, since retaining more checkpoints can increase cache use.

#### 9.2.1 Tool-Assisted Tuning with msModeling

MindStudio-Modeling (msModeling) tunes serving and benchmark parameters using measured results and its knowledge base.

For instructions, see [Optix-for-PD-disaggregation](https://gitcode.com/Ascend/msmodeling/blob/master/docs/en/quick_start/optix_agent_pd_disaggregation.md).

### 9.3 Model Runner V2 Decode Submission

Model Runner V2 automatically reduces CPU synchronization during decode when the target and MTP attention implementations support it; no extra configuration switch is required. Exact token counts and state remain on the device. However, unsupported configurations retain exact CPU synchronization; runtime compatibility checks select the behavior.

## 10 FAQ

For common environment, installation, and parameter issues, refer to the [Public FAQs](../../faqs.md).

### Container Start Fails with a Glibc Version Error {: #docker-runtime-glibc-faq }

{% include "getting_started/installation/ascend_docker_runtime_glibc_faq.inc.md" %}
