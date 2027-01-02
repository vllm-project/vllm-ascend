# Qwen4-35B-A3B

## 1 Introduction

!!! note

    The "PD Separation Deployment" mentioned in this document is provided only as an example/reference design to demonstrate the basic process of deploying Prefill and Decode in separated mode. It is not recommended for use in the production environment.

    **For the production environment on the customer side, [MindIE Motor](https://www.hiascend.com/document/detail/en/mindie/latest/quickstart/docs/en/user_guide/quick_start.md) + vLLM Ascend is recommended.**

Qwen4-35B-A3B is a multimodal Mixture-of-Experts (MoE) model in the Qwen4 series. Its language model combines Gated DeltaNet (GDN) and Qwen Sparse Attention (QSA), gated residual connections, Position Learning Enhancement (PLE), and a native Multi-Token Prediction (MTP) head, supporting a native 1,048,576-token context window.

This tutorial covers preparation, deployment, verification, and evaluation on A2 series, A3 series, and 950DT products, including colocated, PD separation, and Memcache KV cache pooling deployment.

`Qwen4-35B-A3B` was first supported in **vLLM Ascend v0.34.0rc1**, and this document has been refreshed based on **vLLM Ascend v0.35.0rc1** for colocated (Section 5.1), PD separation (Section 5.2), and Memcache KV cache pooling (Section 5.3) deployments — using W4A8C8 checkpoints on A3 series and 950DT products and the updated `Qwen4-35B-A3B-w4a8` checkpoint on A2 series. See the image-and-checkpoint pairing notes in [Section 3.1](#31-model-weight) and [Section 4.1](#41-docker-image-installation) if reproducing the earlier 0-day images, and validate external DRAM hits and (when third-tier storage is enabled) SSD eviction and readback on your target runtime image.

## 2 Supported Features

See [supported features](../../user_guide/support_matrix/supported_features.md) for feature availability and the [Feature Guide](../../user_guide/feature_guide/index.md) for configuration details.

## 3 Prerequisites {: #3-prerequisites }

### 3.1 Model Weight {: #31-model-weight }

| Weight Version | Hardware Requirements | Download Links |
| --- | --- | --- |
| `Qwen4-35B-A3B-w4a8` (quantized, experimental; MTP unquantized) | A2 series / A3 series | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8) |
| `Qwen4-35B-A3B-w4a8-mtp` (quantized version, experimental) | A2 series / A3 series | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8-mtp) |
| `Qwen4-35B-A3B-w4a8-mxfp-mtp` (quantized version, experimental) | 950DT products | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp-mtp) |
| `Qwen4-35B-A3B-w4a8c8` (quantized version) | A2 series / A3 series | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8c8) |
| `Qwen4-35B-A3B-w4a8c8-mxfp` (quantized version) | 950DT products | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8c8-mxfp) |

The deployment examples below use `Eco-Tech/Qwen4-35B-A3B-w4a8c8` on A3 series, `Eco-Tech/Qwen4-35B-A3B-w4a8c8-mxfp` on 950DT products, and `Eco-Tech/Qwen4-35B-A3B-w4a8` on A2 series with `VLLM_USE_MODELSCOPE=True`. If the checkpoint is pre-downloaded or accessed in an offline environment, replace the ModelScope ID in `vllm serve` with its local directory path. Both PD roles must load the same checkpoint.

!!! note "Image and checkpoint pairing (0-day vs nightly-main)"

    - **vLLM Ascend `nightly-main` (or later releases containing the unified QSA KV cache allocator):** Use the W4A8C8 checkpoints (`Eco-Tech/Qwen4-35B-A3B-w4a8c8` on A2/A3 series, `Eco-Tech/Qwen4-35B-A3B-w4a8c8-mxfp` on 950DT products) or the updated W4A8 checkpoints (`Eco-Tech/Qwen4-35B-A3B-w4a8` on A2/A3 series, `Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp-mtp` on 950DT products; **experimental support**, as full performance validation data is not yet complete) listed in the table above.
    - **Initial 0-day images (`quay.io/ascend/vllm-ascend:qwen4-35b-a3b`, `qwen4-35b-a3b-a3`, `qwen4-35b-a3b-a5`):** Pair only with the earlier 0-day W4A8 checkpoints — [`Eco-Tech/Qwen4-35B-A3B-w4a8`](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8) (A2 / A3 series) and [`Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp`](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp) (950DT products). Do not mix the initial 0-day images with the updated `*-mtp` or `w4a8c8*` checkpoints.

## 4 Installation {: #4-installation }

### 4.1 Docker Image Installation {: #41-docker-image-installation }

{% include "getting_started/installation/ascend_docker_runtime.inc.md" %}

{% include "getting_started/installation/ascend_docker_runtime_glibc_warning.inc.md" %}

Select the container image for your target hardware (`nightly-main`, or a later official release containing the unified QSA KV cache allocator). Refer to [using Docker](../../getting_started/installation.md#installation-prebuilt-image) for additional container options.

!!! note "Initial 0-day container images and legacy W4A8 checkpoints"

    Run Docker on the host. `IMAGE` selects the vLLM Ascend image (`nightly-main` / `nightly-main-a3` / `nightly-main-a5`, matching the `VLLM_KV_CACHE_LAYOUT=LBHNC` commands below); `NAME` is the container name used by `docker exec`. Use matching vLLM, vLLM Ascend, CANN, and TorchNPU versions across all participating hosts.

    The refreshed W4A8C8 (`w4a8c8` / `w4a8c8-mxfp`) and updated W4A8 (`w4a8` / `w4a8-mxfp-mtp`) examples with `VLLM_KV_CACHE_LAYOUT=LBHNC` target **`nightly-main`** (or later releases). On earlier `v0.35.0rc1` images that still require `BLHNC`, keep `VLLM_KV_CACHE_LAYOUT=BLHNC`. If you need to reproduce the initial 0-day adaptation with the legacy `Eco-Tech/Qwen4-35B-A3B-w4a8` or `Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp` checkpoints instead, use the corresponding 0-day container image below:

    | Hardware | 0-day Image Tag | Ascend HDK | CANN version | TorchNPU version | vLLM | vLLM Ascend version |
    | --- | --- | --- | --- | --- | --- | --- |
    | A2 series | `quay.io/ascend/vllm-ascend:qwen4-35b-a3b` | 26.2.RC1 | CANN 9.3.0 | 2.10.0.post7 | v0.34.0 (`65ada0c4`) | Based on v0.34.0rc1 |
    | A3 series | `quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3` | 26.2.RC1 | CANN 9.3.0 | 2.10.0.post7 | v0.34.0 (`65ada0c4`) | Based on v0.34.0rc1 |
    | 950DT products | `quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a5` | 25.6.RC3.1 | CANN 9.3.0 | 2.10.0.post7 | v0.34.0 (`65ada0c4`) | Based on v0.34.0rc1 |

=== "A2 series"

    ```bash
    # Reuse the host model cache at /root/.cache.
    export IMAGE=quay.io/ascend/vllm-ascend:nightly-main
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
    export IMAGE=quay.io/ascend/vllm-ascend:nightly-main-a3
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
    export IMAGE=quay.io/ascend/vllm-ascend:nightly-main-a5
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

Ensure the CANN and ATB environments are initialized in the serving shell. If the image does not initialize them automatically, source the corresponding `set_env.sh` scripts from their installation directories. Then verify that vLLM and vLLM Ascend can be imported:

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

The following examples use `VLLM_KV_CACHE_LAYOUT=LBHNC` with the unified QSA allocator. On older images that require `BLHNC`, keep the previous setting on both Prefill and Decode. For HiSparse Decode, leave `VLLM_KV_CACHE_LAYOUT` unset so the backend can select `BLNHC`.

### 5.1 Single-Node Online Deployment {: #51-single-node-online-deployment }

Prefill and Decode run in the same service. Select the hardware tab below.

Before starting:

- Ensure the serving environment can access ModelScope (or Hugging Face) to download the checkpoint.
- Verify available NPU memory before changing context length, concurrency, or memory utilization.

**Common settings:**

- All three examples use Ascend quantized checkpoints (`--quantization ascend`), `--trust-remote-code`, prefix caching (`--enable-prefix-caching`), decode graph capture (`FULL_DECODE_ONLY`), three-token MTP (`--speculative-config`), Engram CPU offload (`--engram-config`), tool calling (`--tool-call-parser qwen4`), and reasoning parsing (`--reasoning-parser qwen4`).
- `cpu_offload=true` in `--engram-config` places the n-gram embedding table in host memory; ensure sufficient host RAM.
- Multimodal requests require a vision encoder; add `--language-model-only` for text-only serving.

=== "A2 series"

    This W4A8-MTP deployment uses TP2 × DP1, a maximum context length of 1048576 tokens, and up to 32 active sequences.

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

    This W4A8C8 colocated deployment uses one A3 physical card (two visible dies `0,1`) with TP2 × PP1 × DP1 and expert parallelism, a maximum context length of 1048576 tokens, up to 8 active sequences (smoke-tested up to 64), and 4096 batched tokens. Set `local_ip` to the serving host IP and `nic_name` to its network interface.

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

    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8 \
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
        --block-size 2048 \
        --max-model-len 1048576 \
        --max-num-seqs 8 \
        --max-num-batched-tokens 4096 \
        --gpu-memory-utilization 0.9 \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --additional-config '{"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"enable_fused_mc2":0,"ascend_compilation_config":{"enable_static_kernel":false,"enable_super_kernel":false}}'
    ```

    **Key parameters:**

    - TP2 × PP1 × DP1 uses two dies (`0,1`) with `--block-size 2048`, Model Runner V2, chunked prefill, prefix caching, Engram CPU offload (`dp_shared_memory=false`), shared expert DP, and shared expert multistream overlap (`enable_fused_mc2=0`).
    - Uses `FULL_DECODE_ONLY` with three-token MTP; static kernels and super kernels are disabled.

    **Switch from MTP to DFlash2 on A3**

    With vLLM 0.36.0 or the verified vLLM main revision, keep the A3
    `Eco-Tech/Qwen4-35B-A3B-w4a8c8` target, Model Runner V2 and TP2 × PP1 × DP1.
    This example sets `VLLM_USE_MODELSCOPE=True`, so download the
    [RadixArk draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
    in advance and replace the example path below with its local directory.

    Replace the MTP `--speculative-config` line in the command above with
    both lines below. Keep the trailing backslash to continue the command.

    ```bash
    --hf-overrides '{"aux_hidden_state":"hc_mix"}' \
    --speculative-config '{"method":"dflash","model":"/path/to/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7}' \
    ```

    The draft uses seven speculative tokens per eight-token block. See
    [DFlash2](../../user_guide/feature_guide/speculative_decoding.md#dflash2)
    for the auxiliary state requirements. The A3 validation above covers MTP.
    Check memory usage and supported context length with DFlash2 before
    reusing the 1M context limit.

=== "950DT products"

    This W4A8C8-MXFP deployment uses TP1 × DP1 on a single device (`2`), MXFP8 KV cache (`LBHNC`), a maximum context length of 131072 tokens, and up to 8 active sequences.

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"

    export VLLM_USE_MODELSCOPE=True
    export ASCEND_RT_VISIBLE_DEVICES=2
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_KV_CACHE_LAYOUT=LBHNC
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export VLLM_HOST_IP="${local_ip}"
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export VLLM_ENGINE_READY_TIMEOUT_S=2400

    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8-mxfp \
        --host 0.0.0.0 \
        --port 8062 \
        --master-port 29762 \
        --served-model-name Qwen4-35B-A3B-W4A8C8-PLE-MXFP8 \
        --tokenizer-mode qwen4 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --tensor-parallel-size 1 \
        --quantization ascend \
        --kv-cache-dtype mxfp8 \
        --dtype bfloat16 \
        --trust-remote-code \
        --mamba-ssm-cache-dtype bfloat16 \
        --max-model-len 131072 \
        --max-num-seqs 8 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.85 \
        --engram-config '{"cpu_offload":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --enable-prefix-caching \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
    ```

    **Key parameters:**

    - TP1 × DP1 runs on a single 950DT device (`2`) with `Eco-Tech/Qwen4-35B-A3B-w4a8c8-mxfp` (`--quantization ascend --kv-cache-dtype mxfp8 --dtype bfloat16`, `VLLM_KV_CACHE_LAYOUT=LBHNC`).
    - Enables `--tokenizer-mode qwen4`, `--mamba-ssm-cache-dtype bfloat16`, Engram CPU offload (`--engram-config '{"cpu_offload":true}'`), prefix caching, `FULL_DECODE_ONLY` graph capture, and three-token MTP.

**Service Verification:**

Wait for model loading and graph capture to complete, then check the service from the serving host. Use port `8000` for A2 series, `18440` for A3 series, or `8062` for 950DT:

```bash
# Use 8000 for A2, 18440 for A3, or 8062 for 950DT.
curl --fail "http://127.0.0.1:18440/v1/models"
```

The response should list the configured model name. After startup, use [Section 6](#6-functional-verification) to verify generation.

### 5.2 Basic PD Separation Deployment {: #52-basic-pd-separation-deployment }

Prepare the runtime from Section 4 and follow the [Mooncake installation guide](../features/pd_disaggregation_mooncake_single_node.md). Start Prefill and Decode in separate terminals. Once all endpoints are ready, start the proxy or MindIE Coordinator for the selected configuration.

!!! tip "Set a 1M-token context limit on A3 series and 950DT products"

    For long requests, replace `--max-model-len 135168` (A3) or `--max-model-len 143360` (950DT) with `--max-model-len 1000000` in both the Prefill and Decode commands. The same change applies to the [KV cache pool examples](#53-pd-separation-with-kv-cache-pool).

    The limit includes the prompt and generated tokens. For example, to generate up to 1,024 tokens, keep the formatted prompt within 998,976 tokens. Check that both roles have enough KV cache for the target length before increasing concurrency.

=== "A2 series"

    | Parameter | Prefill | Decode |
    | --- | --- | --- |
    | Visible devices | 0,1 | 2,3 |
    | TP × PP × DP | 1 × 2 × 1 | 1 × 1 × 2 |
    | API port | 18511 | 18513 |
    | DP RPC port | 19511 | 19513 |
    | Master port | 29610 | 29630 |
    | Mooncake role / KV port | `kv_producer` / 33610 | `kv_consumer` / 33630 |
    | Maximum context / sequences / batched tokens | 135168 / 64 / 8192 | 135168 / 32 / 8192 |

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
    export HCCL_BUFFSIZE=512
    export HCCL_BUFFSIZE_EP=512
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_KV_CACHE_LAYOUT=LBHNC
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
        --data-parallel-size 1 \
        --tensor-parallel-size 1 \
        --pipeline-parallel-size 2 \
        --enable-expert-parallel \
        --data-parallel-address "${local_ip}" \
        --data-parallel-rpc-port 19511 \
        --master-addr "${local_ip}" \
        --master-port 29610 \
        --max-model-len 135168 \
        --max-num-seqs 64 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.9 \
        --enable-prefix-caching \
        --async-scheduling \
        --mamba-ssm-cache-dtype bfloat16 \
        --enforce-eager \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}' \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
        --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"enable_prefill_mc2":false,"enable_fused_mc2":0,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false}}' \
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
    export HCCL_BUFFSIZE=768
    export HCCL_BUFFSIZE_EP=768
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_KV_CACHE_LAYOUT=LBHNC
    export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
    export VLLM_ENGINE_READY_TIMEOUT_S=4800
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
        --data-parallel-size 2 \
        --tensor-parallel-size 1 \
        --pipeline-parallel-size 1 \
        --enable-expert-parallel \
        --data-parallel-address "${local_ip}" \
        --data-parallel-rpc-port 19513 \
        --master-addr "${local_ip}" \
        --master-port 29630 \
        --max-model-len 135168 \
        --max-num-seqs 32 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.9 \
        --no-enable-prefix-caching \
        --async-scheduling \
        --mamba-ssm-cache-dtype bfloat16 \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":false}' \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true},"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":true,"enable_super_kernel":false}}' \
        --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33630,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2},"decode":{"dp_size":2,"tp_size":1,"pp_size":1}}}'
    ```

    **MindIE Coordinator:**

    In a separate terminal, run `python -m coord --help`. If `coord` is missing, follow the [standalone Coordinator guide (Chinese)](https://github.com/Ascend/MindIE-Motor/blob/master/docs/zh/user_guide/deployment/standalone.md) to install `mindie-motor-coord`. Start the MindIE Coordinator after both model APIs are ready:

    ```bash
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

    python -m coord --host 127.0.0.1 --port 18510 \
        --prefill 127.0.0.1:18511 \
        --decode 127.0.0.1:18513 \
        --dispatch-mode cpcd
    ```

    **Service Verification:**

    Check that both APIs list `Qwen4-35B-A3B` before starting the Coordinator:

    ```bash
    curl --fail "http://127.0.0.1:18511/v1/models"
    curl --fail "http://127.0.0.1:18513/v1/models"
    ```

    Once the Coordinator is listening, verify the complete PD path:

    ```bash
    curl --fail "http://127.0.0.1:18510/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Who are you?"}],"max_tokens":1024,"temperature":0}'
    ```

    **A2 series key parameters:**

    - Prefill runs TP1 × PP2 × DP1 on devices `0,1` (`--max-num-seqs 64`), and Decode runs TP1 × PP1 × DP2 on devices `2,3` (`--max-num-seqs 32`), both with `--enable-expert-parallel`, `--max-model-len 135168`, and `--max-num-batched-tokens 8192`.
    - Prefill uses `--enforce-eager`; Decode uses `FULL_DECODE_ONLY`.
    - Both roles enable Model Runner V2, `VLLM_KV_CACHE_LAYOUT=LBHNC` (for per-head Mooncake transfer at TP1), `PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True`, `--async-scheduling`, `--mamba-ssm-cache-dtype bfloat16`, Engram CPU offload (`dp_shared_memory=false` for Prefill and `true` for Decode), three-token MTP, `enable_flashcomm1`, `enable_cpu_binding`, `enable_shared_expert_dp`, `multistream_overlap_shared_expert`, and `fuse_norm_quant=false` (Decode also enables `recompute_scheduler_enable`, `enable_npugraph_ex`, and `enable_static_kernel=true` with `enable_super_kernel=false`), with separate HCCL socket ranges (`63000-63099` / `63100-63199`) and buffer sizes (`512` / `768`).
    - Mooncake connects Prefill (`kv_producer`, port `33610`) and Decode (`kv_consumer`, port `33630`) via `MooncakeConnectorV2`.

=== "A3 series"

    Both roles load `Eco-Tech/Qwen4-35B-A3B-w4a8c8`. Both roles use three MTP draft tokens, BF16 SSM states and direct MooncakeConnectorV2 transfer. The APIs and proxy listen on loopback. Run the commands in separate terminals in the same container.

    | Setting | Prefill | Decode |
    | --- | --- | --- |
    | Visible devices | 0,1 | 2,3 |
    | TP × PP × DP | 1 × 2 × 1 | 1 × 1 × 2 |
    | API port | 18347 | 18348 |
    | DP RPC port | 19345 | 19346 |
    | Master port | 29450 | 29460 |
    | Mooncake KV port | 33470 | 33480 |
    | `HCCL_BUFFSIZE` | 1024 | 1536 |
    | Maximum context / sequences / batched tokens | 135168 / 64 / 4096 | 135168 / 64 / 4096 |

    **Key parameters (W4A8C8):**

    Set `VLLM_KV_CACHE_LAYOUT=LBHNC` on both sides so that Prefill and Decode use the same KV cache layout. With the A3 checkpoint, `--kv-cache-dtype auto` lets the runtime select the cache dtype. The 950DT example explicitly selects `mxfp8` for its MXFP checkpoint.

    **Shared environment:**

    Run this block in both serving terminals. Set the host communication IP and its network interface. If the container entrypoint has already initialized CANN and ATB, skip the two `source` lines. Use the Python environment containing vLLM, vLLM Ascend, the custom operators and Mooncake.

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    nic_name="<SERVICE_NETWORK_INTERFACE>"
    unset CPLUS_INCLUDE_PATH CPATH C_INCLUDE_PATH
    unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY all_proxy ALL_PROXY
    source /usr/local/Ascend/cann/set_env.sh
    source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
    unset VLLM_VERSION MMC_LOCAL_CONFIG_PATH
    unset HCCL_INTRA_ROCE_ENABLE ASCEND_GLOBAL_RESOURCE_CONFIG ASCEND_LOCAL_COMM_RES HCCL_BUFFSIZE_EP
    site_dir=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    ascend_dir=$(python -c 'from pathlib import Path; import vllm_ascend; print(Path(vllm_ascend.__file__).resolve().parent)')
    vendor="$ascend_dir/_cann_ops_custom/vendors/custom_transformer"
    export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    export LD_LIBRARY_PATH="$vendor/op_api/lib:$ascend_dir:$site_dir/torch/lib:$site_dir/torch_npu/lib:$site_dir/memcache_hybrid/lib:$site_dir/memfabric_hybrid/lib:$site_dir/mooncake:${LD_LIBRARY_PATH:-}"
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export VLLM_USE_V2_MODEL_RUNNER=1 PYTHONHASHSEED=0
    export ACL_OP_INIT_MODE=1 ASCEND_ENABLE_USE_FABRIC_MEM=1
    export VLLM_HOST_IP="$local_ip" HCCL_IF_IP="$local_ip"
    export GLOO_SOCKET_IFNAME="$nic_name" TP_SOCKET_IFNAME="$nic_name" HCCL_SOCKET_IFNAME="$nic_name"
    export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
    export VLLM_KV_CACHE_LAYOUT=LBHNC
    ```

    **Prefill:**

    Only Prefill caches shared prefixes locally in this example. Decode receives KV from Prefill through Mooncake and keeps its local prefix cache disabled. For a 16k run without a shared prefix, replace `--enable-prefix-caching` with `--no-enable-prefix-caching` on Prefill.

    ```bash
    export VLLM_ENGINE_READY_TIMEOUT_S=2400
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export HCCL_BUFFSIZE=1024
    export HCCL_NPU_SOCKET_PORT_RANGE=62400-62499

    export VLLM_USE_MODELSCOPE=True
    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8 \
        --host 127.0.0.1 \
        --port 18347 \
        --served-model-name Qwen4-35B-A3B-C8 \
        --generation-config auto \
        --trust-remote-code \
        --quantization ascend \
        --kv-cache-dtype auto \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --tensor-parallel-size 1 \
        --pipeline-parallel-size 2 \
        --data-parallel-size 1 \
        --data-parallel-address "$local_ip" \
        --data-parallel-rpc-port 19345 \
        --master-addr "$local_ip" \
        --master-port 29450 \
        --block-size 2048 \
        --max-model-len 135168 \
        --max-num-seqs 64 \
        --max-num-batched-tokens 4096 \
        --gpu-memory-utilization 0.9 \
        --enable-prefix-caching \
        --async-scheduling \
        --enable-expert-parallel \
        --mamba-ssm-cache-dtype bfloat16 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
        --enforce-eager \
        --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"enable_prefill_mc2":false,"enable_fused_mc2":0,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false}}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}' \
        --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":33470,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2},"decode":{"dp_size":2,"tp_size":1,"pp_size":1}}}'
    ```

    !!! note

        When using ModelScope, leave `VLLM_USE_FASTOKENS` unset. If you do not use ModelScope, add `export VLLM_USE_FASTOKENS=1` before `vllm serve` in the Prefill shell only.

    **Decode:**

    ```bash
    export VLLM_ENGINE_READY_TIMEOUT_S=4800
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false
    export ASCEND_RT_VISIBLE_DEVICES=2,3
    export HCCL_BUFFSIZE=1536
    export HCCL_BUFFSIZE_EP=1536
    export HCCL_NPU_SOCKET_PORT_RANGE=62500-62599

    export VLLM_USE_MODELSCOPE=True
    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8 \
        --host 127.0.0.1 \
        --port 18348 \
        --served-model-name Qwen4-35B-A3B-C8 \
        --generation-config auto \
        --trust-remote-code \
        --quantization ascend \
        --kv-cache-dtype auto \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --tensor-parallel-size 1 \
        --pipeline-parallel-size 1 \
        --data-parallel-size 2 \
        --data-parallel-address "$local_ip" \
        --data-parallel-rpc-port 19346 \
        --master-addr "$local_ip" \
        --master-port 29460 \
        --block-size 2048 \
        --max-model-len 135168 \
        --max-num-seqs 64 \
        --max-num-batched-tokens 4096 \
        --gpu-memory-utilization 0.9 \
        --no-enable-prefix-caching \
        --async-scheduling \
        --enable-expert-parallel \
        --mamba-ssm-cache-dtype bfloat16 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true},"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":true,"enable_super_kernel":false}}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":false}' \
        --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33480,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2},"decode":{"dp_size":2,"tp_size":1,"pp_size":1}}}'
    ```

    **MindIE Coordinator:**

    In a separate terminal, run `python -m coord --help`. If `coord` is missing, follow the [standalone Coordinator guide (Chinese)](https://github.com/Ascend/MindIE-Motor/blob/master/docs/zh/user_guide/deployment/standalone.md) to install `mindie-motor-coord`. Once both health checks return HTTP 200, start the MindIE Coordinator:

    ```bash
    curl --fail --noproxy '*' http://127.0.0.1:18347/health
    curl --fail --noproxy '*' http://127.0.0.1:18348/health
    ```

    ```bash
    export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
    python -m coord --host 127.0.0.1 --port 18510 \
        --prefill 127.0.0.1:18347 \
        --decode 127.0.0.1:18348 \
        --dispatch-mode cpcd
    ```

    Verify the PD path in a separate terminal.

    ```bash
    curl --fail --noproxy '*' http://127.0.0.1:18510/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{"model":"Qwen4-35B-A3B-C8","messages":[{"role":"user","content":"Who are you?"}],"max_tokens":1024,"temperature":0}'
    ```

=== "950DT products"

    This single-host example uses a Qwen4-35B-A3B W4A8C8 checkpoint, MXFP8 KV cache, BF16 SSM states, and two MTP draft tokens. MooncakeConnectorV2 transfers KV directly between roles. MindIE Coordinator routes requests on port `8110`.

    | Setting | Prefill | Decode |
    | --- | --- | --- |
    | Devices | 2 | 3 |
    | Parallelism | TP1 × DP1 | TP1 × DP1 |
    | API ports | 8111 | 8112 |
    | Maximum context / sequences / batched tokens | 143360 / 128 / 8192 | 143360 / 128 / 8192 |
    | `--gpu-memory-utilization` | 0.85 | 0.85 |

    Both roles load `Eco-Tech/Qwen4-35B-A3B-w4a8c8-mxfp`. Use matching vLLM and vLLM Ascend builds with MXFP8 support. Both commands set `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`. If single-device process isolation causes HIXL automatic discovery to fail with `No endpoint edges generated`, prepare the host’s [HIXL endpoint files](../../getting_started/installation.md#installation-multi-node-physical), mount `/etc/hixlep` as shown in Section 4.1, and add `"ascend_local_comm_res_path":"/etc/hixlep"` to `kv_connector_extra_config`.

    **Key parameters (W4A8C8):**

    Use `VLLM_KV_CACHE_LAYOUT=LBHNC` and `--kv-cache-dtype mxfp8` on both sides so that the KV cache layout and dtype match during transfer. This example uses the checkpoint’s native context settings and a service limit of 143360 tokens.

    Only Prefill caches shared prefixes locally in this example. Decode receives KV from Prefill through Mooncake and keeps its local prefix cache disabled. For uncached requests, replace `--enable-prefix-caching` with `--no-enable-prefix-caching` on Prefill.

    First-time Decode startup with `enable_static_kernel=true` compiles static kernels and can take around an hour; keep `VLLM_ENGINE_READY_TIMEOUT_S=10800` and wait for compilation to finish.

    **Shared environment:**

    Check each Prefill and Decode terminal before starting the services. If the container entrypoint already initialized CANN, AscendNPU IR and ATB, skip the three `source` lines. Otherwise, adjust the paths for your installation and load CANN first so that `ASCEND_HOME_PATH` is set.

    ```bash
    source /usr/local/Ascend/cann/set_env.sh
    source "$ASCEND_HOME_PATH/share/info/ascendnpu-ir/bin/set_env.sh"
    source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
    ```

    If the image already loads the bundled custom operators, skip the path exports below. For a separate GBSA package, load its environment after setting the paths. Verify the operators in Section 4.3 before continuing.

    ```bash
    ascend_dir=$(python -c 'from pathlib import Path; import vllm_ascend; print(Path(vllm_ascend.__file__).resolve().parent)')
    vendor="$ascend_dir/_cann_ops_custom/vendors/custom_transformer"
    export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    export LD_LIBRARY_PATH="$vendor/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    ```

    **Prefill:**

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    export ASCEND_RT_VISIBLE_DEVICES=2
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_KV_CACHE_LAYOUT=LBHNC
    export VLLM_HOST_IP="$local_ip"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export VLLM_ENGINE_READY_TIMEOUT_S=10800
    export LD_LIBRARY_PATH="$(python -c 'import mooncake; print(next(iter(mooncake.__path__)))'):${LD_LIBRARY_PATH:-}"

    export VLLM_USE_MODELSCOPE=True
    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8-mxfp \
        --host 0.0.0.0 \
        --port 8111 \
        --master-port 29612 \
        --served-model-name Qwen4-35B-A3B-W4A8C8-PLE-MXFP8 \
        --tokenizer-mode qwen4 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --tensor-parallel-size 1 \
        --quantization ascend \
        --kv-cache-dtype mxfp8 \
        --dtype bfloat16 \
        --trust-remote-code \
        --override-generation-config '{"max_new_tokens":133120}' \
        --mamba-ssm-cache-dtype bfloat16 \
        --max-model-len 143360 \
        --max-num-seqs 128 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.85 \
        --engram-config '{"cpu_offload":true}' \
        --enforce-eager \
        --enable-prefix-caching \
        --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":32000,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":1},"decode":{"dp_size":1,"tp_size":1,"pp_size":1}}}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
    ```

    **Decode:**

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    export ASCEND_RT_VISIBLE_DEVICES=3
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_KV_CACHE_LAYOUT=LBHNC
    export VLLM_HOST_IP="$local_ip"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export VLLM_ENGINE_READY_TIMEOUT_S=10800
    export LD_LIBRARY_PATH="$(python -c 'import mooncake; print(next(iter(mooncake.__path__)))'):${LD_LIBRARY_PATH:-}"

    export VLLM_USE_MODELSCOPE=True
    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8-mxfp \
        --host 0.0.0.0 \
        --port 8112 \
        --master-port 29613 \
        --served-model-name Qwen4-35B-A3B-W4A8C8-PLE-MXFP8 \
        --tokenizer-mode qwen4 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --tensor-parallel-size 1 \
        --quantization ascend \
        --kv-cache-dtype mxfp8 \
        --dtype bfloat16 \
        --trust-remote-code \
        --override-generation-config '{"max_new_tokens":133120}' \
        --mamba-ssm-cache-dtype bfloat16 \
        --max-model-len 143360 \
        --max-num-seqs 128 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.85 \
        --engram-config '{"cpu_offload":true}' \
        --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":true,"enable_super_kernel":false}}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --no-enable-prefix-caching \
        --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":32100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":1},"decode":{"dp_size":1,"tp_size":1,"pp_size":1}}}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
    ```

    **MindIE Coordinator:**

    In a separate terminal, run `python -m coord --help`. If `coord` is missing, follow the [standalone Coordinator guide (Chinese)](https://github.com/Ascend/MindIE-Motor/blob/master/docs/zh/user_guide/deployment/standalone.md) to install `mindie-motor-coord`. Check that the CLI supports `--dispatch-mode cpcd`, which routes requests to Prefill and then to Decode.

    Check that every endpoint lists `Qwen4-35B-A3B-W4A8C8-PLE-MXFP8` before starting the Coordinator in a separate terminal.

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
    for port in 8111 8112; do
        curl --fail "http://${local_ip}:${port}/v1/models" || exit 1
    done
    ```

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    python -m coord --host "$local_ip" --port 8110 \
        --prefill "${local_ip}:8111" \
        --decode "${local_ip}:8112" \
        --dispatch-mode cpcd
    ```

    Verify the full PD path from another terminal.

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    curl --fail "http://${local_ip}:8110/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"model":"Qwen4-35B-A3B-W4A8C8-PLE-MXFP8","messages":[{"role":"user","content":"Who are you?"}],"max_tokens":1024,"temperature":0}'
    ```

### 5.3 PD Separation with KV Cache Pool {: #53-pd-separation-with-kv-cache-pool }

This section extends the PD separation deployment in [Section 5.2](#52-basic-pd-separation-deployment) with a Memcache-backed KV cache pool supporting two-tier (`HBM + DRAM`) and three-tier (`HBM + DRAM + dedicated SSD / loop block device`) storage. Each engine mounts `MultiConnector` combining `MooncakeConnectorV2` (direct Prefill-to-Decode transfer) and `AscendStoreConnector` (`backend: memcache`).

!!! important "Enable `--enable-prefix-caching` on both Prefill and Decode nodes"

    Unlike non-pooled direct PD separation in [Section 5.2](#52-basic-pd-separation-deployment) (where Decode passes `--no-enable-prefix-caching` on A3 series and 950DT products), **both Prefill and Decode nodes must enable `--enable-prefix-caching`** when KV cache pooling (`AscendStoreConnector`) is enabled on `Qwen4-35B-A3B`. Disabling prefix caching on Decode causes Mamba/GDN hybrid cache alignment (`mamba_cache_mode="align"`) and pooling validation to fail.

**Container and dedicated storage device prerequisites (all platforms):**

Before starting the container for a **new three-tier pool**, prepare a personal configuration directory (`<MEMCACHE_CONFIG_DIR>`) and verify that `<SSD_DEVICE_PATH>` (or `<LOOP_DEVICE>`) is a **dedicated blank block or loop device** with no filesystem signature or mountpoint (never point UBS IO at a system disk or an active pool whose cached data must be preserved). If no spare unmounted physical SSD is available, create a loop block device on an existing SSD filesystem first (`sudo fallocate -l <SIZE_WITH_UNIT> <NEW_BACKING_FILE> && sudo losetup --find --show --direct-io=on <NEW_BACKING_FILE>`):

```bash
export MEMCACHE_CONFIG_DIR="<ABSOLUTE_PERSONAL_CONFIG_DIR>"
export SSD_DEVICE_PATH="<DEDICATED_SSD_OR_LOOP_DEVICE>"
mkdir -p "$MEMCACHE_CONFIG_DIR"
test -d "$MEMCACHE_CONFIG_DIR" && test -b "$SSD_DEVICE_PATH" || exit 1
lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINTS "$SSD_DEVICE_PATH"
sudo blkid "$SSD_DEVICE_PATH"
```

Add the configuration directory mount (and `--device` when third-tier storage is enabled) before `$IMAGE` in the matching [Section 4.1](#41-docker-image-installation) `docker run` command while keeping all NPU and network flags:

```bash
# Append before $IMAGE in docker run (omit --device for two-tier DRAM-only runs):
-v "$MEMCACHE_CONFIG_DIR:$MEMCACHE_CONFIG_DIR" \
--device "$SSD_DEVICE_PATH:$SSD_DEVICE_PATH" \
-e MEMCACHE_CONFIG_DIR
```

Inside the container, verify that the Memcache, MemFabric, and Mooncake Python/native packages load cleanly before starting services:

```bash
python -m pip show memcache-hybrid memfabric-hybrid
python -c 'from memcache_hybrid import MetaService, DistributedObjectStore; import memfabric_hybrid, mooncake'
```

When **reusing an existing pool**, skip block-device creation, `force_new_disk=true` initialization, and duplicate `MetaService` (or A3 standalone provider) startup; reuse the existing pool's `MetaService`/`ConfigStore` endpoints and preserve its storage initialization policy.

=== "A2 series"

    #### 5.3.1 Configure Memcache Metadata and Local Services

    Create `mmc-meta.conf` and `mmc-local.conf` in a directory readable inside the container (`<MEMCACHE_CONFIG_DIR>`). Replace `<LOCAL_SERVICE_IP>` with the host IP, `<LOOP_DEVICE>` with the dedicated block or loop device backing the third-tier storage (60 GiB per pooled NPU), and `<WORKERS>` with the number of pooled worker devices. The configuration below enables **three-tier pooling (`HBM + DRAM + SSD`)** by default (for a two-tier DRAM-only run without SSD, omit `--device` in `docker run`, comment out `ock.mmc.evict_threshold_*` in `mmc-meta.conf`, set `ock.mmc.local_service.storage.enabled = false` in `mmc-local.conf`, and omit the `ubsio.*` lines).

    **`mmc-meta.conf`:**

    ```ini
    ock.mmc.meta_service_url = tcp://<LOCAL_SERVICE_IP>:25580
    ock.mmc.meta_service.config_store_url = tcp://<LOCAL_SERVICE_IP>:25581
    ock.mmc.meta_service.metrics_url = http://<LOCAL_SERVICE_IP>:25582
    ock.mmc.log_level = info
    ock.mmc.evict_threshold_high = 70
    ock.mmc.evict_threshold_low = 60
    ```

    **`mmc-local.conf` (three-tier `HBM + DRAM + SSD`):**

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
    # Dedicated block/loop disk (60 GiB per pooled NPU); re-initialized when force_new_disk = true.
    ubsio.disk.path = <LOOP_DEVICE>
    ubsio.mem.size_in_gb = 50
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
    export VLLM_SERVER_DEV_MODE=1
    export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-local.conf"
    export HCCL_BUFFSIZE=512
    export HCCL_BUFFSIZE_EP=512
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_KV_CACHE_LAYOUT=LBHNC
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
        --data-parallel-size 1 \
        --tensor-parallel-size 1 \
        --pipeline-parallel-size 2 \
        --enable-expert-parallel \
        --data-parallel-address "${local_ip}" \
        --data-parallel-rpc-port 19511 \
        --master-addr "${local_ip}" \
        --master-port 29610 \
        --max-model-len 135168 \
        --max-num-seqs 64 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.9 \
        --enable-prefix-caching \
        --async-scheduling \
        --mamba-ssm-cache-dtype bfloat16 \
        --enforce-eager \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}' \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
        --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"enable_prefill_mc2":false,"enable_fused_mc2":0,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false,"enable_static_kernel":false,"enable_super_kernel":false}}' \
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
    export VLLM_SERVER_DEV_MODE=1
    export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-local.conf"
    export HCCL_BUFFSIZE=768
    export HCCL_BUFFSIZE_EP=768
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_KV_CACHE_LAYOUT=LBHNC
    export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
    export VLLM_ENGINE_READY_TIMEOUT_S=4800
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
        --data-parallel-size 2 \
        --tensor-parallel-size 1 \
        --pipeline-parallel-size 1 \
        --enable-expert-parallel \
        --data-parallel-address "${local_ip}" \
        --data-parallel-rpc-port 19513 \
        --master-addr "${local_ip}" \
        --master-port 29630 \
        --max-model-len 135168 \
        --max-num-seqs 32 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.9 \
        --enable-prefix-caching \
        --async-scheduling \
        --mamba-ssm-cache-dtype bfloat16 \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":false}' \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true},"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":true,"enable_super_kernel":false}}' \
        --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33630,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2},"decode":{"dp_size":2,"tp_size":1,"pp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"qwen4_35b_pool_d","use_layerwise":false,"save_decode_cache":true,"prefill_pp_size":2}}]}}'
    ```

    **Key differences from basic PD:**

    - Uses RoCE (`HCCL_INTRA_ROCE_ENABLE=1`) and unsets `ASCEND_ENABLE_USE_FABRIC_MEM`, `ASCEND_GLOBAL_RESOURCE_CONFIG`, and `ASCEND_LOCAL_COMM_RES`.
    - Loads `memcache_hybrid` and `memfabric_hybrid` libraries via `LD_LIBRARY_PATH` and points `MMC_LOCAL_CONFIG_PATH` to `mmc-local.conf`.
    - Prefill enables layerwise pool access (`use_layerwise: true`, `lookup_rpc_port: "qwen4_35b_pool_p"`); Decode writes decode cache back to the pool (`use_layerwise: false`, `save_decode_cache: true`, `prefill_pp_size: 2`, `lookup_rpc_port: "qwen4_35b_pool_d"`), and **both Prefill and Decode enable `--enable-prefix-caching`**.
    - Keeps `enable_static_kernel` set to `false` on Prefill and `true` on Decode (matching A3 pooling).

    After both APIs are ready, start the A2 MindIE Coordinator (`18510`) and run the verification `curl` commands from [Section 5.2](#52-basic-pd-separation-deployment). This pooling deployment reuses the Section 5.2 A2 API, DP RPC, master, and Coordinator ports (`18511`/`18513`, `19511`/`19513`, `29610`/`29630`, `18510`), so stop the Section 5.2 A2 deployment before starting it.

=== "A3 series"

    On A3 series (`Eco-Tech/Qwen4-35B-A3B-w4a8c8`, served as `Qwen4-35B-A3B-C8`), the three-tier KV cache pool separates the standalone storage provider (`mmc-standalone.conf`, `HBM + DRAM + SSD`) from the engine-side pool clients (`mmc-local.conf`, `protocol = device_sdma`, `0GB` DRAM/HBM contribution). Make sure the container was launched with `-v "$MEMCACHE_CONFIG_DIR:$MEMCACHE_CONFIG_DIR" --device "$SSD_DEVICE_PATH:$SSD_DEVICE_PATH" -e MEMCACHE_CONFIG_DIR` as shown above. Both `MooncakeConnectorV2` and Prefill's `AscendStoreConnector` enable layerwise transfer (`use_layerwise: true`), routed by `load_balance_proxy_layerwise_server_example.py` on port `18510`.

    **`mmc-meta.conf`:**

    ```ini
    ock.mmc.meta_service_url = tcp://<LOCAL_SERVICE_IP>:5027
    ock.mmc.meta_service.config_store_url = tcp://<LOCAL_SERVICE_IP>:6027
    ock.mmc.meta_service.metrics_url = http://<LOCAL_SERVICE_IP>:8027
    ock.mmc.log_level = info
    ock.mmc.evict_threshold_high = 70
    ock.mmc.evict_threshold_low = 60
    ```

    **`mmc-standalone.conf` (storage provider process):**

    ```ini
    ock.mmc.meta_service_url = tcp://<LOCAL_SERVICE_IP>:5027
    ock.mmc.local_service.config_store_url = tcp://<LOCAL_SERVICE_IP>:6027
    ock.mmc.log_level = info
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_sdma
    ock.mmc.local_service.dram.size = 80GB
    ock.mmc.local_service.max.dram.size = 2048GB
    ock.mmc.local_service.storage.enabled = true
    ubsio.disk.path = <SSD_DEVICE_PATH>
    ubsio.mem.size_in_gb = 50
    ubsio.standalone.device_count = 1
    ubsio.standalone.force_new_disk = true
    ```

    For a **two-tier DRAM-only run (`HBM + DRAM`)** on A3, omit `--device` in `docker run`, comment out `ock.mmc.evict_threshold_*` in `mmc-meta.conf`, set `ock.mmc.local_service.storage.enabled = false` in `mmc-standalone.conf`, and omit the `ubsio.*` lines (`force_new_disk = true` applies only when initializing a new three-tier pool on dedicated blank storage).

    **`mmc-local.conf` (engine client):**

    ```ini
    ock.mmc.meta_service_url = tcp://<LOCAL_SERVICE_IP>:5027
    ock.mmc.local_service.config_store_url = tcp://<LOCAL_SERVICE_IP>:6027
    ock.mmc.log_level = info
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_sdma
    ock.mmc.local_service.dram.size = 0GB
    ock.mmc.local_service.max.dram.size = 2048GB
    ock.mmc.local_service.hbm.size = 0GB
    ock.mmc.local_service.storage.enabled = false
    ```

    For a **new pool**, start `MetaService` first, confirm ports `5027`/`6027`/`8027` are listening, then start the standalone storage provider and verify that `s.init(0)` returns `0` and positive DRAM capacity (and SSD capacity when third-tier storage is enabled) is registered in `MetaService` metrics before launching Prefill and Decode (when reusing an existing A3 pool, skip starting a second `MetaService` or provider, verify existing registered capacity, and keep the zero-capacity `mmc-local.conf` for P/D):

    ```bash
    # Terminal 1: MetaService
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
    export MMC_META_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-meta.conf"
    export LD_LIBRARY_PATH="$(python -c 'import memcache_hybrid, memfabric_hybrid, pathlib; print(":".join(str(pathlib.Path(next(iter(m.__path__))) / "lib") for m in (memcache_hybrid, memfabric_hybrid)))'):${LD_LIBRARY_PATH:-}"
    python -u -c 'from memcache_hybrid import MetaService; MetaService.main()'

    # Terminal 2: Standalone storage provider
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
    export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-standalone.conf"
    export LD_LIBRARY_PATH="$(python -c 'import memcache_hybrid, memfabric_hybrid, pathlib; print(":".join(str(pathlib.Path(next(iter(m.__path__))) / "lib") for m in (memcache_hybrid, memfabric_hybrid)))'):${LD_LIBRARY_PATH:-}"
    python -u -c 'import time; from memcache_hybrid import DistributedObjectStore; s = DistributedObjectStore(); rc = s.init(0); assert rc == 0, rc; print("MemCache storage provider ready"); time.sleep(10**9)'

    # Verify MetaService ports and registered DRAM capacity (> 0; plus SSD capacity > 0 when third-tier storage is enabled):
    ss -lnt | grep -E ':(5027|6027|8027) '
    curl -fsS --noproxy '*' "http://<LOCAL_SERVICE_IP>:8027/metrics" | grep '^memcache_total_capacity_bytes'
    ```

    **Prefill (A3 W4A8C8, devices `0,1`, TP1 × PP2 × DP1):**

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    nic_name="<SERVICE_NETWORK_INTERFACE>"

    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
    unset HCCL_INTRA_ROCE_ENABLE ASCEND_GLOBAL_RESOURCE_CONFIG ASCEND_LOCAL_COMM_RES HCCL_BUFFSIZE_EP VLLM_USE_FASTOKENS

    export VLLM_USE_MODELSCOPE=True
    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_V2_MODEL_RUNNER=1
    export PYTHONHASHSEED=0
    export VLLM_ASCEND_PLE_BACKEND=torch
    export VLLM_KV_CACHE_LAYOUT=LBHNC
    export ACL_OP_INIT_MODE=1
    export ASCEND_ENABLE_USE_FABRIC_MEM=1
    export VLLM_HOST_IP="${local_ip}"
    export HCCL_IF_IP="${local_ip}"
    export GLOO_SOCKET_IFNAME="${nic_name}"
    export TP_SOCKET_IFNAME="${nic_name}"
    export HCCL_SOCKET_IFNAME="${nic_name}"
    export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
    export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-local.conf"
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export HCCL_BUFFSIZE=1024
    export HCCL_NPU_SOCKET_PORT_RANGE=62400-62499
    export VLLM_ENGINE_READY_TIMEOUT_S=2400
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export LD_LIBRARY_PATH="$(python -c 'import memcache_hybrid, memfabric_hybrid, mooncake, pathlib; print(":".join([str(pathlib.Path(next(iter(memcache_hybrid.__path__))) / "lib"), str(pathlib.Path(next(iter(memfabric_hybrid.__path__))) / "lib"), str(next(iter(mooncake.__path__)))]))'):${LD_LIBRARY_PATH:-}"

    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8 \
        --host 127.0.0.1 \
        --port 18347 \
        --served-model-name Qwen4-35B-A3B-C8 \
        --generation-config auto \
        --trust-remote-code \
        --quantization ascend \
        --kv-cache-dtype auto \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --tensor-parallel-size 1 \
        --pipeline-parallel-size 2 \
        --data-parallel-size 1 \
        --data-parallel-address "${local_ip}" \
        --data-parallel-rpc-port 19345 \
        --master-addr "${local_ip}" \
        --master-port 29450 \
        --block-size 2048 \
        --max-model-len 135168 \
        --max-num-seqs 64 \
        --max-num-batched-tokens 4096 \
        --gpu-memory-utilization 0.9 \
        --enable-prefix-caching \
        --async-scheduling \
        --enable-expert-parallel \
        --mamba-ssm-cache-dtype bfloat16 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
        --enforce-eager \
        --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"enable_prefill_mc2":false,"enable_fused_mc2":0,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false}}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}' \
        --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":33470,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2},"decode":{"dp_size":2,"tp_size":1,"pp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"qwen4_pool_p","use_layerwise":true}}]}}'
    ```

    !!! note

        When using ModelScope, leave `VLLM_USE_FASTOKENS` unset. If you do not use ModelScope, add `export VLLM_USE_FASTOKENS=1` before `vllm serve` in the Prefill shell only.

    **Decode (A3 W4A8C8, devices `2,3`, TP1 × PP1 × DP2):**

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    nic_name="<SERVICE_NETWORK_INTERFACE>"

    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
    unset HCCL_INTRA_ROCE_ENABLE ASCEND_GLOBAL_RESOURCE_CONFIG ASCEND_LOCAL_COMM_RES HCCL_BUFFSIZE_EP

    export VLLM_USE_MODELSCOPE=True
    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_V2_MODEL_RUNNER=1
    export PYTHONHASHSEED=0
    export VLLM_ASCEND_PLE_BACKEND=torch
    export VLLM_KV_CACHE_LAYOUT=LBHNC
    export VLLM_ASCEND_GDN_RECOVERSSM_BACKEND=ascendc
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export OMP_PROC_BIND=false
    export ACL_OP_INIT_MODE=1
    export ASCEND_ENABLE_USE_FABRIC_MEM=1
    export VLLM_HOST_IP="${local_ip}"
    export HCCL_IF_IP="${local_ip}"
    export GLOO_SOCKET_IFNAME="${nic_name}"
    export TP_SOCKET_IFNAME="${nic_name}"
    export HCCL_SOCKET_IFNAME="${nic_name}"
    export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
    export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-local.conf"
    export ASCEND_RT_VISIBLE_DEVICES=2,3
    export HCCL_BUFFSIZE=1536
    export HCCL_BUFFSIZE_EP=1536
    export HCCL_NPU_SOCKET_PORT_RANGE=62500-62599
    export VLLM_ENGINE_READY_TIMEOUT_S=4800
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export LD_LIBRARY_PATH="$(python -c 'import memcache_hybrid, memfabric_hybrid, mooncake, pathlib; print(":".join([str(pathlib.Path(next(iter(memcache_hybrid.__path__))) / "lib"), str(pathlib.Path(next(iter(memfabric_hybrid.__path__))) / "lib"), str(next(iter(mooncake.__path__)))]))'):${LD_LIBRARY_PATH:-}"

    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8 \
        --host 127.0.0.1 \
        --port 18348 \
        --served-model-name Qwen4-35B-A3B-C8 \
        --generation-config auto \
        --trust-remote-code \
        --quantization ascend \
        --kv-cache-dtype auto \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --tensor-parallel-size 1 \
        --pipeline-parallel-size 1 \
        --data-parallel-size 2 \
        --data-parallel-address "${local_ip}" \
        --data-parallel-rpc-port 19346 \
        --master-addr "${local_ip}" \
        --master-port 29460 \
        --block-size 2048 \
        --max-model-len 135168 \
        --max-num-seqs 64 \
        --max-num-batched-tokens 4096 \
        --gpu-memory-utilization 0.9 \
        --enable-prefix-caching \
        --async-scheduling \
        --enable-expert-parallel \
        --mamba-ssm-cache-dtype bfloat16 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true},"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":true,"enable_super_kernel":false}}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":false}' \
        --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33480,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2},"decode":{"dp_size":2,"tp_size":1,"pp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"qwen4_pool_d","use_layerwise":false}}]}}'
    ```

    **Layerwise Proxy (port `18510`):**

    Run from the matching `vllm-ascend` repository root (note that port `18510` is shared as an alternative to the Section 5.2 A3 PD proxy; run only one deployment mode on `18510` at a time):

    ```bash
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

    python examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py \
        --host 127.0.0.1 \
        --port 18510 \
        --prefiller-hosts 127.0.0.1 \
        --prefiller-ports 18347 \
        --decoder-hosts 127.0.0.1 \
        --decoder-ports 18348
    ```

    **A3 service verification:**

    `load_balance_proxy_layerwise_server_example.py` exposes `GET /healthcheck` and generation routes (`/v1/chat/completions`, `/v1/completions`), not `GET /v1/models`. Check `/health` and `/v1/models` on Prefill (`18347`) and Decode (`18348`) directly, check `/healthcheck` on `18510`, and then send `/v1/chat/completions` through `18510` (if an evaluation harness such as AISBench probes `/v1/models` before sending load, point its model-list check at `18347`/`18348` or forward `/v1/models` in a local proxy wrapper so preflight does not treat `404` as startup failure):

    ```bash
    for port in 18347 18348; do
        curl -fsS --noproxy '*' "http://127.0.0.1:${port}/health" || exit 1
        curl -fsS --noproxy '*' "http://127.0.0.1:${port}/v1/models" || exit 1
    done
    curl -fsS --noproxy '*' "http://127.0.0.1:18510/healthcheck" || exit 1
    curl -fsS --noproxy '*' "http://127.0.0.1:18510/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"model":"Qwen4-35B-A3B-C8","messages":[{"role":"user","content":"Reply with OK"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
    ```

    After basic completion succeeds, perform the two-tier external DRAM hit check (and, when `storage.enabled = true`, the third-tier SSD eviction/readback check) at the end of Section 5.3.

=== "950DT products"

    On 950DT products (`Eco-Tech/Qwen4-35B-A3B-w4a8c8-mxfp`, served as `Qwen4-35B-A3B-W4A8C8-PLE-MXFP8`), the KV cache pool runs over `device_urma` with embedded `LocalService` (`mmc-local.conf`) and a standalone `MetaService` (`mmc-meta.conf`). `MooncakeConnectorV2` handles standard non-layerwise P→D transfer, while Prefill's `AscendStoreConnector` enables layerwise pool access (`use_layerwise: true`) and Decode's `AscendStoreConnector` uses `use_layerwise: false`. Requests are routed through the [Section 5.2](#52-basic-pd-separation-deployment) MindIE Coordinator on port `8110` (stop the Section 5.2 deployment before starting Section 5.3 on the same ports).

    The configuration below enables **three-tier pooling (`HBM + DRAM + SSD`)** by default via UBS IO (make sure the container maps `--device "$SSD_DEVICE_PATH:$SSD_DEVICE_PATH"`). For a two-tier DRAM-only run (`HBM + DRAM`), omit `--device` in `docker run`, set `ock.mmc.local_service.storage.enabled = false` in `mmc-local.conf`, and omit the `ubsio.*` lines.

    **`mmc-meta.conf`:**

    ```ini
    ock.mmc.meta_service_url = tcp://<LOCAL_SERVICE_IP>:5000
    ock.mmc.meta_service.config_store_url = tcp://<LOCAL_SERVICE_IP>:6000
    ock.mmc.meta_service.metrics_url = http://<LOCAL_SERVICE_IP>:18000
    ock.mmc.log_level = error
    ```

    **`mmc-local.conf` (three-tier `HBM + DRAM + SSD`):**

    ```ini
    ock.mmc.meta_service_url = tcp://<LOCAL_SERVICE_IP>:5000
    ock.mmc.local_service.config_store_url = tcp://<LOCAL_SERVICE_IP>:6000
    ock.mmc.log_level = info

    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_urma
    ock.mmc.local_service.dram.size = 80GB
    ock.mmc.local_service.max.dram.size = 256GB

    ock.mmc.local_service.storage.enabled = true
    ubsio.disk.path = <SSD_DEVICE_PATH>
    ubsio.mem.size_in_gb = 50
    ubsio.standalone.device_count = 2
    ```

    !!! warning "Dedicated SSD / block device"

        Point `<SSD_DEVICE_PATH>` only to a dedicated blank SSD or loop block device (for example `/dev/loop0`). Set `ubsio.standalone.device_count` to match the host's DRAM-providing `LocalService` workers (`2` for 1P1D TP1×DP1).

    **Start MetaService (new pool only):**

    ```bash
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
    export MMC_META_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-meta.conf"
    export LD_LIBRARY_PATH="$(python -c 'import memcache_hybrid, memfabric_hybrid, pathlib; print(":".join(str(pathlib.Path(next(iter(m.__path__))) / "lib") for m in (memcache_hybrid, memfabric_hybrid)))'):${LD_LIBRARY_PATH:-}"
    python -u -c 'from memcache_hybrid import MetaService; MetaService.main()'
    ```

    Confirm ports `5000`, `6000`, and `18000` are listening (`ss -lnt | grep -E ':(5000|6000|18000) '`) before starting Prefill and Decode; once Prefill and Decode finish initializing, confirm both DRAM and SSD capacities (`> 0`) are registered via `curl -fsS --noproxy '*' "http://<LOCAL_SERVICE_IP>:18000/metrics" | grep '^memcache_total_capacity_bytes'`.

    **Prefill (950DT W4A8C8, device `2`, TP1 × PP1 × DP1):**

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    nic_name="<SERVICE_NETWORK_INTERFACE>"

    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

    export VLLM_USE_MODELSCOPE=True
    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_V2_MODEL_RUNNER=1
    export PYTHONHASHSEED=0
    export VLLM_KV_CACHE_LAYOUT=LBHNC
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export VLLM_HOST_IP="${local_ip}"
    export HCCL_IF_IP="${local_ip}"
    export GLOO_SOCKET_IFNAME="${nic_name}"
    export TP_SOCKET_IFNAME="${nic_name}"
    export HCCL_SOCKET_IFNAME="${nic_name}"
    export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-local.conf"
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export ASCEND_RT_VISIBLE_DEVICES=2
    export VLLM_ENGINE_READY_TIMEOUT_S=2400
    export LD_LIBRARY_PATH="$(python -c 'import memcache_hybrid, memfabric_hybrid, mooncake, pathlib; print(":".join([str(pathlib.Path(next(iter(memcache_hybrid.__path__))) / "lib"), str(pathlib.Path(next(iter(memfabric_hybrid.__path__))) / "lib"), str(next(iter(mooncake.__path__)))]))'):${LD_LIBRARY_PATH:-}"

    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8-mxfp \
        --host 0.0.0.0 \
        --port 8111 \
        --master-port 29612 \
        --served-model-name Qwen4-35B-A3B-W4A8C8-PLE-MXFP8 \
        --tokenizer-mode qwen4 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --tensor-parallel-size 1 \
        --quantization ascend \
        --kv-cache-dtype mxfp8 \
        --dtype bfloat16 \
        --trust-remote-code \
        --override-generation-config '{"max_new_tokens":133120}' \
        --mamba-ssm-cache-dtype bfloat16 \
        --max-model-len 143360 \
        --max-num-seqs 128 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.85 \
        --engram-config '{"cpu_offload":true}' \
        --enforce-eager \
        --enable-prefix-caching \
        --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
        --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":31200,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":31200,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":1},"decode":{"dp_size":1,"tp_size":1,"pp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"qwen4_a5_pool_p","use_layerwise":true}}]}}'
    ```

    **Decode (950DT W4A8C8, device `3`, TP1 × PP1 × DP1):**

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    nic_name="<SERVICE_NETWORK_INTERFACE>"

    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

    export VLLM_USE_MODELSCOPE=True
    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_V2_MODEL_RUNNER=1
    export PYTHONHASHSEED=0
    export VLLM_KV_CACHE_LAYOUT=LBHNC
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export VLLM_HOST_IP="${local_ip}"
    export HCCL_IF_IP="${local_ip}"
    export GLOO_SOCKET_IFNAME="${nic_name}"
    export TP_SOCKET_IFNAME="${nic_name}"
    export HCCL_SOCKET_IFNAME="${nic_name}"
    export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-local.conf"
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export ASCEND_RT_VISIBLE_DEVICES=3
    export VLLM_ENGINE_READY_TIMEOUT_S=4800
    export LD_LIBRARY_PATH="$(python -c 'import memcache_hybrid, memfabric_hybrid, mooncake, pathlib; print(":".join([str(pathlib.Path(next(iter(memcache_hybrid.__path__))) / "lib"), str(pathlib.Path(next(iter(memfabric_hybrid.__path__))) / "lib"), str(next(iter(mooncake.__path__)))]))'):${LD_LIBRARY_PATH:-}"

    vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8-mxfp \
        --host 0.0.0.0 \
        --port 8112 \
        --master-port 29613 \
        --served-model-name Qwen4-35B-A3B-W4A8C8-PLE-MXFP8 \
        --tokenizer-mode qwen4 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --tensor-parallel-size 1 \
        --quantization ascend \
        --kv-cache-dtype mxfp8 \
        --dtype bfloat16 \
        --trust-remote-code \
        --override-generation-config '{"max_new_tokens":133120}' \
        --mamba-ssm-cache-dtype bfloat16 \
        --max-model-len 143360 \
        --max-num-seqs 128 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.85 \
        --engram-config '{"cpu_offload":true}' \
        --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --enable-prefix-caching \
        --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
        --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":31300,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":31300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":1},"decode":{"dp_size":1,"tp_size":1,"pp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"qwen4_a5_pool_d","use_layerwise":false}}]}}'
    ```

    **MindIE Coordinator (port `8110`):**

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

    python -m coord --host "${local_ip}" --port 8110 \
        --prefill "${local_ip}:8111" \
        --decode "${local_ip}:8112" \
        --dispatch-mode cpcd
    ```

    **950DT service verification:**

    Query `/health` and `/v1/models` on Prefill (`8111`) and Decode (`8112`) directly, then send `/v1/chat/completions` through MindIE Coordinator (`8110`):

    ```bash
    local_ip="<LOCAL_SERVICE_IP>"
    for port in 8111 8112; do
        curl -fsS --noproxy '*' "http://${local_ip}:${port}/health" || exit 1
        curl -fsS --noproxy '*' "http://${local_ip}:${port}/v1/models" || exit 1
    done
    curl -fsS --noproxy '*' "http://${local_ip}:8110/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"model":"Qwen4-35B-A3B-W4A8C8-PLE-MXFP8","messages":[{"role":"user","content":"Reply with OK"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
    ```

**Verify three-tier KV cache pool reuse (`HBM + DRAM + SSD`):**

1. **Service & P-to-D generation:** Check `/health` and `/v1/models` on the Prefill and Decode ports directly, confirm registered capacity in `MetaService` metrics (`memcache_total_capacity_bytes` > 0 for DRAM and, when enabled, SSD), verify the pooling proxy (`18510` on A2/A3, `8110` MindIE Coordinator on 950DT; `/healthcheck` on the A3 layerwise proxy), and send `/v1/chat/completions` through the proxy. If a benchmark client probes `/v1/models` before sending traffic, point its model-list check at the Prefill/Decode backend port while keeping inference requests on the proxy.
2. **Two-tier external DRAM reuse (`HBM + DRAM`):** Warm multiple distinct long prefixes so they are written into Memcache. To isolate external pool hits from local HBM cache hits on a dedicated test service, either exceed local HBM retention or reset only local prefix cache after in-flight requests drain (for builds supporting `/reset_prefix_cache?reset_running_requests=false&reset_external=false`), then re-send those prefixes with distinct suffixes. Measure Prefill-side Prometheus counter deltas (`Δvllm:external_prefix_cache_hits_total / Δvllm:prompt_tokens_total`, tracked separately from local `vllm:prefix_cache_hits_total`; exclude Decode's external token counters, which include P→D KV transfer).
3. **Three-tier SSD eviction and readback (`storage.enabled = true`):** When enabling third-tier UBS IO storage on a dedicated block/loop device (validate DRAM→SSD readback on your target runtime image, particularly on A2):
   - Prime one distinct long prefix `P0` into the pool, then send enough other distinct long prefixes (`P1..Pk`) on an isolated host so total KV volume exceeds both HBM and the Memcache DRAM high watermark (`evict_threshold_high`), evicting `P0` to the dedicated SSD / loop device.
   - Re-send `P0` with a new suffix while `MetaService`, standalone provider (on A3), and P/D remain running, and verify **all three** signals in the same measurement window: Prefill external cache hit increment (`vllm:external_prefix_cache_hits_total`), Memcache restore byte/count increments (`memcache_rewarm_bytes_total`, checking `memcache_rewarm_failed_total` == 0), and dedicated block/loop device read sector/byte increments, alongside HTTP 200 completion. HTTP 200 output, SSD write volume, or external hit rate alone cannot prove third-tier SSD readback.

**Key pooling parameters:**

- Keep `PYTHONHASHSEED=0` identical across Prefill and Decode workers. Use distinct `lookup_rpc_port` IPC identifiers on Prefill and Decode (`qwen4_35b_pool_p` / `qwen4_35b_pool_d` on A2; `qwen4_pool_p` / `qwen4_pool_d` on A3; `qwen4_a5_pool_p` / `qwen4_a5_pool_d` on 950DT), and add an instance suffix when running multiple instances on the same host.
- **Enable `--enable-prefix-caching` on both Prefill and Decode (Mamba / hybrid compatibility on vLLM Ascend v0.35.0rc1+):** On `Qwen4-35B-A3B` pooling deployments, **both Prefill and Decode nodes must pass `--enable-prefix-caching`** (do not pass `--no-enable-prefix-caching` on Decode). `vllm_ascend` derives `mamba_cache_mode="align"` from `--enable-prefix-caching` (`vllm_ascend.utils.get_mamba_cache_mode`), and `AscendStore` requires `"align"` mode when validating Mamba/GDN hybrid cache groups (`pool_scheduler.py`). Check the resolved `CacheConfig` log at startup, and verify startup, initial pool write, repeat external hit, and P→D generation on your target image.
- **Sub-connector layerwise configuration:**

    | Platform / Proxy | Sub-connector | Prefill (`kv_producer`) | Decode (`kv_consumer`) |
    | --- | --- | --- | --- |
    | A3 series (Layerwise Proxy) | `MooncakeConnectorV2` (P→D transfer) | `use_layerwise: true` | `use_layerwise: true` |
    | 950DT products (MindIE Coordinator) | `MooncakeConnectorV2` (P→D transfer) | standard (no `use_layerwise`) | standard (no `use_layerwise`) |
    | A3 series & 950DT products | `AscendStoreConnector` (Memcache pool) | `backend: "memcache"`, `use_layerwise: true` | `backend: "memcache"`, `use_layerwise: false` (do not copy Prefill's `true`) |

## 6 Functional Verification {: #6-functional-verification }

The examples below use the colocated service (`http://localhost:8000`, `qwen4-35B`). For PD separation in [Section 5.2](#52-basic-pd-separation-deployment) or KV cache pooling in [Section 5.3](#53-pd-separation-with-kv-cache-pool), replace the endpoint and `model` value with the matching row below. Section 5.2 and Section 5.3 reuse default proxy and backend ports (`18510` and `18511`/`18513` on A2, `18510` and `18347`/`18348` on A3, `8110` and `8111`/`8112` on 950DT) as mutually exclusive deployment modes — stop one mode before starting the other on the same host. On A3 Section 5.3 deployments, `load_balance_proxy_layerwise_server_example.py` exposes `/healthcheck` and generation routes rather than `/v1/models`; query `/health` and `/v1/models` on the Prefill and Decode ports directly first, and follow the two-tier external hit verification (plus the optional third-tier SSD check when enabled) in [Section 5.3](#53-pd-separation-with-kv-cache-pool).

| Deployment | API address | Model name |
| --- | --- | --- |
| A2 series basic PD / pooling MindIE Coordinator (Sections 5.2 & 5.3) | `http://127.0.0.1:18510` | `Qwen4-35B-A3B` |
| A3 series W4A8C8 MindIE Coordinator (Section 5.2) | `http://127.0.0.1:18510` | `Qwen4-35B-A3B-C8` |
| A3 series W4A8C8 pooling layerwise proxy (Section 5.3) | `http://127.0.0.1:18510` | `Qwen4-35B-A3B-C8` |
| 950DT products W4A8C8 MindIE Coordinator (Section 5.2) | `http://<LOCAL_SERVICE_IP>:8110` | `Qwen4-35B-A3B-W4A8C8-PLE-MXFP8` |
| 950DT products W4A8C8 pooling MindIE Coordinator (Section 5.3) | `http://<LOCAL_SERVICE_IP>:8110` | `Qwen4-35B-A3B-W4A8C8-PLE-MXFP8` |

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
    --model Eco-Tech/Qwen4-35B-A3B-w4a8c8 \
    --served-model-name Qwen4-35B-A3B \
    --dataset-name random \
    --random-input-len 1024 \
    --random-output-len 128 \
    --num-prompts 100 \
    --max-concurrency 8 \
    --ignore-eos
```

Confirm that all requests succeed, then record throughput, TTFT, and TPOT from the benchmark summary. Note that `--dataset-name random` (`1024` input / `128` output, `100` requests, concurrency `8`) only measures uncached baseline throughput; to evaluate two-tier KV cache pool hit rates (or third-tier SSD eviction/readback when `storage.enabled = true`) for [Section 5.3](#53-pd-separation-with-kv-cache-pool), run a shared-prefix workload (for example long shared prefixes with distinct suffixes) and record the Prefill external hit and Memcache restore counters described in Section 5.3. Refer to [vLLM benchmark](https://docs.vllm.ai/en/latest/benchmarking/) for more details.

## 9 Performance Tuning

### 9.1 Recommended Configurations

Use the configuration for your hardware. The table summarizes the deployment configurations in [Section 5](#5-online-service-deployment); tune context length, concurrency, and memory utilization for the target workload.

The W4A8C8 PD and pooling examples set `--max-model-len` to 135168 on A3 series and 143360 on 950DT products as service workload budgets.

| Hardware | Deployment / role | Devices | TP × PP × DP | Max model length | Max sequences | Batch tokens |
| --- | --- | --- | --- | --- | --- | --- |
| A2 series | Colocated (W4A8-MTP) | 0–1 | 2 × 1 × 1 | 1048576 | 32 | 4096 |
| A3 series | Colocated (W4A8C8) | 0–1 | 2 × 1 × 1 | 1048576 | 8 | 4096 |
| 950DT products | Colocated (W4A8C8-MXFP) | 2 | 1 × 1 × 1 | 131072 | 8 | 8192 |
| A2 series | Prefill (W4A8-MTP basic PD & pooling) | 0–1 | 1 × 2 × 1 | 135168 | 64 | 8192 |
| A2 series | Decode (W4A8-MTP basic PD & pooling) | 2–3 | 1 × 1 × 2 | 135168 | 32 | 8192 |
| A3 series | Prefill (W4A8C8 basic PD & pooling) | 0–1 | 1 × 2 × 1 | 135168 | 64 | 4096 |
| A3 series | Decode (W4A8C8 basic PD & pooling) | 2–3 | 1 × 1 × 2 | 135168 | 64 | 4096 |
| 950DT products | Prefill (W4A8C8-MXFP basic PD & pooling) | 2 | 1 × 1 × 1 | 143360 | 128 | 8192 |
| 950DT products | Decode (W4A8C8-MXFP basic PD & pooling) | 3 | 1 × 1 × 1 | 143360 | 128 | 8192 |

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

### Container Start Fails with a glibc Version Error {: #docker-runtime-glibc-faq }

{% include "getting_started/installation/ascend_docker_runtime_glibc_faq.inc.md" %}

### Minimal LoRA Hot-Update Smoke (Language-Model-Only) {: #qwen4-minimal-lora-smoke }

This records only a minimal smoke on the dedicated A2 image (`quay.io/ascend/vllm-ascend:qwen4-35b-a3b`, Atlas A2 910B3, 2 NPUs). It does not mean full Qwen4 LoRA support is ready; see the LoRA RFC #24816 for the remaining blockers (HyperConnection / TextGatedResidual, MTP, EP + LoRA, ACLGraph FULL).

1. Train a short PEFT LoRA adapter (rank 8, `lora_alpha` 16) with `target_modules = [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]`. The smoke finished with loss 5.76762 and 320 LoRA parameter tensors.
2. Serve the base checkpoint with the adapter registered:

```bash
vllm serve <Qwen4-35B-A3B> \
  --served-model-name qwen4-35b-a3b \
  --tensor-parallel-size 2 --dtype bfloat16 \
  --max-model-len 4096 --language-model-only --trust-remote-code \
  --enable-lora --max-loras 1 --max-lora-rank 8 \
  --lora-modules qwen4-smoke-lora=<adapter_dir>
```

3. Check `/v1/models`: it lists both `qwen4-35b-a3b` and `qwen4-smoke-lora`. A completion request with `"model": "qwen4-smoke-lora"` returned normally (`finish_reason=stop`).

**Coverage caveat:** Qwen4-35B-A3B interleaves Gated DeltaNet (GDN) layers (`layers.i.linear_attn`) with full-attention layers (`layers.i.self_attn`); in this checkpoint 30 of 40 decoder layers are GDN. The common `target_modules` suffixes above only match `self_attn.{q,k,v,o}_proj` and `mlp.shared_expert.{gate,up,down}_proj`. In the smoke, 0 of the 240 `linear_attn` modules received a LoRA tensor, because the GDN projections are named `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` and `out_proj`. If you intend to adapt the GDN layers, inspect `named_modules()` and add those names explicitly. A GDN-inclusive adapter has not been validated on Ascend here, and narrow GDN projections can hit LoRA kernel alignment limits (see #24816).

The two configurations can be read as tiers:

| Tier | `target_modules` | What it adapts |
| --- | --- | --- |
| 1 (low memory) | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | full-attention and shared-expert projections only; this is the smoke above (320 tensors, 0 of 240 `linear_attn`) |
| 2 (GDN included) | tier 1 plus `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj` | also the GDN / linear-attention projections; not validated on Ascend here |
