# Kimi K3.1 Pro

## 1 Introduction {: #1-introduction}

!!! note

    The PD separation deployment (including the Proxy) in this document is provided only as an example/reference design to demonstrate the basic process of deploying Prefill and Decode separately. It is not recommended for use in production environments.

    **For the production environment on the customer side, [MindIE Motor](https://www.hiascend.com/document/detail/en/mindie/latest/quickstart/docs/en/user_guide/quick_start.md) + vLLM-Ascend is recommended.**

This guide covers feature configuration, environment preparation, multi-node Prefill/Decode (PD) separation, functional verification, and accuracy and performance evaluation for Kimi K3.1 Pro. Deployment scenarios include basic PD separation, 1M long-context PD separation, pooled PD separation, and high-throughput PD separation on both platforms.

This guide covers the validated Atlas 800I A3 and 950DT Products platforms. A2 and 950PR Products are not currently supported.

Kimi K3.1 Pro is a multimodal Mixture-of-Experts (MoE) model developed by Moonshot AI as an evolution of Kimi K3. It retains the hybrid attention and Latent MoE architecture and introduces DSA sparse attention. The model supports visual understanding and a one-million-token context, combining language understanding, reasoning, and tool calling for coding, long-document processing, and multi-step agent tasks.

Basic PD deployments use four Prefill (P) nodes and four Decode (D) nodes (4P+4D) on both platforms. 1M long-context and pooled PD deployments use 4P+8D on Atlas 800I A3 and 4P+4D on 950DT Products. [Section 5.4](#54-high-throughput-decode) covers high-throughput PD with 8P+8D on Atlas 800I A3 and 4P+8D on 950DT Products.

Kimi K3.1 Pro is supported in **vLLM-Ascend v0.30.0 and later**. In **vLLM-Ascend v0.34.0**, Kimi K3.1 Pro supports PD separation and W4A8C8 quantization on both Atlas 800I A3 and 950DT Products. This guide follows the deployment configurations on the vLLM-Ascend `releases/v0.34.0` branch for both Atlas 800I A3 and 950DT Products, using **vLLM v0.34.0** as a reference. See [Section 4.1](#41-docker-image-installation) for the platform-specific images. Supported scenarios, performance, and configuration interfaces may evolve in later releases.

## 2 Supported Features {: #2-supported-features}

Refer to [supported features](../../user_guide/support_matrix/supported_models.md#multimodal-language-models) for the model's supported feature matrix.

Refer to the [feature guide](../../user_guide/feature_guide/index.md) for feature configuration.

## 3 Prerequisites {: #3-prerequisites}

### 3.1 Model Weights {: #31-model-weights}

| Weight Version | Hardware Requirements | Download Links | Notes |
|---|---|---|---|
| Kimi K3.1 Pro target model (A3)<br>`Kimi-K3.1-Pro-w4a8` | Basic PD separation:<br>1 Prefill instance (4 nodes) + 1 Decode instance (4 nodes), 8 Atlas 800I A3 servers total.<br>[1M long-context PD](#52-long-context) and [pooled PD](#53-pooled-pd):<br>1 Prefill instance (4 nodes) + 1 Decode instance (8 nodes), 12 Atlas 800I A3 servers total.<br>High-throughput PD ([Section 5.4](#54-high-throughput-decode)):<br>2 Prefill instances (4 nodes each) + 1 shared Decode instance (8 nodes), 16 Atlas 800I A3 servers total.<br>Each node has 16 devices, 64 GB per device (64 GB × 16). | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Kimi-K3.1-Pro-w4a8) | Use the W4A8 quantized checkpoint for A3 with `--quantization ascend`. See [Section 5](#5-online-service-deployment) for the topology and loading options. |
| Kimi K3.1 Pro target model (950DT Products)<br>`Kimi-K3.1-Pro-w4a8-mxfp` | Basic, 1M, and pooled PD separation:<br>1 Prefill instance (4 nodes) + 1 Decode instance (4 nodes), 8 950DT servers total.<br>High-throughput PD ([Section 5.4](#54-high-throughput-decode)):<br>1 Prefill instance (4 nodes) + 1 Decode instance (8 nodes), 12 950DT servers total.<br>Each node has 8 NPUs with 96 GB per device (96 GB × 8). | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp) | Use the W4A8_MXFP quantized checkpoint for 950DT Products with `--quantization ascend`. See the [950DT server specifications](https://www.hiascend.com/hardware/ai-server) and the host RAM/storage planning guidance below. |
| Kimi K3.1 Pro DSpark draft (A3 and 950DT Products)<br>`Kimi-K3.1-Pro-DSpark-preview` | Atlas 800I A3 and 950DT Products | [Hugging Face](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark-preview) | The same draft checkpoint supports both A3 and 950DT Products. Download it in addition to the platform-specific target model. |
| Kimi K3.1 Pro DSpark sliding-window draft (A3 and 950DT Products)<br>`Kimi-K3.1-Pro-DSpark` | Atlas 800I A3 and 950DT Products | [ModelScope](https://www.modelscope.cn/models/Inferact/Kimi-K3.1-Pro-DSpark) | The same draft checkpoint supports both A3 and 950DT Products. Download it in addition to the platform-specific target model. |

The target checkpoint directory must contain the model configuration, tokenizer, image processor, and model weight files required by the Kimi K3.1 Pro release. DSpark is a speculative decoding method: a draft model proposes candidate tokens, which the target model then verifies. For DSpark in PD separation or pooled PD deployment, prepare a draft checkpoint compatible with the platform and target model and specify its local directory.

For each role, `draft_tensor_parallel_size` must match the target model's `--tensor-parallel-size`; Prefill and Decode may use different TP sizes.

**Target model paths:** Download the complete target checkpoint for your platform from the table above. A3 commands use `/root/.cache/Kimi-K3.1-Pro-w4a8` as an example; update the `vllm serve` path in each A3 template if you choose another directory. In the 950DT Products templates, `<YOUR_MODEL_PATH>` denotes the absolute local directory containing the downloaded W4A8_MXFP target checkpoint. Replace it in each template's `MODEL_PATH` assignment, for example `MODEL_PATH="/root/.cache/Kimi-K3.1-Pro-w4a8-mxfp"`. The command `vllm serve "$MODEL_PATH"` reads that variable.

**Draft model paths:** `<YOUR_DRAFT_MODEL_PATH>` denotes the absolute local directory of the DSpark draft checkpoint listed above, which is shared by A3 and 950DT Products. Set `DRAFT_MODEL_PATH` to that directory in the 950DT Products templates, or replace the placeholder in the A3 speculative configuration. Use the same target and draft paths on every node and mount the weight directories inside every container. Weight directory names are independent of the API service name; keep `kimi-k3.1-pro` for both the served model name and the request `model` field.

**Host RAM and storage planning**

The following recommendations are capacity-planning allowances. Size each host for its role, checkpoint revision, and concurrency, then confirm peak memory use during model loading and serving.

| Resource | Planning recommendation |
|---|---|
| Host RAM | Budget for checkpoint loading, all local workers, the OS, and any CPU KV or Memcache allocations. For [1M](#52-long-context) and [pooled PD](#53-pooled-pd) on A3, as well as [high-throughput PD](#54-high-throughput-decode), reserve [4 GiB per Decode rank](../../user_guide/feature_guide/preempt_offload_connector.md#configuration-parameters) for CPU KV offload (`cpu_bytes_to_use_per_rank=4294967296`). Each Decode host needs `16 × 4 GiB = 64 GiB` on A3 or `8 × 4 GiB = 32 GiB` on 950DT Products for this cache alone. Check available RAM and actual cache allocations in the startup logs. |
| Model storage | As a planning recommendation, reserve available space of at least `2 × (target checkpoint size + draft checkpoint size)` on the filesystem holding a complete checkpoint copy, allowing for a download/cache copy and a serving copy. Budget container images, logs, and any pool/offload files separately. A shared checkpoint filesystem is counted once for capacity, but must be accessible from every model host. |

After downloading the complete checkpoints, check their sizes, the backing filesystems, and available host RAM on every model host:

```bash
MODEL_PATH="<YOUR_MODEL_PATH>"
DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"
du -shL "$MODEL_PATH" "$DRAFT_MODEL_PATH"
df -h "$MODEL_PATH" "$DRAFT_MODEL_PATH"
free -h
```

### 3.2 Verify Multi-node Communication {: #32-verify-multi-node-communication}

Before multi-node deployment, follow the [multi-node communication verification guide](../../getting_started/installation.md#installation-multi-node) to check communication within and between nodes.

## 4 Installation {: #4-installation}

### 4.1 Docker Image Installation {: #41-docker-image-installation}

{% include "getting_started/installation/ascend_docker_runtime.inc.md" %}

{% include "getting_started/installation/ascend_docker_runtime_glibc_warning.inc.md" %}

Select an image for the deployment platform and host operating system, and start a container on every node. Refer to the [installation guide](../../getting_started/installation.md) for additional container options.

=== "A3 series"

    Kimi K3.1 Pro is validated on Atlas 800I A3 (64 GB × 16).

    For A3 Decode in [Section 5.2](#52-long-context), [Section 5.3](#53-pooled-pd), and [Section 5.4](#54-high-throughput-decode), check the [Docker shared memory requirements](../../user_guide/feature_guide/preempt_offload_connector.md#docker-shared-memory) for `PreemptOffloadConnector` before starting the container. Increase `--shm-size` if the `1g` shown below is insufficient for your deployment. Too little shared memory can prevent the service from starting.

    Select the complete command for the host operating system and run it on every node. If the model directory is outside `/root/.cache/`, update the mount path accordingly.

    === "Ubuntu"

        ```bash
        export IMAGE="quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a3"
        docker run --rm \
            -e ASCEND_VISIBLE_DEVICES=0-15 \
            --name kimi-k31 \
            --shm-size=1g \
            --net=host \
            -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
            -v /root/.cache:/root/.cache \
            -it "$IMAGE" bash
        ```

    === "openEuler"

        ```bash
        export IMAGE="quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a3-openeuler"
        docker run --rm \
            -e ASCEND_VISIBLE_DEVICES=0-15 \
            --name kimi-k31 \
            --shm-size=1g \
            --net=host \
            -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
            -v /root/.cache:/root/.cache \
            -it "$IMAGE" bash
        ```

=== "950DT Products"

    Select the complete command for the host operating system and run it on every node. If the model directory is outside `/root/.cache/`, update the mount path accordingly.

    === "Ubuntu"

        ```bash
        export IMAGE="quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a5"
        docker run --rm \
            -e ASCEND_VISIBLE_DEVICES=0-7 \
            --name kimi-k31 \
            --shm-size=1g \
            --net=host \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
            -v /root/.cache:/root/.cache \
            -it "$IMAGE" bash
        ```

    === "openEuler"

        ```bash
        export IMAGE="quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a5-openeuler"
        docker run --rm \
            -e ASCEND_VISIBLE_DEVICES=0-7 \
            --name kimi-k31 \
            --shm-size=1g \
            --net=host \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
            -v /root/.cache:/root/.cache \
            -it "$IMAGE" bash
        ```

After starting the container, run `docker ps` in another terminal and confirm that the container specified by `--name` is listed with status `Up`. The commands above use `--rm`, which removes the container when it exits; if startup fails, inspect the output in the launch terminal first. To retain the exit status and logs, rerun without `--rm`, then inspect the container with `docker ps -a` and `docker logs <CONTAINER_NAME>`.

The containers above use host networking and writable host mounts, and are intended for a controlled deployment environment. Services listen on `0.0.0.0`, and the examples do not configure access authentication; restrict network access to Proxy, engine, and cache service ports. Save scripts, configuration, and logs that must persist in explicitly mounted directories. `--rm` removes files in the container writable layer but does not delete host files in bind-mounted directories.

### 4.2 Source Code Installation {: #42-source-code-installation}

If you do not use the Docker images above, you can build from source. Follow the [installation guide](../../getting_started/installation.md) to install vLLM-Ascend and prepare the same runtime environment on every deployment node.

Kimi K3.1 Pro model configuration, multimodal processing, reasoning parsing, and tool-call parsing are registered by vLLM-Ascend. For both Atlas 800I A3 and 950DT Products, use **vLLM v0.34.0** and the **vLLM-Ascend `releases/v0.34.0` branch** as the source installation reference. Keep the same runtime versions on every node.

## 5 Online Service Deployment {: #5-online-service-deployment}

Use 4P+4D for [basic PD](#51-pd-deployment). For [1M long-context PD](#52-long-context) and [pooled PD](#53-pooled-pd), use 4P+8D on A3 and 4P+4D on 950DT Products. For [high-throughput PD](#54-high-throughput-decode), use the complete scripts for your platform in Section 5.4. Enable `VLLM_USE_V2_MODEL_RUNNER=1` on every node, use `kimi-k3.1-pro` as the served model name, and fill in model paths as described in [Section 3.1](#31-model-weights).

If startup or a request fails, inspect the relevant engine and Proxy logs, then consult the [public FAQ](../../faqs.md) for environment, installation, and common parameter issues.

MegaMoE refers to the fused MoE computation path controlled by `enable_fused_mc2`. Use the setting specified in each deployment template.

### 5.1 Basic Multi-node PD Separation Deployment {: #51-pd-deployment}

In both platform examples, one Prefill instance spans nodes P0–P3 and one Decode instance spans nodes D0–D3, for a total of eight model nodes. The four Decode nodes run data-parallel ranks 0–3 of the same Decode instance. The examples use a 1:1 ratio. Choose the number of Prefill and Decode instances independently to match your workload.

#### 5.1.1 Create the Engine Templates {: #511-create-the-engine-templates}

=== "A3 series"

    On A3, the Prefill instance uses **DP1 / PP4 / PCP16 / TP1 / DCP16**, with layer partition `24,24,24,21`, and the Decode instance uses **DP4 / DCP16 / TP16**. Only P0 exposes the Prefill API; each of the four Decode nodes exposes its own API.

    Both roles use Model Runner V2, ReplaySSM, and MooncakeConnectorV2 through MultiConnector, with a maximum model length of `204800`. Prefill uses eager execution and a GPU memory utilization setting of `0.90`, and enables PCP16, DCP16, and MegaMoE. The Prefill template sets `enable_flashcomm1` and `enable_shared_expert_dp` to `true`. Both optimizations remain inactive with TP1 and PP4. Decode uses `FULL_DECODE_ONLY` and a GPU memory utilization setting of `0.90`, with shared-expert multistream overlap, scheduler recomputation, and MLAPO enabled.

    Leave `HCCL_OP_EXPANSION_MODE` unset on Prefill and set it to `AIV` on Decode. Use `HCCL_BUFFSIZE=2048` on Prefill and `HCCL_BUFFSIZE=1024` on Decode. The main attention cache and indexer K cache use INT8, with a block size and interleave size of `768` on both roles. The Prefill topology in the connector configuration on both roles is TP1 / PCP16 / PP4 / DCP16.

    DSpark is optional and enabled in the templates. To run without DSpark, remove `--speculative-config` and `--use-replayssm` from both roles. Draft TP is 1 on Prefill and 16 on Decode and must match the target TP on each role; both roles use three speculative tokens. Refer to the [Mooncake PD disaggregation guide](../../tutorials/features/pd_disaggregation_mooncake_multi_node.md) for the general service workflow.

    MooncakeConnectorV2 exchanges actual layer metadata through its handshake and does not read `pp_layer_partition` from `kv_connector_extra_config`. Keep `VLLM_PP_LAYER_PARTITION=24,24,24,21` on every Prefill node for model layer partitioning; leave the environment variable unset on Decode. Use the same partition in the connector's `prefill` configuration on both roles. This applies to the basic, 1M, and pooled templates.



    To enable DSpark, replace `<YOUR_DRAFT_MODEL_PATH>` with the local directory of a draft model compatible with the A3 target model. Use the same draft checkpoint on both roles and the same directory path on every node.

    === "Prefill"

        Save the Prefill template below as `run_dp_template.sh`. Fill in the local IP, NIC, model paths, KV/HCCL ports, and the top-level `API_PORT`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT` variables, then start it directly with Bash. The script automatically sets `--headless` on P1–P3.

        ```bash
        #!/usr/bin/env bash
        set -euo pipefail

        API_PORT="<PREFILL_API_PORT>"
        NODE_RANK="<PREFILL_NODE_RANK>"
        MASTER_ADDR="<PREFILL_MASTER_IP>"
        MASTER_PORT="<PREFILL_MASTER_PORT>"
        PREFILL_DP_RPC_PORT='<PREFILL_DP_RPC_PORT>'
        headless_args=()
        if (( NODE_RANK > 0 )); then
            headless_args=(--headless)
        fi

        KV_PORT='<PREFILL_KV_PORT>'
        nic_name='<PREFILL_NIC_NAME>'
        local_ip='<PREFILL_LOCAL_IP>'

        unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY
        unset LD_PRELOAD HCCL_OP_EXPANSION_MODE VLLM_PP_LAYER_PARTITION

        export HCCL_IF_IP="$local_ip"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export HCCL_BUFFSIZE=2048
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_IF_BASE_PORT='<PREFILL_HCCL_BASE_PORT>'
        export HCCL_HOST_SOCKET_PORT_RANGE='<PREFILL_HCCL_PORT_RANGE>'
        export HCCL_NPU_SOCKET_PORT_RANGE=auto
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export PYTHONHASHSEED=0
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export VLLM_SSM_CONV_STATE_LAYOUT=SD
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export VLLM_HOST_IP="$local_ip"
        export VLLM_PP_LAYER_PARTITION="24,24,24,21"
        export FLA_STABLE_DEBUG_DESC=0
        export VLLM_KV_CACHE_LAYOUT=BLHNC

        vllm serve '/root/.cache/Kimi-K3.1-Pro-w4a8' \
            --host 0.0.0.0 \
            --port "$API_PORT" \
            --quantization ascend \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --data-parallel-size "1" \
            --pipeline-parallel-size 4 \
            --prefill-context-parallel-size 16 \
            --decode-context-parallel-size 16 \
            --nnodes 4 \
            --node-rank "$NODE_RANK" \
            "${headless_args[@]}" \
            --distributed-executor-backend mp \
            --data-parallel-backend mp \
            --data-parallel-size-local 1 \
            --data-parallel-address "$MASTER_ADDR" \
            --data-parallel-rpc-port "$PREFILL_DP_RPC_PORT" \
            --master-addr "$MASTER_ADDR" \
            --master-port "$MASTER_PORT" \
            --tensor-parallel-size 1 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name kimi-k3.1-pro \
            --max-model-len 204800 \
            --max-num-batched-tokens 8192 \
            --max-num-seqs 32 \
            --enforce-eager \
            --trust-remote-code \
            --gpu-memory-utilization 0.90 \
            --block-size 768 \
            --cp-kv-cache-interleave-size 768 \
            --num-gpu-blocks-override 246 \
            --kv-cache-dtype int8 \
            --attention_config.indexer_kv_dtype int8 \
            --speculative-config '{"method":"dspark","model":"<YOUR_DRAFT_MODEL_PATH>","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","enforce_eager":true}' \
            --mm-encoder-tp-mode data \
            --mm-processor-cache-gb 1 \
            --skip-mm-profiling \
            --enable-prefix-caching \
            --use-replayssm \
            --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
            --limit-mm-per-prompt '{"vision_chunk":2}' \
            --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "kv_role": "kv_producer",
              "kv_connector_extra_config": {
                "connectors": [
                  {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_producer",
                    "kv_port": "'"$KV_PORT"'",
                    "kv_connector_extra_config": {
                      "prefill": {
                        "dp_size": 1,
                        "tp_size": 1,
                        "pp_size": 4,
                        "pcp_size": 16,
                        "dcp_size": 16,
                        "pp_layer_partition": "24,24,24,21"
                      },
                      "decode": {
                        "dp_size": 4,
                        "tp_size": 16,
                        "pp_size": 1,
                        "pcp_size": 1,
                        "dcp_size": 16
                      }
                    }
                  }
                ]
              }
            }'
        ```

        **DSpark options**

        The `vllm serve` command above includes the following DSpark option. Use the same draft checkpoint and three speculative tokens on both roles.

        ```bash
        --speculative-config '{"method":"dspark","model":"<YOUR_DRAFT_MODEL_PATH>","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","enforce_eager":true}'
        ```

    === "Decode"

        Save the Decode template below as `run_dp_template.sh` on each Decode node. Fill in the local IP, network interface, and model path. Fill in the KV port for your environment, avoiding port conflicts.

        ```bash
        #!/usr/bin/env bash
        set -euo pipefail

        # Start one Decode DP rank. The script requires $1-$7 and provides no defaults.
        # $1  Comma-separated local NPU IDs (0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 here).
        # $2  API port for this rank (1-65535, launcher default 9000).
        # $3  Global Decode DP size (positive integer, 4 here).
        # $4  Global DP rank (0 to DP size minus 1, launcher starts at 0 by default).
        # $5  Decode master IP (use D0's IP on every rank).
        # $6  DP RPC port on D0 (1-65535, same on all ranks, launcher default 12345).
        # $7  TP size (number of visible NPUs, 16 here, launcher default 1).
        # Use distinct, free ports for the API, DP RPC and KV transfer on the same host.

        # launch_online_dp.py also passes $8 (PCP) and $9 (PP), both fixed at 1 here.
        if (( $# != 7 && $# != 9 )); then
            echo "Usage: bash $0 <npu_ids> <api_port> <dp_size> <dp_rank> <master_ip> <dp_rpc_port> <tp_size> [1 1]" >&2
            exit 2
        fi
        if (( $# == 9 )) && [[ $8 != 1 || $9 != 1 ]]; then
            echo "This Decode template requires --pcp-size 1 and --pp-size 1." >&2
            exit 2
        fi

        KV_PORT='<DECODE_KV_PORT>'
        nic_name='<DECODE_NIC_NAME>'
        local_ip='<DECODE_LOCAL_IP>'

        unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY
        unset LD_PRELOAD VLLM_PP_LAYER_PARTITION

        export HCCL_IF_IP="$local_ip"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export HCCL_OP_EXPANSION_MODE=AIV
        export HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=1200
        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
        export PYTHONHASHSEED=0
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export VLLM_SSM_CONV_STATE_LAYOUT=SD
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export VLLM_HOST_IP="$local_ip"
        export FLA_STABLE_DEBUG_DESC=0
        export VLLM_KV_CACHE_LAYOUT=BLHNC

        vllm serve '/root/.cache/Kimi-K3.1-Pro-w4a8' \
            --host 0.0.0.0 \
            --port "$2" \
            --quantization ascend \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --data-parallel-size "$3" \
            --data-parallel-size-local 1 \
            --data-parallel-rank "$4" \
            --data-parallel-address "$5" \
            --data-parallel-rpc-port "$6" \
            --distributed-executor-backend mp \
            --tensor-parallel-size "$7" \
            --pipeline-parallel-size 1 \
            --prefill-context-parallel-size 1 \
            --decode-context-parallel-size 16 \
            --cp-kv-cache-interleave-size 768 \
            --block-size 768 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name kimi-k3.1-pro \
            --max-model-len 204800 \
            --max-num-batched-tokens 8192 \
            --max-num-seqs 32 \
            --trust-remote-code \
            --gpu-memory-utilization 0.90 \
            --kv-cache-dtype int8 \
            --attention_config.indexer_kv_dtype int8 \
            --speculative-config '{"method":"dspark","model":"<YOUR_DRAFT_MODEL_PATH>","num_speculative_tokens":3,"draft_tensor_parallel_size":16,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","enforce_eager":false}' \
            --mm-encoder-tp-mode data \
            --mm-processor-cache-gb 1 \
            --skip-mm-profiling \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --no-enable-prefix-caching \
            --use-replayssm \
            --additional-config '{"multistream_overlap_shared_expert":true,"enable_mlapo":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
            --limit-mm-per-prompt '{"vision_chunk":2}' \
            --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "kv_role": "kv_consumer",
              "kv_connector_extra_config": {
                "connectors": [
                  {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_consumer",
                    "kv_port": "'"$KV_PORT"'",
                    "kv_connector_extra_config": {
                      "transfer_max_workers": 4,
                      "prefill": {
                        "dp_size": 1,
                        "tp_size": 1,
                        "pp_size": 4,
                        "pcp_size": 16,
                        "dcp_size": 16,
                        "pp_layer_partition": "24,24,24,21"
                      },
                      "decode": {
                        "dp_size": 4,
                        "tp_size": 16,
                        "pp_size": 1,
                        "pcp_size": 1,
                        "dcp_size": 16
                      }
                    }
                  }
                ]
              }
            }'
        ```

        **DSpark options**

        The `vllm serve` command above includes the following DSpark option. Use the same draft checkpoint and three speculative tokens on both roles.

        ```bash
        --speculative-config '{"method":"dspark","model":"<YOUR_DRAFT_MODEL_PATH>","num_speculative_tokens":3,"draft_tensor_parallel_size":16,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","enforce_eager":false}'
        ```

=== "950DT Products"

    On 950DT Products, the Prefill instance uses DP1 / PP4 / PCP8 / DCP8 / TP1 with layer partition `24,24,24,21`. The Decode instance uses DP4 / TP8 / DCP8. Only P0 exposes a Prefill API; P1–P3 use `--headless`, and all four Decode nodes expose APIs.

    The basic configuration uses `--max-model-len 140000` on both roles. For 1M context, use the templates in [Section 5.2](#52-long-context). The target model uses W4A8_MXFP weights with `--quantization ascend`; the main attention and indexer K caches use FP8. Both roles enable ReplaySSM (`--use-replayssm`), Model Runner V2, and CCU communication (`HCCL_OP_EXPANSION_MODE=CCU_SCHED`), with `HCCL_BUFFSIZE` set to `2000/800` on Prefill/Decode and `HCCL_EXEC_TIMEOUT=2040`.

    Prefill uses eager execution, memory utilization `0.85`, a batched-token limit of `16384`, and a sequence limit of `64`, with `enable_shared_expert_dp=true` and `enable_fused_mc2=2` (MegaMoE). Prefill also sets DCP8 and `VLLM_SSM_CONV_STATE_LAYOUT=SD`. Decode uses `FULL_DECODE_ONLY`, memory utilization `0.92`, a batched-token limit of `768`, and a sequence limit of `64`, with MLAPO, shared-expert multistream overlap, and scheduler recomputation enabled. Both roles use the `BLHNC` KV cache layout and a block size of `1536`. Set `--cp-kv-cache-interleave-size` to `128` on Prefill and `512` on Decode.

    The current TP1 configuration does not meet the TP > 1 requirement for shared-expert DP, so `enable_shared_expert_dp=true` does not imply that this path is active; check startup logs for the matching version. All 950DT Products templates configure MLAPO through `--additional-config`: `enable_mlapo=false` on Prefill and `enable_mlapo=true` on Decode.

    The 950DT Products basic and 1M templates enable DSpark with the same draft checkpoint on both roles, draft TP `1/8` on Prefill/Decode matching the target TP on each role, three speculative tokens, draft `enforce_eager=false`, and `kv_cache_dtype=auto`. The Prefill target model retains `--enforce-eager`. Replace `<YOUR_DRAFT_MODEL_PATH>` with the local directory of a draft checkpoint compatible with the target model on this platform.

    The templates configure `--tokenizer-mode kimi_k3`, `--reasoning-parser kimi_k3`, `--tool-call-parser kimi_k3`, and `--enable-auto-tool-choice` together for reasoning parsing and tool calling. See [Section 10](#10-faq).

    Fill in a unique `<PREFILL_ENGINE_ID>` or `<DECODE_ENGINE_ID>` for each engine. Use distinct node ranks for P0–P3; the template automatically adds `--headless` on P1–P3.

    Set `MODEL_PATH` to the local directory of the target checkpoint and `DRAFT_MODEL_PATH` to the compatible DSpark draft directory. Use the same paths on every node.

    === "Prefill"

        Save the Prefill template below as `run_dp_template.sh`. Fill in the local IP, NIC, model paths, KV/HCCL ports, and the top-level `API_PORT`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT` variables, then start it directly with Bash. The script automatically sets `--headless` on P1–P3.

        ```bash
        #!/usr/bin/env bash
        set -e

        API_PORT="<PREFILL_API_PORT>"
        NODE_RANK="<PREFILL_NODE_RANK>"
        MASTER_ADDR="<PREFILL_MASTER_IP>"
        MASTER_PORT="<PREFILL_MASTER_PORT>"

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY

        nic_name="<PREFILL_NIC_NAME>"
        local_ip="<PREFILL_LOCAL_IP>"
        KV_PORT="<PREFILL_KV_PORT>"
        ENGINE_ID="<PREFILL_ENGINE_ID>"
        # Absolute local directory of the target checkpoint; see Section 3.1.
        MODEL_PATH="<YOUR_MODEL_PATH>"
        DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"

        headless_args=()
        if (( NODE_RANK > 0 )); then
            headless_args=(--headless)
        fi

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=2040
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_BUFFSIZE=2000
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1
        export VLLM_KV_CACHE_LAYOUT=BLHNC

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
          "$DRAFT_MODEL_PATH"
        )"

        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0
        export VLLM_PP_LAYER_PARTITION=24,24,24,21
        export VLLM_SSM_CONV_STATE_LAYOUT=SD

        vllm serve "$MODEL_PATH" \
            --use-replayssm \
            --host 0.0.0.0 \
            --port "$API_PORT" \
            --data-parallel-size "1" \
            --tensor-parallel-size "1" \
            --prefill-context-parallel-size 8 \
            --decode-context-parallel-size 8 \
            --nnodes 4 \
            --node-rank "$NODE_RANK" \
            --master-addr "$MASTER_ADDR" \
            --master-port "$MASTER_PORT" \
            --pipeline-parallel-size 4 \
            "${headless_args[@]}" \
            --block-size 1536 \
            --cp-kv-cache-interleave-size 128 \
            --served-model-name kimi-k3.1-pro \
            --allowed-local-media-path / \
            --trust-remote-code \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --enable-expert-parallel \
            --max-num-seqs 64 \
            --max-model-len 140000 \
            --max-num-batched-tokens 16384 \
            --gpu-memory-utilization 0.85 \
            --enable-prefix-caching \
            --kv-cache-dtype fp8 \
            --quantization ascend \
            --attention_config.indexer_kv_dtype fp8 \
            --tokenizer-mode kimi_k3 \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --mm-processor-cache-gb 0 \
            --mm-encoder-tp-mode data \
            --enforce-eager \
            --additional-config '{"enable_mlapo":false,"enable_flashcomm1":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_force_eplb":false}' \
            --profiler-config '{"profiler":"torch","torch_profiler_dir":"<PROFILER_OUTPUT_DIR>","torch_profiler_with_stack":false}' \
            --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_producer",
                "kv_port": "'"$KV_PORT"'",
                "engine_id": "'"$ENGINE_ID"'",
                "kv_connector_extra_config": {
                    "prefill": {
                        "pp_layer_partition": "24,24,24,21",
                        "pp_size": 4,
                        "pcp_size": 8,
                        "dcp_size": 8,
                        "dp_size": 1,
                        "tp_size": 1
                    },
                    "decode": {
                        "dp_size": 4,
                        "pp_size": 1,
                        "pcp_size": 1,
                        "dcp_size": 8,
                        "tp_size": 8
                    }
                }
            }' \
            --speculative-config "$SPECULATIVE_CONFIG"
        ```

    === "Decode"

        Save the Decode template below as `run_dp_template.sh` on the corresponding nodes. Fill in the local IP, network interface, KV port, and target and draft model paths, and replace `<PROFILER_OUTPUT_DIR>` with a writable profiling output directory.

        ```bash
        #!/usr/bin/env bash
        set -e

        # Start one Decode DP rank. The script requires $1-$7 and provides no defaults.
        # $1  Comma-separated local NPU IDs (0,1,2,3,4,5,6,7 here).
        # $2  API port for this rank (1-65535, launcher default 9000).
        # $3  Global Decode DP size (positive integer, 4 here).
        # $4  Global DP rank (0 to DP size minus 1, launcher starts at 0 by default).
        # $5  Decode master IP (use D0's IP on every rank).
        # $6  DP RPC port on D0 (1-65535, same on all ranks, launcher default 12345).
        # $7  TP size (number of visible NPUs, 8 here, launcher default 1).
        # Use distinct, free ports for the API, DP RPC and KV transfer on the same host.

        # launch_online_dp.py also passes $8 (PCP) and $9 (PP), both fixed at 1 here.
        if (( $# != 7 && $# != 9 )); then
            echo "Usage: bash $0 <npu_ids> <api_port> <dp_size> <dp_rank> <master_ip> <dp_rpc_port> <tp_size> [1 1]" >&2
            exit 2
        fi
        if (( $# == 9 )) && [[ $8 != 1 || $9 != 1 ]]; then
            echo "This Decode template requires --pcp-size 1 and --pp-size 1." >&2
            exit 2
        fi

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY

        nic_name="<DECODE_NIC_NAME>"
        local_ip="<DECODE_LOCAL_IP>"
        KV_PORT="<DECODE_KV_PORT>"
        ENGINE_ID="<DECODE_ENGINE_ID>"
        # Absolute local directory of the target checkpoint; see Section 3.1.
        MODEL_PATH="<YOUR_MODEL_PATH>"
        DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"

        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=2040
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_BUFFSIZE=800
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1
        export VLLM_KV_CACHE_LAYOUT=BLHNC

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":3,"draft_tensor_parallel_size":8,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
          "$DRAFT_MODEL_PATH"
        )"

        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0

        vllm serve "$MODEL_PATH" \
            --use-replayssm \
            --host 0.0.0.0 \
            --port "$2" \
            --data-parallel-size "$3" \
            --data-parallel-rank "$4" \
            --data-parallel-address "$5" \
            --data-parallel-rpc-port "$6" \
            --tensor-parallel-size "$7" \
            --decode-context-parallel-size 8 \
            --prefill-context-parallel-size 1 \
            --pipeline-parallel-size 1 \
            --block-size 1536 \
            --cp-kv-cache-interleave-size 512 \
            --served-model-name kimi-k3.1-pro \
            --allowed-local-media-path / \
            --trust-remote-code \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --enable-expert-parallel \
            --max-num-seqs 64 \
            --max-model-len 140000 \
            --max-num-batched-tokens 768 \
            --gpu-memory-utilization 0.92 \
            --enable-prefix-caching \
            --kv-cache-dtype fp8 \
            --quantization ascend \
            --attention_config.indexer_kv_dtype fp8 \
            --tokenizer-mode kimi_k3 \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --mm-processor-cache-gb 0 \
            --mm-encoder-tp-mode data \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --additional-config '{"enable_mlapo":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
            --profiler-config '{"profiler":"torch","torch_profiler_dir":"<PROFILER_OUTPUT_DIR>","torch_profiler_with_stack":false}' \
            --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_consumer",
                "kv_port": "'"$KV_PORT"'",
                "engine_id": "'"$ENGINE_ID"'",
                "kv_connector_extra_config": {
                    "prefill": {
                        "pp_layer_partition": "24,24,24,21",
                        "pp_size": 4,
                        "pcp_size": 8,
                        "dcp_size": 8,
                        "dp_size": 1,
                        "tp_size": 1
                    },
                    "decode": {
                        "dp_size": 4,
                        "pp_size": 1,
                        "pcp_size": 1,
                        "dcp_size": 8,
                        "tp_size": 8
                    }
                }
            }' \
            --speculative-config "$SPECULATIVE_CONFIG"
        ```

**Key deployment parameters:**

| Parameter | Description and tuning guidance |
|---|---|
| `--tensor-parallel-size` / `--data-parallel-size` / `--pipeline-parallel-size` | Control tensor, data and pipeline parallelism. Update node assignments, launcher arguments and the P/D connector topology together when changing these values. |
| `--prefill-context-parallel-size` / `--decode-context-parallel-size` | Control Prefill and Decode context parallelism. Choose values for the device topology and long-sequence cache requirements, keeping TP, PP and connector settings consistent. |
| `--max-model-len` | Limit the total input and output tokens per request. Check KV cache capacity before increasing this limit and reserve room for generated output. |
| `--max-num-seqs` | Limit the number of sequences processed in a scheduling iteration. Increasing this value can improve concurrent throughput but also increase cache usage and request latency. |
| `--max-num-batched-tokens` | Set the token budget per scheduling iteration. Tune it for input length and concurrency, comparing throughput, time to first token and time per output token. |
| `--gpu-memory-utilization` | Set the fraction of device memory budgeted for the model executor. A larger budget can leave more space for KV cache; retain runtime headroom and check for out-of-memory errors. |
| `--enable-prefix-caching` | Allow KV cache reuse for matching prefixes. Record cold or warm cache state when benchmarking to make results comparable. |
| `--enforce-eager` / `--compilation-config` | Select eager or graph execution. The templates use eager Prefill and `FULL_DECODE_ONLY` Decode; recheck memory usage and performance after changing modes. |
| `--kv-cache-dtype` / `--attention_config.indexer_kv_dtype` | Set the main attention KV cache and indexer K cache types. Keep a platform-supported combination and validate accuracy and cache capacity after changes. |
| `--block-size` / `--cp-kv-cache-interleave-size` | Control KV cache block size and token interleaving granularity for context parallelism. Use the platform template values and check P/D cache layout and connector compatibility before changing them. |
| `--speculative-config` | Configure the DSpark draft model and speculative token count. Draft TP must equal target-model TP for each role; evaluate gains using acceptance rate and end-to-end throughput. |
| `--enable-expert-parallel` / `--additional-config` | Control expert parallelism and platform optimization options. Start from the template for each platform and role, then change and measure one option at a time. |

#### 5.1.2 Start the Engines and Proxy {: #512-start-the-engines-and-proxy}

The Decode launcher is located at [`vllm-ascend/examples/external_online_dp/launch_online_dp.py`](https://github.com/vllm-project/vllm-ascend/blob/main/examples/external_online_dp/launch_online_dp.py) in the vLLM-Ascend repository. Place it in the same directory as the corresponding `run_dp_template.sh` on each Decode node.

=== "A3 series"

    **Start Prefill (P0–P3)**

    Save the matching Prefill template as `run_dp_template.sh` on each P node, fill in its variables, and run it directly without positional arguments. This deployment uses DP=1 and PP=4 on Prefill, with one PP stage per node.

    On A3, Prefill uses TP1, PCP16, and DCP16, with 16 NPU devices per node.

    ```bash
    bash run_dp_template.sh
    ```

    | Prefill script variable | Configuration |
    |---|---|
    | `NODE_RANK` | Set to `0, 1, 2, 3` on P0–P3 respectively; this is the PP node rank. |
    | `MASTER_ADDR` | Use the P0 IP on all four P nodes. |
    | `MASTER_PORT` | Use the same Prefill master port on all four P nodes. |
    | `PREFILL_DP_RPC_PORT` | Use the same DP RPC port on all four P nodes, distinct from `MASTER_PORT`. The reference uses `16341`. |
    | `API_PORT` | P0 API listening port; register the P0 IP and port with the Proxy. P1–P3 use `--headless` and do not expose an API service. |

    The template automatically adds `--headless` on P1–P3. Start P0 before P1–P3, keeping model paths, layer partitioning, and parallelism settings consistent across all four P nodes.

    **Start Decode (D0–D3)**

    Deploy `launch_online_dp.py` on the D nodes and save the matching Decode template as `run_dp_template.sh` in the same directory. Run the following command from that directory on each Decode node to start its local data-parallel rank.

    The Decode templates use the first seven positional arguments passed by the repository launcher. DCP is explicitly set in the Decode template: `16` for A3 and `8` for 950DT Products. Use a launcher that matches the template; leave the launcher's optional PCP and PP settings at their defaults for Decode.

    ```bash
    python launch_online_dp.py \
        --dp-size 4 \
        --tp-size 16 \
        --dp-size-local 1 \
        --dp-rank-start '<DECODE_DP_RANK>' \
        --dp-address '<DECODE_MASTER_IP>' \
        --dp-rpc-port '<DECODE_DP_RPC_PORT>' \
        --vllm-start-port '<DECODE_API_PORT>'
    ```

    Set `<DECODE_DP_RANK>` to `0, 1, 2, 3` on D0–D3 respectively. Use the D0 IP for `<DECODE_MASTER_IP>` and the same `<DECODE_DP_RPC_PORT>` on all four D nodes. Set `<DECODE_API_PORT>` to each node's actual API port. Start D0 before D1–D3.

    The launcher still passes Decode arguments `$1`–`$7`: device list, API port, DP size, DP rank, Decode master IP, DP RPC port, and TP size. Configure master addresses and ports separately for P and D, and register the actual API endpoints with the Proxy.

    **Start the Proxy**

    Once the P0 API and all four Decode APIs are ready, run the following command in the configured environment on the Proxy node:


    ```bash
    python '<VLLM_ASCEND_SOURCE_DIR>/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py' \
        --host 0.0.0.0 \
        --port '<PROXY_PORT>' \
        --workers 1 \
        --prefiller-hosts '<P0_IP>' \
        --prefiller-ports '<P0_API_PORT>' \
        --decoder-hosts '<D0_IP>' '<D1_IP>' '<D2_IP>' '<D3_IP>' \
        --decoder-ports '<D0_API_PORT>' '<D1_API_PORT>' '<D2_API_PORT>' '<D3_API_PORT>'
    ```

    Alternatively, use the MindIE-Motor Coordinator as the inference proxy for PD disaggregation.

    ```bash
    PROXY_PORT="<PROXY_PORT>"
    P0_IP="<P0_IP>"
    P0_API_PORT="<P0_API_PORT>"
    D0_IP="<D0_IP>"
    D0_API_PORT="<D0_API_PORT>"
    D1_IP="<D1_IP>"
    D1_API_PORT="<D1_API_PORT>"
    D2_IP="<D2_IP>"
    D2_API_PORT="<D2_API_PORT>"
    D3_IP="<D3_IP>"
    D3_API_PORT="<D3_API_PORT>"

    python3 -m coord \
        --host 0.0.0.0 \
        --port "${PROXY_PORT}" \
        --prefill "${P0_IP}:${P0_API_PORT}" \
        --decode "${D0_IP}:${D0_API_PORT};${D1_IP}:${D1_API_PORT};${D2_IP}:${D2_API_PORT};${D3_IP}:${D3_API_PORT}"
    ```

    Register only P0 as the Prefill service. Send client inference requests to the Proxy, which forwards them to P0 and the four Decode nodes. The Decode APIs also support health checks and metrics queries.

    **Key PD Settings:**

    | Setting | A3 Prefill | A3 Decode |
    |---|---|---|
    | DP / TP / PP | `1 / 1 / 4` | `4 / 16 / 1` |
    | PCP / DCP | `16 / 16` | `1 / 16` |
    | `VLLM_PP_LAYER_PARTITION` | `24,24,24,21` | Unset |
    | `--block-size` | `768` | `768` |
    | `--cp-kv-cache-interleave-size` | `768` | `768` |
    | `VLLM_KV_CACHE_LAYOUT` | `BLHNC` | `BLHNC` |
    | `--max-num-batched-tokens` | `8192` | `8192` |
    | `--max-num-seqs` | `32` | `32` |
    | `HCCL_BUFFSIZE` | `2048` | `1024` |
    | `HCCL_OP_EXPANSION_MODE` | Unset | `AIV` |
    | `--max-model-len` | `204800` | `204800` |
    | `--gpu-memory-utilization` | `0.90` | `0.90` |
    | Graph mode | Eager | `FULL_DECODE_ONLY` |
    | `--quantization` | `ascend` | `ascend` |
    | `--kv-cache-dtype` | `int8` | `int8` |
    | `--attention_config.indexer_kv_dtype` (indexer K cache) | `int8` | `int8` |
    | `enable_fused_mc2` | `2` | Not explicitly set |
    | `enable_flashcomm1` | `true` | Not explicitly set |
    | `enable_shared_expert_dp` | `true` | Not explicitly set |
    | `multistream_overlap_shared_expert` | `false` | `true` |
    | `enable_mlapo` | Not explicitly set | `true` |
    | `scheduler_config.recompute_scheduler_enable` | Not explicitly set | `true` |
    | Prefix Cache | Enabled | Disabled |
    | Model Runner | V2 | V2 |
    | KV connector | `MultiConnector` with `MooncakeConnectorV2` | `MultiConnector` with `MooncakeConnectorV2` |
    | `transfer_max_workers` | Not explicitly set | `4` |
    | Draft TP (optional DSpark) | `1` | `16` |
    | Draft `enforce_eager` (optional DSpark) | `true` | `false` |
    | Draft KV dtype (optional DSpark) | `bfloat16` | `bfloat16` |
    | `num_speculative_tokens` (optional DSpark) | `3` | `3` |

    For 1M context, use the A3 Prefill and Decode templates in [Section 5.2](#52-long-context).

=== "950DT Products"

    **Start Prefill (P0–P3)**

    Save the matching Prefill template as `run_dp_template.sh` on each P node, fill in its variables, and run it directly without positional arguments. This deployment uses DP=1 and PP=4 on Prefill, with one PP stage per node.

    This 950DT Products deployment uses DP=1, PP=4, TP=1, and PCP=8 on Prefill, with eight NPU devices per node.

    ```bash
    bash run_dp_template.sh
    ```

    | Prefill script variable | Configuration |
    |---|---|
    | `NODE_RANK` | Set to `0, 1, 2, 3` on P0–P3 respectively; this is the PP node rank. |
    | `MASTER_ADDR` | Use the P0 IP on all four P nodes. |
    | `MASTER_PORT` | Use the same Prefill master port on all four P nodes. |
    | `API_PORT` | P0 API listening port; register the P0 IP and port with the Proxy. P1–P3 use `--headless` and do not expose an API service. |

    The template automatically adds `--headless` on P1–P3. Start P0 before P1–P3, keeping model paths, layer partitioning, and parallelism settings consistent across all four P nodes.

    **Start Decode (D0–D3)**

    Deploy `launch_online_dp.py` on the D nodes and save the matching Decode template as `run_dp_template.sh` in the same directory. Run the following command from that directory on each Decode node to start its local data-parallel rank.

    The Decode templates use the first seven positional arguments passed by the repository launcher. DCP is explicitly set in the Decode template: `16` for A3 and `8` for 950DT Products. Use a launcher that matches the template; leave the launcher's optional PCP and PP settings at their defaults for Decode.

    ```bash
    python launch_online_dp.py \
        --dp-size 4 \
        --tp-size 8 \
        --dp-size-local 1 \
        --dp-rank-start '<DECODE_DP_RANK>' \
        --dp-address '<DECODE_MASTER_IP>' \
        --dp-rpc-port '<DECODE_DP_RPC_PORT>' \
        --vllm-start-port '<DECODE_API_PORT>'
    ```

    Set `<DECODE_DP_RANK>` to `0, 1, 2, 3` on D0–D3 respectively. Use the D0 IP for `<DECODE_MASTER_IP>` and the same `<DECODE_DP_RPC_PORT>` on all four D nodes. Set `<DECODE_API_PORT>` to each node's actual API port. Start D0 before D1–D3.

    The launcher still passes Decode arguments `$1`–`$7`: device list, API port, DP size, DP rank, Decode master IP, DP RPC port, and TP size. Configure master addresses and ports separately for P and D, and register the actual API endpoints with the Proxy.

    **Start the Proxy**

    After the P0 API and all four Decode APIs are ready, register these five addresses with the Proxy. Each API port below must match that node's launch command. Send client requests to the Proxy using model name `kimi-k3.1-pro`.

    ```bash
    python '<VLLM_ASCEND_SOURCE_DIR>/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py' \
        --host 0.0.0.0 \
        --port '<PROXY_PORT>' \
        --workers 1 \
        --prefiller-hosts '<P0_IP>' \
        --prefiller-ports '<P0_API_PORT>' \
        --decoder-hosts '<D0_IP>' '<D1_IP>' '<D2_IP>' '<D3_IP>' \
        --decoder-ports '<D0_API_PORT>' '<D1_API_PORT>' '<D2_API_PORT>' '<D3_API_PORT>'
    ```

    Alternatively, use the MindIE-Motor Coordinator as the inference proxy for PD disaggregation.

    ```bash
    PROXY_PORT="<PROXY_PORT>"
    P0_IP="<P0_IP>"
    P0_API_PORT="<P0_API_PORT>"
    D0_IP="<D0_IP>"
    D0_API_PORT="<D0_API_PORT>"
    D1_IP="<D1_IP>"
    D1_API_PORT="<D1_API_PORT>"
    D2_IP="<D2_IP>"
    D2_API_PORT="<D2_API_PORT>"
    D3_IP="<D3_IP>"
    D3_API_PORT="<D3_API_PORT>"

    python3 -m coord \
        --host 0.0.0.0 \
        --port "${PROXY_PORT}" \
        --prefill "${P0_IP}:${P0_API_PORT}" \
        --decode "${D0_IP}:${D0_API_PORT};${D1_IP}:${D1_API_PORT};${D2_IP}:${D2_API_PORT};${D3_IP}:${D3_API_PORT}"
    ```

    **Key PD Settings:**

    | Setting | 950DT Products Prefill | 950DT Products Decode |
    |---|---|---|
    | DP / TP / PP | `1 / 1 / 4` | `4 / 8 / 1` |
    | PCP / DCP | `8 / 8` | `1 / 8` |
    | `VLLM_PP_LAYER_PARTITION` | `24,24,24,21` | Not explicitly set |
    | `--block-size` / `--cp-kv-cache-interleave-size` | `1536 / 128` | `1536 / 512` |
    | `--max-model-len` | `140000` | `140000` |
    | `--max-num-batched-tokens` | `16384` | `768` |
    | `--use-replayssm` | Enabled | Enabled |
    | `VLLM_SSM_CONV_STATE_LAYOUT` | `SD` | Not explicitly set |
    | `enable_fused_mc2` | `2` (MegaMoE) | Not explicitly set |
    | `HCCL_EXEC_TIMEOUT` | `2040` | `2040` |
    | `--max-num-seqs` | `64` | `64` |
    | `--gpu-memory-utilization` | `0.85` | `0.92` |
    | `--kv-cache-dtype` / `--attention_config.indexer_kv_dtype` | `fp8 / fp8` | `fp8 / fp8` |
    | `HCCL_OP_EXPANSION_MODE` / `HCCL_BUFFSIZE` | `CCU_SCHED / 2000` | `CCU_SCHED / 800` |
    | Graph mode | Eager | `FULL_DECODE_ONLY` |
    | Draft TP / num_speculative_tokens | `1 / 3` | `8 / 3` |
    | Draft enforce_eager / kv_cache_dtype | `false / auto` | `false / auto` |
    | `--tokenizer-mode` | `kimi_k3` | `kimi_k3` |

### 5.2 Long-Context and 1M PD Separation Deployment {: #52-long-context}

Both 1M examples use one Prefill instance on P0–P3 and one Decode instance. Decode spans D0–D7 on A3 (4P+8D, 12 nodes) and D0–D3 on 950DT Products (4P+4D, 8 nodes).

#### 5.2.1 Create the Engine Templates {: #521-create-the-engine-templates}

=== "A3 series"

    A3 uses the same 4P+8D layout as [Section 5.3](#53-pooled-pd). Prefill uses DP1 / PP4 / PCP16 / TP1 / DCP16 and Decode uses DP128 / TP1 / DCP1. Both roles set `--max-model-len 1048576` and `VLLM_KV_CACHE_LAYOUT=BLHNC`. MooncakeConnectorV2 transfers KV directly between Prefill and Decode. Decode also uses `PreemptOffloadConnector` for CPU KV offload.

    The 1M limit includes both input and output tokens. Reserve space for the generated response.

    To use DSpark, replace `<YOUR_DRAFT_MODEL_PATH>` with the local directory of the A3 draft checkpoint listed in [Section 3.1](#31-model-weights). Both roles use draft TP1 and three speculative tokens. Use the same draft checkpoint on both roles and the same directory path on every node. Complete Prefill and Decode templates and launch and verification instructions are provided below.

    Set `<TRUSTED_MEDIA_DIR>` to the directory containing local media or omit `--allowed-local-media-path` if you only use remote media. On each Decode host, budget 64 GiB for `PreemptOffloadConnector` (4 GiB per rank) and check the [Docker shared memory requirements](../../user_guide/feature_guide/preempt_offload_connector.md#docker-shared-memory).

    === "Prefill"

        Save the Prefill template below as `run_dp_template.sh`. Fill in the local IP, NIC, model paths, KV/HCCL ports, and the top-level `API_PORT`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT` variables, then start it directly with Bash. The script automatically sets `--headless` on P1–P3.

        ```bash
        #!/usr/bin/env bash
        set -euo pipefail

        API_PORT="<PREFILL_API_PORT>"
        NODE_RANK="<PREFILL_NODE_RANK>"
        MASTER_ADDR="<PREFILL_MASTER_IP>"
        MASTER_PORT="<PREFILL_MASTER_PORT>"
        PREFILL_DP_RPC_PORT='<PREFILL_DP_RPC_PORT>'
        headless_args=()
        if (( NODE_RANK > 0 )); then
            headless_args=(--headless)
        fi

        KV_PORT='<PREFILL_KV_PORT>'
        nic_name='<PREFILL_NIC_NAME>'
        local_ip='<PREFILL_LOCAL_IP>'

        unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY
        unset LD_PRELOAD HCCL_OP_EXPANSION_MODE VLLM_PP_LAYER_PARTITION

        export HCCL_IF_IP="$local_ip"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export HCCL_BUFFSIZE=2048
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_IF_BASE_PORT='<PREFILL_HCCL_BASE_PORT>'
        export HCCL_HOST_SOCKET_PORT_RANGE='<PREFILL_HCCL_PORT_RANGE>'
        export HCCL_NPU_SOCKET_PORT_RANGE=auto
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export PYTHONHASHSEED=0
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export VLLM_SSM_CONV_STATE_LAYOUT=SD
        export VLLM_KV_CACHE_LAYOUT=BLHNC
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export VLLM_HOST_IP="$local_ip"
        export VLLM_PP_LAYER_PARTITION="24,24,24,21"
        export FLA_STABLE_DEBUG_DESC=0

        vllm serve '/root/.cache/Kimi-K3.1-Pro-w4a8' \
            --host 0.0.0.0 \
            --port "$API_PORT" \
            --quantization ascend \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --data-parallel-size "1" \
            --pipeline-parallel-size 4 \
            --prefill-context-parallel-size 16 \
            --decode-context-parallel-size 16 \
            --nnodes 4 \
            --node-rank "$NODE_RANK" \
            "${headless_args[@]}" \
            --distributed-executor-backend mp \
            --data-parallel-size-local 1 \
            --data-parallel-address "$MASTER_ADDR" \
            --data-parallel-rpc-port "$PREFILL_DP_RPC_PORT" \
            --master-addr "$MASTER_ADDR" \
            --master-port "$MASTER_PORT" \
            --tensor-parallel-size 1 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name kimi-k3.1-pro \
            --max-model-len 1048576 \
            --max-num-batched-tokens 8192 \
            --max-num-seqs 32 \
            --enforce-eager \
            --trust-remote-code \
            --gpu-memory-utilization 0.90 \
            --block-size 768 \
            --kv-cache-dtype int8 \
            --attention_config.indexer_kv_dtype int8 \
            --speculative-config '{"method":"dspark","model":"<YOUR_DRAFT_MODEL_PATH>","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","enforce_eager":true}' \
            --mm-encoder-tp-mode data \
            --mm-processor-cache-gb 1 \
            --skip-mm-profiling \
            --enable-prefix-caching \
            --use-replayssm \
            --allowed-local-media-path '<TRUSTED_MEDIA_DIR>' \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
            --limit-mm-per-prompt '{"vision_chunk":2}' \
            --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "kv_role": "kv_producer",
              "kv_connector_extra_config": {
                "connectors": [
                  {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_producer",
                    "kv_port": "'"$KV_PORT"'",
                    "kv_connector_extra_config": {
                      "prefill": {
                        "dp_size": 1,
                        "tp_size": 1,
                        "pp_size": 4,
                        "pcp_size": 16,
                        "dcp_size": 16,
                        "pp_layer_partition": "24,24,24,21"
                      },
                      "decode": {
                        "dp_size": 128,
                        "tp_size": 1,
                        "pp_size": 1,
                        "pcp_size": 1,
                        "dcp_size": 1
                      }
                    }
                  }
                ]
              }
            }'
        ```

    === "Decode"

        Save the 1M Decode template below as `run_dp_template.sh` on each Decode node. Fill in the local IP, network interface, model path, and KV port. The reference uses `33100` for Prefill and `28500` for Decode.

        ```bash
        #!/usr/bin/env bash
        set -euo pipefail

        # Start one Decode DP rank. The script requires $1-$7 and provides no defaults.
        # $1  One local NPU ID (0–15 on each host).
        # $2  API port for this rank (1-65535, launcher default 9000).
        # $3  Global Decode DP size (positive integer, 128 here).
        # $4  Global DP rank (0 to DP size minus 1, launcher starts at 0 by default).
        # $5  Decode master IP (use D0's IP on every rank).
        # $6  DP RPC port on D0 (1-65535, same on all ranks, launcher default 12345).
        # $7  TP size (number of visible NPUs, 1 here, launcher default 1).
        # Use distinct, free ports for the API, DP RPC and KV transfer on the same host.

        # launch_online_dp.py also passes $8 (PCP) and $9 (PP), both fixed at 1 here.
        if (( $# != 7 && $# != 9 )); then
            echo "Usage: bash $0 <npu_ids> <api_port> <dp_size> <dp_rank> <master_ip> <dp_rpc_port> <tp_size> [1 1]" >&2
            exit 2
        fi
        if (( $# == 9 )) && [[ $8 != 1 || $9 != 1 ]]; then
            echo "This Decode template requires --pcp-size 1 and --pp-size 1." >&2
            exit 2
        fi

        KV_PORT='<DECODE_KV_PORT>'
        nic_name='<DECODE_NIC_NAME>'
        local_ip='<DECODE_LOCAL_IP>'
        engine_id="kimi-k31-d-$4"

        unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY
        unset LD_PRELOAD VLLM_PP_LAYER_PARTITION

        export HCCL_IF_IP="$local_ip"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export HCCL_OP_EXPANSION_MODE=AIV
        export HCCL_BUFFSIZE=500
        export HCCL_CONNECT_TIMEOUT=1200
        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"
        export PYTHONHASHSEED=0
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export VLLM_SSM_CONV_STATE_LAYOUT=SD
        export VLLM_KV_CACHE_LAYOUT=BLHNC
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export VLLM_HOST_IP="$local_ip"
        export FLA_STABLE_DEBUG_DESC=0
        export VLLM_PORT=$((22000 + 16 * $4))

        vllm serve '/root/.cache/Kimi-K3.1-Pro-w4a8' \
            --host 0.0.0.0 \
            --port "$2" \
            --quantization ascend \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --data-parallel-size "$3" \
            --data-parallel-size-local 1 \
            --data-parallel-rank "$4" \
            --data-parallel-address "$5" \
            --data-parallel-rpc-port "$6" \
            --distributed-executor-backend mp \
            --tensor-parallel-size "$7" \
            --pipeline-parallel-size 1 \
            --decode-context-parallel-size 1 \
            --block-size 768 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name kimi-k3.1-pro \
            --max-model-len 1048576 \
            --max-num-batched-tokens 128 \
            --max-num-seqs 8 \
            --trust-remote-code \
            --gpu-memory-utilization 0.92 \
            --kv-cache-dtype int8 \
            --attention_config.indexer_kv_dtype int8 \
            --speculative-config '{"method":"dspark","model":"<YOUR_DRAFT_MODEL_PATH>","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","enforce_eager":false}' \
            --mm-encoder-tp-mode data \
            --mm-processor-cache-gb 1 \
            --skip-mm-profiling \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --no-enable-prefix-caching \
            --use-replayssm \
            --allowed-local-media-path '<TRUSTED_MEDIA_DIR>' \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --enable-eplb \
            --eplb-config.window_size 512 \
            --eplb-config.step_interval 1024 \
            --eplb-config.num_redundant_experts 128 \
            --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":16,"gproj_tensor_parallel_size":16,"oproj_tensor_parallel_size":16,"mlp_tensor_parallel_size":16,"shared_expert_tensor_parallel_size":16,"embedding_tensor_parallel_size":16,"lmhead_tensor_parallel_size":16},"enable_shared_expert_dp":false,"enable_mlapo":true,"multistream_overlap_shared_expert":true,"enable_force_eplb":false,"scheduler_config":{"recompute_scheduler_enable":true},"eplb_config":{"mode":"dynamic"}}' \
            --limit-mm-per-prompt '{"vision_chunk":2}' \
            --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "kv_role": "kv_consumer",
              "engine_id": "'"$engine_id"'",
              "kv_connector_extra_config": {
                "connectors": [
                  {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_consumer",
                    "kv_port": '"$KV_PORT"',
                    "kv_connector_extra_config": {
                      "transfer_max_workers": 4,
                      "prefill": {
                        "dp_size": 1,
                        "tp_size": 1,
                        "pp_size": 4,
                        "pcp_size": 16,
                        "dcp_size": 16,
                        "pp_layer_partition": "24,24,24,21"
                      },
                      "decode": {
                        "dp_size": 128,
                        "tp_size": 1,
                        "pp_size": 1,
                        "pcp_size": 1,
                        "dcp_size": 1
                      }
                    }
                  },
                  {
                    "kv_connector": "PreemptOffloadConnector",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {"cpu_bytes_to_use_per_rank": 4294967296}
                  }
                ]
              }
            }'
        ```

=== "950DT Products"

    The 950DT Products 1M example uses DP1 / PP4 / PCP8 / DCP8 / TP1 on Prefill and DP4 / TP8 / DCP8 on Decode. Increase `--max-model-len` to `1048576` on both roles, retaining ReplaySSM and the other cache and scheduling settings.

    The 1M limit includes both input and output tokens. Reserve space for the generated response.

    The 950DT Products basic and 1M templates enable DSpark with the same draft checkpoint on both roles, draft TP `1/8` on Prefill/Decode matching the target TP on each role, three speculative tokens, draft `enforce_eager=false`, and `kv_cache_dtype=auto`. The Prefill target model retains `--enforce-eager`. Replace `<YOUR_DRAFT_MODEL_PATH>` with the local directory of a draft checkpoint compatible with the target model on this platform.

    The templates configure `--tokenizer-mode kimi_k3`, `--reasoning-parser kimi_k3`, `--tool-call-parser kimi_k3`, and `--enable-auto-tool-choice` together for reasoning parsing and tool calling. See [Section 10](#10-faq).

    Fill in a unique `<PREFILL_ENGINE_ID>` or `<DECODE_ENGINE_ID>` for each engine. Use distinct node ranks for P0–P3; the template automatically adds `--headless` on P1–P3.

    Set `MODEL_PATH` to the local directory of the target checkpoint and `DRAFT_MODEL_PATH` to the compatible DSpark draft directory. Use the same paths on every node.

    === "Prefill"

        Save the Prefill template below as `run_dp_template.sh`. Fill in the local IP, NIC, model paths, KV/HCCL ports, and the top-level `API_PORT`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT` variables, then start it directly with Bash. The script automatically sets `--headless` on P1–P3.

        ```bash
        #!/usr/bin/env bash
        set -e

        API_PORT="<PREFILL_API_PORT>"
        NODE_RANK="<PREFILL_NODE_RANK>"
        MASTER_ADDR="<PREFILL_MASTER_IP>"
        MASTER_PORT="<PREFILL_MASTER_PORT>"

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY

        nic_name="<PREFILL_NIC_NAME>"
        local_ip="<PREFILL_LOCAL_IP>"
        KV_PORT="<PREFILL_KV_PORT>"
        ENGINE_ID="<PREFILL_ENGINE_ID>"
        # Absolute local directory of the target checkpoint; see Section 3.1.
        MODEL_PATH="<YOUR_MODEL_PATH>"
        DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"

        headless_args=()
        if (( NODE_RANK > 0 )); then
            headless_args=(--headless)
        fi

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=2040
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_BUFFSIZE=2000
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1
        export VLLM_KV_CACHE_LAYOUT=BLHNC

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
          "$DRAFT_MODEL_PATH"
        )"

        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0
        export VLLM_PP_LAYER_PARTITION=24,24,24,21
        export VLLM_SSM_CONV_STATE_LAYOUT=SD

        vllm serve "$MODEL_PATH" \
            --use-replayssm \
            --host 0.0.0.0 \
            --port "$API_PORT" \
            --data-parallel-size "1" \
            --tensor-parallel-size "1" \
            --prefill-context-parallel-size 8 \
            --decode-context-parallel-size 8 \
            --nnodes 4 \
            --node-rank "$NODE_RANK" \
            --master-addr "$MASTER_ADDR" \
            --master-port "$MASTER_PORT" \
            --pipeline-parallel-size 4 \
            "${headless_args[@]}" \
            --block-size 1536 \
            --cp-kv-cache-interleave-size 128 \
            --served-model-name kimi-k3.1-pro \
            --allowed-local-media-path / \
            --trust-remote-code \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --enable-expert-parallel \
            --max-num-seqs 64 \
            --max-model-len 1048576 \
            --max-num-batched-tokens 16384 \
            --gpu-memory-utilization 0.85 \
            --enable-prefix-caching \
            --kv-cache-dtype fp8 \
            --quantization ascend \
            --attention_config.indexer_kv_dtype fp8 \
            --tokenizer-mode kimi_k3 \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --mm-processor-cache-gb 0 \
            --mm-encoder-tp-mode data \
            --enforce-eager \
            --additional-config '{"enable_mlapo":false,"enable_flashcomm1":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_force_eplb":false}' \
            --profiler-config '{"profiler":"torch","torch_profiler_dir":"<PROFILER_OUTPUT_DIR>","torch_profiler_with_stack":false}' \
            --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_producer",
                "kv_port": "'"$KV_PORT"'",
                "engine_id": "'"$ENGINE_ID"'",
                "kv_connector_extra_config": {
                    "prefill": {
                        "pp_layer_partition": "24,24,24,21",
                        "pp_size": 4,
                        "pcp_size": 8,
                        "dcp_size": 8,
                        "dp_size": 1,
                        "tp_size": 1
                    },
                    "decode": {
                        "dp_size": 4,
                        "pp_size": 1,
                        "pcp_size": 1,
                        "dcp_size": 8,
                        "tp_size": 8
                    }
                }
            }' \
            --speculative-config "$SPECULATIVE_CONFIG"
        ```

    === "Decode"

        Save the 1M Decode template below as `run_dp_template.sh` on the corresponding nodes. Fill in the local IP, network interface, KV port, and target and draft model paths, and replace `<PROFILER_OUTPUT_DIR>` with a writable profiling output directory.

        ```bash
        #!/usr/bin/env bash
        set -e

        # Start one Decode DP rank. The script requires $1-$7 and provides no defaults.
        # $1  Comma-separated local NPU IDs (0,1,2,3,4,5,6,7 here).
        # $2  API port for this rank (1-65535, launcher default 9000).
        # $3  Global Decode DP size (positive integer, 4 here).
        # $4  Global DP rank (0 to DP size minus 1, launcher starts at 0 by default).
        # $5  Decode master IP (use D0's IP on every rank).
        # $6  DP RPC port on D0 (1-65535, same on all ranks, launcher default 12345).
        # $7  TP size (number of visible NPUs, 8 here, launcher default 1).
        # Use distinct, free ports for the API, DP RPC and KV transfer on the same host.

        # launch_online_dp.py also passes $8 (PCP) and $9 (PP), both fixed at 1 here.
        if (( $# != 7 && $# != 9 )); then
            echo "Usage: bash $0 <npu_ids> <api_port> <dp_size> <dp_rank> <master_ip> <dp_rpc_port> <tp_size> [1 1]" >&2
            exit 2
        fi
        if (( $# == 9 )) && [[ $8 != 1 || $9 != 1 ]]; then
            echo "This Decode template requires --pcp-size 1 and --pp-size 1." >&2
            exit 2
        fi

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY

        nic_name="<DECODE_NIC_NAME>"
        local_ip="<DECODE_LOCAL_IP>"
        KV_PORT="<DECODE_KV_PORT>"
        ENGINE_ID="<DECODE_ENGINE_ID>"
        # Absolute local directory of the target checkpoint; see Section 3.1.
        MODEL_PATH="<YOUR_MODEL_PATH>"
        DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"

        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=2040
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_BUFFSIZE=800
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1
        export VLLM_KV_CACHE_LAYOUT=BLHNC

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":3,"draft_tensor_parallel_size":8,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
          "$DRAFT_MODEL_PATH"
        )"

        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0

        vllm serve "$MODEL_PATH" \
            --use-replayssm \
            --host 0.0.0.0 \
            --port "$2" \
            --data-parallel-size "$3" \
            --data-parallel-rank "$4" \
            --data-parallel-address "$5" \
            --data-parallel-rpc-port "$6" \
            --tensor-parallel-size "$7" \
            --decode-context-parallel-size 8 \
            --prefill-context-parallel-size 1 \
            --pipeline-parallel-size 1 \
            --block-size 1536 \
            --cp-kv-cache-interleave-size 512 \
            --served-model-name kimi-k3.1-pro \
            --allowed-local-media-path / \
            --trust-remote-code \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --enable-expert-parallel \
            --max-num-seqs 64 \
            --max-model-len 1048576 \
            --max-num-batched-tokens 768 \
            --gpu-memory-utilization 0.92 \
            --enable-prefix-caching \
            --kv-cache-dtype fp8 \
            --quantization ascend \
            --attention_config.indexer_kv_dtype fp8 \
            --tokenizer-mode kimi_k3 \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --mm-processor-cache-gb 0 \
            --mm-encoder-tp-mode data \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --additional-config '{"enable_mlapo":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
            --profiler-config '{"profiler":"torch","torch_profiler_dir":"<PROFILER_OUTPUT_DIR>","torch_profiler_with_stack":false}' \
            --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_consumer",
                "kv_port": "'"$KV_PORT"'",
                "engine_id": "'"$ENGINE_ID"'",
                "kv_connector_extra_config": {
                    "prefill": {
                        "pp_layer_partition": "24,24,24,21",
                        "pp_size": 4,
                        "pcp_size": 8,
                        "dcp_size": 8,
                        "dp_size": 1,
                        "tp_size": 1
                    },
                    "decode": {
                        "dp_size": 4,
                        "pp_size": 1,
                        "pcp_size": 1,
                        "dcp_size": 8,
                        "tp_size": 8
                    }
                }
            }' \
            --speculative-config "$SPECULATIVE_CONFIG"
        ```

#### 5.2.2 Start and Verify the Service {: #522-start-and-verify-the-service}

=== "A3 series"

    Use the 1M engine templates from [Section 5.2.1](#521-create-the-engine-templates). Reuse only the Prefill and Decode launch commands and Proxy settings from [Section 5.3.6](#536-start-the-engines-and-proxy). Skip the Memcache setup and lookup settings. Start 16 Decode ranks per node (`--dp-size 128 --tp-size 1 --dp-size-local 16`). Register P0 and all 128 Decode endpoints with the Proxy.

    Check the logs for model length `1048576`, PCP16 / TP1 / DCP16 on Prefill, and DP128 / TP1 / DCP1 on Decode. First check the service and complete a short request as described in [Section 6](#6-functional-verification), then validate long requests through the Proxy. Total input and output tokens must remain within the configured limit. Record the actual lengths, concurrency, memory usage, and request completion status.

=== "950DT Products"

    Using the 1M templates above, follow [Section 5.1.2](#512-start-the-engines-and-proxy) to run Bash directly on each P node and the Python launcher on each D node, then start the Proxy. Check maximum length `1048576`, ReplaySSM, and DCP8 on both roles; validate a short request before testing long sequences through the Proxy.

### 5.3 Pooled PD Separation Deployment {: #53-pooled-pd}

Both pooled examples use one Prefill instance on P0–P3 and one Decode instance. The Decode instance spans D0–D7 on A3 (4P+8D, 12 model nodes) and D0–D3 on 950DT Products (4P+4D, 8 model nodes).

A3 uses a separate MetaService, 12 standalone Memcache providers, and zero-capacity engine clients. 950DT Products uses the same MetaService startup procedure without standalone providers. See [Section 5.3.2](#532-prepare-the-memcache-configuration-files) for configuration.

The supplied A3 reference uses **DP1 / PP4 / PCP16 / TP1 / DCP16** on Prefill and **DP128 / PP1 / PCP1 / TP1 / DCP1** on Decode. Both roles use a maximum model length of `1048576`, INT8 attention/indexer caches, and DSpark. Both roles disable layerwise pool transfer (`use_layerwise=false`). The pooled example uses a separate MetaService host and one 1 GiB DRAM provider per P/D node. The 950DT Products engine templates below follow [Section 5.1.1](#511-create-the-engine-templates); see [Section 5.3.5](#535-create-the-engine-templates) for their lookup identifier assignments.

These are supplied deployment references. Environment readiness does not establish model-side pool hits, output correctness, or performance. Verify those on the deployed runtime as described in [Section 5.3.7](#537-verify-the-pool-and-model-service). Both A3 roles use TP1. Do not infer support for another cache layout from this reference.

#### 5.3.1 Prepare the MF Components {: #531-prepare-the-mf-components}

=== "A3 series"

    Use the model environment prepared in [Section 4](#4-installation). The supplied A3 environment uses `memcache_hybrid==1.3.0` and `memfabric_hybrid==1.3.0`. Check the packages with the same Python environment used by vLLM:

    ```bash
    python3 -m pip show memcache_hybrid memfabric_hybrid
    ```

    If these compatible versions are missing, install them in that environment:

    ```bash
    python3 -m pip install "memfabric_hybrid==1.3.0" "memcache_hybrid==1.3.0"
    ```

    For offline installation or a source build, follow the [Memcache installation guide](https://gitcode.com/Ascend/memcache/blob/master/doc/install_run.md). See the [KV Cache Pool deployment guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md) for additional backend and platform requirements.

    Choose an absolute working directory, represented by `<MEMCACHE_CONFIG_DIR>`, on every provider and engine node and on the MetaService host. Keep the following files there; this need not be the package installation directory:

    | File | Purpose |
    |---|---|
    | `runtime_env.sh` | Select the Python interpreter, add package libraries to `LD_LIBRARY_PATH`, and set `PYTHONHASHSEED=0`. |
    | `mmc-meta.conf` | MetaService configuration; needed only on the MetaService host. |
    | `mmc-local-standalone.conf` | Standalone provider configuration, with DRAM capacity. |
    | `mmc-local.conf` | Engine client configuration, with `dram.size=0GB`. |
    | `memcache_standalone.py` | Start and keep the standalone provider running. |

    Save the following as `<MEMCACHE_CONFIG_DIR>/runtime_env.sh`. Set `MEMC_PYTHON` before sourcing it if the interpreter is not `python3`. Both packages must be installed in the selected interpreter's environment:

    ```bash
    #!/usr/bin/env bash
    export MEMC_PYTHON="${MEMC_PYTHON:-python3}"
    MEMFABRIC_PACKAGE_DIR="$("$MEMC_PYTHON" -c 'import importlib.util; print(next(iter(importlib.util.find_spec("memfabric_hybrid").submodule_search_locations)))')"
    MEMCACHE_PACKAGE_DIR="$("$MEMC_PYTHON" -c 'import importlib.util; print(next(iter(importlib.util.find_spec("memcache_hybrid").submodule_search_locations)))')"
    export LD_LIBRARY_PATH="${MEMFABRIC_PACKAGE_DIR}/lib:${MEMCACHE_PACKAGE_DIR}/lib:${LD_LIBRARY_PATH:-}"
    export PYTHONHASHSEED=0
    ```

    Check imports from the actual engine launch directory as well as a neutral directory such as `/tmp`. A local directory named `vllm_ascend` can shadow an editable installation:

    ```bash
    source '<MEMCACHE_CONFIG_DIR>/runtime_env.sh'
    "$MEMC_PYTHON" -c 'import vllm, vllm_ascend, memcache_hybrid, memfabric_hybrid; print(vllm.__file__); print(vllm_ascend.__file__)'
    ```

    For A3, expose all 16 logical NPU devices to each node's container.

=== "950DT Products"

    Use MF packages compatible with 950DT Products. Prepare `runtime_env.sh` as shown in the A3 tab on the MetaService host and all eight P/D nodes. Select a Python environment with the matching packages. Skip the A3 standalone providers.

#### 5.3.2 Prepare the Memcache Configuration Files {: #532-prepare-the-memcache-configuration-files}

On A3, each standalone provider contributes `1GB` of host DRAM and engine clients set `dram.size=0GB`. On 950DT Products, the example allocates `40GB` per LocalService instance. Check aggregate host memory use across instances and leave room for the model, OS and other processes. See the [Memcache configuration documentation](https://gitcode.com/Ascend/memcache).

=== "A3 series"

    Select one MetaService host, which may be separate from the 12 model nodes. Create `<MEMCACHE_CONFIG_DIR>/mmc-meta.conf` on that host. The supplied environment uses ports `5000`, `6000`, and `8099`:

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
    ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:6000
    ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:8099
    ock.mmc.log_level = info
    ```

    On every P/D node, create `<MEMCACHE_CONFIG_DIR>/mmc-local.conf` for the **engine clients**. Use the same MetaService address everywhere:

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:6000
    ock.mmc.log_level = info
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_sdma
    ock.mmc.local_service.dram.size = 0GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ```

    Use [mem_scan.py](https://gitcode.com/Ascend/memfabric_hybrid/blob/master/src/smem/python/memfabric_hybrid/memfabric_hybrid/mem_scan.py) to determine each node's available memory after reserving resources for the model and operating system. Create `<MEMCACHE_CONFIG_DIR>/mmc-local-standalone.conf` for the **standalone provider** on every node. The example below assumes at least 1 GiB of memory is available for the pool; adjust its DRAM capacity to the memory available on that node:

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:6000
    ock.mmc.log_level = info
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_sdma
    ock.mmc.local_service.dram.size = 1GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ```

    `world_size=256` is the LocalService communication capacity, not the number of standalone providers to start. The reference starts one provider on each of the 12 P/D nodes. Its 12 DRAM segments of 1 GiB each total 12 GiB.

=== "950DT Products"

    Create `mmc-local.conf` on P0–P3 and D0–D3. Replace `<META_SERVICE_IP>` with the same address on every node. Set `<LOCAL_SSD_DIR>` to a dedicated writable directory on each node. Adjust the DRAM and SSD budgets before startup.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:25100
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:26100
    ock.mmc.log_level = info
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_urma
    ock.mmc.local_service.dram.size = 40GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ock.mmc.local_service.storage.enabled = true
    ubsio.disk.path =
    ubsio.mem.size_in_gb = 10
    ubsio.standalone.device_count = 8
    ubsio.standalone.force_new_disk = false
    ubsio.underfs.file_system_type = local
    ubsio.underfs.root_path = <LOCAL_SSD_DIR>/
    ubsio.underfs.eviction.policy = lru
    ```

    The reference sets `ubsio.standalone.force_new_disk=true` for fresh storage. Leave it disabled when reusing storage. Verify the target directory is empty and dedicated to this deployment before enabling it.

    Create `mmc-meta.conf` on the MetaService host. Keep the service and configuration store endpoints consistent with all eight local files.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:25100
    ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:26100
    ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:28199
    ock.mmc.log_level = info
    ock.mmc.evict_threshold_high = 70
    ock.mmc.evict_threshold_low = 60
    ```

#### 5.3.3 Start MetaService {: #533-start-metaservice}

=== "A3 series"

    Check for an existing MetaService before starting a new one. On the selected MetaService host, source the runtime environment and select the metadata configuration:

    ```bash
    source '<MEMCACHE_CONFIG_DIR>/runtime_env.sh'
    export MMC_META_CONFIG_PATH='<MEMCACHE_CONFIG_DIR>/mmc-meta.conf'
    "$MEMC_PYTHON" -u -c 'from memcache_hybrid import MetaService; MetaService.main()'
    ```

    Keep the process running. All P/D nodes must reach the configured MetaService on TCP ports `5000` and `6000`; query metrics on port `8099`. Update every configuration if the addresses or ports change. Reuse an existing healthy MetaService without restarting it as part of a single provider's startup.

=== "950DT Products"

    Following the A3 procedure, load the runtime environment and select the metadata configuration on the chosen MetaService host, then start the service:

    ```bash
    source '<MEMCACHE_CONFIG_DIR>/runtime_env.sh'
    export MMC_META_CONFIG_PATH='<MEMCACHE_CONFIG_DIR>/mmc-meta.conf'
    "$MEMC_PYTHON" -u -c 'from memcache_hybrid import MetaService; MetaService.main()'
    ```

    Keep the process running and ensure all P/D nodes can reach the configured MetaService address and ports. Reuse an existing healthy service. This step starts only MetaService, without per-node standalone Memcache processes.

#### 5.3.4 Start the Standalone Memcache Processes {: #534-start-the-standalone-memcache-processes}

=== "A3 series"

    Save the following as `<MEMCACHE_CONFIG_DIR>/memcache_standalone.py` on every P/D node:

    ```python
    import time

    from memcache_hybrid import DistributedObjectStore


    if __name__ == "__main__":
        store = DistributedObjectStore()
        result = store.init(0)
        if result != 0:
            print(f"Failed to initialize MemCache, result = {result}", flush=True)
            raise SystemExit(1)
        print("Successfully initialized memcache.", flush=True)

        while True:
            time.sleep(1)
    ```

    After confirming that no existing provider uses the same resources, start **one** standalone provider per node in a separate shell:

    ```bash
    source '<MEMCACHE_CONFIG_DIR>/runtime_env.sh'
    export MMC_LOCAL_CONFIG_PATH='<MEMCACHE_CONFIG_DIR>/mmc-local-standalone.conf'
    "$MEMC_PYTHON" -u '<MEMCACHE_CONFIG_DIR>/memcache_standalone.py'
    ```

    Wait for `Successfully initialized memcache.` on all 12 nodes. Confirm that each process is still alive and that MetaService reports the expected registered DRAM capacity before starting the engines.

    The provider uses `mmc-local-standalone.conf`; each vLLM engine must use `mmc-local.conf`. Passing the provider configuration to engine workers can allocate DRAM repeatedly.

=== "950DT Products"

    Skip this step for 950DT Products. Once MetaService is ready, start the P/D engines as described in [Section 5.3.6](#536-start-the-engines-and-proxy).

#### 5.3.5 Create the Engine Templates {: #535-create-the-engine-templates}

=== "A3 series"

    Prefill sets its PP node rank and master address/port through script variables and starts directly with Bash. Decode uses the launcher's first seven positional arguments. Use the pooled template for each role and consistent model paths on all nodes.

    Fill in the A3 pooled templates' KV ports, lookup identifiers, and HCCL ports for your environment. Reference values are `33100/28500` for `<PREFILL_KV_PORT>` / `<DECODE_KV_PORT>`, `0/0` for `<PREFILL_LOOKUP_RPC_PORT>` / `<DECODE_LOOKUP_RPC_PORT>`, and Prefill HCCL base port `45000` with range `45000-45511`. Avoid service-port conflicts on the same host.

    The reference uses the same compatible DSpark draft checkpoint on both roles, with three speculative tokens and BF16 draft caches. Draft TP is 1 on both roles. The Prefill draft uses eager execution and the Decode draft uses `enforce_eager=false`. Fill in the local directory of a draft checkpoint compatible with the A3 target model.

    Set `<TRUSTED_MEDIA_DIR>` to the directory containing local media or omit `--allowed-local-media-path` if you only use remote media. On each Decode host, budget 64 GiB for `PreemptOffloadConnector` (4 GiB per rank) and check the [Docker shared memory requirements](../../user_guide/feature_guide/preempt_offload_connector.md#docker-shared-memory).



    === "Prefill"

        ```bash
        #!/usr/bin/env bash
        set -euo pipefail

        API_PORT="<PREFILL_API_PORT>"
        NODE_RANK="<PREFILL_NODE_RANK>"
        MASTER_ADDR="<PREFILL_MASTER_IP>"
        MASTER_PORT="<PREFILL_MASTER_PORT>"

        local_ip='<PREFILL_LOCAL_IP>'
        PREFILL_DP_RPC_PORT='<PREFILL_DP_RPC_PORT>'
        worker_args=()
        if [[ "$NODE_RANK" != 0 ]]; then
            worker_args+=(--headless)
        fi
        nic_name='<PREFILL_NIC_NAME>'

        unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY
        unset LD_PRELOAD HCCL_OP_EXPANSION_MODE VLLM_PP_LAYER_PARTITION

        export HCCL_IF_IP="$local_ip"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export HCCL_BUFFSIZE=2048
        export HCCL_IF_BASE_PORT='<PREFILL_HCCL_BASE_PORT>'
        export HCCL_HOST_SOCKET_PORT_RANGE='<PREFILL_HCCL_PORT_RANGE>'
        export HCCL_NPU_SOCKET_PORT_RANGE=auto
        export HCCL_CONNECT_TIMEOUT=1200
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"

        source '<MEMCACHE_CONFIG_DIR>/runtime_env.sh'
        export MMC_LOCAL_CONFIG_PATH='<MEMCACHE_CONFIG_DIR>/mmc-local.conf'
        test -r "$MMC_LOCAL_CONFIG_PATH"
        export VLLM_PP_LAYER_PARTITION="24,24,24,21"
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export PYTHONHASHSEED=0
        export VLLM_HOST_IP="$local_ip"
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export VLLM_SSM_CONV_STATE_LAYOUT=SD
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export FLA_STABLE_DEBUG_DESC=0
        export VLLM_KV_CACHE_LAYOUT=BLHNC

        exec vllm serve '/root/.cache/Kimi-K3.1-Pro-w4a8' \
            --host 0.0.0.0 --port "$API_PORT" \
            --quantization ascend \
            --tensor-parallel-size 1 \
            --nnodes 4 \
            --node-rank "$NODE_RANK" \
            --master-addr "$MASTER_ADDR" \
            --master-port "$MASTER_PORT" \
            "${worker_args[@]}" \
            --prefill-context-parallel-size 16 \
            --pipeline-parallel-size 4 \
            --decode-context-parallel-size 16 \
            --data-parallel-size "1" \
            --data-parallel-size-local 1 \
            --data-parallel-address "$MASTER_ADDR" \
            --data-parallel-rpc-port "$PREFILL_DP_RPC_PORT" \
            --distributed-executor-backend mp \
            --enable-expert-parallel --seed 1024 \
            --tokenizer-mode kimi_k3 \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --served-model-name kimi-k3.1-pro \
            --max-model-len 1048576 \
            --max-num-batched-tokens 8192 \
            --max-num-seqs 32 \
            --enforce-eager --trust-remote-code \
            --gpu-memory-utilization 0.9 \
            --block-size 768 \
            --kv-cache-dtype int8 \
            --attention_config.indexer_kv_dtype int8 \
            --speculative-config '{"method":"dspark","model":"<YOUR_DRAFT_MODEL_PATH>","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","enforce_eager":true}' \
            --mm-encoder-tp-mode data \
            --mm-processor-cache-gb 1 \
            --skip-mm-profiling \
            --enable-prefix-caching \
            --use-replayssm \
            --allowed-local-media-path '<TRUSTED_MEDIA_DIR>' \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --limit-mm-per-prompt '{"vision_chunk":2}' \
            --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
            --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "kv_role": "kv_producer",
              "kv_connector_extra_config": {
                "connectors": [
                  {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_producer",
                    "kv_port": "<PREFILL_KV_PORT>",
                    "kv_connector_extra_config": {
                      "prefill": {
                        "dp_size": 1,
                        "tp_size": 1,
                        "pp_size": 4,
                        "pcp_size": 16,
                        "dcp_size": 16,
                        "pp_layer_partition": "24,24,24,21"
                      },
                      "decode": {
                        "dp_size": 128,
                        "tp_size": 1,
                        "pp_size": 1,
                        "pcp_size": 1,
                        "dcp_size": 1
                      }
                    }
                  },
                  {
                    "kv_connector": "AscendStoreConnector",
                    "kv_role": "kv_producer",
                    "kv_connector_extra_config": {
                      "backend": "memcache",
                      "lookup_rpc_port": "<PREFILL_LOOKUP_RPC_PORT>",
                      "use_layerwise": false
                    }
                  }
                ]
              }
            }'
        ```

    === "Decode"

        ```bash
        #!/usr/bin/env bash
        set -euo pipefail

        # Start one Decode DP rank. The script requires $1-$7 and provides no defaults.
        # $1  One local NPU ID (0–15 on each host).
        # $2  API port for this rank (1-65535, launcher default 9000).
        # $3  Global Decode DP size (positive integer, 128 here).
        # $4  Global DP rank (0 to DP size minus 1, launcher starts at 0 by default).
        # $5  Decode master IP (use D0's IP on every rank).
        # $6  DP RPC port on D0 (1-65535, same on all ranks, launcher default 12345).
        # $7  TP size (number of visible NPUs, 1 here, launcher default 1).
        # Use distinct, free ports for the API, DP RPC and KV transfer on the same host.

        # launch_online_dp.py also passes $8 (PCP) and $9 (PP), both fixed at 1 here.
        if (( $# != 7 && $# != 9 )); then
            echo "Usage: bash $0 <npu_ids> <api_port> <dp_size> <dp_rank> <master_ip> <dp_rpc_port> <tp_size> [1 1]" >&2
            exit 2
        fi
        if (( $# == 9 )) && [[ $8 != 1 || $9 != 1 ]]; then
            echo "This Decode template requires --pcp-size 1 and --pp-size 1." >&2
            exit 2
        fi

        local_ip='<DECODE_LOCAL_IP>'
        nic_name='<DECODE_NIC_NAME>'
        KV_PORT='<DECODE_KV_PORT>'
        engine_id="kimi-k31-d-$4"

        unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY
        unset LD_PRELOAD VLLM_PP_LAYER_PARTITION

        export HCCL_IF_IP="$local_ip"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export HCCL_BUFFSIZE=500
        export HCCL_OP_EXPANSION_MODE=AIV
        export HCCL_CONNECT_TIMEOUT=1200
        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"

        source '<MEMCACHE_CONFIG_DIR>/runtime_env.sh'
        export MMC_LOCAL_CONFIG_PATH='<MEMCACHE_CONFIG_DIR>/mmc-local.conf'
        test -r "$MMC_LOCAL_CONFIG_PATH"

        export PYTHONHASHSEED=0
        export VLLM_HOST_IP="$local_ip"
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export VLLM_SSM_CONV_STATE_LAYOUT=SD
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export FLA_STABLE_DEBUG_DESC=0
        export VLLM_KV_CACHE_LAYOUT=BLHNC
        export VLLM_PORT=$((22000 + 16 * $4))

        exec vllm serve '/root/.cache/Kimi-K3.1-Pro-w4a8' \
            --host 0.0.0.0 --port "$2" \
            --quantization ascend \
            --tensor-parallel-size "$7" \
            --pipeline-parallel-size 1 \
            --data-parallel-size "$3" \
            --data-parallel-size-local 1 \
            --distributed-executor-backend mp \
            --data-parallel-rank "$4" \
            --data-parallel-address "$5" \
            --data-parallel-rpc-port "$6" \
            --decode-context-parallel-size 1 \
            --block-size 768 \
            --enable-expert-parallel --seed 1024 \
            --tokenizer-mode kimi_k3 \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --served-model-name kimi-k3.1-pro \
            --max-model-len 1048576 \
            --max-num-batched-tokens 128 \
            --max-num-seqs 8 \
            --trust-remote-code \
            --gpu-memory-utilization 0.92 \
            --kv-cache-dtype int8 \
            --attention_config.indexer_kv_dtype int8 \
            --speculative-config '{"method":"dspark","model":"<YOUR_DRAFT_MODEL_PATH>","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","enforce_eager":false}' \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --mm-encoder-tp-mode data \
            --mm-processor-cache-gb 1 \
            --skip-mm-profiling \
            --no-enable-prefix-caching \
            --use-replayssm \
            --allowed-local-media-path '<TRUSTED_MEDIA_DIR>' \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --enable-eplb \
            --eplb-config.window_size 512 \
            --eplb-config.step_interval 1024 \
            --eplb-config.num_redundant_experts 128 \
            --limit-mm-per-prompt '{"vision_chunk":2}' \
            --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":16,"gproj_tensor_parallel_size":16,"oproj_tensor_parallel_size":16,"mlp_tensor_parallel_size":16,"shared_expert_tensor_parallel_size":16,"embedding_tensor_parallel_size":16,"lmhead_tensor_parallel_size":16},"enable_shared_expert_dp":false,"enable_mlapo":true,"multistream_overlap_shared_expert":true,"enable_force_eplb":false,"scheduler_config":{"recompute_scheduler_enable":true},"eplb_config":{"mode":"dynamic"}}' \
            --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "kv_role": "kv_consumer",
              "engine_id": "'"$engine_id"'",
              "kv_connector_extra_config": {
                "connectors": [
                  {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_consumer",
                    "kv_port": '"$KV_PORT"',
                    "kv_connector_extra_config": {
                      "transfer_max_workers": 4,
                      "prefill": {
                        "dp_size": 1,
                        "tp_size": 1,
                        "pp_size": 4,
                        "pcp_size": 16,
                        "dcp_size": 16,
                        "pp_layer_partition": "24,24,24,21"
                      },
                      "decode": {
                        "dp_size": 128,
                        "tp_size": 1,
                        "pp_size": 1,
                        "pcp_size": 1,
                        "dcp_size": 1
                      }
                    }
                  },
                  {
                    "kv_connector": "PreemptOffloadConnector",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {"cpu_bytes_to_use_per_rank": 4294967296}
                  },
                  {
                    "kv_connector": "AscendStoreConnector",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {
                      "backend": "memcache",
                      "lookup_rpc_port": "<DECODE_LOOKUP_RPC_PORT>",
                      "use_layerwise": false
                    }
                  }
                ]
              }
            }'
        ```

=== "950DT Products"

    Both roles use `MultiConnector` with `MooncakeConnectorV2` for direct PD transfer and `AscendStoreConnector` for Memcache. Set `use_layerwise=false` on both roles. Prefill uses `kv_producer` and Decode uses `kv_consumer`. Both templates require a readable `MMC_LOCAL_CONFIG_PATH`.

    See [Section 5.3.7](#537-verify-the-pool-and-model-service) for configuration and cache verification after startup.

    !!! note "Lookup Identifier Assignments"

        Set `LOOKUP_RPC_PORT=0` on P0–P3 and D0–D3 for local pool IPC. This identifier is independent of the PP rank, DP rank and Memcache registration rank.

    Use the [1M templates](#521-create-the-engine-templates) as the baseline for parallelism, FP8 caches and DSpark. Keep the same draft checkpoint on both roles, with draft TP `1` on Prefill and `8` on Decode. Set `HCCL_BUFFSIZE` to `2000` on Prefill and `800` on Decode. Set `VLLM_SSM_CONV_STATE_LAYOUT=SD` on Prefill only.

    Set `MODEL_PATH` to the local directory of the target checkpoint and `DRAFT_MODEL_PATH` to the compatible DSpark draft directory. Use the same paths on every node.

    === "Prefill"

        Save the Prefill template below as `run_dp_template.sh`. Fill in the local IP, NIC, model paths, KV/HCCL ports, and the top-level `API_PORT`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT` variables, then start it directly with Bash. The script automatically sets `--headless` on P1–P3.

        ```bash
        #!/usr/bin/env bash
        set -e

        API_PORT="<PREFILL_API_PORT>"
        NODE_RANK="<PREFILL_NODE_RANK>"
        MASTER_ADDR="<PREFILL_MASTER_IP>"
        MASTER_PORT="<PREFILL_MASTER_PORT>"

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY

        nic_name="<PREFILL_NIC_NAME>"
        local_ip="<PREFILL_LOCAL_IP>"
        KV_PORT="<PREFILL_KV_PORT>"
        ENGINE_ID="<PREFILL_ENGINE_ID>"
        # Absolute local directory of the target checkpoint; see Section 3.1.
        MODEL_PATH="<YOUR_MODEL_PATH>"
        DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"

        headless_args=()
        if (( NODE_RANK > 0 )); then
            headless_args=(--headless)
        fi

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=2040
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_BUFFSIZE=2000
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1
        export VLLM_KV_CACHE_LAYOUT=BLHNC

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
          "$DRAFT_MODEL_PATH"
        )"

        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0
        export VLLM_PP_LAYER_PARTITION=24,24,24,21
        export VLLM_SSM_CONV_STATE_LAYOUT=SD

        LOOKUP_RPC_PORT=0
        : "${MMC_LOCAL_CONFIG_PATH:?Load the node-specific pool environment before starting vLLM}"
        test -r "$MMC_LOCAL_CONFIG_PATH"
        export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"

        vllm serve "$MODEL_PATH" \
            --use-replayssm \
            --host 0.0.0.0 \
            --port "$API_PORT" \
            --data-parallel-size "1" \
            --tensor-parallel-size "1" \
            --prefill-context-parallel-size 8 \
            --decode-context-parallel-size 8 \
            --nnodes 4 \
            --node-rank "$NODE_RANK" \
            --master-addr "$MASTER_ADDR" \
            --master-port "$MASTER_PORT" \
            --pipeline-parallel-size 4 \
            "${headless_args[@]}" \
            --block-size 1536 \
            --cp-kv-cache-interleave-size 128 \
            --served-model-name kimi-k3.1-pro \
            --allowed-local-media-path / \
            --trust-remote-code \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --enable-expert-parallel \
            --max-num-seqs 64 \
            --max-model-len 1048576 \
            --max-num-batched-tokens 16384 \
            --gpu-memory-utilization 0.85 \
            --enable-prefix-caching \
            --kv-cache-dtype fp8 \
            --quantization ascend \
            --attention_config.indexer_kv_dtype fp8 \
            --tokenizer-mode kimi_k3 \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --mm-processor-cache-gb 0 \
            --mm-encoder-tp-mode data \
            --enforce-eager \
            --additional-config '{"enable_mlapo":false,"enable_flashcomm1":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_force_eplb":false}' \
            --profiler-config '{"profiler":"torch","torch_profiler_dir":"<PROFILER_OUTPUT_DIR>","torch_profiler_with_stack":false}' \
            --kv-transfer-config '{
                "kv_connector": "MultiConnector",
                "kv_role": "kv_producer",
                "engine_id": "'"$ENGINE_ID"'",
                "kv_port": "'"$KV_PORT"'",
                "kv_connector_extra_config": {
                    "connectors": [
                        {
                            "kv_connector": "MooncakeConnectorV2",
                            "kv_role": "kv_producer",
                            "kv_port": "'"$KV_PORT"'",
                            "kv_connector_extra_config": {
                                "prefill": {
                                    "pp_layer_partition": "24,24,24,21",
                                    "pp_size": 4,
                                    "pcp_size": 8,
                                    "dcp_size": 8,
                                    "dp_size": 1,
                                    "tp_size": 1
                                },
                                "decode": {
                                    "dp_size": 4,
                                    "pp_size": 1,
                                    "pcp_size": 1,
                                    "dcp_size": 8,
                                    "tp_size": 8
                                }
                            }
                        },
                        {
                            "kv_connector": "AscendStoreConnector",
                            "kv_role": "kv_producer",
                            "kv_connector_extra_config": {
                                "backend": "memcache",
                                "use_layerwise": false,
                                "lookup_rpc_port": "'"$LOOKUP_RPC_PORT"'"
                            }
                        }
                    ]
                }
            }' \
            --speculative-config "$SPECULATIVE_CONFIG"
        ```

    === "Decode"

        Save the Pooled Decode template below as `run_dp_template.sh` on the corresponding nodes. Fill in the local IP, network interface, KV port, and target and draft model paths, and replace `<PROFILER_OUTPUT_DIR>` with a writable profiling output directory.

        ```bash
        #!/usr/bin/env bash
        set -e

        # Start one Decode DP rank. The script requires $1-$7 and provides no defaults.
        # $1  Comma-separated local NPU IDs (0,1,2,3,4,5,6,7 here).
        # $2  API port for this rank (1-65535, launcher default 9000).
        # $3  Global Decode DP size (positive integer, 4 here).
        # $4  Global DP rank (0 to DP size minus 1, launcher starts at 0 by default).
        # $5  Decode master IP (use D0's IP on every rank).
        # $6  DP RPC port on D0 (1-65535, same on all ranks, launcher default 12345).
        # $7  TP size (number of visible NPUs, 8 here, launcher default 1).
        # Use distinct, free ports for the API, DP RPC and KV transfer on the same host.

        # launch_online_dp.py also passes $8 (PCP) and $9 (PP), both fixed at 1 here.
        if (( $# != 7 && $# != 9 )); then
            echo "Usage: bash $0 <npu_ids> <api_port> <dp_size> <dp_rank> <master_ip> <dp_rpc_port> <tp_size> [1 1]" >&2
            exit 2
        fi
        if (( $# == 9 )) && [[ $8 != 1 || $9 != 1 ]]; then
            echo "This Decode template requires --pcp-size 1 and --pp-size 1." >&2
            exit 2
        fi

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY

        nic_name="<DECODE_NIC_NAME>"
        local_ip="<DECODE_LOCAL_IP>"
        KV_PORT="<DECODE_KV_PORT>"
        ENGINE_ID="<DECODE_ENGINE_ID>"
        # Absolute local directory of the target checkpoint; see Section 3.1.
        MODEL_PATH="<YOUR_MODEL_PATH>"
        DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"

        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=2040
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_BUFFSIZE=800
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1
        export VLLM_KV_CACHE_LAYOUT=BLHNC

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":3,"draft_tensor_parallel_size":8,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
          "$DRAFT_MODEL_PATH"
        )"

        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0

        LOOKUP_RPC_PORT=0
        : "${MMC_LOCAL_CONFIG_PATH:?Load the node-specific pool environment before starting vLLM}"
        test -r "$MMC_LOCAL_CONFIG_PATH"
        export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"

        vllm serve "$MODEL_PATH" \
            --use-replayssm \
            --host 0.0.0.0 \
            --port "$2" \
            --data-parallel-size "$3" \
            --data-parallel-rank "$4" \
            --data-parallel-address "$5" \
            --data-parallel-rpc-port "$6" \
            --tensor-parallel-size "$7" \
            --decode-context-parallel-size 8 \
            --prefill-context-parallel-size 1 \
            --pipeline-parallel-size 1 \
            --block-size 1536 \
            --cp-kv-cache-interleave-size 512 \
            --served-model-name kimi-k3.1-pro \
            --allowed-local-media-path / \
            --trust-remote-code \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --enable-expert-parallel \
            --max-num-seqs 64 \
            --max-model-len 1048576 \
            --max-num-batched-tokens 768 \
            --gpu-memory-utilization 0.92 \
            --enable-prefix-caching \
            --kv-cache-dtype fp8 \
            --quantization ascend \
            --attention_config.indexer_kv_dtype fp8 \
            --tokenizer-mode kimi_k3 \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --mm-processor-cache-gb 0 \
            --mm-encoder-tp-mode data \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --additional-config '{"enable_mlapo":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
            --profiler-config '{"profiler":"torch","torch_profiler_dir":"<PROFILER_OUTPUT_DIR>","torch_profiler_with_stack":false}' \
            --kv-transfer-config '{
                "kv_connector": "MultiConnector",
                "kv_role": "kv_consumer",
                "engine_id": "'"$ENGINE_ID"'",
                "kv_port": "'"$KV_PORT"'",
                "kv_connector_extra_config": {
                    "connectors": [
                        {
                            "kv_connector": "MooncakeConnectorV2",
                            "kv_role": "kv_consumer",
                            "kv_port": "'"$KV_PORT"'",
                            "kv_connector_extra_config": {
                                "prefill": {
                                    "pp_layer_partition": "24,24,24,21",
                                    "pp_size": 4,
                                    "pcp_size": 8,
                                    "dcp_size": 8,
                                    "dp_size": 1,
                                    "tp_size": 1
                                },
                                "decode": {
                                    "dp_size": 4,
                                    "pp_size": 1,
                                    "pcp_size": 1,
                                    "dcp_size": 8,
                                    "tp_size": 8
                                }
                            }
                        },
                        {
                            "kv_connector": "AscendStoreConnector",
                            "kv_role": "kv_consumer",
                            "kv_connector_extra_config": {
                                "backend": "memcache",
                                "use_layerwise": false,
                                "lookup_rpc_port": "'"$LOOKUP_RPC_PORT"'"
                            }
                        }
                    ]
                }
            }' \
            --speculative-config "$SPECULATIVE_CONFIG"
        ```

#### 5.3.6 Start the Engines and Proxy {: #536-start-the-engines-and-proxy}

=== "A3 series"

    Before starting pooled engines, ensure MetaService and all 12 standalone providers are ready. Use the pooled templates in this section, which load `runtime_env.sh` and the client configuration. Keep A3 Prefill `<PREFILL_DP_RPC_PORT>` identical on all four P nodes and distinct from `MASTER_PORT`; Prefill DP rank remains `0`.

    **Start Prefill (P0–P3)**

    Save the matching Prefill template as `run_dp_template.sh` on each P node, fill in its variables, and run it directly without positional arguments. This deployment uses DP=1 and PP=4 on Prefill, with one PP stage per node.

    On A3, Prefill uses TP1, PCP16, and DCP16, with 16 NPU devices per node.

    ```bash
    bash run_dp_template.sh
    ```

    | Prefill script variable | Configuration |
    |---|---|
    | `NODE_RANK` | Set to `0, 1, 2, 3` on P0–P3 respectively; this is the PP node rank. |
    | `MASTER_ADDR` | Use the P0 IP on all four P nodes. |
    | `MASTER_PORT` | Use the same Prefill master port on all four P nodes. |
    | `PREFILL_DP_RPC_PORT` | Use the same DP RPC port on all four P nodes, distinct from `MASTER_PORT`. The reference uses `16341`. |
    | `API_PORT` | Set to `29088` on all four nodes and register the P0 IP and port with the Proxy. P1–P3 use `--headless` and do not expose an API service. |

    The template automatically adds `--headless` on P1–P3. Start P0 before P1–P3, keeping model paths, layer partitioning, and parallelism settings consistent across all four P nodes.

    **Start Decode (D0–D7)**

    Deploy `launch_online_dp.py` on the D nodes and save the matching Decode template as `run_dp_template.sh` in the same directory. Run the following command from that directory on each Decode node to start 16 local data-parallel ranks, one per NPU.

    D0–D7 form a single DP128 instance with TP1 and DCP1. Leave the launcher’s PCP and PP settings at their defaults.

    ```bash
    python launch_online_dp.py \
        --dp-size 128 \
        --tp-size 1 \
        --dp-size-local 16 \
        --dp-rank-start '<DECODE_DP_RANK>' \
        --dp-address '<DECODE_MASTER_IP>' \
        --dp-rpc-port '<DECODE_DP_RPC_PORT>' \
        --vllm-start-port '<DECODE_API_PORT>'
    ```

    Set `<DECODE_DP_RANK>` to the starting rank `0, 16, 32, 48, 64, 80, 96, 112` on D0–D7 respectively. Use the D0 IP for `<DECODE_MASTER_IP>`, `16331` for `<DECODE_DP_RPC_PORT>` and `29000` for `<DECODE_API_PORT>` on every host. The launcher assigns ports `29000–29015` to devices `0–15`. Start D0 before D1–D7.

    The launcher still passes Decode arguments `$1`–`$7`: device list, API port, DP size, DP rank, Decode master IP, DP RPC port, and TP size. Configure master addresses and ports separately for P and D, and register the actual API endpoints with the Proxy.

    Set `lookup_rpc_port` to `0` on both roles. The local IPC path includes the DP index, so ranks on one host can share this identifier. Use separate Mooncake KV base ports (`33100` for Prefill and `28500` for Decode).

    Once P0 and all 128 Decode APIs are ready, use the A3 load-balancing proxy command in [Section 5.4.2](#542-start-the-engines-and-proxy) with **only P0** as the prefiller. Replace the two Prefill options with `--prefiller-hosts '<P0_IP>' --prefiller-ports 29088`. Keep the decoder loop over D0–D7 and ports `29000–29015`. Clients use `kimi-k3.1-pro` through the Proxy.

    | Setting | A3 pooled Prefill | A3 pooled Decode |
    |---|---|---|
    | DP / TP / PP | `1 / 1 / 4` | `128 / 1 / 1` |
    | PCP / DCP | `16 / 16` | `1 / 1` |
    | Maximum model length | `1048576` | `1048576` |
    | Block size | `768` | `768` |
    | `VLLM_KV_CACHE_LAYOUT` | `BLHNC` | `BLHNC` |
    | Main / indexer cache dtype | `int8 / int8` | `int8 / int8` |
    | Batched tokens / maximum sequences | `8192 / 32` | `128 / 8` |
    | GPU memory utilization | `0.90` | `0.92` |
    | Graph mode | Eager | `FULL_DECODE_ONLY` |
    | DSpark tokens / draft TP | `3 / 1` | `3 / 1` |
    | Draft cache / eager | `bfloat16 / true` | `bfloat16 / false` |
    | `enable_shared_expert_dp` | `true` | `false` |
    | Shared-expert overlap / MLAPO | `false` / not explicitly set | `true / true` |
    | Allocator expandable segments | `True` | Not explicitly set |
    | Pool backend / layerwise | `memcache / false` | `memcache / false` |
    | Prefix cache | Enabled | Disabled |
    | Pool role | `kv_producer` | `kv_consumer` |

    Pooled PD uses the same 4P+8D layout as the 1M deployment in [Section 5.2](#52-long-context). The pooled templates in [Section 5.3.5](#535-create-the-engine-templates) load the Memcache environment and client configuration and add `AscendStoreConnector` on both Prefill and Decode.

=== "950DT Products"

    Start [MetaService](#533-start-metaservice). In each P/D launch shell, load the MF runtime and select the [local configuration](#532-prepare-the-memcache-configuration-files):

    ```bash
    source '<MEMCACHE_CONFIG_DIR>/runtime_env.sh'
    export MMC_LOCAL_CONFIG_PATH='<ABSOLUTE_NODE_CONFIG_PATH>/mmc-local.conf'
    ```

    In the same shells, run the pooled Prefill script with Bash on P0–P3 and the Decode Python launcher on D0–D3. Use the arguments and Proxy command from [Section 5.1.2](#512-start-the-engines-and-proxy).

    Keep `--max-model-len 1048576` on both roles. P1–P3 use `--headless`. Register only P0 and the four Decode APIs with the Proxy.

#### 5.3.7 Verify the Pool and Model Service {: #537-verify-the-pool-and-model-service}

=== "A3 series"

    The registered capacities below assume the reference configuration of 1 GiB per provider. After changing DRAM capacity, verify registration against the actual configuration rather than a fixed 12 GiB total.


    Check the current provider PID and its current initialization log on every node. Query the configured MetaService, bypassing HTTP proxies:

    ```bash
    curl --noproxy '*' -fsS --max-time 10 \
        'http://<META_SERVICE_IP>:8099/metrics' \
        | grep -E '^memcache_(segment_capacity_bytes|total_capacity_bytes)'
    ```

    With 12 providers, expect 12 DRAM segments of 1 GiB each and a total of 12 GiB. Memcache assigns registration ranks dynamically, so a segment rank can differ from its P/D rank. MetaService metrics establish provider registration and capacity, not model-side cache hits.

    After the engines and Proxy are ready, send the text and multimodal requests in [Section 6](#6-functional-verification) using `kimi-k3.1-pro`. Inspect the active engine configuration for `MultiConnector`, `backend=memcache`, and the client `MMC_LOCAL_CONFIG_PATH`. Confirm `use_layerwise=false` on both roles. Repeat a request with the same sufficiently long prefix and correlate the engine's external-cache lookup/load/save logs or metrics with the request and the returned output. Prefill still uses local prefix caching, so a faster repeated request alone does not prove a Memcache hit.

    Validate model-side pool reuse, output correctness, and accuracy before recording the deployment as accepted. Measure performance separately with the same runtime, topology, and cache state. Starting the provider or passing `bash -n` does not establish those results.

=== "950DT Products"

    Check MetaService and P/D worker logs for registration, effective DRAM capacity and local SSD initialization. Verify the local configuration path and both connectors on each role, including `backend=memcache`, `use_layerwise=false` and `lookup_rpc_port=0`. With synthetic acceptance disabled, repeat a request through the Proxy and check external cache hit metrics and output correctness. Registration alone does not prove cache reuse.

### 5.4 High-Throughput PD Configuration {: #54-high-throughput-decode}

Both platforms use direct KV transfer from Prefill to Decode with a 1M context limit (`--max-model-len 1048576`). The limit includes input and output tokens. Reserve space for the generated response.

Atlas 800I A3 uses 16 model nodes (8P+8D) and 950DT Products uses 12 (4P+8D). Select your platform for the [engine templates](#541-create-the-engine-templates) and [startup commands](#542-start-the-engines-and-proxy).

#### 5.4.1 Create the Engine Templates {: #541-create-the-engine-templates}

=== "A3 series"

    Use 16 Atlas 800I A3 hosts with 16 logical NPUs each. P0–P3 and P4–P7 form two independent Prefill instances. Both send KV directly to a single Decode instance on D0–D7 through `MooncakeConnectorV2`. This configuration does not require a Memcache pool.

    Each Prefill instance uses **DP1 / PP4 / PCP16 / TP1 / DCP16** with layer partition `24,24,24,21`. Decode uses **DP128 / TP1 / DCP1** with 16 ranks per host. The seven components in `finegrained_tp_config` use local TP16. Both roles use INT8 attention and indexer caches and DSpark with draft TP1 and three speculative tokens.

    Use the target and draft checkpoints from [Section 3.1](#31-model-weights) on all hosts. Replace `<YOUR_DRAFT_MODEL_PATH>` in both templates. Before starting the Decode containers, check the [shared memory requirements](../../user_guide/feature_guide/preempt_offload_connector.md#docker-shared-memory) for `PreemptOffloadConnector`. Restrict `--allowed-local-media-path /` to a trusted media directory or omit it before exposing the API.

    === "Prefill"

        Save the following script as `run_dp_template.sh` on P0–P7. Fill in the local IP, NIC, and ports. Set the master address and node rank separately for each four-node group as shown in [Section 5.4.2](#542-start-the-engines-and-proxy).

        ```bash
        #!/usr/bin/env bash
        set -euo pipefail

        API_PORT="<PREFILL_API_PORT>"
        NODE_RANK="<PREFILL_NODE_RANK>"
        MASTER_ADDR="<PREFILL_MASTER_IP>"
        MASTER_PORT="<PREFILL_MASTER_PORT>"
        PREFILL_DP_RPC_PORT='<PREFILL_DP_RPC_PORT>'
        headless_args=()
        if (( NODE_RANK > 0 )); then
            headless_args=(--headless)
        fi

        KV_PORT='<PREFILL_KV_PORT>'
        nic_name='<PREFILL_NIC_NAME>'
        local_ip='<PREFILL_LOCAL_IP>'

        unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY
        unset LD_PRELOAD HCCL_OP_EXPANSION_MODE VLLM_PP_LAYER_PARTITION

        export HCCL_IF_IP="$local_ip"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export HCCL_BUFFSIZE=2048
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_IF_BASE_PORT='<PREFILL_HCCL_BASE_PORT>'
        export HCCL_HOST_SOCKET_PORT_RANGE='<PREFILL_HCCL_PORT_RANGE>'
        export HCCL_NPU_SOCKET_PORT_RANGE=auto
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export PYTHONHASHSEED=0
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export VLLM_SSM_CONV_STATE_LAYOUT=SD
        export VLLM_KV_CACHE_LAYOUT=BLHNC
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export VLLM_HOST_IP="$local_ip"
        export VLLM_PP_LAYER_PARTITION="24,24,24,21"
        export FLA_STABLE_DEBUG_DESC=0

        vllm serve '/root/.cache/Kimi-K3.1-Pro-w4a8' \
            --host 0.0.0.0 \
            --port "$API_PORT" \
            --quantization ascend \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --data-parallel-size "1" \
            --pipeline-parallel-size 4 \
            --prefill-context-parallel-size 16 \
            --decode-context-parallel-size 16 \
            --nnodes 4 \
            --node-rank "$NODE_RANK" \
            "${headless_args[@]}" \
            --distributed-executor-backend mp \
            --data-parallel-backend mp \
            --data-parallel-size-local 1 \
            --data-parallel-address "$MASTER_ADDR" \
            --data-parallel-rpc-port "$PREFILL_DP_RPC_PORT" \
            --master-addr "$MASTER_ADDR" \
            --master-port "$MASTER_PORT" \
            --tensor-parallel-size 1 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name kimi-k3.1-pro \
            --max-model-len 1048576 \
            --max-num-batched-tokens 8192 \
            --max-num-seqs 32 \
            --enforce-eager \
            --trust-remote-code \
            --gpu-memory-utilization 0.90 \
            --block-size 768 \
            --kv-cache-dtype int8 \
            --attention_config.indexer_kv_dtype int8 \
            --speculative-config '{"method":"dspark","model":"<YOUR_DRAFT_MODEL_PATH>","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","enforce_eager":true}' \
            --mm-encoder-tp-mode data \
            --mm-processor-cache-gb 1 \
            --skip-mm-profiling \
            --enable-prefix-caching \
            --use-replayssm \
            --allowed-local-media-path / \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
            --limit-mm-per-prompt '{"vision_chunk":2}' \
            --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "kv_role": "kv_producer",
              "kv_connector_extra_config": {
                "connectors": [
                  {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_producer",
                    "kv_port": '"$KV_PORT"',
                    "kv_connector_extra_config": {
                      "prefill": {
                        "dp_size": 1,
                        "tp_size": 1,
                        "pp_size": 4,
                        "pcp_size": 16,
                        "dcp_size": 16,
                        "pp_layer_partition": "24,24,24,21"
                      },
                      "decode": {
                        "dp_size": 128,
                        "tp_size": 1,
                        "pp_size": 1,
                        "pcp_size": 1,
                        "dcp_size": 1
                      }
                    }
                  }
                ]
              }
            }'
        ```

    === "Decode"

        Save the following script as `run_dp_template.sh` on D0–D7 alongside `launch_online_dp.py` from [Section 5.1.2](#512-start-the-engines-and-proxy). Fill in the local IP and NIC, and set `<DECODE_KV_PORT>` to `33500`.

        ```bash
        #!/usr/bin/env bash
        set -euo pipefail

        # Start one Decode DP rank. The script requires $1-$7 and provides no defaults.
        # $1  One local NPU ID (0–15 on each host).
        # $2  API port for this rank (1-65535, launcher default 9000).
        # $3  Global Decode DP size (positive integer, 128 here).
        # $4  Global DP rank (0 to DP size minus 1, launcher starts at 0 by default).
        # $5  Decode master IP (use D0's IP on every rank).
        # $6  DP RPC port on D0 (1-65535, same on all ranks, launcher default 12345).
        # $7  TP size (number of visible NPUs, 1 here, launcher default 1).
        # Use distinct, free ports for the API, DP RPC and KV transfer on the same host.

        # launch_online_dp.py also passes $8 (PCP) and $9 (PP), both fixed at 1 here.
        if (( $# != 7 && $# != 9 )); then
            echo "Usage: bash $0 <npu_ids> <api_port> <dp_size> <dp_rank> <master_ip> <dp_rpc_port> <tp_size> [1 1]" >&2
            exit 2
        fi
        if (( $# == 9 )) && [[ $8 != 1 || $9 != 1 ]]; then
            echo "This Decode template requires --pcp-size 1 and --pp-size 1." >&2
            exit 2
        fi

        KV_PORT='<DECODE_KV_PORT>'
        nic_name='<DECODE_NIC_NAME>'
        local_ip='<DECODE_LOCAL_IP>'

        unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY
        unset LD_PRELOAD VLLM_PP_LAYER_PARTITION
        engine_id="kimi-k31-d-$4"

        export HCCL_IF_IP="$local_ip"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export HCCL_OP_EXPANSION_MODE=AIV
        export HCCL_BUFFSIZE=500
        export HCCL_CONNECT_TIMEOUT=1200
        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export PYTHONHASHSEED=0
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export VLLM_SSM_CONV_STATE_LAYOUT=SD
        export VLLM_KV_CACHE_LAYOUT=BLHNC
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export VLLM_HOST_IP="$local_ip"
        export FLA_STABLE_DEBUG_DESC=0

        vllm serve '/root/.cache/Kimi-K3.1-Pro-w4a8' \
            --host 0.0.0.0 \
            --port "$2" \
            --quantization ascend \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --data-parallel-size "$3" \
            --data-parallel-size-local 1 \
            --data-parallel-rank "$4" \
            --data-parallel-address "$5" \
            --data-parallel-rpc-port "$6" \
            --distributed-executor-backend mp \
            --tensor-parallel-size "$7" \
            --pipeline-parallel-size 1 \
            --prefill-context-parallel-size 1 \
            --decode-context-parallel-size 1 \
            --block-size 768 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name kimi-k3.1-pro \
            --max-model-len 1048576 \
            --max-num-batched-tokens 128 \
            --max-num-seqs 8 \
            --trust-remote-code \
            --gpu-memory-utilization 0.92 \
            --kv-cache-dtype int8 \
            --attention_config.indexer_kv_dtype int8 \
            --speculative-config '{"method":"dspark","model":"<YOUR_DRAFT_MODEL_PATH>","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","enforce_eager":false}' \
            --mm-encoder-tp-mode data \
            --mm-processor-cache-gb 1 \
            --skip-mm-profiling \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --no-enable-prefix-caching \
            --enable-eplb \
            --eplb-config.window_size 512 \
            --eplb-config.step_interval 1024 \
            --eplb-config.num_redundant_experts 128 \
            --use-replayssm \
            --allowed-local-media-path / \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":16,"gproj_tensor_parallel_size":16,"oproj_tensor_parallel_size":16,"mlp_tensor_parallel_size":16,"shared_expert_tensor_parallel_size":16,"embedding_tensor_parallel_size":16,"lmhead_tensor_parallel_size":16},"enable_shared_expert_dp":false,"enable_mlapo":true,"multistream_overlap_shared_expert":true,"enable_force_eplb":false,"scheduler_config":{"recompute_scheduler_enable":true},"eplb_config":{"mode":"dynamic"}}' \
            --limit-mm-per-prompt '{"vision_chunk":2}' \
            --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "engine_id": "'"$engine_id"'",
              "kv_role": "kv_consumer",
              "kv_connector_extra_config": {
                "connectors": [
                  {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_consumer",
                    "kv_port": '"$KV_PORT"',
                    "kv_connector_extra_config": {
                      "transfer_max_workers": 4,
                      "prefill": {
                        "dp_size": 1,
                        "tp_size": 1,
                        "pp_size": 4,
                        "pcp_size": 16,
                        "dcp_size": 16,
                        "pp_layer_partition": "24,24,24,21"
                      },
                      "decode": {
                        "dp_size": 128,
                        "tp_size": 1,
                        "pp_size": 1,
                        "pcp_size": 1,
                        "dcp_size": 1
                      }
                    }
                  },
                  {
                    "kv_connector": "PreemptOffloadConnector",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {"cpu_bytes_to_use_per_rank": 4294967296}
                  }
                ]
              }
            }'
        ```

=== "950DT Products"

    This high-throughput PD configuration uses one four-host Prefill instance and one eight-host Decode instance on 950DT Products, with eight NPUs per host and twelve model hosts in total. Prefill follows the 1M configuration in [Section 5.2](#52-long-context): **DP1 / PP4 / PCP8 / DCP8 / TP1**, with layer partition `24,24,24,21`. Decode uses **DP64 / TP1 / EP64 / DCP1 / PCP1 / PP1**, with eight local DP ranks per host. Its seven `finegrained_tp_config` components use local TP8 across each host's DP ranks; the standard `--tensor-parallel-size` remains `1`.

    Prepare the model environment and W4A8_MXFP target and compatible DSpark draft checkpoints as described in [Section 3](#3-prerequisites) and [Section 4](#4-installation). This Decode configuration receives KV through `MooncakeConnectorV2` and uses `PreemptOffloadConnector` with the recompute scheduler, following the [fine-grained TP requirements](../../user_guide/feature_guide/Fine_grained_TP.md#preconditions-for-o_proj-mlp-tp). See the [preempt offload guide](../../user_guide/feature_guide/preempt_offload_connector.md#docker-shared-memory) for host memory and container shared-memory sizing.

    === "Prefill"

        For the high-throughput deployment in Section 5.4, use the complete Prefill script below and save it as `run_ep64_prefill.sh` on P0–P3. The script uses the same Prefill parallelism and 1M context length as the 950DT example in [Section 5.2.1](#521-create-the-engine-templates). It uses `--max-num-batched-tokens 16384` and sets the connector's `decode` topology to DP64 / TP1 / DCP1. Fill in the Prefill IP, NIC, `KV_PORT`, engine ID, target and draft paths, and `<PROFILER_OUTPUT_DIR>`. Set `NODE_RANK` to `0`, `1`, `2`, or `3`, use the P0 address for `MASTER_ADDR`, and use the same `MASTER_PORT` on all four P hosts. `API_PORT` is the P0 API port used by the Proxy.

        ```bash
        #!/usr/bin/env bash
        set -e

        API_PORT="<PREFILL_API_PORT>"
        NODE_RANK="<PREFILL_NODE_RANK>"
        MASTER_ADDR="<PREFILL_MASTER_IP>"
        MASTER_PORT="<PREFILL_MASTER_PORT>"

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY

        nic_name="<PREFILL_NIC_NAME>"
        local_ip="<PREFILL_LOCAL_IP>"
        KV_PORT="<PREFILL_KV_PORT>"
        ENGINE_ID="<PREFILL_ENGINE_ID>"
        # Absolute local directory of the target checkpoint; see Section 3.1.
        MODEL_PATH="<YOUR_MODEL_PATH>"
        DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"

        headless_args=()
        if (( NODE_RANK > 0 )); then
            headless_args=(--headless)
        fi

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export VLLM_ENGINE_READY_TIMEOUT_S=7200
        export HCCL_EXEC_TIMEOUT=2040
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_BUFFSIZE=2000
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":4,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
          "$DRAFT_MODEL_PATH"
        )"

        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0
        export VLLM_PP_LAYER_PARTITION=24,24,24,21
        export VLLM_SSM_CONV_STATE_LAYOUT=SD
        export VLLM_KV_CACHE_LAYOUT=BLHNC

        vllm serve "$MODEL_PATH" \
            --use-replayssm \
            --host 0.0.0.0 \
            --port "$API_PORT" \
            --distributed-executor-backend mp \
            --data-parallel-backend mp \
            --data-parallel-size "1" \
            --tensor-parallel-size "1" \
            --prefill-context-parallel-size 8 \
            --decode-context-parallel-size 8 \
            --nnodes 4 \
            --node-rank "$NODE_RANK" \
            --master-addr "$MASTER_ADDR" \
            --master-port "$MASTER_PORT" \
            --pipeline-parallel-size 4 \
            "${headless_args[@]}" \
            --block-size 1536 \
            --cp-kv-cache-interleave-size 128 \
            --served-model-name kimi-k3.1-pro \
            --allowed-local-media-path / \
            --trust-remote-code \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --enable-expert-parallel \
            --max-num-seqs 64 \
            --max-model-len 1048576 \
            --max-num-batched-tokens 16384 \
            --gpu-memory-utilization 0.85 \
            --enable-prefix-caching \
            --kv-cache-dtype fp8 \
            --quantization ascend \
            --attention_config.indexer_kv_dtype fp8 \
            --tokenizer-mode kimi_k3 \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --mm-processor-cache-gb 0 \
            --mm-encoder-tp-mode data \
            --enforce-eager \
            --additional-config '{"enable_mlapo":false,"enable_flashcomm1":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_force_eplb":false}' \
            --profiler-config '{"profiler":"torch","torch_profiler_dir":"<PROFILER_OUTPUT_DIR>","torch_profiler_with_stack":false}' \
            --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_producer",
                "kv_port": "'"$KV_PORT"'",
                "engine_id": "'"$ENGINE_ID"'",
                "kv_connector_extra_config": {
                    "prefill": {
                        "pp_size": 4,
                        "pcp_size": 8,
                        "dcp_size": 8,
                        "dp_size": 1,
                        "tp_size": 1
                    },
                    "decode": {
                        "dp_size": 64,
                        "pp_size": 1,
                        "pcp_size": 1,
                        "dcp_size": 1,
                        "tp_size": 1
                    }
                }
            }' \
            --speculative-config "$SPECULATIVE_CONFIG"
        ```

    === "Decode"

        Save the following script as `run_ep64_decode.sh` on each D host. Replace the local IP, NIC, Decode master IP, and model-path placeholders. Use the same master address and RPC port on all eight hosts. Each process sees one NPU and serves one global DP rank. Each rank reserves 4 GiB of host memory for preemption offload (32 GiB per host).

        Keep `enable_force_eplb=false` for inference and accuracy checks. Set it to `true` only for synthetic routing benchmarks, since it replaces the model's routing decisions.

        ```bash
        #!/usr/bin/env bash
        set -euo pipefail

        NODE_RANK="${1:?Usage: bash run_ep64_decode.sh <node-index-0-7>}"
        if [[ ! "$NODE_RANK" =~ ^[0-7]$ ]]; then
            printf 'Decode node index must be between 0 and 7.\n' >&2
            exit 2
        fi
        FIRST_DP_RANK=$((NODE_RANK * 8))
        local_ip="<LOCAL_IP>"
        nic_name="<NIC_NAME>"
        MASTER_ADDR="<DECODE_MASTER_IP>"
        MODEL_PATH="<YOUR_MODEL_PATH>"
        DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"

        unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY
        unset ALL_PROXY all_proxy VLLM_PP_LAYER_PARTITION
        unset no_proxy NO_PROXY
        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export VLLM_ENGINE_READY_TIMEOUT_S=7200
        export HCCL_EXEC_TIMEOUT=2040
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_BUFFSIZE=512
        export HCCL_OP_EXPANSION_MODE=CCU_SCHED
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0
        export VLLM_SSM_CONV_STATE_LAYOUT=SD
        export VLLM_KV_CACHE_LAYOUT=HND
        export VLLM_WORKER_MULTIPROC_METHOD=spawn
        export VLLM_RANDOMIZE_DP_DUMMY_INPUTS=0
        export MC_TRANSFER_TIMEOUT=180
        export ASCEND_CONNECT_TIMEOUT=60000
        export ASCEND_TRANSFER_TIMEOUT=30000
        export ASCEND_THREAD_POOL_SIZE=32

        SPECULATIVE_CONFIG="$(
            printf \
            '{"method":"dspark","model":"%s","num_speculative_tokens":4,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
            "$DRAFT_MODEL_PATH"
        )"

        start_rank() {
            local DP_RANK=$((FIRST_DP_RANK + $1))
            local API_PORT=$((18564 + $1))
            export ASCEND_RT_VISIBLE_DEVICES="$1"
            vllm serve "$MODEL_PATH" \
                --host 0.0.0.0 \
                --port "$API_PORT" \
                --distributed-executor-backend mp \
                --data-parallel-backend mp \
                --data-parallel-address "$MASTER_ADDR" \
                --data-parallel-rpc-port 22564 \
                --data-parallel-size 64 \
                --data-parallel-size-local 1 \
                --data-parallel-rank "$DP_RANK" \
                --api-server-count 1 \
                --tensor-parallel-size 1 \
                --decode-context-parallel-size 1 \
                --prefill-context-parallel-size 1 \
                --pipeline-parallel-size 1 \
                --enable-expert-parallel \
                --enable-ep-weight-filter \
                --safetensors-load-strategy lazy \
                --served-model-name kimi-k3.1-pro \
                --allowed-local-media-path / \
                --trust-remote-code \
                --max-num-seqs 10 \
                --max-model-len 1048576 \
                --max-num-batched-tokens 256 \
                --gpu-memory-utilization 0.90 \
                --no-enable-prefix-caching \
                --enable-prompt-tokens-details \
                --block-size 1536 \
                --kv-cache-dtype fp8 \
                --quantization ascend \
                --attention-config '{"indexer_kv_dtype":"fp8"}' \
                --tokenizer-mode kimi_k3 \
                --mm-processor-cache-gb 0 \
                --mm-encoder-tp-mode data \
                --skip-mm-profiling \
                --no-mm-device-do-normalize \
                --enable-auto-tool-choice \
                --reasoning-parser kimi_k3 \
                --tool-call-parser kimi_k3 \
                --use-replayssm \
                --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":50,"cudagraph_capture_sizes":[50]}' \
                --speculative-config "$SPECULATIVE_CONFIG" \
                --additional-config '{
                    "finegrained_tp_config": {
                        "qkv_iproj_tensor_parallel_size": 8,
                        "gproj_tensor_parallel_size": 8,
                        "oproj_tensor_parallel_size": 8,
                        "mlp_tensor_parallel_size": 8,
                        "embedding_tensor_parallel_size": 8,
                        "lmhead_tensor_parallel_size": 8,
                        "shared_expert_tensor_parallel_size": 8
                    },
                    "enable_force_eplb": false,
                    "enable_mlapo": true,
                    "enable_shared_expert_dp": false,
                    "multistream_overlap_shared_expert": true,
                    "scheduler_config": {
                        "recompute_scheduler_enable": true
                    }
                }' \
                --kv-transfer-config '{
                    "kv_connector": "MultiConnector",
                    "engine_id": "ep64-d-'"$DP_RANK"'",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {
                        "connectors": [
                            {
                                "kv_connector": "MooncakeConnectorV2",
                                "kv_role": "kv_consumer",
                                "kv_port": 31364,
                                "kv_connector_extra_config": {
                                    "prefill": {
                                        "dp_size": 1,
                                        "tp_size": 1,
                                        "pp_size": 4,
                                        "pcp_size": 8,
                                        "dcp_size": 8
                                    },
                                    "decode": {
                                        "dp_size": 64,
                                        "tp_size": 1,
                                        "pp_size": 1,
                                        "pcp_size": 1,
                                        "dcp_size": 1
                                    }
                                }
                            },
                            {
                                "kv_connector": "PreemptOffloadConnector",
                                "kv_role": "kv_consumer",
                                "kv_connector_extra_config": {
                                    "cpu_bytes_to_use_per_rank": 4294967296
                                }
                            }
                        ]
                    }
                }'
        }

        pids=()
        for device in {0..7}; do
            start_rank "$device" &
            pids+=("$!")
        done
        status=0
        for pid in "${pids[@]}"; do
            wait "$pid" || status=$?
        done
        exit "$status"
        ```

#### 5.4.2 Start the Engines and Proxy {: #542-start-the-engines-and-proxy}

=== "A3 series"

    **Start Prefill (P0–P7)**

    Start both Prefill instances manually. Run the script directly on each P node without positional arguments.

    Apply the table separately to P0–P3 and P4–P7. Set the Prefill KV port to `33100` and the HCCL base port to `45000` (range `45000-45511`).

    ```bash
    bash run_dp_template.sh
    ```

    | Prefill script variable | Configuration |
    |---|---|
    | `NODE_RANK` | Set to `0, 1, 2, 3` within each group (P0–P3 and P4–P7). |
    | `MASTER_ADDR` | Use the P0 IP on P0–P3 and the P4 IP on P4–P7. |
    | `MASTER_PORT` | Set to `29501` on all four nodes in each group. |
    | `PREFILL_DP_RPC_PORT` | Set to `16341` on all four nodes in each group. |
    | `API_PORT` | Set to `29088`. Only P0 and P4 expose an API. |

    The template automatically adds `--headless` on P1–P3 and P5–P7. Start P0 and P4 before their peers, keeping model paths, layer partitioning, and parallelism settings consistent across both groups.

    **Start Decode (D0–D7)**

    Run the following command on each Decode node from the directory containing both scripts. Use the high-throughput Decode template from [Section 5.4.1](#541-create-the-engine-templates). Leave the launcher’s PCP and PP settings at their defaults.

    ```bash
    python launch_online_dp.py \
        --dp-size 128 \
        --tp-size 1 \
        --dp-size-local 16 \
        --dp-rank-start '<DECODE_DP_RANK>' \
        --dp-address '<DECODE_MASTER_IP>' \
        --dp-rpc-port '<DECODE_DP_RPC_PORT>' \
        --vllm-start-port '<DECODE_API_PORT>'
    ```

    Set `<DECODE_DP_RANK>` to the starting rank `0, 16, 32, 48, 64, 80, 96, 112` on D0–D7 respectively. Use the D0 IP for `<DECODE_MASTER_IP>`, `16331` for `<DECODE_DP_RPC_PORT>` and `29000` for `<DECODE_API_PORT>` on every host. The launcher assigns ports `29000–29015` to devices `0–15`. Start D0 before D1–D7.

    **Start the Proxy**

    Once the P0 and P4 APIs and all 128 Decode APIs are ready, run the following command in the configured environment on the Proxy node:


    ```bash
    DECODER_HOSTS=()
    DECODER_PORTS=()
    for decoder_ip in '<D0_IP>' '<D1_IP>' '<D2_IP>' '<D3_IP>' '<D4_IP>' '<D5_IP>' '<D6_IP>' '<D7_IP>'; do
        for ((port = 29000; port <= 29015; port++)); do
            DECODER_HOSTS+=("$decoder_ip")
            DECODER_PORTS+=("$port")
        done
    done

    python '<VLLM_ASCEND_SOURCE_DIR>/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py' \
        --host 0.0.0.0 \
        --port '<PROXY_PORT>' \
        --workers 1 \
        --prefiller-hosts '<P0_IP>' '<P4_IP>' \
        --prefiller-ports 29088 29088 \
        --decoder-hosts "${DECODER_HOSTS[@]}" \
        --decoder-ports "${DECODER_PORTS[@]}"
    ```

    Alternatively, use the MindIE-Motor Coordinator as the inference proxy for PD disaggregation.

    ```bash
    PROXY_PORT="<PROXY_PORT>"
    P0_IP="<P0_IP>"
    P4_IP="<P4_IP>"
    DECODE_ENDPOINTS=()
    for ip in '<D0_IP>' '<D1_IP>' '<D2_IP>' '<D3_IP>' '<D4_IP>' '<D5_IP>' '<D6_IP>' '<D7_IP>'; do
        DECODE_ENDPOINTS+=("$ip":{29000..29015})
    done

    python3 -m coord \
        --host 0.0.0.0 \
        --port "${PROXY_PORT}" \
        --prefill "${P0_IP}:29088;${P4_IP}:29088" \
        --decode "$(IFS=';'; echo "${DECODE_ENDPOINTS[*]}")"
    ```

    Send requests to the Proxy using `kimi-k3.1-pro`. Verify both text and multimodal requests as described in [Section 6](#6-functional-verification).

=== "950DT Products"

    **Start Prefill (P0–P3)**

    On each P host, edit the variables at the top of `run_ep64_prefill.sh`. Set the local IP, NIC, model paths, and ports for that host, and assign `NODE_RANK` as follows:

    | Prefill host | `NODE_RANK` |
    |---|---|
    | P0 | `0` |
    | P1 | `1` |
    | P2 | `2` |
    | P3 | `3` |

    Use the P0 IP for `MASTER_ADDR` and the same Prefill `MASTER_PORT` on all four P hosts. Set `API_PORT` to the Prefill API port that the Proxy will use for P0. Start P0 first, then P1–P3, running the following command directly on each host:

    ```bash
    bash run_ep64_prefill.sh
    ```

    The script automatically adds `--headless` on P1–P3. Only P0 exposes the Prefill API.

    **Start Decode (D0–D7)**

    Assign node indices `0` through `7` to the eight D hosts and run the script directly on each host, starting with the coordinator host at index `0`:

    ```bash
    # Set to this host's index: 0, 1, 2, 3, 4, 5, 6, or 7.
    NODE_RANK="<DECODE_NODE_INDEX>"
    bash run_ep64_decode.sh "$NODE_RANK"
    ```

    The starting DP ranks are `0, 8, 16, 24, 32, 40, 48, 56`, respectively. On every host, ports `18564` through `18571` serve the eight local ranks. Register all 64 Decode API endpoints with the Proxy. Each process sees only its assigned NPU.

    Both templates declare the same P/D topology and use block size `1536`, FP8 attention/indexer caches, and DSpark with draft TP1 and four speculative tokens. Use the same target and draft checkpoints on every P and D host.

    **Start the Proxy**

    After the P0 API and all 64 Decode APIs are ready, run the following command in the prepared environment on the Proxy host. Replace the source-directory, Proxy-port, P0-endpoint, and D0–D7 IP placeholders. The arrays register P0 as the Prefill endpoint and ports `18564` through `18571` on each D host as the 64 Decode endpoints.

    ```bash
    DECODER_IPS=(
        "<D0_IP>" "<D1_IP>" "<D2_IP>" "<D3_IP>"
        "<D4_IP>" "<D5_IP>" "<D6_IP>" "<D7_IP>"
    )
    DECODER_HOSTS=()
    DECODER_PORTS=()
    for decoder_ip in "${DECODER_IPS[@]}"; do
        for ((port = 18564; port <= 18571; port++)); do
            DECODER_HOSTS+=("$decoder_ip")
            DECODER_PORTS+=("$port")
        done
    done

    python '<VLLM_ASCEND_SOURCE_DIR>/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py' \
        --host 0.0.0.0 \
        --port '<PROXY_PORT>' \
        --workers 1 \
        --prefiller-hosts '<P0_IP>' \
        --prefiller-ports '<P0_API_PORT>' \
        --decoder-hosts "${DECODER_HOSTS[@]}" \
        --decoder-ports "${DECODER_PORTS[@]}"
    ```

    Alternatively, use the MindIE-Motor Coordinator as the inference proxy for PD disaggregation.

    ```bash
    PROXY_PORT="<PROXY_PORT>"
    P0_IP="<P0_IP>"
    P0_API_PORT="<P0_API_PORT>"
    DECODER_IPS=(
        "<D0_IP>" "<D1_IP>" "<D2_IP>" "<D3_IP>"
        "<D4_IP>" "<D5_IP>" "<D6_IP>" "<D7_IP>"
    )
    DECODE_ENDPOINTS=()
    for decoder_ip in "${DECODER_IPS[@]}"; do
        DECODE_ENDPOINTS+=("${decoder_ip}:18564,18565,18566,18567,18568,18569,18570,18571")
    done
    DECODE_INSTANCE=$(IFS=";"; printf "%s" "${DECODE_ENDPOINTS[*]}")

    python3 -m coord \
        --host 0.0.0.0 \
        --port "${PROXY_PORT}" \
        --prefill "${P0_IP}:${P0_API_PORT}" \
        --decode "${DECODE_INSTANCE}"
    ```

    Check the `/health` endpoint on each Decode API port. Send inference requests to the Proxy and verify text and multimodal requests using [Section 6](#6-functional-verification).

## 6 Functional Verification {: #6-functional-verification}

### 6.1 Text and Multimodal Requests {: #61-text-and-multimodal-requests}

Once the P/D engines and Proxy are ready, replace `<PROXY_IP>` and `<PROXY_PORT>` with the actual service address and the port used to start the Proxy. Both the request's `model` field and `--served-model-name` are `kimi-k3.1-pro`.

```bash
curl "http://<PROXY_IP>:<PROXY_PORT>/v1/models"

curl "http://<PROXY_IP>:<PROXY_PORT>/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "kimi-k3.1-pro",
    "messages": [{"role": "user", "content": "Introduce yourself in one sentence."}],
    "max_tokens": 1024
  }'
```

Image request example (replace `<IMAGE_URL_OR_DATA_URL>` with an accessible image URL or a valid image data URL):

```bash
curl "http://<PROXY_IP>:<PROXY_PORT>/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{
        "model": "kimi-k3.1-pro",
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "<IMAGE_URL_OR_DATA_URL>"}
                },
                {
                    "type": "text",
                    "text": "Describe the image."
                }
            ]
        }],
        "max_tokens": 1024,
        "temperature": 1.0,
        "top_p": 0.95
    }'
```

The request should return HTTP 200, with generated content in the response's `choices` field. For image requests, the response should match the image. If generation stops at the output token limit, adjust the output budget for the reasoning mode in use.

## 7 Accuracy Evaluation {: #7-accuracy-evaluation}

The following accuracy results were reported for Kimi K3.1 Pro with PD separation.

| Dataset | Version | Metric | Mode | Score (%) | Deployment |
|---|---|---|---|---|---|
| GPQA | - | accuracy | gen | 92.93 | 950DT Products, PD separation |
| MMMU-Pro | - | accuracy | gen | 83.75 | 950DT Products, PD separation |
| DeepSWE | - | accuracy | gen | 78.76 | 950DT Products, PD separation |
| GPQA | - | accuracy | gen | 93.94 | Atlas 800I A3, PD separation |
| MMMU-Pro | - | accuracy | gen | 83.06 | Atlas 800I A3, PD separation |
| DeepSWE | - | accuracy | gen | 75.22 | Atlas 800I A3, PD separation |

### 7.1 Using AISBench {: #71-using-aisbench}

1. Refer to the [AISBench guide](../../developer_guide/evaluation/using_ais_bench.md) to prepare the environment and evaluation configuration.
2. Run evaluation through the Proxy API and save the configuration, generated outputs, and evaluation report.
3. When comparing results, keep the model and tokenizer revisions, chat template, sampling settings, output length, dataset, and evaluation-tool version fixed.

## 8 Performance Evaluation {: #8-performance-evaluation}

### 8.1 Using AISBench {: #81-using-aisbench}

Refer to the [AISBench performance evaluation guide](../../developer_guide/evaluation/using_ais_bench.md#execute-performance-evaluation) to prepare the environment and test configuration.

### 8.2 Using vLLM Benchmark {: #82-using-vllm-benchmark}

The following minimal random-text benchmark sends 16 requests through the Proxy with concurrency 1, 1024 input tokens, and 128 output tokens. Replace the service address with the actual Proxy endpoint, set `<LOCAL_MODEL_PATH>` to the platform checkpoint directory accessible to the benchmark client, and choose a writable results directory.

```bash
vllm bench serve \
    --base-url 'http://<PROXY_IP>:<PROXY_PORT>' \
    --endpoint /v1/completions \
    --model kimi-k3.1-pro \
    --tokenizer '<LOCAL_MODEL_PATH>' \
    --tokenizer-mode kimi_k3 \
    --trust-remote-code \
    --dataset-name random \
    --random-input-len 1024 \
    --random-output-len 128 \
    --num-prompts 16 \
    --max-concurrency 1 \
    --request-rate inf \
    --ignore-eos \
    --seed 0 \
    --save-result \
    --result-dir '<BENCHMARK_RESULT_DIR>'
```

After a successful run, check that 16 requests succeeded and record request throughput (requests/s), output-token throughput (tokens/s), time to first token (TTFT, ms), and time per output token after the first (TPOT, ms). Result files are saved under `--result-dir`. This small workload verifies the benchmark procedure; adjust lengths, concurrency, and request count to represent the target workload.

See the [vLLM Benchmark guide](../../developer_guide/performance_and_debug/performance_benchmark.md) for more parameters, and check options using `vllm bench serve --help` from the installed version. Keep test data, concurrency, lengths, cache state, and metric definitions consistent when comparing results, and save the commands used.

## 9 Performance Tuning {: #9-performance-tuning}

### 9.1 Recommended Configurations {: #91-recommended-configurations}

Use the configurations in [Chapter 5, Online Service Deployment](#5-online-service-deployment) as the starting point for tuning. The optimal configuration depends on the workload and hardware environment.

### 9.2 Tuning Guide {: #92-tuning-guide}

Use the deployment settings above as a baseline. Adjust `max-model-len`, `max-num-seqs`, `max-num-batched-tokens`, and `gpu-memory-utilization` together for the target workload.

Refer to the [performance tuning guide](../../developer_guide/performance_and_debug/optimization_and_tuning.md) and [feature matrix](../../user_guide/support_matrix/feature_matrix.md) for additional guidance.

## 10 FAQ {: #10-faq}

For common environment, installation, and parameter questions, refer to the [public FAQ](../../faqs.md).

- **Q: Which multimodal inputs are supported by the current Kimi K3.1 Pro implementation?** A: This guide provides configuration and verification examples for image input. See [Section 6](#6-functional-verification).

- **Q: Which server options are required for Kimi K3.1 Pro reasoning and tool calling?** A: Configure `--tokenizer-mode`, `--enable-auto-tool-choice`, `--reasoning-parser`, and `--tool-call-parser` together. Use `kimi_k3` for the tokenizer and parsers on both A3 and 950DT Products.

- **Q: How should TP size be selected?** A: The attention-head count in the checkpoint must be divisible by TP size. TP also changes the KDA state layout and expert placement; check memory requirements and communication performance together.

- **Q: How is DSpark enabled in PD separation?** A: Prepare a DSpark draft checkpoint compatible with the target model on this platform and replace `<YOUR_DRAFT_MODEL_PATH>` in both templates with its local directory. Apply the role-specific `--speculative-config` from [Section 5.1](#51-pd-deployment), [Section 5.2](#52-long-context), [Section 5.3](#53-pooled-pd), or [Section 5.4](#54-high-throughput-decode). Keep the draft checkpoint and `num_speculative_tokens` identical on both sides, and retain `--enforce-eager` for the Prefill target model.

### Container Start Fails with a glibc Version Error {: #docker-runtime-glibc-faq }

{% include "getting_started/installation/ascend_docker_runtime_glibc_faq.inc.md" %}
