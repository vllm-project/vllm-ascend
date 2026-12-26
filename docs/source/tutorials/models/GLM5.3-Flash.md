# GLM-5.3-Flash

## 1 Introduction

!!! note

    The "PD Separation Deployment" mentioned in this document is provided only as an example/reference design to demonstrate the basic process of deploying Prefill and Decode in separated mode. It is not recommended for use in the production environment.

    **For the production environment on the customer side, [MindIE Motor](https://www.hiascend.com/document/detail/en/mindie/latest/quickstart/docs/en/user_guide/quick_start.md) + vLLM Ascend is recommended.**

[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) is the first natively multimodal model in the GLM-5 series. Built on a hybrid architecture that combines sparse and linear attention for the first time in the GLM series, it adopts Manifold-Constrained Hyper-Connections (mHC) and is trained on a 30T-token multimodal pre-training corpus. With 320B total parameters and only 18B active parameters, it outperforms GLM-5.2 across benchmarks and real-world workloads at one-tenth the price, while approaching Claude Opus 4.8 on coding and agentic benchmarks. GLM-5.3-Flash also supports controlling the thinking budget through the `reasoning_effort` parameter (`low`, `high`, `max`).

This document shows the main verification steps of the model, including supported features, feature configuration, environment preparation, single-node deployment, Prefill-Decode (PD) disaggregated deployment, multi-node deployment, and accuracy and performance evaluation.

`GLM-5.3-Flash` has been supported since **[vLLM Ascend v0.30.0](../../user_guide/release_notes.md#v0300-20261029)**. This guide uses **vLLM Ascend v0.34.0** on A3 series and 950DT&950PR products for Prefill-Decode (PD) disaggregation and KV cache pooling.

Section 4 lists the vLLM Ascend `{{ vllm_ascend_version }}` images for each platform.

Use the matching upstream vLLM revision for the selected vLLM Ascend version.
For source builds, use the upstream vLLM tag recorded in
`.github/vllm-release-tag.commit` at the selected vLLM Ascend release tag.

## 2 Supported Features

Refer to [Supported Features List](../../user_guide/support_matrix/supported_models.md) to get the model's supported feature matrix.

Refer to [Feature Guide](../../user_guide/feature_guide/index.md) to get the feature's configuration.

The deployment commands on this page use MTP for speculative decoding. On
A3, GLM-5.3-Flash also supports DFlash2 speculative decoding with
Model Runner V2: configure `"method": "dflash"` and use a matching
`DFlash2DraftModel` checkpoint. See
the [speculative decoding guide](../../user_guide/feature_guide/speculative_decoding.md)
for details.

A3 PD deployments use TP1/PCP16 on Prefill.
PD deployments on 950DT&950PR products and A2 series use TP1/PCP8 on Prefill. Decode uses PCP1.

The [A3 series PD example](#glm53-flash-5-3-a3) uses Prefill Context
Parallelism (PCP) and BF16 SSM state (`--mamba-ssm-cache-dtype bfloat16`).

With native KDA, enabling PCP shards the KDA attention heads and recurrent
state across the product of tensor parallel size and prefill context parallel
size. The KDA head count must be divisible by that product.

### INT8 KPool indexer cache on A3

Set `--attention-config.indexer_kv_dtype int8` to quantize the KPool indexer's
queries and compressed keys to INT8. This option is independent of
`--kv-cache-dtype`, which controls the main attention cache. The default `auto`
and explicit `bf16` retain the BF16 indexer path.

The INT8 path calls `torch.ops.cann_ops_transformer.pool_key_indexer` with
per-vector FP16 scales and requires an ops-transformer build that supports INT8
and requests with no completed pools. The 2026-10-31 A3 CANN 9.3.0
ops-transformer build provides this interface. Keys and scales share managed
cache pages so cache transport includes both. No separate indexer environment
variable is required.

### NoPE Prolog V3

On A2/A3, eligible dynamic W8A8 checkpoints automatically fuse the NoPE SFA
projections, normalization and INT8 KV-cache write with
`torch_npu.npu_mla_prolog_v3`. This path requires
a TorchNPU/CANN build that supports `rope_dim=0` for this operator.
The MLA down and query-up projections must be INT8; checkpoints that keep those
projections in BF16 retain native preprocessing. A BF16 indexer retains its original query
projection and normalization, whose cost remains part of the layer.
Use BF16 activations and INT8 KV cache in the serving command:

```shell
--dtype bfloat16 --kv-cache-dtype int8
```

Selection applies to prefill, decode and MTP calls on eligible NoPE SFA layers.
It requires D=256, Hckv=512 and Hcq=1536/2048. A5/MXFP8, C16, PCP, DCP and
other incompatible configurations retain native preprocessing. No additional
configuration switch is needed.

### Fused MC2 Mode 2 Requirements {: #glm53-fused-mc2-mode2 }

The PD examples set `enable_fused_mc2: 2` on Prefill to request CANN
MegaMoe. MegaMoe is selected only when both of the following hold:

- The `cann_ops_transformer` package is installed in the container.
- The model and parallel configuration is inside the MegaMoe range:
  the hidden size is in `[1024, 8192]` and a multiple of 512, the MoE
  intermediate size is in `[256, 4096]` and a multiple of 128, at least two
  EP ranks are used with `num_experts` divisible by the EP world size, the
  top-k is at most 16, and (when the checkpoint declares a MoE quantization
  type) that type is W8A8 or W4A8, either static or dynamic.

Otherwise the option falls back without stopping the service. When
`cann_ops_transformer` is missing, Prefill runs fused MC2 mode `1`
(dispatch-FFN-combine). When the package is present but the model
configuration is outside the range above, vLLM-Ascend logs
`MegaMoe is not supported for this model config; additional_config.enable_fused_mc2 will be set to 0`
at startup and Prefill runs without fused MC2. Check for that warning in the
service log before measuring Prefill performance.

## 3 Prerequisites

### 3.1 Model Weight

Download the checkpoint from ModelScope for the hardware shown below. Checkpoints for A3 series and 950DT&950PR products use different quantization formats. Use the checkpoint for your hardware. The scripts use `/root/.cache/modelscope/hub/models/vllm-ascend/<checkpoint-name>` as a local mount path, not as a download source. Preserve the exact case of the repository name when naming the local directory.

| Checkpoint | Hardware | Deployment | Download | Notes |
| --- | --- | --- | --- | --- |
| `GLM-5.3-Flash-w8a8-mxfp8` | 950DT&950PR products (96GB × 8 per node) | 1 node for colocated deployment on 950DT only. 2 nodes for PD on either product. | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) | Supports a W8A8C8 configuration: C8 is dynamic KV-cache quantization. Set `--kv-cache-dtype fp8` in the serving command to enable FP8 KV cache; no separate C8 checkpoint is required. |
| `GLM-5.3-Flash-w8a8` | A3 series (64GB × 16) | 1 node for single-node deployment; 2 nodes for PD | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8) | Supports a W8A8C8 configuration: C8 is dynamic KV-cache quantization. Set `--kv-cache-dtype int8` in the serving command to enable INT8 KV cache; no separate C8 checkpoint is required. |
| `GLM-5.3-Flash-w8a8` | A2 series (64GB × 8 per node) | 2 nodes for colocated deployment; 4 nodes for PD | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8) | / |

- You can use [msModelSlim](https://gitcode.com/Ascend/msmodelslim) to quantize the model directly.

The checkpoints linked above are already quantized and can be served directly. For self-quantization, follow the installation and command examples in the [msModelSlim quantization guide](https://www.hiascend.com/document/detail/en/mindstudio/2610/TITools/msModelSlim/docs/en/user_guide/feature_guide/quick_quantization_v1/usage.md) and select the configuration for the exact model and target hardware from the [model recipes](https://gitcode.com/Ascend/msmodelslim/tree/master/lab_practice). Do not reuse a different model's YAML file.

It is recommended to download the model weight to the shared directory of multiple nodes, such as `/root/.cache/`.

### 3.2 Verify Multi-node Communication (Optional)

If you want to deploy multi-node environment, you need to verify multi-node communication according to [Verify Multi-node Communication Environment](../../getting_started/installation.md#installation-multi-node-interconnect).

## 4 Installation

{% include "getting_started/installation/ascend_docker_runtime.inc.md" %}

{% include "getting_started/installation/ascend_docker_runtime_glibc_warning.inc.md" %}

Select an image for your hardware and start a container on each node.
Refer to [Using Docker](../../getting_started/installation.md#installation-prebuilt-image) for details.

`-v /root/.cache:/root/.cache` mounts the host's model cache. For weights elsewhere,
add `-v <HOST_MODEL_PATH>:/models` to `docker run`, replacing `<HOST_MODEL_PATH>`
with the actual absolute checkpoint directory, such as `/data/models/GLM-5.3-Flash`.
Inside the container, set `MODEL_PATH=/models` in the serving scripts.

`IMAGE` selects the software build; `NAME` identifies the container on its host.

`--rm` removes the container when its main process exits. For a container that
you want to reuse, omit `--rm`; resume it with `docker start -ai "$NAME"`.
To leave an attached session without stopping it, use Ctrl-P followed by Ctrl-Q.
With a detached container, enter it with `docker exec -it "$NAME" bash`.

Run `npu-smi info` inside each container before starting vLLM. If it reports
that the device is already used, check for other containers assigned the same
NPUs using the [Ascend device-occupancy troubleshooting procedure](https://www.hiascend.com/document/detail/en/ModelZoo/releasedmodel/rmtes/rmtes_00014.html).
Coordinate with their owners before stopping them; an empty compute-process
list alone does not establish that a container has released its devices.

The `--shm-size` values below are examples. Adjust the limit to suit your
workload and available host memory. Run `df -h /dev/shm` inside the container
to check the available space.

=== "950DT&950PR products"

    Use the same container command and PD scripts on both products.
    The single-node example covers 950DT only.

    Start the Docker container on each node.

    ```shell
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
    -v /lib/route.conf:/lib/route.conf \
    -itd $IMAGE bash
    ```

    For [three-tier pooling](#glm53-flash-5-4-950dt), add
    `--device=<DEDICATED_SSD_DEVICE>` before the image name in `docker run`
    on both nodes. Use the absolute path of a dedicated, empty, unmounted
    block device on each host. Two-tier pooling needs no disk device.

=== "A3 series"

    Start the Docker container on each node.

    ```shell

    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a3
    export NAME=vllm-ascend

    # Run the container using the defined variables
    # If you use Docker bridge networking, expose the required ports for multi-node communication in advance.
    docker run --rm \
    -e ASCEND_VISIBLE_DEVICES=0-15 \
    --name $NAME \
    --net=host \
    --shm-size=100g \
    -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
    -v /etc/hccn.conf:/etc/hccn.conf:ro \
    -v /root/.cache:/root/.cache \
    -it $IMAGE bash
    ```

=== "A2 series"

    Start the Docker container on each node.

    ```shell

    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}
    export NAME=vllm-ascend

    docker run --rm \
    -e ASCEND_VISIBLE_DEVICES=0-7 \
    --name $NAME \
    --net=host \
    --shm-size=500g \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
    -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /etc/hccn.conf:/etc/hccn.conf:ro \
    -v /root/.cache:/root/.cache \
    -it $IMAGE bash
    ```

    **Check the software stack inside each A2 container**

    ```shell
    command -v python3 vllm
    python3 -m pip show vllm vllm-ascend transformers
    ```

    If startup reports that Transformers does not recognize `glm5_next`, the failure occurs while
    loading the model configuration, before DP engine initialization. Check
    the active software versions and recreate the containers with a compatible
    image if they still use the legacy `glm-5.3-flash` image or a vLLM
    `0.23.0` environment. For source builds, follow the
    [installation guide](../../getting_started/installation.md) and use the
    matching vLLM, vLLM Ascend, and Transformers dependencies for the checked-out
    revision.

## 5 Online Service Deployment

<a id="glm-common-parameters"></a>

**Common Parameter Descriptions**

These definitions apply to the deployment scenarios in this chapter. Use the
values in the selected hardware and role scripts; hardware-specific values
are not interchangeable.

| Parameter | Meaning and constraints |
| --- | --- |
| `HCCL_BUFFSIZE` | CANN/HCCL communication buffer size in MB; a positive integer, with a documented default of 200. Larger buffers consume more device memory, multiplied by the number of communication domains. Keep the example's hardware/role-specific value and account for this memory when sizing the KV cache. See the [CANN HCCL reference](https://www.hiascend.com/document/detail/zh/canncommercial/latest/API/hcclug/hcclenvref_07_0005.html) for allocation details and version-specific constraints. |
| `HCCL_IF_IP` and socket interface variables | Set the current node's communication IP and matching network interface. Peers must be reachable through the selected network. |
| `--data-parallel-size`, `--tensor-parallel-size`, `--pipeline-parallel-size` | DP is the number of data-parallel ranks; TP and PP partition each model engine across devices and pipeline stages. Follow the topology and placement in the selected tab. |
| `--max-model-len` | Maximum total sequence length in tokens, including input and generated output. Requests must fit this limit and the available KV cache capacity. |
| `--max-num-seqs`, `--max-num-batched-tokens` | Scheduler limits for sequences and tokens processed in an iteration, respectively. These are per engine, not aggregate proxy limits; tune them together with context length and memory capacity. |
| `--gpu-memory-utilization` | Fraction of device memory budgeted to the model executor. Despite the flag name, it also applies to the NPU backend. Leave room for communication buffers and other device allocations. |
| `--quantization ascend` | Selects the Ascend quantization loader for ModelSlim checkpoints. Use weights matching the selected hardware and quantization format. |
| `--kv-cache-dtype`, `--attention-config.indexer_kv_dtype` | Select the attention and indexer KV cache formats. Follow the selected checkpoint and hardware example; the supported formats differ across platforms. |
| `--tool-call-parser glm47`, `--enable-auto-tool-choice` | Parse tool calls and allow automatic tool selection. Configure them on both API-serving roles in a PD deployment. |
| `--reasoning-parser` | Separates reasoning from the final answer. Use `glm47` for all examples on this page. |
| `--safetensors-load-strategy prefetch` | Reads checkpoint files into the operating system page cache before workers load them. It can help with network or high-latency storage and needs sufficient host memory; it does not preload weights into NPU memory. See [vLLM weight-loading options](https://docs.vllm.ai/en/latest/configuration/engine_args/#--safetensors-load-strategy). |

### 5.1 Single-Node Online Deployment

=== "950DT products"

    #### 950DT products {: #glm53-flash-5-1-950dt }

    - Quantized model `GLM-5.3-Flash-w8a8-mxfp8` can be deployed on 1 950DT products (96GB × 8).

    Run the following script to execute online inference. The target model
    uses decode graphs and the MTP draft runs in eager mode.

    ```shell
    # Replace with the checkpoint path recorded in Section 3.1.
    MODEL_PATH="<YOUR_MODEL_PATH>"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=1024

    vllm serve "$MODEL_PATH" \
      --host 0.0.0.0 \
      --port 8000 \
      --data-parallel-size 1 \
      --tensor-parallel-size 8 \
      --enable-expert-parallel \
      --seed 1024 \
      --quantization ascend \
      --kv-cache-dtype fp8 \
      --attention-config.indexer_kv_dtype fp8 \
      --served-model-name glm \
      --max-num-seqs 32 \
      --max-model-len 133120 \
      --max-num-batched-tokens 8192 \
      --trust-remote-code \
      --gpu-memory-utilization 0.9 \
      --enable-prefix-caching \
      --enable-chunked-prefill \
      --tool-call-parser glm47 \
      --reasoning-parser glm47 \
      --enable-auto-tool-choice \
      --limit-mm-per-prompt '{"image":1,"video":0}' \
      --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
      --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": true}'
    ```

=== "A3 series"

    #### A3 series {: #glm53-flash-5-1-a3 }

    - Quantized model `GLM-5.3-Flash-w8a8` can be deployed on 1 A3 series (64GB × 16).

    Run the following script to execute online inference.

    ```shell
    #!/bin/sh

    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    export HCCL_BUFFSIZE=1024
    # Replace with the checkpoint path recorded in Section 3.1.
    MODEL_PATH="<YOUR_MODEL_PATH>"

    vllm serve "$MODEL_PATH" \
      --host 0.0.0.0 \
      --port 8000 \
      --max-model-len 1048576 \
      --data-parallel-size 1 \
      --tensor-parallel-size 16 \
      --enable-expert-parallel \
      --seed 1024 \
      --served-model-name glm \
      --safetensors-load-strategy prefetch \
      --max-num-seqs 32 \
      --max-num-batched-tokens 8192 \
      --trust-remote-code \
      --quantization ascend \
      --kv-cache-dtype int8 \
      --mamba-ssm-cache-dtype bfloat16 \
      --limit-mm-per-prompt '{"image":1,"video":0}' \
      --gpu-memory-utilization 0.92 \
      --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": false}' \
      --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
      --additional-config '{"multistream_overlap_shared_expert": true}' \
      --api-server-count 1
    ```

**Key Parameter Descriptions**

Only the key parameters specific to this model/scenario are described below. `max-model-len` and `max-num-seqs` need to be set according to the actual usage scenario.

**Model-specific parameters:**

- `--data-parallel-size 1`: Runs a single DP rank. `--tensor-parallel-size` is 8 on 950DT products and 16 on A3 series. This layout is recommended to balance memory capacity and compute efficiency for the w8a8 weights.
- `--enable-expert-parallel`: Must be enabled for the MoE architecture of GLM-5.3-Flash.
- `--quantization ascend`: Enables Ascend quantization for the w8a8 quantized weights.
- `--kv-cache-dtype`: Enables 8-bit KV cache quantization (C8) for Sparse Flash Attention (SFA).
  Use C8 when long contexts or concurrent requests are limited by KV cache memory.
  The complete single-node commands above use `fp8` on 950DT products and `int8` on A3 series.
  KV cache quantization is independent of weight quantization: enabling C8 does not require W8A8 weights or a separate C8 checkpoint.
  The examples use W8A8-MXFP8 weights on 950DT products and W8A8 weights on A3 series, as listed in Section 3.1.
- `--attention-config.indexer_kv_dtype`: Uses FP8 KPool indexer cache on 950DT products, independently of `--kv-cache-dtype`. The A3 series example leaves the indexer cache dtype at its default.
- `--mamba-ssm-cache-dtype bfloat16`: Uses BF16 SSM state in the A3 series single-node example.
- `--compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'`: Enables graph capture for the decode phase only, improving decode performance by reducing kernel launch overhead.
- `--limit-mm-per-prompt '{"image":1,"video":0}'`: Allows at most one image per prompt and disables video input where specified.
  [A3 ordinary PD](#glm53-flash-5-3-a3) uses `'{"image":7,"video":0}'` for up to seven images and no video.
  The [A3 pool example](#glm53-flash-5-4-a3) uses `'{"image":1}'`.
- `--speculative-config`: Enables Multi-Token Prediction (MTP) speculative decoding with the DeepSeek-style MTP draft head of GLM-5.3-Flash. The single-node examples use five speculative tokens. GLM-5.3-Flash supports MTP draft graph execution.

### 5.2 Multi-Node Colocated Deployment

=== "A2 series"

    #### A2 series {: #glm53-flash-5-2-a2 }

    - Quantized model `GLM-5.3-Flash-w8a8` can be deployed on 2 A2 series (64GB × 8) nodes with DP2 across the two nodes (one DP rank per node) and TP8 inside each node.

    Run the following scripts on two nodes respectively.

    ##### node 0

    ```shell
    # Obtain the current node IP and its network interface using ifconfig.
    # Set nic_name to the network interface corresponding to local_ip on this node.
    nic_name="xxxx"
    local_ip="xx.xx.xx.1"

    # The value of node0_ip must be consistent with the value of local_ip set in node0 (master node)
    node0_ip="xx.xx.xx.1"

    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=1024
    export VLLM_RPC_TIMEOUT=3600000
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export HCCL_EXEC_TIMEOUT=3600
    export HCCL_CONNECT_TIMEOUT=1200
    export GLOO_SOCKET_IFNAME=$nic_name
    export TP_SOCKET_IFNAME=$nic_name
    export HCCL_SOCKET_IFNAME=$nic_name
    export HCCL_IF_IP=$local_ip
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

    vllm serve /path/to/GLM-5.3-Flash-w8a8 \
        --host 0.0.0.0 \
        --port 8000 \
        --max-model-len 133120 \
        --data-parallel-size 2 \
        --data-parallel-size-local 1 \
        --data-parallel-address $node0_ip \
        --data-parallel-rpc-port 12321 \
        --tensor-parallel-size 8 \
        --enable-expert-parallel \
        --seed 1024 \
        --served-model-name glm \
        --safetensors-load-strategy prefetch \
        --max-num-seqs 32 \
        --max-num-batched-tokens 8192 \
        --trust-remote-code \
        --quantization ascend \
        --limit-mm-per-prompt '{"image":1,"video":0}' \
        --gpu-memory-utilization 0.85 \
        --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}' \
        --api-server-count 1
    ```

    ##### node 1

    ```shell
    # Obtain the current node IP and its network interface using ifconfig.
    # Set nic_name to the network interface corresponding to local_ip on this node.
    nic_name="xxxx"
    local_ip="xx.xx.xx.2"

    # The value of node0_ip must be consistent with the value of local_ip set in node0 (master node)
    node0_ip="xx.xx.xx.1"

    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=1024
    export VLLM_RPC_TIMEOUT=3600000
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export HCCL_EXEC_TIMEOUT=3600
    export HCCL_CONNECT_TIMEOUT=1200
    export GLOO_SOCKET_IFNAME=$nic_name
    export TP_SOCKET_IFNAME=$nic_name
    export HCCL_SOCKET_IFNAME=$nic_name
    export HCCL_IF_IP=$local_ip
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

    vllm serve /path/to/GLM-5.3-Flash-w8a8 \
        --host 0.0.0.0 \
        --port 8000 \
        --headless \
        --max-model-len 133120 \
        --data-parallel-size 2 \
        --data-parallel-size-local 1 \
        --data-parallel-start-rank 1 \
        --data-parallel-address $node0_ip \
        --data-parallel-rpc-port 12321 \
        --tensor-parallel-size 8 \
        --enable-expert-parallel \
        --seed 1024 \
        --served-model-name glm \
        --safetensors-load-strategy prefetch \
        --max-num-seqs 32 \
        --max-num-batched-tokens 8192 \
        --trust-remote-code \
        --quantization ascend \
        --limit-mm-per-prompt '{"image":1,"video":0}' \
        --gpu-memory-utilization 0.85 \
        --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}'
    ```

**Key Parameter Descriptions**

**Multi-node network and data parallel configuration:**

- `HCCL_IF_IP`, `GLOO_SOCKET_IFNAME`, `TP_SOCKET_IFNAME`, `HCCL_SOCKET_IFNAME`: Network interface configuration for multi-node communication. Set `nic_name` to the network interface name (obtained via `ifconfig`) and `local_ip` to the current node's IP address. These must be correctly configured on each node for successful multi-node communication.
- `--data-parallel-size 2 --data-parallel-size-local 1`: Runs two DP ranks across the two nodes, one rank per node; each rank uses TP8 within its node.
- `--data-parallel-start-rank`: Starting DP rank offset of the current node. Node 0 omits this option and automatically uses rank `0`; headless node 1 explicitly uses `1`.
- `--data-parallel-address`: IP address of the data parallel master node (node 0). Must match the `local_ip` of the master node.
- `--data-parallel-rpc-port 12321`: RPC port for data parallel master communication. Must be the same across all nodes.
- `--headless`: Indicates a non-master node (used on node 1). Do not use on node 0.

After starting all nodes of the selected deployment, open another terminal and run `curl --fail <API_HOST>:<API_PORT>/health` against every API endpoint. For single-node deployment use that node's API; for colocated A2 use the API-serving master, since the headless node has no API. Wait for successful responses before sending the [Functional Verification](#6-functional-verification). Check the launch terminals on all nodes if initialization fails.

### 5.3 PD Disaggregated Deployment {: #53-1p1d-pd-disaggregated-deployment }

Before starting any role script, verify [Multi-node Communication Environment](../../getting_started/installation.md#installation-multi-node-interconnect), select the matching host IP and interface on every node, and allow the DP RPC, API, HCCL socket, Mooncake handshake/control, and transfer-engine ports through the firewall. Use the port settings in the selected hardware tab; allowing only the proxy port is insufficient. Physical node count and the number of DP engines are different: follow each tab's topology and endpoint mapping.

PD deployments on 950DT&950PR products, A3 series and A2 series use the same `launch_online_dp.py` script to
start one vLLM process per local DP rank. Save it on every Prefill and Decode
node before following the platform-specific instructions below. Save the
code block below as `launch_online_dp.py` in the same working directory as the
role scripts on each node. Use this tutorial's launcher, rather than a different
copy found in an older image; its arguments and DP1 handling are part of these
examples. Use `python3` in the same environment as `vllm`.

With `--net=host`, the container shares the host's network interfaces.
Run these commands inside each container to identify the interface and IPv4 address.

```shell
ifconfig -a
route -n
```

Find the route to the peer host in `route -n`. Set `NIC_NAME` to its `Iface`
and `LOCAL_IP` to the peer-reachable IPv4 address listed for that interface
by `ifconfig -a`. Use the same interface for the socket variables and the
same address for `HCCL_IF_IP` and `VLLM_HOST_IP`.

```python
import argparse
import multiprocessing
import subprocess


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", default="./run_p.sh")
    parser.add_argument("--dp-size", type=int, required=True)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--pcp-size", type=int, default=1)
    parser.add_argument("--dp-size-local", type=int, default=-1)
    parser.add_argument("--dp-rank-start", type=int, default=0)
    parser.add_argument("--dp-address", required=True)
    parser.add_argument("--dp-rpc-port", default="12325")
    parser.add_argument("--vllm-start-port", type=int, default=8000)
    args = parser.parse_args()
    if args.dp_size_local == -1:
        args.dp_size_local = args.dp_size
    return args


def run(args, devices, port, dp_rank):
    script_args = [
        devices,
        str(port),
        str(args.dp_size),
        str(dp_rank),
        args.dp_address,
        args.dp_rpc_port,
        str(args.tp_size),
    ]
    if args.dp_size == 1:
        with open(args.template, encoding="utf-8") as f:
            script = f.read()
        script = "\n".join(
            line for line in script.splitlines()
            if "--data-parallel-rank" not in line
            and "--data-parallel-external-lb" not in line
        )
        command = ["bash", "-o", "pipefail", "-c", script, args.template, *script_args]
    else:
        command = ["bash", "-o", "pipefail", args.template, *script_args]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    args = parse_args()
    processes = []
    devices_per_dp_rank = args.tp_size * args.pcp_size
    for i in range(args.dp_size_local):
        devices = ",".join(
            str(device)
            for device in range(i * devices_per_dp_rank, (i + 1) * devices_per_dp_rank)
        )
        process = multiprocessing.Process(
            target=run,
            args=(
                args,
                devices,
                args.vllm_start_port + i,
                args.dp_rank_start + i,
            ),
        )
        processes.append(process)
        process.start()
    for process in processes:
        process.join()
    if any(process.exitcode != 0 for process in processes):
        raise SystemExit(1)
```

The launcher passes visible devices, engine port, global DP size, DP rank, DP
address, DP RPC port, and TP size to each role script as `$1` through `$7`.
Each role script sets its PCP size explicitly. Keep the launcher
`--pcp-size` equal to that value so each local DP rank receives TP×PCP
devices. `--pcp-size` defaults to `1`.

When `--dp-size 1` is selected, the launcher removes lines containing
`--data-parallel-rank` or `--data-parallel-external-lb` before running the role
script. These options enable external DP load balancing, which requires DP>1.
Keep each option on its own line so other arguments are preserved when filtering.
For DP>1, the launcher executes the role script without filtering.

=== "950DT&950PR products"

    #### 950DT&950PR products {: #glm53-flash-5-3-950dt }

    ##### Topology and Prerequisites

    Use two nodes with eight devices each: Prefill TP1/PCP8/DP1 and Decode
    TP1/PCP1/DP8. Both roles use EP8.
    Both nodes use the same GLM-5.3-Flash W8A8-MXFP8 checkpoint and software build.
    Set the local IP, network interface and checkpoint path in each script.

    Ordinary PD enables `fastokens` on both Prefill and Decode.
    In both containers, install the version required by your vLLM build and
    verify it with `python3 -c "import fastokens"`.

    ##### Prepare the Scripts

    1. prepare the script `launch_online_dp.py` on each node, using the
       [PD Disaggregated Deployment](#53-1p1d-pd-disaggregated-deployment) above.

    2. prepare the script `run_dp_template.sh` on each node.

        1. Prefill node

            ```shell
            #!/usr/bin/env bash

            local_ip="<P0_IP>"
            nic_name="<NETWORK_INTERFACE>"
            # Replace with the checkpoint path recorded in Section 3.1.
            MODEL_PATH="<YOUR_MODEL_PATH>"

            export HCCL_IF_IP=$local_ip
            export VLLM_USE_FASTOKENS=1
            export GLOO_SOCKET_IFNAME=$nic_name
            export TP_SOCKET_IFNAME=$nic_name
            export HCCL_SOCKET_IFNAME=$nic_name
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=3072
            export ASCEND_RT_VISIBLE_DEVICES="$1"

            vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port $2 \
              --data-parallel-size $3 \
              --data-parallel-rank $4 \
              --data-parallel-address $5 \
              --data-parallel-rpc-port $6 \
              --tensor-parallel-size $7 \
              --prefill-context-parallel-size 8 \
              --enable-expert-parallel \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --kv-cache-dtype fp8 \
              --attention-config.indexer_kv_dtype fp8 \
              --max-num-seqs 32 \
              --max-model-len 1048576 \
              --max-num-batched-tokens 32768 \
              --trust-remote-code \
              --quantization ascend \
              --tool-call-parser glm47 \
              --enable-auto-tool-choice \
              --reasoning-parser glm47 \
              --enable-prefix-caching \
              --limit-mm-per-prompt '{"image": 7, "video": 0}' \
              --gpu-memory-utilization 0.95 \
              --enforce-eager \
              --use-replayssm \
              --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp"}' \
              --additional-config '{
                "enable_cpu_binding": true,
                "enable_fused_mc2": 2
              }' \
              --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_producer",
                "engine_id": "0",
                "kv_port": "30100",
                "kv_connector_extra_config": {
                  "prefill": {"dp_size": 1, "tp_size": 1, "pcp_size": 8},
                  "decode": {"dp_size": 8, "tp_size": 1, "pcp_size": 1}
                }
              }'
            ```

        2. Decode node

            ```shell
            #!/usr/bin/env bash

            local_ip="<D0_IP>"
            nic_name="<NETWORK_INTERFACE>"
            # Replace with the checkpoint path recorded in Section 3.1.
            MODEL_PATH="<YOUR_MODEL_PATH>"

            export HCCL_IF_IP=$local_ip
            export VLLM_USE_FASTOKENS=1
            export GLOO_SOCKET_IFNAME=$nic_name
            export TP_SOCKET_IFNAME=$nic_name
            export HCCL_SOCKET_IFNAME=$nic_name
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=2048
            export ASCEND_RT_VISIBLE_DEVICES="$1"

            vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port $2 \
              --data-parallel-size $3 \
              --data-parallel-rank $4 \
              --data-parallel-address $5 \
              --data-parallel-rpc-port $6 \
              --tensor-parallel-size $7 \
              --prefill-context-parallel-size 1 \
              --enable-expert-parallel \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --kv-cache-dtype fp8 \
              --attention-config.indexer_kv_dtype fp8 \
              --max-num-seqs 60 \
              --max-model-len 1048576 \
              --max-num-batched-tokens 360 \
              --trust-remote-code \
              --quantization ascend \
              --tool-call-parser glm47 \
              --enable-auto-tool-choice \
              --reasoning-parser glm47 \
              --enable-prefix-caching \
              --limit-mm-per-prompt '{"image": 7, "video": 0}' \
              --gpu-memory-utilization 0.95 \
              --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
              --use-replayssm \
              --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp"}' \
              --additional-config '{
                "enable_fused_mc2": 0,
                "multistream_overlap_shared_expert": true,
                "scheduler_config": {"recompute_scheduler_enable": true},
                "ascend_compilation_config": {
                  "enable_npugraph_ex": true,
                  "enable_static_kernel": false,
                  "enable_super_kernel": false
                }
              }' \
              --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_consumer",
                "engine_id": "1",
                "kv_port": "30800",
                "kv_connector_extra_config": {
                  "prefill": {"dp_size": 1, "tp_size": 1, "pcp_size": 8},
                  "decode": {"dp_size": 8, "tp_size": 1, "pcp_size": 1}
                }
              }'
            ```

    ##### Start the Engines

    1. Prefill node

        ```shell
        P0_IP="<P0_IP>"
        python3 launch_online_dp.py --template ./run_dp_template.sh \
            --dp-size 1 --tp-size 1 --pcp-size 8 --dp-size-local 1 \
            --dp-rank-start 0 --dp-address "$P0_IP" --dp-rpc-port 12325 \
            --vllm-start-port 8000
        ```

    2. Decode node

        ```shell
        D0_IP="<D0_IP>"
        python3 launch_online_dp.py --template ./run_dp_template.sh \
            --dp-size 8 --tp-size 1 --dp-size-local 8 \
            --dp-rank-start 0 --dp-address "$D0_IP" --dp-rpc-port 12325 \
            --vllm-start-port 8000
        ```

    ##### Start the Proxy

    Run on a separate host after the Prefill and Decode endpoints are healthy.

    ```shell
    P0_IP="<P0_IP>"
    D0_IP="<D0_IP>"

    python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
        --host 0.0.0.0 --port 8000 \
        --prefiller-hosts "$P0_IP" --prefiller-ports 8000 \
        --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
            "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
        --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007
    ```

    Alternatively, use the MindIE-Motor Coordinator as the inference proxy for PD disaggregation.

    ```shell
    P0_IP="<P0_IP>"
    D0_IP="<D0_IP>"

    python3 -m coord \
        --host 0.0.0.0 --port 8000 \
        --prefill "${P0_IP}:8000" \
        --decode "${D0_IP}:8000,8001,8002,8003,8004,8005,8006,8007"
    ```

    If `MooncakeConnectorV2` uses `use_layerwise=true` on both Prefill and Decode,
    add `--dispatch-mode cdp` and set `--host` to the Coordinator IP reachable from Decode.

    **Key Parameter Descriptions**

    - `--data-parallel-size`, `--tensor-parallel-size`, and
      `--prefill-context-parallel-size` define TP1/PCP8/DP1 on Prefill
      and TP1/PCP1/DP8 on Decode. Each role uses eight devices on one node.
      Prefill runs one eight-device engine. `ASCEND_RT_VISIBLE_DEVICES="$1"` binds each
      engine to the device list passed by the launcher: devices `0-7` for
      Prefill and one device per DP rank for Decode.
    - `--data-parallel-address` and `--data-parallel-rpc-port` coordinate
      ranks within each role. Prefill and Decode use their respective node
      IPs; RPC port `12325` is reused on the separate hosts.
    - `--vllm-start-port 8000` assigns Prefill API port `8000` and Decode
      API ports `8000-8007`. Register all eight Decode endpoints with the
      proxy.
    - Both roles use `--max-model-len 1048576`, `--kv-cache-dtype fp8`, and
      `deepseek_mtp` with five speculative tokens and `--use-replayssm`.
    - Prefill sets `--max-num-seqs 32` and
      `--max-num-batched-tokens 32768`; Decode sets `60` and `360`,
      respectively. Tune these per-engine scheduler limits for the workload.
    - Prefill uses CPU binding and fused MC2 mode 2. Its target and MTP draft
      run eagerly. Fused MC2 mode 2 takes effect only under the conditions in
      [Fused MC2 Mode 2 Requirements](#glm53-fused-mc2-mode2); check the startup
      log for the rollback warning when Prefill performance is lower than
      expected. Decode enables shared-expert multistream overlap and
      recomputation scheduling through `scheduler_config`.
      Decode uses `FULL_DECODE_ONLY` with `enable_npugraph_ex: true`,
      while static and super kernels are disabled.
    - Prefill uses PCP8, while Decode keeps the default PCP1. Both roles
      keep the default DCP1. For PCP configuration, refer to
      [Context Parallel](../../user_guide/feature_guide/context_parallel.md).
    - Both roles enable prefix caching and disable video input through
      `--limit-mm-per-prompt`, with at most seven images per prompt.
    - `MooncakeConnectorV2` transfers KV cache directly between the roles. It uses
      `kv_producer` on Prefill and `kv_consumer` on Decode, with base KV ports
      `30100` and `30800`. Both roles declare Prefill TP1/PCP8/DP1 and
      Decode TP1/PCP1/DP8.
    - `HCCL_IF_IP` and the socket interface variables select each node's
      communication network. `HCCL_BUFFSIZE` is `3072` on Prefill and
      `2048` on Decode. The DP RPC, API, Mooncake and proxy ports must be
      reachable between the corresponding hosts.

=== "A3 series"

    #### A3 series {: #glm53-flash-5-3-a3 }

    This example uses two A3 series servers. The Prefill node runs one
    DP rank with TP1/PCP16 (DP1/TP1/PCP16), and the Decode node runs 16 DP ranks
    with TP1 (DP16/TP1). Both layouts consume all 16 logical devices on their
    respective servers. `MooncakeConnectorV2` transfers KV cache from the
    Prefill engines to the Decode engines.

    Before starting the services, replace `LOCAL_IP`, `NIC_NAME`, and
    `MODEL_PATH` in the following scripts with values for the deployment
    environment.

    Both role scripts enable the fastokens tokenizer backend. Ensure the
    version of `fastokens` required by your vLLM build is installed in
    each container.

    In another terminal, check `<DECODE_NODE_IP>:9900/health` through port `9915` and `<PREFILL_NODE_IP>:9081/health` with `curl --fail`. Start the proxy only after all 17 endpoints respond successfully; inspect each launcher terminal if a rank fails to initialize.

    ##### A3 series Serving Scripts and Startup Commands

    ##### Start the Prefill node

    On the Prefill node, save the following script as `run_p.sh`. The launcher
    passes the visible devices, API port, DP configuration, TP size, and PCP size as
    positional arguments.

    ```shell
    #!/usr/bin/env bash
    # Usage: bash run_p.sh <visible_devices> <http_port> <dp_size> \
    #   <dp_rank> <dp_address> <rpc_port> <tp_size>

    export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'

    LOCAL_IP="<PREFILL_NODE_IP>"
    NIC_NAME="<NETWORK_INTERFACE>"
    MODEL_PATH="<YOUR_MODEL_PATH>"

    export HCCL_IF_IP="$LOCAL_IP"
    export VLLM_USE_FASTOKENS=1
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export VLLM_HOST_IP="$LOCAL_IP"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=1024
    export ASCEND_RT_VISIBLE_DEVICES="$1"
    export PYTHONHASHSEED=0
    export ACL_OP_INIT_MODE=1

    exec vllm serve "$MODEL_PATH" \
      --host 0.0.0.0 \
      --port "$2" \
      --data-parallel-size "$3" \
      --data-parallel-rank "$4" \
      --data-parallel-address "$5" \
      --data-parallel-rpc-port "$6" \
      --tensor-parallel-size "$7" \
      --api-server-count 1 \
      --prefill-context-parallel-size 16 \
      --enable-expert-parallel \
      --enable-eplb \
      --eplb-config '{"window_size":300,"step_interval":300,"num_redundant_experts":0,"use_async":true,"policy":"stair","communicator":"hixl"}' \
      --seed 1024 \
      --served-model-name glm \
      --safetensors-load-strategy prefetch \
      --max-num-seqs 64 \
      --max-model-len 1048576 \
      --max-num-batched-tokens 16384 \
      --trust-remote-code \
      --quantization ascend \
      --limit-mm-per-prompt '{"image":7,"video":0}' \
      --gpu-memory-utilization 0.92 \
      --tool-call-parser glm47 \
      --reasoning-parser glm47 \
      --enable-auto-tool-choice \
      --kv-cache-dtype int8 \
      --prefix-cache-retention-interval None \
      --enforce-eager \
      --use-replayssm \
      --enable-prefix-caching \
      --mamba-ssm-cache-dtype bfloat16 \
      --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": false}' \
      --additional-config '{"enable_fused_mc2":2}' \
      --kv-transfer-config \
      '{"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer", "engine_id": "0", "kv_port": "36680"}'
    ```

    <a id="glm53-flash-a3-prefill-command"></a>

    Start one TP1/PCP16 Prefill engine (total DP1). `--dp-address` uses the Prefill node IP.
    Pass `--pcp-size 16` to the launcher so it assigns all 16 devices to this
    engine. It assigns API port `9081` and strips the external DP rank option
    for DP1.

    ```shell
    python3 launch_online_dp.py \
      --template ./run_p.sh \
      --dp-size 1 \
      --tp-size 1 \
      --pcp-size 16 \
      --dp-address "<PREFILL_NODE_IP>" \
      --vllm-start-port 9081
    ```

    ##### Start the Decode Node

    On the Decode node, save the following script as `run_d.sh`. Decode uses
    `FULL_DECODE_ONLY` graph mode for the target model and graph mode for
    the MTP draft model.

    ```shell
    #!/usr/bin/env bash
    # Usage is the same as run_p.sh.

    export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'

    LOCAL_IP="<DECODE_NODE_IP>"
    NIC_NAME="<NETWORK_INTERFACE>"
    MODEL_PATH="<YOUR_MODEL_PATH>"

    export HCCL_IF_IP="$LOCAL_IP"
    export VLLM_USE_FASTOKENS=1
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export VLLM_HOST_IP="$LOCAL_IP"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=1024
    export ASCEND_RT_VISIBLE_DEVICES="$1"
    export PYTHONHASHSEED=0
    export ACL_OP_INIT_MODE=1

    exec vllm serve "$MODEL_PATH" \
      --host 0.0.0.0 \
      --port "$2" \
      --data-parallel-size "$3" \
      --data-parallel-rank "$4" \
      --data-parallel-address "$5" \
      --data-parallel-rpc-port "$6" \
      --tensor-parallel-size "$7" \
      --enable-expert-parallel \
      --seed 1024 \
      --served-model-name glm \
      --safetensors-load-strategy prefetch \
      --max-num-seqs 40 \
      --max-model-len 1048576 \
      --max-num-batched-tokens 240 \
      --trust-remote-code \
      --quantization ascend \
      --limit-mm-per-prompt '{"image":7,"video":0}' \
      --gpu-memory-utilization 0.92 \
      --tool-call-parser glm47 \
      --reasoning-parser glm47 \
      --enable-auto-tool-choice \
      --kv-cache-dtype int8 \
      --use-replayssm \
      --enable-prefix-caching \
      --mamba-ssm-cache-dtype bfloat16 \
      --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
      --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": false}' \
      --additional-config '{
        "multistream_overlap_shared_expert": false,
        "scheduler_config": {"recompute_scheduler_enable": true},
        "enable_fused_mc2": 2,
        "finegrained_tp_config": {"qkv_iproj_tensor_parallel_size":8,"lmhead_tensor_parallel_size":4,"oproj_tensor_parallel_size":1},
        "ascend_compilation_config": {"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}
      }' \
      --kv-transfer-config \
      '{"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer", "engine_id": "1", "kv_port": "36580"}'
    ```

    <a id="glm53-flash-a3-decode-command"></a>

    Start 16 TP1 Decode engines (total DP16). `--dp-address` uses the Decode node
    IP. The launcher assigns API ports `9900-9915`.

    ```shell
    python3 launch_online_dp.py \
      --template ./run_d.sh \
      --dp-size 16 \
      --tp-size 1 \
      --dp-address "<DECODE_NODE_IP>" \
      --vllm-start-port 9900
    ```

    <a id="glm53-flash-a3-proxy"></a>

    ##### Deploy the PD Proxy

    After all Prefill and Decode engines are ready, open another terminal in
    the Prefill container and start the
    [load-balancing proxy](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py).
    The proxy listens on port `8081`, sends Prefill requests to
    endpoint `9081`, and then forwards Decode work to endpoints
    `9900-9915`.

    ```shell
    #!/usr/bin/env bash

    P_IP="${P_IP:-<PREFILL_NODE_IP>}"
    P_N=${P_N:-1}
    P_PORT0=${P_PORT0:-9081}
    D_IP="${D_IP:-<DECODE_NODE_IP>}"
    D_N=${D_N:-16}
    D_PORT0=${D_PORT0:-9900}

    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
    python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
      --host 0.0.0.0 \
      --port 8081 \
      --prefiller-hosts $(printf "$P_IP %.0s" $(seq 1 "$P_N")) \
      --prefiller-ports $(seq "$P_PORT0" $((P_PORT0 + P_N - 1))) \
      --decoder-hosts $(printf "$D_IP %.0s" $(seq 1 "$D_N")) \
      --decoder-ports $(seq "$D_PORT0" $((D_PORT0 + D_N - 1)))
    ```

    Alternatively, use the MindIE-Motor Coordinator as the inference proxy for PD disaggregation.

    ```shell
    #!/usr/bin/env bash

    P_IP="${P_IP:-<PREFILL_NODE_IP>}"
    P_N=${P_N:-1}
    P_PORT0=${P_PORT0:-9081}
    D_IP="${D_IP:-<DECODE_NODE_IP>}"
    D_N=${D_N:-16}
    D_PORT0=${D_PORT0:-9900}

    P_PORTS=$(seq -s, "$P_PORT0" "$((P_PORT0 + P_N - 1))")
    D_PORTS=$(seq -s, "$D_PORT0" "$((D_PORT0 + D_N - 1))")

    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

    python3 -m coord \
      --host 0.0.0.0 \
      --port 8081 \
      --prefill "${P_IP}:${P_PORTS}" \
      --decode "${D_IP}:${D_PORTS}"
    ```

    **Key Parameter Descriptions**

    - Prefill uses DP1/TP1/PCP16: its engine receives 16
      devices from `launch_online_dp.py`. Decode uses DP16/TP1: each of its
      16 engines receives one device. Both roles use all 16 logical devices
      on their respective A3 series nodes.
    - `--data-parallel-address` and `--data-parallel-rpc-port` coordinate DP
      ranks within one role. Prefill and Decode use their respective node IPs.
      The default RPC port `12325` can be reused on the separate hosts.
    - `ASCEND_RT_VISIBLE_DEVICES="$1"` selects the launcher-assigned devices
      for each engine.
    - The Prefill API port is `9081`; Decode API ports are `9900-9915`.
      All 17 endpoints must be reachable from the proxy.
    - Both roles use Model Runner V2, INT8 main KV cache,
      `--max-model-len 1048576`, MTP5, and
      `--mamba-ssm-cache-dtype bfloat16`. Both roles explicitly enable ReplaySSM and prefix caching.
    - Prefill runs the target eagerly and enables draft graph execution.
      It enables asynchronous EPLB with the `stair` policy and `hixl`
      communicator, a window and step interval of 300, and zero redundant
      experts. Prefill uses fused MC2 mode 2. See
      [Fused MC2 Mode 2 Requirements](#glm53-fused-mc2-mode2) for the
      conditions under which MegaMoe is selected.
    - The shorter EPLB window and interval give faster feedback in short
      benchmark or accuracy runs. A smaller window uses fewer load samples,
      and a shorter interval can increase how often experts are rearranged
      and reduce stability. For production, use the defaults of
      `window_size=1000` and `step_interval=3000`. See
      [Asynchronous EPLB](../../user_guide/feature_guide/expert_parallelism_load_balancer.md#asynchronous-eplb).
    - Prefill uses `--max-num-seqs 64` and
      `--max-num-batched-tokens 16384`. Decode uses `40` and `240`, respectively.
    - Decode uses `FULL_DECODE_ONLY` with default capture sizes and NPUGraph Ex.
      It uses fused MC2 mode 2.
      QKV input-projection TP is 8, LM-head TP is 4 and output-projection TP is 1.
      Recompute scheduling is enabled through
      `scheduler_config.recompute_scheduler_enable` in `--additional-config`.
    - Both roles allow up to seven images per prompt and disable video input.
    - `MooncakeConnectorV2` uses `kv_producer` and engine ID `0` on Prefill,
      and `kv_consumer` and engine ID `1` on Decode. These IDs identify the
      roles in this deployment. Base KV ports are `36680` and `36580`.
    - Both roles set `HCCL_BUFFSIZE=1024`. The DP RPC, API, Mooncake and
      proxy ports must be available on the respective hosts.

=== "A2 series"

    #### A2 series {: #glm53-flash-5-3-a2 }

    This example uses four A2 series (64GB × 8) servers: two Prefill
    nodes running one DP rank with TP1/PCP8 each (DP2/TP1/PCP8 in total), and two
    Decode nodes running four DP ranks with TP2 each (DP8/TP2 in total).
    Each Prefill rank uses eight devices, and each Decode rank uses two.
    Together, the local ranks use all eight devices on each server.
    `MooncakeConnectorV2` transfers KV cache from the Prefill engines to the
    Decode engines. The topology names the two Prefill nodes P0/P1 and the
    two Decode nodes D0/D1. P0 and P1 serve Prefill requests
    on ports `9081` and `9082`, respectively. The proxy addresses both
    Prefill APIs and all eight Decode APIs on D0 and D1.

    The shared `launch_online_dp.py` launcher from [PD Disaggregated Deployment](#53-1p1d-pd-disaggregated-deployment) starts the
    engines on all four nodes. Save the launcher and the corresponding
    serving template in the same directory on each node. Set `LOCAL_IP`
    and `NIC_NAME` to the current node's service IPv4 address and network
    interface. Set `MODEL_PATH` to the GLM-5.3-Flash W8A8 checkpoint
    directory inside the container (`/models` in Section 4).

    Each role accepts up to seven images per prompt. For trusted local
    images, mount a dedicated read-only directory on every node and add
    `--allowed-local-media-path /path/to/images` to both commands.

    The launcher passes these seven arguments to each serving template.

    | Argument | P0 | P1 | D0 | D1 |
    | --- | --- | --- | --- | --- |
    | `$1` Devices per rank | 0-7 | 0-7 | 0,1 / 2,3 / 4,5 / 6,7 | 0,1 / 2,3 / 4,5 / 6,7 |
    | `$2` API port | 9081 | 9082 | 9900-9903 | 9900-9903 |
    | `$3` Global DP size | 2 | 2 | 8 | 8 |
    | `$4` Global DP rank | 0 | 1 | 0-3 | 4-7 |
    | `$5` DP master IP | P0 IP | P0 IP | D0 IP | D0 IP |
    | `$6` DP RPC port | 12321 | 12321 | 12325 | 12325 |
    | `$7` TP size | 1 | 1 | 2 | 2 |

    ##### Common Prefill template

    Save the following script as `run_p.sh` on P0 and P1.

    Prefill uses external DP load balancing. The launcher starts one rank
    per node with `--dp-size-local 1` and passes global DP rank 0 on P0
    and rank 1 on P1 as `$4`. Keep `--data-parallel-rank "$4"` on both
    nodes so each serves its own API. Do not add `--headless` or
    `--data-parallel-start-rank` to either Prefill command. Decode also
    uses explicit DP ranks and API-serving engines.

    ```shell
    #!/usr/bin/env bash
    # $1 devices, $2 API port, $3 DP size, $4 DP rank
    # $5 DP master IP, $6 DP RPC port, $7 TP size

    LOCAL_IP="<CURRENT_PREFILL_NODE_IP>"
    NIC_NAME="<NETWORK_INTERFACE>"
    MODEL_PATH="/models"

    export VLLM_HOST_IP="$LOCAL_IP"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES="$1"
    export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_INTRA_ROCE_ENABLE=1
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=3000
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
    export VLLM_RPC_TIMEOUT=3600000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTHONHASHSEED=0

    vllm serve "$MODEL_PATH" \
      --host 0.0.0.0 \
      --port "$2" \
      --data-parallel-size "$3" \
      --data-parallel-rank "$4" \
      --data-parallel-address "$5" \
      --data-parallel-rpc-port "$6" \
      --tensor-parallel-size "$7" \
      --prefill-context-parallel-size 8 \
      --enable-expert-parallel \
      --seed 1024 \
      --served-model-name glm \
      --limit-mm-per-prompt '{"image": 7, "video": 0}' \
      --safetensors-load-strategy prefetch \
      --max-model-len 1048576 \
      --max-num-seqs 32 \
      --max-num-batched-tokens 8192 \
      --trust-remote-code \
      --quantization ascend \
      --kv-cache-dtype int8 \
      --attention-config.indexer_kv_dtype int8 \
      --enable-chunked-prefill \
      --enable-prefix-caching \
      --prefix-cache-retention-interval None \
      --gpu-memory-utilization 0.9 \
      --async-scheduling \
      --tool-call-parser glm47 \
      --reasoning-parser glm47 \
      --enable-auto-tool-choice \
      --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": false}' \
      --enforce-eager \
      --additional-config '{"enable_flashcomm1": false}' \
      --kv-transfer-config '{
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_producer",
        "kv_port": 30000,
        "kv_connector_extra_config": {
          "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 8},
          "decode": {"dp_size": 8, "tp_size": 2, "pcp_size": 1}
        }
      }'
    ```

    <a id="glm53-flash-a2-prefill-command"></a>

    ##### Start P0 and P1

    Run each command on its respective node. Both Prefill ranks use P0's
    address for DP coordination. Keep `--pcp-size 8` so the launcher
    assigns all eight devices to each rank.

    ```shell
    # P0
    python3 launch_online_dp.py \
      --template ./run_p.sh \
      --dp-size 2 \
      --tp-size 1 \
      --pcp-size 8 \
      --dp-size-local 1 \
      --dp-rank-start 0 \
      --dp-address "<PREFILL_NODE0_IP>" \
      --dp-rpc-port 12321 \
      --vllm-start-port 9081

    # P1
    python3 launch_online_dp.py \
      --template ./run_p.sh \
      --dp-size 2 \
      --tp-size 1 \
      --pcp-size 8 \
      --dp-size-local 1 \
      --dp-rank-start 1 \
      --dp-address "<PREFILL_NODE0_IP>" \
      --dp-rpc-port 12321 \
      --vllm-start-port 9082
    ```

    ##### Common Decode template

    Save the following script as `run_d.sh` on D0 and D1. Decode uses
    `FULL_DECODE_ONLY` graph mode for the target model. Each DP rank
    uses two devices and a separate range of 100 HCCL socket ports.

    ```shell
    #!/usr/bin/env bash
    # $1 devices, $2 API port, $3 DP size, $4 DP rank
    # $5 DP master IP, $6 DP RPC port, $7 TP size

    LOCAL_IP="<CURRENT_DECODE_NODE_IP>"
    NIC_NAME="<NETWORK_INTERFACE>"
    MODEL_PATH="/models"

    export VLLM_HOST_IP="$LOCAL_IP"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES="$1"
    export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_INTRA_ROCE_ENABLE=1
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=3000
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
    export VLLM_RPC_TIMEOUT=3600000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTHONHASHSEED=0
    # Rank 0 uses 60000-60099, rank 1 uses 60100-60199, and so on through rank 7.
    export HCCL_HOST_SOCKET_PORT_RANGE="60${4}00-60${4}99"
    export HCCL_NPU_SOCKET_PORT_RANGE="$HCCL_HOST_SOCKET_PORT_RANGE"

    vllm serve "$MODEL_PATH" \
      --host 0.0.0.0 \
      --port "$2" \
      --data-parallel-size "$3" \
      --data-parallel-rank "$4" \
      --data-parallel-address "$5" \
      --data-parallel-rpc-port "$6" \
      --tensor-parallel-size "$7" \
      --enable-expert-parallel \
      --seed 1024 \
      --served-model-name glm \
      --limit-mm-per-prompt '{"image": 7, "video": 0}' \
      --safetensors-load-strategy prefetch \
      --max-model-len 1048576 \
      --max-num-seqs 40 \
      --max-num-batched-tokens 240 \
      --trust-remote-code \
      --quantization ascend \
      --kv-cache-dtype int8 \
      --attention-config.indexer_kv_dtype int8 \
      --enable-chunked-prefill \
      --enable-prefix-caching \
      --prefix-cache-retention-interval None \
      --gpu-memory-utilization 0.9 \
      --async-scheduling \
      --tool-call-parser glm47 \
      --reasoning-parser glm47 \
      --enable-auto-tool-choice \
      --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": false}' \
      --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
      --additional-config '{
        "enable_shared_expert_dp": true,
        "scheduler_config": {"recompute_scheduler_enable": true},
        "enable_flashcomm1": false,
        "ascend_compilation_config": {
          "enable_npugraph_ex": true,
          "enable_static_kernel": false,
          "enable_super_kernel": false
        }
      }' \
      --kv-transfer-config '{
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_consumer",
        "kv_port": 30200,
        "kv_connector_extra_config": {
          "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 8},
          "decode": {"dp_size": 8, "tp_size": 2, "pcp_size": 1}
        }
      }'
    ```

    <a id="glm53-flash-a2-decode-command"></a>

    ##### Start D0 and D1

    Start four TP2 engines on each Decode node. D0 runs DP ranks 0-3
    and D1 runs ranks 4-7. Both nodes use D0's address for DP
    coordination and expose API ports `9900-9903`.

    ```shell
    # D0
    python3 launch_online_dp.py \
      --template ./run_d.sh \
      --dp-size 8 \
      --tp-size 2 \
      --pcp-size 1 \
      --dp-size-local 4 \
      --dp-rank-start 0 \
      --dp-address "<DECODE_NODE0_IP>" \
      --dp-rpc-port 12325 \
      --vllm-start-port 9900

    # D1
    python3 launch_online_dp.py \
      --template ./run_d.sh \
      --dp-size 8 \
      --tp-size 2 \
      --pcp-size 1 \
      --dp-size-local 4 \
      --dp-rank-start 4 \
      --dp-address "<DECODE_NODE0_IP>" \
      --dp-rpc-port 12325 \
      --vllm-start-port 9900
    ```

    <a id="glm53-flash-a2-proxy"></a>

    ##### Deploy the PD Proxy

    Check `GET /v1/models` on P0:9081, P1:9082 and ports 9900-9903
    on both Decode nodes. Once all ten APIs are ready, open a separate
    terminal on P0 and start the proxy. Adjust the path to the proxy
    example if you use a source checkout.

    ```shell
    P0_IP="<PREFILL_NODE0_IP>"
    P1_IP="<PREFILL_NODE1_IP>"
    D0_IP="<DECODE_NODE0_IP>"
    D1_IP="<DECODE_NODE1_IP>"

    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
    python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
      --host 0.0.0.0 \
      --port 8081 \
      --prefiller-hosts "$P0_IP" "$P1_IP" \
      --prefiller-ports 9081 9082 \
      --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
                      "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
      --decoder-ports 9900 9901 9902 9903 9900 9901 9902 9903
    ```

    Alternatively, use the MindIE-Motor Coordinator as the inference proxy for PD disaggregation.

    ```shell
    P0_IP="${P0_IP:-<PREFILL_NODE0_IP>}"
    P1_IP="${P1_IP:-<PREFILL_NODE1_IP>}"
    D0_IP="${D0_IP:-<DECODE_NODE0_IP>}"
    D1_IP="${D1_IP:-<DECODE_NODE1_IP>}"

    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

    python3 -m coord \
        --host 0.0.0.0 \
        --port 8081 \
        --prefill "${P0_IP}:9081;${P1_IP}:9082" \
        --decode "${D0_IP}:9900,9901,9902,9903;${D1_IP}:9900,9901,9902,9903"
    ```

    Send [verification requests](#6-functional-verification) to port
    `8081` with the served model name `glm`.

    ##### Key parameter differences from the A3 series layout

    - A2 uses DP2/TP1/PCP8 for Prefill and DP8/TP2 for Decode across
      four nodes. A3 ordinary PD uses DP1/TP1/PCP16 for Prefill and
      DP16/TP1 for Decode across two nodes.
    - On A2, each Prefill engine uses eager mode, up to 32 sequences and
      8,192 batched tokens. Each Decode engine uses `FULL_DECODE_ONLY`,
      up to 40 sequences and 240 batched tokens.
    - Both A2 roles use INT8 attention and indexer caches, three MTP
      tokens and `--gpu-memory-utilization 0.9`. The 1,048,576-token
      limit includes input and output. Check KV capacity before serving
      long requests.
    - vLLM assigns each engine a unique `engine_id`. Reserve Mooncake
      handshake and scheduler ports 30000-30017 for Prefill and
      30200-30223 for Decode.

### 5.4 Prefill-Decode Disaggregation with KV Cache Pool

This section uses Memcache as the AscendStoreConnector backend for KV Cache Pooling.
On A2 series, MooncakeConnectorV2 remains the Prefill-to-Decode KV transfer connector.
Memcache provides the shared pool. Select the platform subsection that matches the
PD topology in [PD Disaggregated Deployment](#53-1p1d-pd-disaggregated-deployment).
`MultiConnector` combines two connectors:

- `MooncakeConnectorV2` continues to transfer KV cache from Prefill to Decode.
- `AscendStoreConnector` lets Prefill look up, load, and save cached prefixes
  in the KV Cache Pool, reducing repeated Prefill computation.

For backend installation, hardware dependencies, memory sizing, eviction,
and tenant options, refer to the [KV Cache Pool Deployment Guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md).

=== "950DT&950PR products"

    #### 950DT&950PR products {: #glm53-flash-5-4-950dt }

    Reuse the Prefill TP1/PCP8/DP1 and Decode TP1/PCP1/DP8 topology,
    launcher and proxy from [Section 5.3](#glm53-flash-5-3-950dt).
    Both roles use EP8, FP8 main KV cache and an FP8 indexer.
    Keep the serving parameters from Section 5.3, including `--use-replayssm`
    and `--enable-prefix-caching` on both roles.

    ##### Prepare Memcache

    Follow the [Memcache backend setup](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend)
    to install Memcache and check device-side UB connectivity for `device_urma`.
    This example uses one MetaService and an embedded LocalService in each
    vLLM worker. Replace `<META_SERVICE_IP>` with the same reachable address
    in both files. Use `<MEMCACHE_CONFIG_DIR>` for the directory containing
    the configuration files inside each container.

    **Two tiers (HBM and DRAM)**

    Update `mmc-local.conf` on both Prefill and Decode nodes. Each node has
    eight workers contributing 60 GB of DRAM each (480 GB per node).
    vLLM keeps its local KV cache in HBM. Memcache reserves no additional HBM.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:6000
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_urma
    ock.mmc.local_service.dram.size = 60GB
    ock.mmc.local_service.max.dram.size = 2048GB
    ock.mmc.local_service.hbm.size = 0GB
    ock.mmc.local_service.max.hbm.size = 0GB
    ock.mmc.local_service.storage.enabled = false
    ock.mmc.log_level = error
    ```

    Update `mmc-meta.conf` on the metadata host for both two-tier and
    three-tier pooling.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
    ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:6000
    ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:18000
    ock.mmc.log_level = error
    ```

    **Optional third tier (SSD)**

    On both nodes, replace the `storage.enabled = false` line in
    `mmc-local.conf` with the settings below. Use the device passed to
    the container in Section 4. For functional tests,
    you can use a dedicated loop device as described in the
    [Memcache setup guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend).

    **`force_new_disk = true` reinitializes the cache on every startup and
    can erase data.** Check that the device has no mount points or filesystem
    signatures. The eight LocalServices on each host share the device.
    Reserve another 5 GB of DRAM per worker for UBS I/O (40 GB per node),
    in addition to the 480 GB pool and memory for vLLM and the OS.

    ```ini
    ock.mmc.local_service.storage.enabled = true
    ubsio.disk.path = <DEDICATED_SSD_DEVICE>
    ubsio.mem.size_in_gb = 5
    ubsio.standalone.device_count = 8
    ubsio.standalone.force_new_disk = true
    ```

    ##### Start MetaService and configure the workers

    Start one MetaService on the metadata host in a separate terminal.

    ```shell
    export MMC_META_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-meta.conf"
    python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'
    ```

    For both two-tier and three-tier pooling, replace the `VLLM_USE_FASTOKENS`
    export from Section 5.3 in each `run_dp_template.sh` with the block below.
    This disables `fastokens` on Prefill and Decode even if the container enables it.
    The workers start their embedded LocalServices automatically.

    ```shell
    unset VLLM_USE_FASTOKENS
    export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-local.conf"
    export PYTHONHASHSEED=0
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    ```

    ##### Configure KV transfer

    Use the same connectors for both storage options. Set `use_layerwise=true`
    for Prefill and `use_layerwise=false` for Decode.

    For cold traffic with a long shared prefix and different suffixes, try adding
    [`--prefix-cache-retention-interval None`](https://docs.vllm.ai/en/latest/configuration/engine_args/#-prefix-cache-retention-interval) to the Prefill command.
    Check HBM and pool usage, since retaining more checkpoints can increase cache use.

    1. On the Prefill node, replace the final `--kv-transfer-config`
       argument in `run_dp_template.sh` with the following fragment.
       Keep the remaining Prefill flags from Section 5.3, including
       `ASCEND_RT_VISIBLE_DEVICES="$1"`, PCP8, FP8 indexer and eager execution.

        ```shell
          --kv-transfer-config \
          '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_producer",
                  "kv_port": 26010,
                  "kv_connector_extra_config": {
                    "prefill": {"dp_size": 1, "tp_size": 1, "pcp_size": 8},
                    "decode": {"dp_size": 8, "tp_size": 1, "pcp_size": 1}
                  }
                },
                {
                  "kv_connector": "AscendStoreConnector",
                  "kv_role": "kv_producer",
                  "kv_connector_extra_config": {
                    "backend": "memcache",
                    "use_layerwise": true,
                    "lookup_rpc_port": "0"
                  }
                }
              ]
            }
          }'
        ```

    2. On the Decode node, replace the final `--kv-transfer-config`
       argument in `run_dp_template.sh` with the following fragment.
       Keep the remaining Decode flags from Section 5.3, including
       `ASCEND_RT_VISIBLE_DEVICES="$1"`, the FP8 indexer, MTP5 and `FULL_DECODE_ONLY`.

        ```shell
          --kv-transfer-config \
          '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "engine_id": "1",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_consumer",
                  "kv_port": 27010,
                  "kv_connector_extra_config": {
                    "prefill": {"dp_size": 1, "tp_size": 1, "pcp_size": 8},
                    "decode": {"dp_size": 8, "tp_size": 1, "pcp_size": 1}
                  }
                },
                {
                  "kv_connector": "AscendStoreConnector",
                  "kv_role": "kv_consumer",
                  "kv_connector_extra_config": {
                    "backend": "memcache",
                    "use_layerwise": false,
                    "lookup_rpc_port": "0"
                  }
                }
              ]
            }
          }'
        ```

    `lookup_rpc_port` identifies a local IPC endpoint. AscendStore appends
    the DP index, so the eight Decode ranks can use the same value.
    Prefill loads and saves pooled prefixes. Decode receives KV cache
    through `MooncakeConnectorV2` and contributes capacity to the pool.

    ##### Start and verify the pool

    After MetaService is ready, start both engines and the proxy using
    [Section 5.3](#glm53-flash-5-3-950dt). Check that all LocalServices
    register with the same MetaService.

    To verify the third tier, send requests with distinct long prefixes
    until the pool evicts an earlier prefix from DRAM to disk. Repeat that
    prefix after it has left the local HBM cache. Check for a disk write
    followed by a read from the cache device and a corresponding Prefill
    cache hit. A hit in HBM or DRAM alone does not verify the SSD tier.

=== "A3 series"

    #### A3 series {: #glm53-flash-5-4-a3 }

    This KV Cache Pool example uses DP1/TP1/PCP16 Prefill and DP16/TP1 Decode,
    using Model Runner V2 and native KDA. Prepare separate `run_p.sh` and
    `run_d.sh` files for this scenario from the [A3 series PD example](#glm53-flash-5-3-a3).
    Before adding the pool connectors, restore these pool-specific settings:

    - Use Prefill DP1/TP1/PCP16 and Decode DP16/TP1 with the startup commands below.
    - Set `num_speculative_tokens` to `3` on both roles, remove `--use-replayssm`,
      and set `--limit-mm-per-prompt` to `'{"image":1}'`.
    - On Prefill, set EPLB `window_size` and `step_interval` to `3000`,
      and `num_redundant_experts` to `0`; remove `--api-server-count 1`.
    - On Decode, set `HCCL_BUFFSIZE=1024` and `multistream_overlap_shared_expert`
      to `true`.
      Remove `enable_fused_mc2`, `finegrained_tp_config`, and
      `ascend_compilation_config` from `--additional-config`.

    Keep `ASCEND_RT_VISIBLE_DEVICES="$1"`, INT8 main KV cache,
    BF16 SSM state, and the role-specific scheduling limits.
    Prefill uses 64 sequences and 16384 batched tokens; Decode uses 40
    sequences and 240 batched tokens. Both roles limit image input to one image.
    Add `--enable-prefix-caching` for this pooling example.
    Add the Memcache environment settings and replace the connectors as
    described below. Use the layerwise proxy in this section for this topology.

    ##### Prepare the Memcache Backend

    Follow [Scenario 2: Memcache Backend](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend)
    for prerequisite checks and memory sizing. The A3 series
    configuration uses `device_sdma`, which requires LingQu Computing Network
    1.5 or later. Also check the HDK and CANN requirements in the guide's
    [HDK and CANN Version Compatibility Reference](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#hdk-and-cann-version-compatibility-reference).

    LingQu Computing Network is a host-side platform prerequisite for `device_sdma`, not the version of the Memcache Python package. Before starting the containers, have the platform administrator check the installed LingQu release against the server's vendor installation records and confirm version 1.5 or later together with the HDK/CANN compatibility matrix linked above. Installing or upgrading `memcache-hybrid` alone does not establish this prerequisite.

    **When starting the A3 series containers on both Prefill and Decode nodes, you must include the following read-only mount in the Docker command from Section 4:**

    ```shell
    -v /etc/hccn.conf:/etc/hccn.conf:ro \
    ```

    The Docker images in Section 4 already include `memfabric-hybrid` and
    `memcache-hybrid`. Locate the installed Memcache package in each container:

    ```shell
    pip show memcache_hybrid
    ```

    The `Location` field from `pip show` is `<PYTHON_SITE_PACKAGES>` in the
    commands below. Replace `<CONFIG_DIRECTORY>` with the absolute directory
    containing the configuration files on each node.

    This example stores pooled KV cache in DRAM on both the Prefill and Decode
    nodes. One standalone Memcache LocalService on each node provides its pool capacity.
    Decode receives KV cache through `MooncakeConnectorV2`.

    On the Prefill node, create `mmc-meta.conf`:

    ```ini
    ock.mmc.meta_service_url = tcp://<PREFILL_NODE_IP>:5000
    ock.mmc.meta_service.config_store_url = tcp://<PREFILL_NODE_IP>:6000
    ock.mmc.meta_service.metrics_url = http://<PREFILL_NODE_IP>:8000
    ock.mmc.log_level = info
    ```

    On both the Prefill and Decode nodes, create the following `mmc-local.conf`:

    ```ini
    ock.mmc.meta_service_url = tcp://<PREFILL_NODE_IP>:5000
    ock.mmc.local_service.config_store_url = tcp://<PREFILL_NODE_IP>:6000
    ock.mmc.log_level = info
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_sdma
    ock.mmc.local_service.dram.size = 0GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ock.mmc.local_service.storage.enabled = false
    ```

    Copy it to `mmc-local-standalone.conf` on each node and set `dram.size` to
    the provider's DRAM budget, for example `320GB` per node for a `640GB` pool.
    Reserve memory for the operating system and vLLM, and align the provider size
    to `1GB` for `device_sdma`.

    `world_size` is the maximum number of LocalServices supported by Memcache.
    Keep it consistent across the pool and large enough for the 32 workers and
    two providers in this deployment.

    ##### Add the Pool Environment Variables

    In both `run_p.sh` and `run_d.sh`, add the following exports before
    `exec vllm serve`:

    ```shell
    MEMCACHE_PACKAGE_DIR="<PYTHON_SITE_PACKAGES>/memcache_hybrid"
    PYTHON_LIB_DIR="$(python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"

    export PYTHONHASHSEED=0
    export MMC_LOCAL_CONFIG_PATH="<CONFIG_DIRECTORY>/mmc-local.conf"
    export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}/lib:${PYTHON_LIB_DIR}:${LD_LIBRARY_PATH:-}"

    export ACL_OP_INIT_MODE=1
    export ASCEND_ENABLE_USE_FABRIC_MEM=1
    ```

    Use the same `PYTHONHASHSEED` and Memcache service endpoints on both nodes.

    ##### Update the Prefill and Decode Connectors

    For A3 series KV Cache Pool deployment, add `--enable-prefix-caching` to both
    `run_p.sh` and `run_d.sh` prepared above, and keep
    chunked prefill enabled (the model default). GLM-5.3-Flash has
    linear-attention state, and `AscendStoreConnector`
    requires `mamba_cache_mode=align`; the model configuration selects this mode
    when prefix caching is enabled. Keep the hybrid KV cache manager enabled.

    Set `use_layerwise=true` for `MooncakeConnectorV2` on both roles to push
    KV cache from Prefill to Decode layer by layer. For `AscendStoreConnector`,
    enable layerwise pool access only on Prefill. Decode receives KV cache
    through Mooncake and keeps both `use_layerwise` and `enable_lookup` disabled
    on the store connector.

    Replace the final `--kv-transfer-config` argument in `run_p.sh` with the
    following fragment. Keep the pool-specific overrides above and
    the remaining A3 series Prefill flags, including
    `--max-num-seqs 64`.

    ```shell
      --kv-transfer-config \
      '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_producer",
        "engine_id": "0",
        "kv_connector_extra_config": {
          "connectors": [
            {
              "kv_connector": "MooncakeConnectorV2",
              "kv_role": "kv_producer",
              "kv_port": "30000",
              "kv_connector_extra_config": {
                "transfer_backend": "memfabric",
                "memfabric_transfer_protocol": "device_rdma",
                "prefill": {
                  "dp_size": 1,
                  "tp_size": 1,
                  "pcp_size": 16
                },
                "decode": {
                  "dp_size": 16,
                  "tp_size": 1,
                  "pcp_size": 1
                },
                "use_layerwise": true
              }
            },
            {
              "kv_connector": "AscendStoreConnector",
              "kv_role": "kv_producer",
              "kv_connector_extra_config": {
                "backend": "memcache",
                "use_layerwise": true,
                "lookup_rpc_port": '"$((37000 + $4))"'
              }
            }
          ]
        }
      }'
    ```

    In `run_d.sh`, keep `FULL_DECODE_ONLY` graph mode from Section 5.3 and
    use MTP3 without ReplaySSM. Replace the final `--kv-transfer-config`
    argument with the following fragment.

    ```shell
      --kv-transfer-config \
      '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_consumer",
        "engine_id": "1",
        "kv_connector_extra_config": {
          "connectors": [
            {
              "kv_connector": "MooncakeConnectorV2",
              "kv_role": "kv_consumer",
              "kv_port": "36580",
              "kv_connector_extra_config": {
                "transfer_backend": "memfabric",
                "memfabric_transfer_protocol": "device_rdma",
                "prefill": {
                  "dp_size": 1,
                  "tp_size": 1,
                  "pcp_size": 16
                },
                "decode": {
                  "dp_size": 16,
                  "tp_size": 1,
                  "pcp_size": 1
                },
                "use_layerwise": true
              }
            },
            {
              "kv_connector": "AscendStoreConnector",
              "kv_role": "kv_consumer",
              "kv_connector_extra_config": {
                "backend": "memcache",
                "use_layerwise": false,
                "enable_lookup": false,
                "lookup_rpc_port": '"$((37100 + $4))"'
              }
            }
          ]
        }
      }'
    ```

    `$4` is the DP rank passed by `launch_online_dp.py`. Each engine must have a
    unique `lookup_rpc_port`. The Prefill lookup value is `37000`, and the
    Decode lookup values are `37100-37115`. Mooncake uses KV base port `30000`
    on Prefill and `36580` on Decode. Workers and schedulers derive their
    ports from the topology.

    ##### Start the Services

    Start the pool before launching the vLLM workers.

    1. In a separate terminal in the Prefill container, start MetaService.
       Ensure ports `5000` and `6000` are reachable from both nodes and port
       `8000` is available for metrics.

       ```shell
       MEMCACHE_PACKAGE_DIR="<PYTHON_SITE_PACKAGES>/memcache_hybrid"
       PYTHON_LIB_DIR="$(python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
       export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}/lib:${PYTHON_LIB_DIR}:${LD_LIBRARY_PATH:-}"
       export MMC_META_CONFIG_PATH="<CONFIG_DIRECTORY>/mmc-meta.conf"
       python -c "from memcache_hybrid import MetaService; MetaService.main()"
       ```

    2. [Start a standalone Memcache provider on each node](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#Memcache-and-vLLM-Separated-Deployment)
       with `mmc-local-standalone.conf` and wait for both providers to register capacity.
    3. Start Decode with DP16/TP1. Wait until all 16 engines on ports `9900-9915` are ready.

       ```shell
       python3 launch_online_dp.py --template ./run_d.sh \
         --dp-size 16 --tp-size 1 --dp-address "<DECODE_NODE_IP>" \
         --vllm-start-port 9900
       ```

    4. Start Prefill with DP1/TP1/PCP16. Wait until the engine on port `9081` is ready.

       ```shell
       python3 launch_online_dp.py --template ./run_p.sh \
         --dp-size 1 --tp-size 1 --pcp-size 16 --dp-address "<PREFILL_NODE_IP>" \
         --vllm-start-port 9081
       ```

    5. Start the layerwise proxy in a separate terminal on the Prefill node.
       Set `P_IP` to the Prefill IPv4 address reachable from Decode. For proxy
       versions with multiple workers, also allow the [worker callback ports](../features/pd_disaggregation_mooncake_multi_node.md#7-example-proxy-for-deployment)
       from Decode (ports `8082-8085` with four workers).

       ```shell
       P_IP="<PREFILL_NODE_IP>"
       D_IP="<DECODE_NODE_IP>"

       unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
       python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py \
         --host "$P_IP" --port 8081 \
         --prefiller-hosts "$P_IP" --prefiller-ports 9081 \
         --decoder-hosts "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
           "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
           "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
           "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
         --decoder-ports 9900 9901 9902 9903 9904 9905 9906 9907 \
           9908 9909 9910 9911 9912 9913 9914 9915
       ```

       Send requests to `<PREFILL_NODE_IP>:8081` using
       [Functional Verification](#6-functional-verification).

    <a id="glm53-flash-pool-reuse"></a>

    ##### Verify KV Cache Reuse

    Warm up the pool through the proxy with a prompt longer than one cache
    block, then repeat requests with the same prefix. Check Prefill output for
    successful pool saves, lookups, loads, and cache hits, and check Decode
    output for successful P→D transfers.

    Compare `vllm:external_prefix_cache_hits_total` at the Prefill API's
    `/metrics` endpoint before and after repeating the prefix. An increase
    indicates an external cache hit. Check the Prefill log for positive
    `kvpool hit tokens` and `need to load` values for the repeated request.
    Confirm that the request completes successfully.

    With one Prefill engine, a repeated request can hit its local prefix cache.
    In an isolated validation deployment, start Prefill with
    `VLLM_SERVER_DEV_MODE=1`. After the warm-up save completes, send
    `POST /reset_prefix_cache?reset_external=false` to Prefill port `9081`.
    Repeat the prefix after the local reset succeeds. Only
    complete, cacheable blocks are reused, so a partial trailing block can
    still require computation.

=== "A2 series"

    #### A2 series {: #glm53-flash-5-4-a2 }

    Use four A2 nodes with eight 64GB devices each. `MultiConnector`
    combines `MooncakeConnectorV2` for Prefill-to-Decode transfer with
    `AscendStoreConnector` for non-layerwise Memcache pooling.

    | Nodes | Parallelism | DP ranks | API ports |
    | --- | --- | --- | --- |
    | P0, P1 | DP2/TP1/PCP8 | 0 on P0, 1 on P1 | P0:9081, P1:9082 |
    | D0, D1 | DP8/TP2/PCP1 | 0-3 on D0, 4-7 on D1 | 9900-9903 on each node |

    Save [`launch_online_dp.py`](#53-1p1d-pd-disaggregated-deployment)
    next to the pooled role script on each node. The templates below
    include all serving options and both connectors.

    ##### Prepare Memcache

    Follow the [Memcache backend setup](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend) for prerequisites and installation. For A2, check the guide's [HDK/CANN compatibility reference](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#hdk-and-cann-version-compatibility-reference): HDK 25.5 or later is recommended and CANN 9.1.0 or later is required.
    Confirm `/etc/hccn.conf` is visible inside every engine container (mount the host file when needed), and that the configured service IP and NIC match the A2 network. Install `memfabric-hybrid>=1.3.0` and `memcache-hybrid>=1.3.0`. All nodes must reach the same MetaService.

    Prepare `mmc-meta.conf` on the MetaService host:

    ```ini
    ock.mmc.meta_service_url = tcp://<MEMCACHE_META_IP>:5000
    ock.mmc.meta_service.config_store_url = tcp://<MEMCACHE_META_IP>:6000
    ock.mmc.meta_service.metrics_url = http://<MEMCACHE_META_IP>:8009
    ock.mmc.log_level = info
    ```

    Prepare `mmc-local.conf` in shared storage or place an identical copy on
    every Prefill and Decode node. Keep its MetaService endpoints identical to
    `mmc-meta.conf`. `dram.size` is the
    allocation per LocalService; non-zero `device_*` allocations are aligned
    to 1GB. `40GB` is an example only. Check available host memory with
    `free -h`, reserve headroom for the OS and vLLM, and size the pool for the
    workload.

    In this topology, each host runs eight model-parallel workers when all
    configured devices are used: one Prefill rank with PCP8, or four Decode
    ranks with TP2. Each worker initializes a LocalService, so estimate each
    host's DRAM contribution as eight times `dram.size`; use the actual worker
    count if it differs. `world_size` is the maximum supported number of
    LocalServices, not a DP-rank count. Keep it consistent and large enough
    across the deployment; changing it after ranks connect requires restarting
    MetaService.

    ```ini
    ock.mmc.meta_service_url = tcp://<MEMCACHE_META_IP>:5000
    ock.mmc.local_service.config_store_url = tcp://<MEMCACHE_META_IP>:6000
    ock.mmc.log_level = info
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_rdma
    ock.mmc.local_service.dram.size = 40GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ock.mmc.local_service.storage.enabled = false
    ```

    This configuration pools DRAM only; SSD device parameters are not needed.

    Mount the configuration directory in each container if the files are
    on the host. Check the [Memcache backend prerequisites](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend)
    for host huge pages and RDMA resources before starting services.

    ##### Check paths in each container

    Run these commands in the Python environment used by vLLM on each
    Prefill and Decode node. Replace the placeholders in both templates
    with the values for that container.

    ```shell
    python3 -m pip show memcache-hybrid
    python3 -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))'
    ```

    | Placeholder | Value to enter |
    | --- | --- |
    | `<MEMCACHE_ROOT>` | Append `/memcache_hybrid` to the `Location` from `pip show`. Check that the resulting directory contains `lib/`. |
    | `<PYTHON_LIB_DIR>` | Use the `LIBDIR` printed by the second command. |
    | `<PATH_TO_MMC_LOCAL_CONF>` | Use the absolute path to the readable `mmc-local.conf` inside the container. |

    ##### Prefill template with Memcache

    Save `run_p_pool.sh` on P0 and P1. Set the IP, interface, checkpoint
    and MemCache paths for each Prefill container.

    ```shell
    #!/usr/bin/env bash
    # $1 devices, $2 API port, $3 DP size, $4 DP rank
    # $5 DP master IP, $6 DP RPC port, $7 TP size

    LOCAL_IP="<CURRENT_PREFILL_NODE_IP>"
    NIC_NAME="<NETWORK_INTERFACE>"
    MODEL_PATH="/models"

    export VLLM_HOST_IP="$LOCAL_IP"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES="$1"
    export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_INTRA_ROCE_ENABLE=1
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=3000
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
    export VLLM_RPC_TIMEOUT=3600000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTHONHASHSEED=0

    # MemCache
    export ACL_OP_INIT_MODE=1
    export MEMCACHE_ROOT="<MEMCACHE_ROOT>"
    export PYTHON_LIB_DIR="<PYTHON_LIB_DIR>"
    export MMC_LOCAL_CONFIG_PATH="<PATH_TO_MMC_LOCAL_CONF>"
    export LD_LIBRARY_PATH="${MEMCACHE_ROOT}/lib:${PYTHON_LIB_DIR}:${LD_LIBRARY_PATH:-}"
    export PYTHONPATH="${PYTHON_LIB_DIR}:${PYTHONPATH:-}"

    vllm serve "$MODEL_PATH" \
      --host 0.0.0.0 \
      --port "$2" \
      --data-parallel-size "$3" \
      --data-parallel-rank "$4" \
      --data-parallel-address "$5" \
      --data-parallel-rpc-port "$6" \
      --tensor-parallel-size "$7" \
      --prefill-context-parallel-size 8 \
      --enable-expert-parallel \
      --seed 1024 \
      --served-model-name glm \
      --limit-mm-per-prompt '{"image": 7, "video": 0}' \
      --safetensors-load-strategy prefetch \
      --max-model-len 1048576 \
      --max-num-seqs 32 \
      --max-num-batched-tokens 8192 \
      --trust-remote-code \
      --quantization ascend \
      --kv-cache-dtype int8 \
      --attention-config.indexer_kv_dtype int8 \
      --enable-chunked-prefill \
      --enable-prefix-caching \
      --prefix-cache-retention-interval None \
      --gpu-memory-utilization 0.9 \
      --async-scheduling \
      --tool-call-parser glm47 \
      --reasoning-parser glm47 \
      --enable-auto-tool-choice \
      --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": false}' \
      --enforce-eager \
      --additional-config '{"enable_flashcomm1": false}' \
      --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_producer",
        "kv_port": 30000,
        "kv_connector_extra_config": {
          "connectors": [
            {
              "kv_connector": "MooncakeConnectorV2",
              "kv_role": "kv_producer",
              "kv_port": 30000,
              "kv_connector_extra_config": {
                "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 8},
                "decode": {"dp_size": 8, "tp_size": 2, "pcp_size": 1}
              }
            },
            {
              "kv_connector": "AscendStoreConnector",
              "kv_role": "kv_producer",
              "kv_connector_extra_config": {
                "lookup_rpc_port": "0",
                "backend": "memcache",
                "use_layerwise": false
              }
            }
          ]
        }
      }'
    ```

    ##### Decode template with MemCache

    Save `run_d_pool.sh` on D0 and D1. Set the node IP, interface,
    checkpoint and MemCache paths for each Decode container.

    ```shell
    #!/usr/bin/env bash
    # $1 devices, $2 API port, $3 DP size, $4 DP rank
    # $5 DP master IP, $6 DP RPC port, $7 TP size

    LOCAL_IP="<CURRENT_DECODE_NODE_IP>"
    NIC_NAME="<NETWORK_INTERFACE>"
    MODEL_PATH="/models"

    export VLLM_HOST_IP="$LOCAL_IP"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES="$1"
    export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_INTRA_ROCE_ENABLE=1
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=3000
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
    export VLLM_RPC_TIMEOUT=3600000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTHONHASHSEED=0
    # Rank 0 uses 60000-60099, rank 1 uses 60100-60199, and so on through rank 7.
    export HCCL_HOST_SOCKET_PORT_RANGE="60${4}00-60${4}99"
    export HCCL_NPU_SOCKET_PORT_RANGE="$HCCL_HOST_SOCKET_PORT_RANGE"

    # MemCache
    export ACL_OP_INIT_MODE=1
    export MEMCACHE_ROOT="<MEMCACHE_ROOT>"
    export PYTHON_LIB_DIR="<PYTHON_LIB_DIR>"
    export MMC_LOCAL_CONFIG_PATH="<PATH_TO_MMC_LOCAL_CONF>"
    export LD_LIBRARY_PATH="${MEMCACHE_ROOT}/lib:${PYTHON_LIB_DIR}:${LD_LIBRARY_PATH:-}"
    export PYTHONPATH="${PYTHON_LIB_DIR}:${PYTHONPATH:-}"

    vllm serve "$MODEL_PATH" \
      --host 0.0.0.0 \
      --port "$2" \
      --data-parallel-size "$3" \
      --data-parallel-rank "$4" \
      --data-parallel-address "$5" \
      --data-parallel-rpc-port "$6" \
      --tensor-parallel-size "$7" \
      --enable-expert-parallel \
      --seed 1024 \
      --served-model-name glm \
      --limit-mm-per-prompt '{"image": 7, "video": 0}' \
      --safetensors-load-strategy prefetch \
      --max-model-len 1048576 \
      --max-num-seqs 40 \
      --max-num-batched-tokens 240 \
      --trust-remote-code \
      --quantization ascend \
      --kv-cache-dtype int8 \
      --attention-config.indexer_kv_dtype int8 \
      --enable-chunked-prefill \
      --enable-prefix-caching \
      --prefix-cache-retention-interval None \
      --gpu-memory-utilization 0.9 \
      --async-scheduling \
      --tool-call-parser glm47 \
      --reasoning-parser glm47 \
      --enable-auto-tool-choice \
      --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": false}' \
      --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
      --additional-config '{
        "enable_shared_expert_dp": true,
        "scheduler_config": {"recompute_scheduler_enable": true},
        "enable_flashcomm1": false,
        "ascend_compilation_config": {
          "enable_npugraph_ex": true,
          "enable_static_kernel": false,
          "enable_super_kernel": false
        }
      }' \
      --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_consumer",
        "kv_port": 30200,
        "kv_connector_extra_config": {
          "connectors": [
            {
              "kv_connector": "MooncakeConnectorV2",
              "kv_role": "kv_consumer",
              "kv_port": 30200,
              "kv_connector_extra_config": {
                "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 8},
                "decode": {"dp_size": 8, "tp_size": 2, "pcp_size": 1}
              }
            },
            {
              "kv_connector": "AscendStoreConnector",
              "kv_role": "kv_consumer",
              "kv_connector_extra_config": {
                "lookup_rpc_port": "0",
                "backend": "memcache",
                "use_layerwise": false
              }
            }
          ]
        }
      }'
    ```

    vLLM assigns a unique engine ID to each process. Both connectors
    inherit this ID. The store's local IPC path includes the DP rank,
    so the ranks in this example can share `lookup_rpc_port` value
    `"0"`. Choose a separate value for any other service sharing the
    same RPC directory.

    ##### Start and verify the pool

    On the metadata host, replace `<PATH_TO_MMC_META_CONF>` with the
    absolute path to `mmc-meta.conf` in the MetaService environment.
    Start MetaService once. All four engine nodes
    must reach ports 5000 and 6000 and the metrics endpoint on 8009.

    ```shell
    export MMC_META_CONFIG_PATH="<PATH_TO_MMC_META_CONF>"
    python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'
    ```

    Start Prefill on P0 and P1. Run each command on the indicated node.

    ```shell
    # P0
    python3 launch_online_dp.py \
      --template ./run_p_pool.sh \
      --dp-size 2 \
      --tp-size 1 \
      --pcp-size 8 \
      --dp-size-local 1 \
      --dp-rank-start 0 \
      --dp-address "<PREFILL_NODE0_IP>" \
      --dp-rpc-port 12321 \
      --vllm-start-port 9081

    # P1
    python3 launch_online_dp.py \
      --template ./run_p_pool.sh \
      --dp-size 2 \
      --tp-size 1 \
      --pcp-size 8 \
      --dp-size-local 1 \
      --dp-rank-start 1 \
      --dp-address "<PREFILL_NODE0_IP>" \
      --dp-rpc-port 12321 \
      --vllm-start-port 9082
    ```

    Start Decode on D0 and D1. Run each command on the indicated node.

    ```shell
    # D0
    python3 launch_online_dp.py \
      --template ./run_d_pool.sh \
      --dp-size 8 \
      --tp-size 2 \
      --pcp-size 1 \
      --dp-size-local 4 \
      --dp-rank-start 0 \
      --dp-address "<DECODE_NODE0_IP>" \
      --dp-rpc-port 12325 \
      --vllm-start-port 9900

    # D1
    python3 launch_online_dp.py \
      --template ./run_d_pool.sh \
      --dp-size 8 \
      --tp-size 2 \
      --pcp-size 1 \
      --dp-size-local 4 \
      --dp-rank-start 4 \
      --dp-address "<DECODE_NODE0_IP>" \
      --dp-rpc-port 12325 \
      --vllm-start-port 9900
    ```

    Check that the Memcache LocalServices are ready on all four nodes.
    Verify `GET /v1/models` on P0:9081, P1:9082 and ports 9900-9903
    on D0 and D1. In a separate terminal on P0, start the pool proxy.

    ```shell
    P0_IP="<PREFILL_NODE0_IP>"
    P1_IP="<PREFILL_NODE1_IP>"
    D0_IP="<DECODE_NODE0_IP>"
    D1_IP="<DECODE_NODE1_IP>"

    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
    python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
      --host 0.0.0.0 \
      --port 28000 \
      --prefiller-hosts "$P0_IP" "$P1_IP" \
      --prefiller-ports 9081 9082 \
      --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
                      "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
      --decoder-ports 9900 9901 9902 9903 9900 9901 9902 9903
    ```

    Send the [functional verification requests](#6-functional-verification)
    to the pool proxy on port `28000`.

    ##### Verify MemCache reuse across Prefill ranks

    The proxy on port `28000` can send two consecutive requests to P0
    when both Prefill ranks are idle. A local prefix-cache hit on P0
    does not demonstrate that P1 can load the prefix from MemCache.

    On P0, start two temporary proxies in separate terminals. Run the
    proxy command above once per row with these four options replaced.
    Keep the same Decode hosts and ports for both proxies.

    | Request | `--host` | `--port` | `--prefiller-hosts` | `--prefiller-ports` |
    | --- | --- | --- | --- | --- |
    | Warm the pool on P0 | `127.0.0.1` | `28001` | `"<PREFILL_NODE0_IP>"` | `9081` |
    | Load the prefix on P1 | `127.0.0.1` | `28002` | `"<PREFILL_NODE1_IP>"` | `9082` |

    From the same container on P0, run the following checks without other
    traffic on the Prefill ranks.

    1. Send a [completion request](#6-functional-verification) to
       `http://127.0.0.1:28001/v1/completions`. Replace the short sample
       prompt with a new prompt that spans several cache blocks. Wait for
       the request to finish and confirm in the P0 logs that the prefix
       was saved to MemCache.
    2. Record `vllm:ascend_store_load_get_keys_total` at
       `http://<PREFILL_NODE1_IP>:9082/metrics`. Send the same request
       to `http://127.0.0.1:28002/v1/completions`.
    3. Confirm that the counter increased on P1 and that its logs show
       a Memcache hit and a successful load. Check the Decode logs for
       successful KV transfers from both Prefill ranks.

    Stop the two temporary proxies when the check is complete. Continue
    using port `28000` for normal traffic.

## 6 Functional Verification {: #6-functional-verification }

Once the selected deployment is ready, query its service endpoint. For PD on
950DT&950PR products, use the separate proxy host and port `8000`.
For the A3 series/A2 PD deployment, use the Prefill node IP and proxy
port `8081`. For the A2 KV Cache Pool deployment, use the configured
proxy host and port `28000`. For a
single-node or A2 series colocated deployment, use the API endpoint exposed by its
vLLM service.

Replace `<service_ip>` and `<service_port>` with the host and port selected above.
Send a short chat request to the model served as `glm`:

```shell
curl -sS "http://<service_ip>:<service_port>/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{
        "model": "glm",
        "messages": [
            {"role": "user", "content": "What is 2 + 2? Reply with just the number."}
        ],
        "temperature": 0,
        "max_tokens": 1024
    }'
```

Check that `choices[0].message.content` contains the answer `4` and
`choices[0].finish_reason` is `"stop"`. If the finish reason is `"length"`,
the response may have been cut off before the final answer. Check
`usage.completion_tokens` and retry with a larger `max_tokens` value
within the model's context limit.

## 7 Accuracy Evaluation

### 7.1 Using AISBench {: #glm53-flash-accuracy-aisbench }

For detailed instructions, refer to [Using AISBench for accuracy evaluation](../../developer_guide/evaluation/using_ais_bench.md).

### 7.2 Accuracy Results with PD Disaggregation

The A3 series results below were obtained using an earlier PD
configuration with DP2/TP8 on the Prefill node and DP8/TP2 on the Decode node.
Evaluation requests were sent through the PD proxy. The table below lists the
generation parameters used for each dataset. See [PD Disaggregated Deployment](#53-1p1d-pd-disaggregated-deployment)
for the current serving examples.

| Dataset | Hardware | Score | generation_kwargs |
| --- | --- | --- | --- |
| GPQA | A3 series | 89.9 | `temperature=1.0, top_p=0.95, max_tokens=131072` |
| GPQA | 950DT products | 91.2 | `temperature=1.0, top_p=0.95, max_tokens=131072` |
| MMMU-PRO | A3 series | 78.4 | `temperature=1.0, top_p=0.95, max_tokens=98304` |

## 8 Performance Evaluation

### 8.1 Using AISBench

Refer to [Using AISBench for performance evaluation](../../developer_guide/evaluation/using_ais_bench.md#execute-performance-evaluation) for details.

### 8.2 Using vLLM Benchmark

Follow the [vLLM Ascend performance benchmark guide](../../developer_guide/performance_and_debug/performance_benchmark.md) for setup and workload examples. The [upstream vLLM benchmark reference](https://docs.vllm.ai/en/latest/benchmarking/) documents the shared benchmark CLI.

## 9 Performance Tuning

### 9.1 Recommended Configurations {: #91-atlas-800i-a3-pd-optimizations }

The following settings are used in the A3 series reference
configuration in [A3 series PD example](#glm53-flash-5-3-a3). Use the same W8A8 weights
and role-specific settings when reproducing the deployment.

| Optimization | Role | Configuration | Purpose and constraints |
| --- | --- | --- | --- |
| Prefill context parallelism | Prefill | `--prefill-context-parallel-size 16` | The TP1 Prefill engine uses all 16 devices. |
| Prefill MoE communication | Prefill | `enable_fused_mc2: 2`, `--enable-eplb` | Uses fused MoE communication and asynchronous EPLB with the `stair` policy and `hixl` communicator. MegaMoe requires `cann_ops_transformer` and a MegaMoe-eligible model config, as described in [Fused MC2 Mode 2 Requirements](#glm53-fused-mc2-mode2). |
| Shared-expert overlap | Decode | `multistream_overlap_shared_expert: false`, `enable_fused_mc2: 2` | Disables shared-expert overlap and enables fused MC2 mode 2. |
| Decode execution | Decode | `FULL_DECODE_ONLY`, NPUGraph Ex | Uses graph execution with Static Kernel and Super Kernel disabled. |
| MTP | Prefill and Decode | `num_speculative_tokens: 5` | Uses draft graph execution on both roles; the Prefill target is eager. |
| KV capacity | Prefill and Decode | `--kv-cache-dtype int8` | Reduces KV cache memory consumption for long contexts. |

### 9.2 Tuning Guidelines {: #92-workload-specific-settings }

The settings below refer to the [A3 series PD example](#glm53-flash-5-3-a3).
For 950DT&950PR products, use the role-specific values in the [PD example](#glm53-flash-5-3-950dt).

W8A8/INT8 on A3 series and MXFP8/FP8 on 950DT&950PR products use different execution and memory
layouts, so do not copy all optimization switches between them. For supported
options and constraints, see [Additional Configuration](../../user_guide/configuration/additional_config.md),
[Context Parallelism](../../user_guide/feature_guide/context_parallel.md) and
[Graph Mode](../../user_guide/feature_guide/graph_mode.md).

- Tune `--max-num-seqs` and `--max-num-batched-tokens` independently on each
  role. The reference uses 64 sequences and 16384 batched tokens on Prefill,
  and 40 sequences and 240 batched tokens on Decode. Measure time to first
  token, time per output token, and throughput before changing these limits.
- For workloads with stable shapes, consider setting
  `ascend_compilation_config.enable_static_kernel` to `true` on Decode.
  Enable it with caution because static kernel compilation can
  substantially increase service startup time.
- If chat-template rendering becomes a bottleneck on the Prefill frontend,
  consider changing `--api-server-count 1` to `--api-server-count 4` in
  `run_p.sh` to distribute the work across four API server processes.
- Set `--max-model-len` to the required context length and adjust
  `--gpu-memory-utilization` to the available NPU memory. The reference uses
  1048576 tokens and a utilization of 0.92 on both roles.
- Enable `scheduler_config.recompute_scheduler_enable` on Decode. Keep it
  disabled on Prefill.
- For repeated prefixes, use the DRAM KV Cache Pool configuration in
  [Section 5.4](#54-prefill-decode-disaggregation-with-kv-cache-pool). On A3,
  the standalone provider on each node contributes the pool DRAM (`320GB`
  per node in this example); Prefill and Decode workers contribute none.
  Confirm pool hits when evaluating reuse benefits.

### 9.3 Tool-Assisted Tuning with msModeling

The msModeling tool (MindStudio-Modeling) tunes serving and benchmark parameters
using measured results and knowledge-base guidance. For the complete walkthrough,
refer to [Optix-for-PD-disaggregation](https://gitcode.com/Ascend/msmodeling/blob/master/docs/en/quick_start/optix_agent_pd_disaggregation.md).

## 10 FAQ

For common environment, installation, and general parameter issues, please refer to the [Public FAQs](../../faqs.md). This chapter covers model-specific issues and the container startup error described under [Glibc version error when starting the container](#docker-runtime-glibc-faq).

- **Q: How to enable function calling for GLM-5.3-Flash?**

  A: Please add following configurations in vLLM startup command.

  ```shell
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  ```

- **Q: Does GLM-5.3-Flash support `enable_thinking: false`?**

  A: No, GLM-5.3-Flash does not support `enable_thinking`.

- **Q: What should I do if I get an out-of-memory (OOM) error during prefill?**

  A: Start by reserving about 15% of device memory. On an otherwise idle
  device, try `--gpu-memory-utilization 0.85`. If the error persists, reduce
  `--max-num-batched-tokens`. Once the workload runs reliably, gradually
  increase `--gpu-memory-utilization` only if you need more KV cache.
  Retest with your heaviest workload after each change.

### Container Start Fails with a glibc Version Error {: #docker-runtime-glibc-faq }

{% include "getting_started/installation/ascend_docker_runtime_glibc_faq.inc.md" %}
