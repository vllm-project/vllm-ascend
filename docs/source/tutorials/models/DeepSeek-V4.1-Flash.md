# DeepSeek-V4.1-Flash

## 1 Introduction

!!! note

    The "PD Separation Deployment" mentioned in this document is provided only as an example/reference design to demonstrate the basic process of deploying Prefill and Decode in separated mode. It is not recommended for use in the production environment.

    **For the production environment on the customer side, [MindIE Motor](https://www.hiascend.com/document/detail/en/mindie/latest/quickstart/docs/en/user_guide/quick_start.md) + vLLM Ascend is recommended.**

[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
is a native multimodal Mixture-of-Experts (MoE) model with 552B backbone
parameters and a context length of up to 1M tokens. It uses a
40-layer Causal Encoder-Decoder (CED) architecture with 20 causal-encoder
layers and 20 decoder layers, activating 8B parameters per token during
Prefill and 16B during Decode.

The model introduces Compressed Sparse Attention 2 (CSA2), FP4 main KV cache,
SWA Bounded Replay, Single-Pass mHC, Engram conditional memory, and DSpark
speculative decoding. These designs reduce the global KV cache footprint to
890 bytes per token and the persistent KV cache footprint to approximately
one eighth of DeepSeek-V4-Flash. The model accepts text and images and supports
a continuously adjustable reasoning effort from 1 to 100.

This guide covers single-node, multi-node, Prefill-Decode (PD) disaggregated,
and KV Cache Pool deployment on A2 and A3 servers and 950DT products.

A2 and A3 support W4A8 and W8A8 weights; W4A8 is recommended for
performance and used in the examples below. The 950DT examples use the
official MXFP checkpoint.

For optimal 1P1D inference performance on 950DT products, we recommend
the latest **950DT DeepInfer** configuration. See
[Section 5.2](#52-1p1d-pd-disaggregated-deployment) for PD disaggregation and
[Section 5.3](#53-1p1d-deployment-with-memcache-kv-cache-pool) for deployment
with a KV cache pool.

DeepSeek-V4.1-Flash is supported in **vLLM Ascend v0.30.0rc1 and later**.
Starting with **v0.35.0**, this guide includes 950DT DeepInfer configurations
for both 1P1D PD disaggregated deployment and 1P1D deployment with a KV
cache pool.
The examples below follow the vLLM Ascend `releases/v0.35.0rc` branch.

For source builds, use the upstream vLLM revision recorded in
`.github/vllm-main-verified.commit` at the selected vLLM Ascend commit.

## 2 Supported Features

Refer to the [Supported Models](../../user_guide/support_matrix/supported_models.md)
for the complete support matrix and the
[Feature Guide](../../user_guide/feature_guide/index.md) for feature
configuration.

Deployment examples include DSpark speculative decoding and
`FULL_DECODE_ONLY` ACL Graph. For the optional combination of adaptive
verification and DSpark draft graph execution, see the
[A3 colocated configuration](#511-dspark-adaptive-verification-with-acl-graph).
The following table summarizes the hardware-specific configurations.

| Hardware | Weights and model runner | Colocated deployment | PD deployment and features |
| --- | --- | --- | --- |
| A2 | Ascend W4A8 or W8A8; model runner V2 | Two nodes, DP2/TP8/EP16 | Two nodes (W4A8): Prefill DP2/TP1/PCP4 and Decode DP8/TP1; four nodes (W8A8): Prefill DP4/TP4 and Decode DP8/TP2; optional Memcache KV Cache Pool (W4A8). |
| A3 | Ascend W4A8, INT8 Engram storage; model runner V2 | One node, DP4/TP4 | Two nodes: Prefill DP4/PCP4/TP1 and Decode DP16/TP1; SWA bounded replay and MegaMoE on Prefill; optional Memcache pooling. |
| 950DT products | Original MXFP checkpoint; model runner V2 | One node, DP8/TP1/EP8 | Two nodes, DP8/TP1/EP8 per role; SWA bounded replay on Prefill; optional Memcache or [Mooncake pooling](#deepseek-v41-950dt-mooncake-pool). |
| 950DT DeepInfer | Original MXFP checkpoint; model runner V2 | - | Two nodes, DP8/TP1/EP8 per role; SWA bounded replay on Prefill; optional [three-tier Memcache pooling](#deepinfer-memcache). |

The A2 configurations in this guide also use W4A8 weights and model runner
V2. The PD configuration uses Mooncake KV transfer, DP2/TP1/PCP4 on the
Prefill node, and DP8/TP1 on the Decode node, with SWA bounded replay on
Prefill, DSpark speculative decoding, and `FULL_DECODE_ONLY` ACL
Graph on Decode. The two-node colocated configuration uses DP2/TP8/EP16.

## 3 Prerequisites

### 3.1 Model Weight

The official DeepSeek-V4.1-Flash-1214 checkpoint is available from
[Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) and
[ModelScope](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214).

Select a checkpoint for the target hardware below. The A2/A3 examples use
W4A8; W8A8 alternatives and their PD layouts are listed in the table.

| Checkpoint | Hardware | Deployment | Download | Notes |
| --- | --- | --- | --- | --- |
| `DeepSeek-V4.1-Flash-1214-w4a8` | A3 series (64GB × 16) | 1 node for single-node deployment; 2 nodes for PD | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1214-w4a8) | Recommended for performance. Includes DSpark draft parameters and INT8 Engram tables. |
| `DeepSeek-V4.1-Flash-1017-w8a8` | A3 series (64GB × 16) | 1 node for single-node deployment; 2 nodes for PD | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8) | Also supported. For PD, use Prefill DP4/TP4 and Decode DP8/TP2. |
| `DeepSeek-V4.1-Flash-1214-w4a8` | A2 series (64GB × 8 per node) | 2 nodes for colocated deployment; 2 nodes for PD (1 Prefill + 1 Decode) | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1214-w4a8) | Recommended for A2. For PD, use Prefill DP2/TP1/PCP4 and Decode DP8/TP1. |
| `DeepSeek-V4.1-Flash-1017-w8a8` | A2 series (64GB × 8 per node) | 2 nodes for colocated deployment; 4 nodes for PD | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8) | Also supported. For PD, use Prefill DP4/TP4 (two nodes) and Decode DP8/TP2 (two nodes). |
| `DeepSeek-V4.1-Flash-1214` (official MXFP) | 950DT products (96 GiB × 8 per node) | 1 node for colocated deployment; 2 nodes for PD | [Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [ModelScope](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Includes DSpark parameters and Engram tables. Use `--quantization deepseek_v4_fp8`. |
| `DeepSeek-V4.1-Flash-1214` (official MXFP) | 950DT DeepInfer (96 GiB × 8 per node) | 2 nodes for 1P1D | [Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [ModelScope](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Includes DSpark parameters and Engram tables. Use `--quantization deepseek_v4_fp8`. |

For A2/A3, you can also use [msModelSlim](https://github.com/Ascend/msmodelslim)
to prepare a compatible W8A8 checkpoint from the official weights.

Download the selected checkpoint to the same absolute path on every server
and make that directory available inside each container. Replace
`<YOUR_MODEL_PATH>` in the subsequent `MODEL_PATH` assignments with this path.
Reserve host memory for Engram offloading and, when enabled, the DRAM KV
Cache Pool.

### 3.2 Verify Multi-node Communication

Before deployment, follow
[Verify Multi-node Communication](../../getting_started/installation.md#installation-multi-node-interconnect).
All servers must be able to communicate through the selected network
interfaces, and the service ports must not be blocked.

## 4 Installation

### 4.1 Docker Image Installation

{% include "getting_started/installation/ascend_docker_runtime.inc.md" %}

{% include "getting_started/installation/ascend_docker_runtime_glibc_warning.inc.md" %}

Select the tab for the target hardware. A2, A3, and 950DT products use
separate images.

=== "A3 series"

    An A3 server exposes 16 logical devices. Run this command on every A3
    server.

    ```shell
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a3
    export MODEL_ROOT="/data/weights"

    docker pull "$IMAGE"

    docker run --rm -it \
      -e ASCEND_VISIBLE_DEVICES=0-15 \
      --name deepseek-v41 \
      --net=host \
      --ipc=host \
      --device /dev/loop0 \
      -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
      -v /etc/hccn.conf:/etc/hccn.conf \
      -v "$MODEL_ROOT:$MODEL_ROOT" \
      "$IMAGE" bash
    ```

=== "A2 series"

    An A2 server exposes 8 devices. Run this command on both A2 servers.

    ```shell
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}
    export MODEL_ROOT="/data/weights"

    docker pull "$IMAGE"

    docker run --rm -it \
      -e ASCEND_VISIBLE_DEVICES=0-7 \
      --name deepseek-v41 \
      --net=host \
      --ipc=host \
      --shm-size=512g \
      -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
      -v /etc/hccn.conf:/etc/hccn.conf \
      -v "$MODEL_ROOT:$MODEL_ROOT" \
      "$IMAGE" bash
    ```

=== "950DT products"

    Prepare Ascend HDK `{{ release_hdk_version_a5 }}` on each host and verify
    the driver and firmware with `npu-smi info`. See the
    [validated software stack](../../getting_started/installation.md#installation-hardware-software-stack).

    On each participating server, pull the 950DT Ubuntu release image. Set
    `MODEL_ROOT` to the parent directory of the checkpoint.

    ```bash
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a5
    export MODEL_ROOT="/data/weights"
    export NPU_SMI="$(command -v npu-smi)"

    docker pull "$IMAGE"
    docker run --rm -it \
      -e ASCEND_VISIBLE_DEVICES=0-7 \
      --name deepseek-v41-950dt \
      --net=host \
      --shm-size=512g \
      -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
      -v "$MODEL_ROOT:$MODEL_ROOT" \
      "$IMAGE" bash
    ```

    Inside the container, run `npu-smi info` and confirm that all eight NPUs
    are visible. Run `vllm --version` to check the installed vLLM version.

    Reserve enough host memory and shared memory for Engram CPU offload and
    local DP sharing. Use the same image and absolute checkpoint path on
    every participating node. For [Memcache pooling](#531-memcache-kv-cache-pool),
    prepare the host files described in the [Memcache backend guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend).
    Add the following option before `"$IMAGE"` in the `docker run` command on each node:

    - `-v /lib/route.conf:/lib/route.conf:ro`

=== "950DT DeepInfer"

    Prepare Ascend HDK `{{ release_hdk_version_a5 }}` on each host and verify
    the driver and firmware with `npu-smi info`. See the
    [validated software stack](../../getting_started/installation.md#installation-hardware-software-stack).

    On each participating server, use an A5 image built for v0.35.0rc.
    Verify that the image includes DeepInfer, DeepSelect and DeepGEMM.
    If the tag below still points to an earlier release, set `IMAGE` to the
    matching v0.35.0rc A5 image before pulling it.
    Both the Prefill and Decode containers must include `fastokens>=0.3.6`.
    The 1P1D and Memcache examples both set `VLLM_USE_FASTOKENS=1`.
    Keep the default container entrypoint so that both workers load the
    CANN environment before starting vLLM.
    Set `MODEL_ROOT` to the parent directory of the checkpoint.

    ```bash
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a5
    export MODEL_ROOT="/data/weights"
    export NPU_SMI="$(command -v npu-smi)"

    docker pull "$IMAGE"
    docker run --rm -it \
      -e ASCEND_VISIBLE_DEVICES=0-7 \
      --name deepseek-v41-950dt \
      --net=host \
      --shm-size=512g \
      -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
      -v "$MODEL_ROOT:$MODEL_ROOT" \
      "$IMAGE" bash
    ```

    Inside the container, run `npu-smi info` and confirm that all eight NPUs
    are visible. Run `vllm --version` to check the installed vLLM version.

    Reserve enough host memory and shared memory for Engram CPU offload and
    local DP sharing. Use the same image and absolute checkpoint path on
    every participating node. For [Memcache pooling](#deepinfer-memcache),
    prepare the host files described in the [Memcache backend guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend).
    For three-tier pooling, also expose the dedicated SSD to the container.
    Replace `<DEDICATED_NVME_DEVICE>` with its absolute path on each host.
    Add the following options before `"$IMAGE"` in the `docker run` command on each node:

    - `-v /lib/route.conf:/lib/route.conf:ro`
    - `--device=<DEDICATED_NVME_DEVICE>` (SSD tier only)

Change `MODEL_ROOT` if the checkpoint is stored elsewhere. Keep the same
absolute path inside and outside every container.

### 4.2 Source Code Installation

To build from source, follow the
[software environment installation guide](../../getting_started/installation.md#installation-software-environment)
and check out the `main` branch of vLLM Ascend. Use the upstream vLLM
commit recorded in `.github/vllm-main-verified.commit` at the selected
vLLM Ascend revision.

## 5 Online Service Deployment

!!! warning

    On a low-memory server, for example a 1 TB machine, free the host from
    long-lived large memory consumers before deploying, so that enough
    contiguous 2 MB host pages are available. Otherwise a pinned host
    allocation can fail with `207001` or `EL0018 ... Insufficient_Host_Memory`
    during startup or serving, even though the host has free memory. See
    [FAQ 26](../../faqs.md#faq-host-pinned-memory-207001) for checks and
    recovery commands.

### 5.1 Single-Node Colocated Deployment {: #51-single-node-colocated-deployment }

=== "950DT products"

    This example uses DP8/TP1/EP8 on one eight-NPU server. Set `MODEL_PATH`
    to the local checkpoint path.

    ```bash
    #!/usr/bin/env bash

    # Replace <YOUR_MODEL_PATH> with the actual path recorded in [Section 3.1](#31-model-weight).
    MODEL_PATH="<YOUR_MODEL_PATH>"

    export VLLM_USE_V2_MODEL_RUNNER=1
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_BUFFSIZE=1600
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 8000 \
        --served-model-name dsv41 \
        --data-parallel-size 8 \
        --tensor-parallel-size 1 \
        --enable-expert-parallel \
        --max-model-len 1048576 \
        --max-num-batched-tokens 4096 \
        --max-num-seqs 64 \
        --gpu-memory-utilization 0.90 \
        --block-size 128 \
        --quantization deepseek_v4_fp8 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --tokenizer-mode deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --trust-remote-code \
        --no-swa-bounded-replay \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
        --additional-config '{
            "multistream_overlap_shared_expert": true,
            "combine_quant_mode": 4
        }'
    ```

=== "A3 series"

    This configuration runs Prefill and Decode on one Atlas 800I A3 server. It
    uses DP4/TP4 across all 16 logical devices, expert parallelism, Engram host
    offload, asynchronous scheduling, and `FULL_DECODE_ONLY` ACL Graph.

    Set `MODEL_PATH` to the local `DeepSeek-V4.1-Flash-1214-w4a8` checkpoint
    directory described in Section 3.1. The `--quantization ascend` option
    loads the W4A8 quantization configuration from this checkpoint.

    ```shell
    #!/usr/bin/env bash

    MODEL_PATH="<YOUR_MODEL_PATH>"

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=36000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    export HCCL_BUFFSIZE=1024
    export HCCL_OP_EXPANSION_MODE="AIV"

    # Ensure the model path matches the directory recorded during download
    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 8900 \
        --max-model-len 150000 \
        --max-num-batched-tokens 8192 \
        --served-model-name dsv41 \
        --gpu-memory-utilization 0.9 \
        --max-num-seqs 32 \
        --data-parallel-size 4 \
        --tensor-parallel-size 4 \
        --enable-expert-parallel \
        --tokenizer-mode deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --safetensors-load-strategy lazy \
        --quantization ascend \
        --block-size 128 \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
        --async-scheduling \
        --no-swa-bounded-replay \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --additional-config '{
            "ascend_compilation_config":{
                "enable_npugraph_ex":true,
                "enable_static_kernel":false
            },
            "enable_cpu_binding":true,
            "enable_fused_mc2":1,
            "enable_flashcomm1":false,
            "enable_shared_expert_dp":true
        }'
    ```

    Key parameters:

    - `--max-model-len 150000` limits the total input and output length of one
        request. `--max-num-batched-tokens 8192` limits the tokens scheduled in one
        iteration, while `--max-num-seqs 32` limits the sequences scheduled by each
        DP engine. Increasing either scheduler limit can improve throughput but also
        increases memory usage.
    - `VLLM_ENGINE_READY_TIMEOUT_S=36000` allows up to 36,000 seconds for engine
        processes to finish initialization, including weight loading and graph
        preparation.
    - `VLLM_USE_V2_MODEL_RUNNER=1` explicitly selects model runner V2.
    - `--engram-config '{"cpu_offload":true,"dp_shared_memory":true}'` keeps the
        Engram table in host memory and lets local DP ranks share the host-memory
        allocation. This is required on A3 because the model's 24 Engram heads
        cannot be evenly divided across 16 logical devices. It also reduces
        duplicate host-memory copies. The A3 container example uses `--ipc=host` so
        all four local DP ranks share the host IPC namespace.
        On Model Runner V2, CPU-offloaded Engram tables require sharing when
        the data parallel size or prefill context parallel size exceeds one.
        Each Prefill and Decode service checks its own topology at startup.
        Set `dp_shared_memory` to `true` or omit it to use the default.
        An explicit `false` stops startup with a configuration error.
    - `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` captures the
        Decode path while Prefill remains outside the captured graph.
    - `--safetensors-load-strategy lazy` avoids eagerly materializing the whole
        checkpoint during loading.
    - `--no-swa-bounded-replay` disables SWA bounded replay.
    - `enable_flashcomm1: false` keeps FlashComm disabled for this A3 configuration.
    - `enable_fused_mc2` and `enable_shared_expert_dp` enable the A3 MoE and
        communication optimizations
        used by this configuration. `enable_cpu_binding` pins worker processes to
        CPUs, while `enable_npugraph_ex` enables the enhanced ACL Graph path.

#### 5.1.1 DSpark Adaptive Verification with ACL Graph

Adaptive verification uses the DSpark confidence head to choose how many draft
tokens the target model verifies for each request at each decode step. It is
opt-in and requires Model Runner V2, a checkpoint with a DSpark confidence head,
and full decode ACL Graphs on the target. Set both
`--prefill-context-parallel-size` and `--decode-context-parallel-size` to `1`
(the defaults). Startup rejects adaptive verification if either size exceeds
`1`, including on the Prefill node in the A2 W4A8 PD example with PCP4.
See the [adaptive verification guide](../../user_guide/feature_guide/speculative_decoding.md#adaptive-verification)
and [PR #21137](https://github.com/vllm-project/vllm-ascend/pull/21137).

For this A3 example, follow [Source Code Installation](#42-source-code-installation)
and select a vLLM Ascend revision that includes
[PR #21137](https://github.com/vllm-project/vllm-ascend/pull/21137), together with
the upstream vLLM commit recorded at that revision. The `v0.32.0rc1-a3` image
from Section 4.1 does not support this configuration: its V4.1 attention
backend only declares `UNIFORM_BATCH` graph support, so adaptive verification
fails the variable-length decode graph check at startup.

Start from the A3 colocated serving command above with this source build,
`VLLM_USE_V2_MODEL_RUNNER=1`, and a compatible checkpoint. The
[A3 evaluation](#81-a3-dspark-draft-graph-evaluation) used W8A8 weights. Replace
only `--compilation-config` and `--speculative-config` with the following block.
Keep the trailing `\` on its closing line so that `--async-scheduling`,
`--no-swa-bounded-replay`, `--engram-config`, and `--additional-config` remain
part of the same `vllm serve` command.

```shell
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
--speculative-config '{
    "method":"dspark",
    "num_speculative_tokens":5,
    "enable_adaptive_verification":true,
    "enforce_eager":false
}' \
```

`FULL_DECODE_ONLY` enables target graph replay for eligible decode batches,
including batches with different verification lengths across requests.
Leave the top-level `--enforce-eager` flag unset to keep these target graphs.
`enforce_eager` inside `--speculative-config` controls the draft model. Set it
to `false` to allow FULL draft graph replay for eligible batches, or `true`
to run the draft model eagerly while retaining target decode graphs and
adaptive verification.

With the optimization in [PR #23110](https://github.com/vllm-project/vllm-ascend/pull/23110),
the draft graph path avoids a redundant attention metadata build before
eligible V4.1 FULL draft replays without context parallelism. Use a build
that includes that change to get the optimization with the same serving flags.

### 5.2 1P1D PD Disaggregated Deployment {: #52-1p1d-pd-disaggregated-deployment }

=== "950DT products"

    #### 950DT DP8 Prefill and DP8 Decode

    Use two eight-NPU servers for 1P1D. Both roles use DP8/TP1/EP8, with
    one vLLM API server (one API port) per DP rank.

    | Role | DP / TP / EP | API ports | DP RPC port | KV handshake ports |
    | ---- | ------------ | --------- | ----------- | ------------------ |
    | Prefill | 8 / 1 / 8 | 7100-7107 | 12321 | 26010-26017 |
    | Decode | 8 / 1 / 8 | 7100-7107 | 12321 | 27010-27017 |

    Each API port is the HTTP port of one DP rank's vLLM API server; the
    endpoint URL is `http://<node-ip>:<api-port>`.

    Use the 950DT runtime from [Section 4.1](#41-docker-image-installation)
    on both nodes. Prefill requires native SWA bounded replay with the PD connector.

    Both roles use DSpark with five speculative tokens and
    `enable_fused_mc2: 3` for MegaMoE with shared-expert fusion. This mode requires
    `cann_ops_transformer` in both containers. The shared expert runs inside
    MegaMoE, so set `multistream_overlap_shared_expert: false`.
    Prefill runs the target and draft models in eager mode and keeps
    `multistream_engram_overlap: false`. Decode uses `FULL_DECODE_ONLY` for the
    target model and the default draft graph execution, with
    `combine_quant_mode: 4` and the recompute scheduler. The examples use the
    950DT defaults for CPU binding, DSA overlap, and Decode Engram overlap.

    Both roles enable `VLLM_USE_FASTOKENS=1` and require `fastokens>=0.3.6`.
    `--renderer-num-workers 4` starts four input-rendering workers per API
    server; it does not configure the PD proxy's worker count.
    `MooncakeConnectorV2` uses its default non-layerwise pull mode.

    Prefill enables EPLB with the `stair` policy and 16 redundant experts across
    the EP group. The `64`-step load window and `128`-step rearrangement interval
    suit short benchmarks. For production, use `window_size: 1000` and
    `step_interval: 3000` as described in the
    [EPLB guide](../../user_guide/feature_guide/expert_parallelism_load_balancer.md).

    `multistream_engram_overlap` uses an auxiliary NPU stream to overlap Engram
    preparation (hash calculation, table lookups, and DP/TP exchanges) with
    model computation.

    Prefill and Decode form separate DP groups on different servers, so both
    can use RPC port `12321`. Within each group, all ranks must use the same
    DP master IP and RPC port.

    ##### Prepare the 950DT DP Launcher

    On both nodes, create a working directory inside the container:

    ```shell
    mkdir -p ~/dsv41-pd
    cd ~/dsv41-pd
    ```

    Save the following script from the
    [official example](https://github.com/vllm-project/vllm-ascend/blob/main/examples/external_online_dp/launch_online_dp.py)
    as `launch_online_dp.py` in this directory, beside the node's
    `run_dp_template.sh`. Run the launcher from that directory.

    ```python
    #!/usr/bin/env python3
    """Launch one shell template per local DP rank."""

    import argparse
    import os
    import signal
    import subprocess
    import sys
    import time

    POLL_INTERVAL = 0.1


    def parse_args():
        parser = argparse.ArgumentParser()
        parser.add_argument("--dp-size", type=int, required=True, help="Global data parallel size.")
        parser.add_argument("--tp-size", type=int, default=1, help="Tensor parallel size.")
        parser.add_argument("--pcp-size", type=int, default=1, help="Prefill context parallel size (default: 1).")
        parser.add_argument("--pp-size", type=int, default=1, help="Pipeline parallel size (default: 1).")
        parser.add_argument("--dp-size-local", type=int, default=-1, help="Local DP size; defaults to --dp-size.")
        parser.add_argument("--dp-rank-start", type=int, default=0, help="First global DP rank on this node.")
        parser.add_argument("--dp-address", required=True, help="IP address of the DP master node.")
        parser.add_argument("--dp-rpc-port", type=int, default=12345, help="DP RPC port.")
        parser.add_argument("--vllm-start-port", type=int, default=9000, help="First API port on this node.")
        parser.add_argument("--template", "--script", default="./run_dp_template.sh", help="Shell template path.")
        args = parser.parse_args()

        if args.dp_size_local == -1:
            args.dp_size_local = args.dp_size
        if min(args.dp_size, args.dp_size_local, args.tp_size, args.pcp_size, args.pp_size) < 1:
            parser.error("Parallel sizes must be positive.")
        if args.dp_rank_start < 0 or args.dp_rank_start + args.dp_size_local > args.dp_size:
            parser.error("Local DP ranks exceed the global DP range.")
        if not os.path.isfile(args.template):
            parser.error(f"Template does not exist: {args.template}")
        return args


    def handle_sigterm(signum, frame):
        raise SystemExit()


    def main():
        args = parse_args()
        devices_per_rank = args.tp_size * args.pcp_size * args.pp_size
        processes = []
        try:
            signal.signal(signal.SIGTERM, handle_sigterm)
            for i in range(args.dp_size_local):
                dp_rank = args.dp_rank_start + i
                port = args.vllm_start_port + i
                devices = ",".join(str(x) for x in range(i * devices_per_rank, (i + 1) * devices_per_rank))
                command = [
                    "bash",
                    "-o",
                    "pipefail",
                    args.template,
                    devices,  # $1: visible devices
                    str(port),  # $2: API port
                    str(args.dp_size),  # $3: global DP size
                    str(dp_rank),  # $4: global DP rank
                    args.dp_address,  # $5: DP address
                    str(args.dp_rpc_port),  # $6: DP RPC port
                    str(args.tp_size),  # $7: TP
                    str(args.pcp_size),  # $8: PCP
                    str(args.pp_size),  # $9: PP
                ]

                print(f"DP rank={dp_rank}, devices={devices}, API port={port}", flush=True)
                # Start all local ranks before waiting; each rank owns a process group.
                processes.append(subprocess.Popen(command, start_new_session=True))

            # Check every rank so a running rank cannot hide another rank's failure.
            while True:
                running = False
                for i, process in enumerate(processes):
                    code = process.poll()
                    if code is None:
                        running = True
                    elif code != 0:
                        raise RuntimeError(f"DP rank {args.dp_rank_start + i} exited with code {code}")
                if not running:
                    return 0
                time.sleep(POLL_INTERVAL)
        except BaseException:
            # Notify every recorded rank, including workers whose shell has exited.
            for process in processes:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    continue
            for process in processes:
                process.wait()
            raise


    if __name__ == "__main__":
        sys.exit(main())
    ```

    Each local DP rank receives `TP × PCP × PP` consecutive devices, numbered
    from zero on each node regardless of `--dp-rank-start`. Keep each rank's
    TP/PCP/PP workers on one node. The launcher monitors all local ranks and
    attempts to terminate their process groups if a rank fails. See the
    [launcher guide](https://github.com/vllm-project/vllm-ascend/tree/main/examples/external_online_dp)
    for interruption and cleanup behavior.

    The launcher arguments are:

    | Parameter | Description |
    | --------- | ----------- |
    | `--dp-size` | Global DP size within the Prefill or Decode group; `8` for each role in this example. |
    | `--tp-size` | Tensor parallel size within each DP rank. Defaults to `1`. |
    | `--pcp-size` | Prefill context parallel size. Defaults to `1`. |
    | `--pp-size` | Pipeline parallel size. Defaults to `1` and is forwarded to the template as `$9`. |
    | `--dp-size-local` | Number of DP ranks started on the current node. Defaults to `--dp-size`. |
    | `--dp-rank-start` | First global DP rank assigned to this node; `0` for both single-node groups here. |
    | `--dp-address` | IP address of the corresponding group's DP master. Use the Prefill IP on Prefill and the Decode IP on Decode. |
    | `--dp-rpc-port` | Coordination port shared by all ranks in the group; `12321` here. |
    | `--vllm-start-port` | First API port, incremented for each local DP rank; `7100` here. |
    | `--template`, `--script` | Path to the shell template. Defaults to `./run_dp_template.sh`. |

    For multi-node DP or wide EP, set `--dp-address` to the corresponding
    group's DP master IP on every node, including worker nodes.

    The launcher passes nine positional arguments to `run_dp_template.sh`:

    | Position | Value | Used by the template |
    | -------- | ----- | -------------------- |
    | `$1` | `devices` | `ASCEND_RT_VISIBLE_DEVICES` |
    | `$2` | `port` | `--port` |
    | `$3` | `args.dp_size` | `--data-parallel-size` |
    | `$4` | `dp_rank` | `--data-parallel-rank` |
    | `$5` | `args.dp_address` | `--data-parallel-address` |
    | `$6` | `args.dp_rpc_port` | `--data-parallel-rpc-port` |
    | `$7` | `args.tp_size` | `--tensor-parallel-size` |
    | `$8` | `args.pcp_size` | `--prefill-context-parallel-size` |
    | `$9` | `args.pp_size` | `--pipeline-parallel-size` |

    The example commands use the default PP size of `1`. Set `--pp-size` on
    the launcher to pass another value through `$9`; the templates do not
    hard-code it. Keep `dp_size_local × tp_size × pcp_size × pp_size` within
    the available devices on each node. The launcher always supplies all nine
    arguments, including omitted PCP/PP defaults. Direct shell-template calls
    must also supply all nine arguments.

    Prefill and Decode can start concurrently in separate terminals. Each
    launcher runs in the foreground; keep its terminal open.

    ##### Start the 950DT Decode Node

    On Decode, save the following as `~/dsv41-pd/run_dp_template.sh`, beside
    `launch_online_dp.py`. Set `LOCAL_IP`, `NIC_NAME`, and `MODEL_PATH` for the
    Decode server.

    ```shell
    #!/usr/bin/env bash

    NIC_NAME="<NETWORK_INTERFACE>"
    LOCAL_IP="<DECODE_NODE_IP>"
    MODEL_PATH="<YOUR_MODEL_PATH>"

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_HOST_IP="$LOCAL_IP"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_RT_VISIBLE_DEVICES=$1
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

    vllm serve "$MODEL_PATH" \
        --host "$LOCAL_IP" \
        --port $2 \
        --served-model-name dsv41 \
        --data-parallel-size $3 \
        --data-parallel-size-local 1 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --pipeline-parallel-size $9 \
        --enable-expert-parallel \
        --max-model-len 1048576 \
        --max-num-batched-tokens 1024 \
        --max-num-seqs 86 \
        --gpu-memory-utilization 0.92 \
        --block-size 128 \
        --quantization deepseek_v4_fp8 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --tokenizer-mode deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --trust-remote-code \
        --renderer-num-workers 4 \
        --enable-prefix-caching \
        --no-swa-bounded-replay \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_decode_cudagraph_capture_requests":86}' \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
        --additional-config '{
            "multistream_overlap_shared_expert": false,
            "enable_fused_mc2": 3,
            "combine_quant_mode": 4,
            "scheduler_config": {
                "recompute_scheduler_enable": true
            }
        }' \
        --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_consumer",
            "kv_port": 27010
        }'
    ```

    Start the eight Decode engines from their working directory:

    ```shell
    cd ~/dsv41-pd
    DP_MASTER_IP="<DECODE_DP_MASTER_IP>"

    python launch_online_dp.py \
        --dp-size 8 \
        --tp-size 1 \
        --pcp-size 1 \
        --dp-size-local 8 \
        --dp-rank-start 0 \
        --dp-address "$DP_MASTER_IP" \
        --dp-rpc-port 12321 \
        --vllm-start-port 7100
    ```

    ##### Start the 950DT Prefill Node

    On Prefill, save the following as `~/dsv41-pd/run_dp_template.sh`, beside
    its own `launch_online_dp.py`. Set `LOCAL_IP`, `NIC_NAME`, and `MODEL_PATH`
    for the Prefill server.

    ```shell
    #!/usr/bin/env bash

    NIC_NAME="<NETWORK_INTERFACE>"
    LOCAL_IP="<PREFILL_NODE_IP>"
    MODEL_PATH="<YOUR_MODEL_PATH>"

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_HOST_IP="$LOCAL_IP"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_RT_VISIBLE_DEVICES=$1
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

    vllm serve "$MODEL_PATH" \
        --host "$LOCAL_IP" \
        --port $2 \
        --served-model-name dsv41 \
        --data-parallel-size $3 \
        --data-parallel-size-local 1 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --pipeline-parallel-size $9 \
        --enable-expert-parallel \
        --enable-eplb \
        --eplb-config '{
            "window_size": 64,
            "step_interval": 128,
            "policy": "stair",
            "num_redundant_experts": 16
        }' \
        --max-model-len 1048576 \
        --max-num-batched-tokens 8192 \
        --max-num-seqs 16 \
        --gpu-memory-utilization 0.90 \
        --block-size 128 \
        --quantization deepseek_v4_fp8 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --tokenizer-mode deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --trust-remote-code \
        --renderer-num-workers 4 \
        --enable-prefix-caching \
        --swa-bounded-replay \
        --enforce-eager \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
        --additional-config '{
            "multistream_engram_overlap": false,
            "multistream_overlap_shared_expert": false,
            "enable_fused_mc2": 3
        }' \
        --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "kv_port": 26010
        }'
    ```

    `kv_port` is a base port; the connector adds the DP/TP/PCP rank offsets.
    Keep the same base port on every rank of the same role. The V2 connector
    discovers the peer topology during its handshake.

    Start the eight Prefill engines from their working directory:

    ```shell
    cd ~/dsv41-pd
    DP_MASTER_IP="<PREFILL_DP_MASTER_IP>"

    python launch_online_dp.py \
        --dp-size 8 \
        --tp-size 1 \
        --pcp-size 1 \
        --dp-size-local 8 \
        --dp-rank-start 0 \
        --dp-address "$DP_MASTER_IP" \
        --dp-rpc-port 12321 \
        --vllm-start-port 7100
    ```

    ##### Deploy the 950DT PD Proxy

    Each Prefill and Decode engine reports `Application startup complete.` in
    its terminal when startup is complete. Once all engines are ready, start
    the proxy inside the 950DT container in a separate terminal on a node that
    can reach both servers. This proxy serves `MooncakeConnectorV2` in
    non-layerwise pull mode. The command starts four proxy workers on port
    `1999` and registers all eight API endpoints for each role.

    ```shell
    P_IP="<PREFILL_IP>"
    D_IP="<DECODE_IP>"

    python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
        --host 0.0.0.0 \
        --port 1999 \
        --workers 4 \
        --prefiller-hosts "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" \
        --prefiller-ports 7100 7101 7102 7103 7104 7105 7106 7107 \
        --decoder-hosts "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
        --decoder-ports 7100 7101 7102 7103 7104 7105 7106 7107
    ```

    Alternatively, use the MindIE-Motor Coordinator as the inference proxy for PD disaggregation.

    ```shell
    P_IP="<PREFILL_IP>"
    D_IP="<DECODE_IP>"
    unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY ALL_PROXY all_proxy

    python3 -m coord \
        --host 0.0.0.0 \
        --port 1999 \
        --prefill "${P_IP}:7100,7101,7102,7103,7104,7105,7106,7107" \
        --decode "${D_IP}:7100,7101,7102,7103,7104,7105,7106,7107"
    ```

    With Coordinator, check `/v1/models` on port `1999` and skip the example proxy's `/healthcheck` request below.

    Check `GET /health` on every backend API endpoint (`7100-7107` on each
    node) before sending requests through the proxy. The proxy's
    `/healthcheck` reports configured instance counts, not backend readiness.
    Verify the proxy and model entry with:

    ```shell
    export SERVICE_URL="http://<PROXY_IP>:1999"

    curl -sS -o /dev/null -w 'HTTP %{http_code}\n' "$SERVICE_URL/healthcheck"
    curl -sS "$SERVICE_URL/v1/models"
    ```

    The health request should return `HTTP 200`, and the model list should
    contain `dsv41`. Reuse `SERVICE_URL` for the text request in
    [Section 6.1](#61-text-request). Check the P/D logs for successful KV transfer.

    ##### 950DT Replay Configuration Notes

    - On Prefill, enable local prefix caching and `--swa-bounded-replay`.
      After a prefix hit, the engine reuses cached non-SWA blocks and
      recomputes the trailing SWA window.
    - On Decode, enable local prefix caching and set
      `scheduler_config.recompute_scheduler_enable` to `true`. The recompute
      scheduler cannot perform bounded replay, so use `--no-swa-bounded-replay`.
    - Set `--max-num-batched-tokens` to `8192` on Prefill and `1024` on Decode.
    - On Decode, set both `--max-num-seqs` and `max_decode_cudagraph_capture_requests`
      to `86` so that graph capture covers the maximum number of concurrent requests.
    - Each launcher child starts one local DP engine. The templates therefore
      pass `--data-parallel-size-local 1`, while the launcher starts eight
      children with `--dp-size-local 8`.

    Verify generation and an actual Prefill prefix-cache hit on the selected
    build. See the [Public FAQs](../../faqs.md) for startup and environment
    troubleshooting.

    ##### 950DT Deployment Extensions

    ###### FlashMLA on Ascend 950

    Add `--attention-backend FLASHMLA_MEGA_ATTN_DSV41` to both the Prefill and
    Decode commands. This selects the FlashMLA attention implementation and its
    packed KV layout for the target model. Use block size 128 and
    `TP=PP=PCP=DCP=1`, with sequence parallelism disabled and the eight-group
    MXFP8 output projection. Provision the external Ascend FlashMLA and
    DeepGEMM wheels, their TileLang and TileKernels runtime dependencies,
    and the matching projection cache for the target image before startup.

    ###### 950DT PCP Prefill (Experimental)

    For long prompts, PCP can distribute one Prefill request across all eight
    NPUs. Starting from the DP8 Prefill template above, make these changes:

    | Setting | DP8 Prefill | PCP8 Prefill |
    | ------- | ----------- | ------------ |
    | DP / TP / PCP / EP | 8 / 1 / 1 / 8 | 1 / 1 / 8 / 8 |
    | Launcher `--pcp-size` (template argument `$8`) | 1 | 8 |
    | `--max-num-batched-tokens` | 8192 | 16384 |
    | Visible devices per process | One NPU | All eight NPUs |
    | Prefill API endpoints | 7100-7107 | 7100 |

    Merge the following entry into Prefill's existing `--additional-config`.
    Keep eager execution and `--max-num-seqs 16` unchanged.

    ```json
    {
        "enable_pcp_o_proj_weight_sharding": true
    }
    ```

    Use the same launcher with `--pcp-size 8`. It assigns all eight devices to
    the single Prefill DP rank; the template forwards `$8` to
    `--prefill-context-parallel-size`.

    ```shell
    cd ~/dsv41-pd
    P_IP="<PREFILL_IP>"

    python launch_online_dp.py \
        --dp-size 1 \
        --tp-size 1 \
        --pcp-size 8 \
        --dp-size-local 1 \
        --dp-rank-start 0 \
        --dp-address "$P_IP" \
        --dp-rpc-port 12321 \
        --vllm-start-port 7100
    ```

    Register only Prefill port `7100` in the proxy. Decode keeps DP8 and its
    existing startup command. MooncakeConnectorV2 discovers the changed topology.
    For Memcache pooling, start from the pooled Prefill template in
    [Section 5.3.1](#531-memcache-kv-cache-pool) and increase `--max-num-batched-tokens`
    from `8192` to `16384`. For this experimental PCP variant, set
    `use_layerwise: false` in the `AscendStoreConnector` child on both roles.
    Run the same PCP launch command from `~/dsv41-memcache` to select the pooled
    Prefill template.
    See the [Context Parallel guide](../../user_guide/feature_guide/context_parallel.md)
    for PCP details.

    ###### 950DT Decode with Wide Expert Parallelism

    For higher Decode performance, evaluate a wider EP group across multiple
    Decode servers. Two eight-NPU Decode servers can form DP16/TP1/EP16 while
    Prefill remains DP8/TP1/EP8. Keep `--enable-expert-parallel` and TP1 in
    the Decode template. Increasing global DP to 16 gives EP16. Retain its
    `--max-num-batched-tokens`, `--max-num-seqs`, graph mode, DSpark, and other
    model settings as a starting point.

    [Verify Multi-node Communication](../../getting_started/installation.md#installation-multi-node-interconnect)
    first. Set the Decode template's local IP and network interface separately
    on each Decode server. Both servers use the first Decode server's IP as
    the DP master:

    ```shell
    D_DP_MASTER_IP="<FIRST_DECODE_IP>"
    DP_RANK_START=0  # Set to 8 on the second Decode server.

    python launch_online_dp.py \
        --dp-size 16 \
        --tp-size 1 \
        --pcp-size 1 \
        --dp-size-local 8 \
        --dp-rank-start "$DP_RANK_START" \
        --dp-address "$D_DP_MASTER_IP" \
        --dp-rpc-port 12321 \
        --vllm-start-port 7100
    ```

    MooncakeConnectorV2 discovers the DP16 Decode topology during its handshake,
    including when used inside the Memcache `MultiConnector`. Keep the Decode
    KV base port at `27010`. Global DP ranks use `27010-27025`.
    Register ports `7100-7107` from each Decode server in the proxy, for 16
    Decode endpoints in total. Start both servers before waiting for readiness.
    Recheck Decode latency and throughput for the target workload before
    changing `--max-num-batched-tokens` or `--max-num-seqs`.

=== "950DT DeepInfer"

    #### 950DT DeepInfer DP8 Prefill and DP8 Decode {: #deepinfer-1p1d }

    Use two eight-NPU servers for 1P1D. Both roles use DP8/TP1/EP8, with
    one vLLM API server (one API port) per DP rank.

    | Role | DP / TP / EP | API ports | DP RPC port | KV handshake ports |
    | ---- | ------------ | --------- | ----------- | ------------------ |
    | Prefill | 8 / 1 / 8 | 7100-7107 | 12321 | 26010-26017 |
    | Decode | 8 / 1 / 8 | 7100-7107 | 12321 | 27010-27017 |

    Each API port is the HTTP port of one DP rank's vLLM API server; the
    endpoint URL is `http://<node-ip>:<api-port>`.

    Use the 950DT DeepInfer runtime from [Section 4.1](#41-docker-image-installation)
    on both nodes. Prefill requires native SWA bounded replay with the PD connector.

    Both roles use DSpark with five speculative tokens, FlashMLA for attention,
    DeepGEMM for linear layers and DeepSelect for sparse indexing. Set
    `OMP_NUM_THREADS=1` and `multistream_engram_overlap: false` on both nodes.
    Prefill uses `deep_gemm_mega_moe` and runs the target and draft models in
    eager mode. Decode uses `deep_gemm_mega_moe_opt` for A4W4 routed experts,
    disables JIT warmup, and enables the recompute scheduler. The target model
    uses `FULL_DECODE_ONLY`. For MC2 combine communication,
    `combine_quant_mode: 4` selects MXFP (`float8_e4m3`) quantization.

    `--renderer-num-workers 4` starts four input-rendering workers per API
    server; it does not configure the PD proxy's worker count.
    `MooncakeConnectorV2` uses its default non-layerwise pull mode.

    Prefill enables EPLB with the `stair` policy and 16 redundant experts across
    the EP group. Both the 1P1D and Memcache benchmarks use `torch_gloo`,
    `window_size: 100` and `step_interval: 200` to rebalance more frequently
    during short runs. For production, start with the defaults
    (`window_size: 1000` and `step_interval: 3000`) documented in the
    [EPLB guide](../../user_guide/feature_guide/expert_parallelism_load_balancer.md).

    `multistream_engram_overlap` uses an auxiliary NPU stream to overlap Engram
    preparation (hash calculation, table lookups, and DP/TP exchanges) with
    model computation.

    Prefill and Decode form separate DP groups on different servers, so both
    can use RPC port `12321`. Within each group, all ranks must use the same
    DP master IP and RPC port.

    ##### Prepare the 950DT DeepInfer DP Launcher

    On both nodes, create a working directory inside the container:

    ```shell
    mkdir -p ~/dsv41-pd
    cd ~/dsv41-pd
    ```

    Save the following script from the
    [official example](https://github.com/vllm-project/vllm-ascend/blob/main/examples/external_online_dp/launch_online_dp.py)
    as `launch_online_dp.py` in this directory, beside the node's
    `run_dp_template.sh`. Run the launcher from that directory.

    ```python
    #!/usr/bin/env python3
    """Launch one shell template per local DP rank."""

    import argparse
    import os
    import signal
    import subprocess
    import sys
    import time

    POLL_INTERVAL = 0.1


    def parse_args():
        parser = argparse.ArgumentParser()
        parser.add_argument("--dp-size", type=int, required=True, help="Global data parallel size.")
        parser.add_argument("--tp-size", type=int, default=1, help="Tensor parallel size.")
        parser.add_argument("--pcp-size", type=int, default=1, help="Prefill context parallel size (default: 1).")
        parser.add_argument("--pp-size", type=int, default=1, help="Pipeline parallel size (default: 1).")
        parser.add_argument("--dp-size-local", type=int, default=-1, help="Local DP size; defaults to --dp-size.")
        parser.add_argument("--dp-rank-start", type=int, default=0, help="First global DP rank on this node.")
        parser.add_argument("--dp-address", required=True, help="IP address of the DP master node.")
        parser.add_argument("--dp-rpc-port", type=int, default=12345, help="DP RPC port.")
        parser.add_argument("--vllm-start-port", type=int, default=9000, help="First API port on this node.")
        parser.add_argument("--template", "--script", default="./run_dp_template.sh", help="Shell template path.")
        args = parser.parse_args()

        if args.dp_size_local == -1:
            args.dp_size_local = args.dp_size
        if min(args.dp_size, args.dp_size_local, args.tp_size, args.pcp_size, args.pp_size) < 1:
            parser.error("Parallel sizes must be positive.")
        if args.dp_rank_start < 0 or args.dp_rank_start + args.dp_size_local > args.dp_size:
            parser.error("Local DP ranks exceed the global DP range.")
        if not os.path.isfile(args.template):
            parser.error(f"Template does not exist: {args.template}")
        return args


    def handle_sigterm(signum, frame):
        raise SystemExit()


    def main():
        args = parse_args()
        devices_per_rank = args.tp_size * args.pcp_size * args.pp_size
        processes = []
        try:
            signal.signal(signal.SIGTERM, handle_sigterm)
            for i in range(args.dp_size_local):
                dp_rank = args.dp_rank_start + i
                port = args.vllm_start_port + i
                devices = ",".join(str(x) for x in range(i * devices_per_rank, (i + 1) * devices_per_rank))
                command = [
                    "bash",
                    "-o",
                    "pipefail",
                    args.template,
                    devices,  # $1: visible devices
                    str(port),  # $2: API port
                    str(args.dp_size),  # $3: global DP size
                    str(dp_rank),  # $4: global DP rank
                    args.dp_address,  # $5: DP address
                    str(args.dp_rpc_port),  # $6: DP RPC port
                    str(args.tp_size),  # $7: TP
                    str(args.pcp_size),  # $8: PCP
                    str(args.pp_size),  # $9: PP
                ]

                print(f"DP rank={dp_rank}, devices={devices}, API port={port}", flush=True)
                # Start all local ranks before waiting; each rank owns a process group.
                processes.append(subprocess.Popen(command, start_new_session=True))

            # Check every rank so a running rank cannot hide another rank's failure.
            while True:
                running = False
                for i, process in enumerate(processes):
                    code = process.poll()
                    if code is None:
                        running = True
                    elif code != 0:
                        raise RuntimeError(f"DP rank {args.dp_rank_start + i} exited with code {code}")
                if not running:
                    return 0
                time.sleep(POLL_INTERVAL)
        except BaseException:
            # Notify every recorded rank, including workers whose shell has exited.
            for process in processes:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    continue
            for process in processes:
                process.wait()
            raise


    if __name__ == "__main__":
        sys.exit(main())
    ```

    Each local DP rank receives `TP × PCP × PP` consecutive devices, numbered
    from zero on each node regardless of `--dp-rank-start`. Keep each rank's
    TP/PCP/PP workers on one node. The launcher monitors all local ranks and
    attempts to terminate their process groups if a rank fails. See the
    [launcher guide](https://github.com/vllm-project/vllm-ascend/tree/main/examples/external_online_dp)
    for interruption and cleanup behavior.

    The launcher arguments are:

    | Parameter | Description |
    | --------- | ----------- |
    | `--dp-size` | Global DP size within the Prefill or Decode group; `8` for each role in this example. |
    | `--tp-size` | Tensor parallel size within each DP rank. Defaults to `1`. |
    | `--pcp-size` | Prefill context parallel size. Defaults to `1`. |
    | `--pp-size` | Pipeline parallel size. Defaults to `1` and is forwarded to the template as `$9`. |
    | `--dp-size-local` | Number of DP ranks started on the current node. Defaults to `--dp-size`. |
    | `--dp-rank-start` | First global DP rank assigned to this node; `0` for both single-node groups here. |
    | `--dp-address` | IP address of the corresponding group's DP master. Use the Prefill IP on Prefill and the Decode IP on Decode. |
    | `--dp-rpc-port` | Coordination port shared by all ranks in the group; `12321` here. |
    | `--vllm-start-port` | First API port, incremented for each local DP rank; `7100` here. |
    | `--template`, `--script` | Path to the shell template. Defaults to `./run_dp_template.sh`. |

    For multi-node DP or wide EP, set `--dp-address` to the corresponding
    group's DP master IP on every node, including worker nodes.

    The launcher passes nine positional arguments to `run_dp_template.sh`:

    | Position | Value | Used by the template |
    | -------- | ----- | -------------------- |
    | `$1` | `devices` | `ASCEND_RT_VISIBLE_DEVICES` |
    | `$2` | `port` | `--port` |
    | `$3` | `args.dp_size` | `--data-parallel-size` |
    | `$4` | `dp_rank` | `--data-parallel-rank` |
    | `$5` | `args.dp_address` | `--data-parallel-address` |
    | `$6` | `args.dp_rpc_port` | `--data-parallel-rpc-port` |
    | `$7` | `args.tp_size` | `--tensor-parallel-size` |
    | `$8` | `args.pcp_size` | `--prefill-context-parallel-size` |
    | `$9` | `args.pp_size` | `--pipeline-parallel-size` |

    The example commands use the default PP size of `1`. Set `--pp-size` on
    the launcher to pass another value through `$9`; the templates do not
    hard-code it. Keep `dp_size_local × tp_size × pcp_size × pp_size` within
    the available devices on each node. The launcher always supplies all nine
    arguments, including omitted PCP/PP defaults. Direct shell-template calls
    must also supply all nine arguments.

    Prefill and Decode can start concurrently in separate terminals. Each
    launcher runs in the foreground; keep its terminal open.

    ##### Start the 950DT DeepInfer Decode Node

    On Decode, save the following as `~/dsv41-pd/run_dp_template.sh`, beside
    `launch_online_dp.py`. Set `LOCAL_IP`, `NIC_NAME`, and `MODEL_PATH` for the
    Decode server.

    ```shell
    #!/usr/bin/env bash

    NIC_NAME="<NETWORK_INTERFACE>"
    LOCAL_IP="<DECODE_NODE_IP>"
    # Replace <YOUR_MODEL_PATH> with the checkpoint path recorded in Section 3.1.
    MODEL_PATH="<YOUR_MODEL_PATH>"

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_HOST_IP="$LOCAL_IP"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=1
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_RT_VISIBLE_DEVICES=$1
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

    vllm serve "$MODEL_PATH" \
        --host "$LOCAL_IP" \
        --port $2 \
        --served-model-name dsv41 \
        --data-parallel-size $3 \
        --data-parallel-size-local 1 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --pipeline-parallel-size $9 \
        --enable-expert-parallel \
        --max-model-len 1048576 \
        --max-num-batched-tokens 1024 \
        --max-num-seqs 86 \
        --gpu-memory-utilization 0.92 \
        --block-size 128 \
        --attention-backend FLASHMLA_MEGA_ATTN_DSV41 \
        --linear-backend deep_gemm \
        --sparse-indexer-topk-backend deep_select \
        --kernel-config '{"moe_backend":"deep_gemm_mega_moe_opt","enable_jit_warmup":false}' \
        --quantization deepseek_v4_fp8 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --tokenizer-mode deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --trust-remote-code \
        --renderer-num-workers 4 \
        --no-enable-prefix-caching \
        --no-swa-bounded-replay \
        --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","max_decode_cudagraph_capture_requests":86}' \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
        --additional-config '{
            "multistream_engram_overlap": false,
            "combine_quant_mode": 4,
            "scheduler_config": {
                "recompute_scheduler_enable": true
            }
        }' \
        --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_consumer",
            "kv_port": 27010
        }'
    ```

    Start the eight Decode engines from their working directory:

    ```shell
    cd ~/dsv41-pd
    DP_MASTER_IP="<DECODE_DP_MASTER_IP>"

    python launch_online_dp.py \
        --dp-size 8 \
        --tp-size 1 \
        --pcp-size 1 \
        --dp-size-local 8 \
        --dp-rank-start 0 \
        --dp-address "$DP_MASTER_IP" \
        --dp-rpc-port 12321 \
        --vllm-start-port 7100
    ```

    ##### Start the 950DT DeepInfer Prefill Node

    On Prefill, save the following as `~/dsv41-pd/run_dp_template.sh`, beside
    its own `launch_online_dp.py`. Set `LOCAL_IP`, `NIC_NAME`, and `MODEL_PATH`
    for the Prefill server.

    ```shell
    #!/usr/bin/env bash

    NIC_NAME="<NETWORK_INTERFACE>"
    LOCAL_IP="<PREFILL_NODE_IP>"
    # Replace <YOUR_MODEL_PATH> with the checkpoint path recorded in Section 3.1.
    MODEL_PATH="<YOUR_MODEL_PATH>"

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_HOST_IP="$LOCAL_IP"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=1
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_RT_VISIBLE_DEVICES=$1
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

    vllm serve "$MODEL_PATH" \
        --host "$LOCAL_IP" \
        --port $2 \
        --served-model-name dsv41 \
        --data-parallel-size $3 \
        --data-parallel-size-local 1 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --pipeline-parallel-size $9 \
        --enable-expert-parallel \
        --enable-eplb \
        --eplb-config '{
            "window_size": 100,
            "step_interval": 200,
            "policy": "stair",
            "num_redundant_experts": 16,
            "communicator": "torch_gloo"
        }' \
        --max-model-len 1048576 \
        --max-num-batched-tokens 8192 \
        --max-num-seqs 16 \
        --gpu-memory-utilization 0.90 \
        --block-size 128 \
        --attention-backend FLASHMLA_MEGA_ATTN_DSV41 \
        --linear-backend deep_gemm \
        --sparse-indexer-topk-backend deep_select \
        --kernel-config '{"moe_backend":"deep_gemm_mega_moe"}' \
        --quantization deepseek_v4_fp8 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --tokenizer-mode deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --trust-remote-code \
        --renderer-num-workers 4 \
        --enable-prefix-caching \
        --swa-bounded-replay \
        --enforce-eager \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
        --additional-config '{
            "multistream_engram_overlap": false
        }' \
        --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "kv_port": 26010
        }'
    ```

    `kv_port` is a base port; the connector adds the DP/TP/PCP rank offsets.
    Keep the same base port on every rank of the same role. The V2 connector
    discovers the peer topology during its handshake.

    Start the eight Prefill engines from their working directory:

    ```shell
    cd ~/dsv41-pd
    DP_MASTER_IP="<PREFILL_DP_MASTER_IP>"

    python launch_online_dp.py \
        --dp-size 8 \
        --tp-size 1 \
        --pcp-size 1 \
        --dp-size-local 8 \
        --dp-rank-start 0 \
        --dp-address "$DP_MASTER_IP" \
        --dp-rpc-port 12321 \
        --vllm-start-port 7100
    ```

    ##### Deploy the 950DT DeepInfer PD Proxy {: #deepinfer-proxy }

    Each Prefill and Decode engine reports `Application startup complete.` in
    its terminal when startup is complete. Once all engines are ready, start
    the proxy inside the 950DT container in a separate terminal on a node that
    can reach both servers. This proxy serves `MooncakeConnectorV2` in
    non-layerwise pull mode. The command starts four proxy workers on port
    `1999` and registers all eight API endpoints for each role.

    ```shell
    P_IP="<PREFILL_IP>"
    D_IP="<DECODE_IP>"

    python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
        --host 0.0.0.0 \
        --port 1999 \
        --workers 4 \
        --prefiller-hosts "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" \
        --prefiller-ports 7100 7101 7102 7103 7104 7105 7106 7107 \
        --decoder-hosts "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
        --decoder-ports 7100 7101 7102 7103 7104 7105 7106 7107
    ```

    Alternatively, run MindIE-Motor Coordinator on the Prefill node after
    all Prefill and Decode endpoints pass their `/health` checks.

    ```shell
    P_IP="<PREFILL_IP>"
    D_IP="<DECODE_IP>"
    unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY ALL_PROXY all_proxy

    python3 -u -m coord \
        --host "$P_IP" \
        --port 1999 \
        --dispatch-mode cpcd \
        --prefill "${P_IP}:7100,7101,7102,7103,7104,7105,7106,7107" \
        --decode "${D_IP}:7100,7101,7102,7103,7104,7105,7106,7107"
    ```

    With Coordinator, check `/v1/models` on port `1999` and skip the example proxy's `/healthcheck` request below.

    Check `GET /health` on every backend API endpoint (`7100-7107` on each
    node) before sending requests through the proxy. The proxy's
    `/healthcheck` reports configured instance counts, not backend readiness.
    Verify the proxy and model entry with:

    ```shell
    export SERVICE_URL="http://<PROXY_IP>:1999"

    curl -sS -o /dev/null -w 'HTTP %{http_code}\n' "$SERVICE_URL/healthcheck"
    curl -sS "$SERVICE_URL/v1/models"
    ```

    The health request should return `HTTP 200`, and the model list should
    contain `dsv41`. Reuse `SERVICE_URL` for the text request in
    [Section 6.1](#61-text-request). Check the P/D logs for successful KV transfer.

    ##### 950DT DeepInfer Replay Configuration Notes

    - On Prefill, enable local prefix caching and `--swa-bounded-replay`.
      After a prefix hit, the engine reuses cached non-SWA blocks and
      recomputes the trailing SWA window.
    - On Decode, disable local prefix caching and set
      `scheduler_config.recompute_scheduler_enable` to `true`. The recompute
      scheduler cannot perform bounded replay, so use `--no-swa-bounded-replay`.
    - Set `--max-num-batched-tokens` to `8192` on Prefill and `1024` on Decode.
    - On Decode, set both `--max-num-seqs` and `max_decode_cudagraph_capture_requests`
      to `86` so that graph capture covers the maximum number of concurrent requests.
    - Each launcher child starts one local DP engine. The templates therefore
      pass `--data-parallel-size-local 1`, while the launcher starts eight
      children with `--dp-size-local 8`.

    Verify generation and an actual Prefill prefix-cache hit on the selected
    build. See the [Public FAQs](../../faqs.md) for startup and environment
    troubleshooting.

=== "A3 series"

    This example uses W4A8 weights and model runner V2 on two Atlas 800 A3
    servers. The Prefill node runs DP4/PCP4/TP1, and the Decode node runs
    DP16/TP1. The Prefill and Decode nodes each use all 16 logical devices on
    their respective servers. Mooncake transfers KV cache from the Prefill
    engines to the Decode engines.

    For W8A8 weights, use Prefill DP4/TP4 and Decode DP8/TP2. Adjust the
    launcher and proxy endpoints to match that topology.

    #### 5.2.1.1 Prepare the DP Launcher {: #5211-prepare-the-dp-launcher }

    Save the following script from the [official example](https://github.com/vllm-project/vllm-ascend/blob/main/examples/external_online_dp/launch_online_dp.py)
    as `launch_online_dp.py` on both nodes, beside the node's `run_dp_template.sh`.
    Run the launcher from that directory. It starts one vLLM process per local DP
    rank, assigning `tp-size * pcp-size * pp-size` devices to each rank.
    The templates below use PP=1; leave `--pp-size` at its default of `1`.

    ```python
    #!/usr/bin/env python3
    """Launch one shell template per local DP rank."""

    import argparse
    import os
    import signal
    import subprocess
    import sys
    import time

    POLL_INTERVAL = 0.1


    def parse_args():
        parser = argparse.ArgumentParser()
        parser.add_argument("--dp-size", type=int, required=True, help="Global data parallel size.")
        parser.add_argument("--tp-size", type=int, default=1, help="Tensor parallel size.")
        parser.add_argument("--pcp-size", type=int, default=1, help="Prefill context parallel size (default: 1).")
        parser.add_argument("--pp-size", type=int, default=1, help="Pipeline parallel size (default: 1).")
        parser.add_argument("--dp-size-local", type=int, default=-1, help="Local DP size; defaults to --dp-size.")
        parser.add_argument("--dp-rank-start", type=int, default=0, help="First global DP rank on this node.")
        parser.add_argument("--dp-address", required=True, help="IP address of the DP master node.")
        parser.add_argument("--dp-rpc-port", type=int, default=12345, help="DP RPC port.")
        parser.add_argument("--vllm-start-port", type=int, default=9000, help="First API port on this node.")
        parser.add_argument("--template", "--script", default="./run_dp_template.sh", help="Shell template path.")
        args = parser.parse_args()

        if args.dp_size_local == -1:
            args.dp_size_local = args.dp_size
        if min(args.dp_size, args.dp_size_local, args.tp_size, args.pcp_size, args.pp_size) < 1:
            parser.error("Parallel sizes must be positive.")
        if args.dp_rank_start < 0 or args.dp_rank_start + args.dp_size_local > args.dp_size:
            parser.error("Local DP ranks exceed the global DP range.")
        if not os.path.isfile(args.template):
            parser.error(f"Template does not exist: {args.template}")
        return args


    def handle_sigterm(signum, frame):
        raise SystemExit()


    def main():
        args = parse_args()
        devices_per_rank = args.tp_size * args.pcp_size * args.pp_size
        processes = []
        try:
            signal.signal(signal.SIGTERM, handle_sigterm)
            for i in range(args.dp_size_local):
                dp_rank = args.dp_rank_start + i
                port = args.vllm_start_port + i
                devices = ",".join(str(x) for x in range(i * devices_per_rank, (i + 1) * devices_per_rank))
                command = [
                    "bash",
                    "-o",
                    "pipefail",
                    args.template,
                    devices,  # $1: visible devices
                    str(port),  # $2: API port
                    str(args.dp_size),  # $3: global DP size
                    str(dp_rank),  # $4: global DP rank
                    args.dp_address,  # $5: DP address
                    str(args.dp_rpc_port),  # $6: DP RPC port
                    str(args.tp_size),  # $7: TP
                    str(args.pcp_size),  # $8: PCP
                    str(args.pp_size),  # $9: PP
                ]

                print(f"DP rank={dp_rank}, devices={devices}, API port={port}", flush=True)
                # Start all local ranks before waiting; each rank owns a process group.
                processes.append(subprocess.Popen(command, start_new_session=True))

            # Check every rank so a running rank cannot hide another rank's failure.
            while True:
                running = False
                for i, process in enumerate(processes):
                    code = process.poll()
                    if code is None:
                        running = True
                    elif code != 0:
                        raise RuntimeError(f"DP rank {args.dp_rank_start + i} exited with code {code}")
                if not running:
                    return 0
                time.sleep(POLL_INTERVAL)
        except BaseException:
            # Notify every recorded rank, including workers whose shell has exited.
            for process in processes:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    continue
            for process in processes:
                process.wait()
            raise


    if __name__ == "__main__":
        sys.exit(main())
    ```

    The launcher arguments are:

    | Parameter | Description |
    |-----------|-------------|
    | `--dp-size` | Global DP size within the Prefill or Decode node group. |
    | `--tp-size` | Tensor-parallel size within each DP rank. |
    | `--pcp-size` | Prefill context-parallel size. Defaults to `1`. |
    | `--pp-size` | Pipeline-parallel size. Leave at the default of `1` for the templates below. |
    | `--dp-size-local` | Number of DP ranks started on the current node. Defaults to `--dp-size`. |
    | `--dp-rank-start` | First DP rank assigned to this node. It is `0` for both single-node groups in this 1P1D example. |
    | `--dp-address` | IP address of the node that coordinates the corresponding DP group. Use the Prefill IP on the Prefill node and the Decode IP on the Decode node. |
    | `--dp-rpc-port` | DP coordination port. It must be unused and reachable within the node group. |
    | `--vllm-start-port` | First API port; the launcher increments it for each local DP rank. |
    | `--template`, `--script` | Path to the shell template. Defaults to `./run_dp_template.sh`. |

    The launcher passes nine positional arguments to `run_dp_template.sh`:

    | Position | Value | Used by the template |
    |----------|-------|----------------------|
    | `$1` | `devices` | `ASCEND_RT_VISIBLE_DEVICES` |
    | `$2` | `port` | `--port` |
    | `$3` | `args.dp_size` | `--data-parallel-size` |
    | `$4` | `dp_rank` | `--data-parallel-rank` |
    | `$5` | `args.dp_address` | `--data-parallel-address` |
    | `$6` | `args.dp_rpc_port` | `--data-parallel-rpc-port` |
    | `$7` | `args.tp_size` | `--tensor-parallel-size` |
    | `$8` | `args.pcp_size` | `--prefill-context-parallel-size` |
    | `$9` | `args.pp_size` | Unused; PP remains `1`. |

    <a id="deepseek-v41-a3-prefill"></a>

    #### 5.2.1.2 Start the Prefill Node {: #5212-start-the-prefill-node }

    On the Prefill node, save the following script as `run_dp_template.sh`. Set
    `LOCAL_IP`, `NIC_NAME`, and `MODEL_PATH` to the Prefill node's service IP,
    network interface, and local checkpoint path.

    The `--eplb-config` settings below use `window_size: 100` and
    `step_interval: 200` for short benchmark runs. These smaller values provide
    faster load feedback and more frequent expert rearrangements. For production
    deployments, use `window_size: 1000` and `step_interval: 3000` for more stable
    behavior, as recommended in the [EPLB guide](../../user_guide/feature_guide/expert_parallelism_load_balancer.md).

    ```shell
    #!/usr/bin/env bash

    unset https_proxy
    unset http_proxy
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib/"

    NIC_NAME="<NETWORK_INTERFACE>"
    LOCAL_IP="<PREFILL_NODE_IP>"
    MODEL_PATH="<YOUR_MODEL_PATH>"

    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_ENGINE_READY_TIMEOUT_S=36000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=1024
    export HCCL_OP_EXPANSION_MODE="AIV"
    export ASCEND_RT_VISIBLE_DEVICES=$1

    # Ensure the model path matches the directory recorded during download
    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port $2 \
        --data-parallel-size $3 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --enable-expert-parallel \
        --enable-eplb \
        --eplb-config '{
            "window_size": 100,
            "step_interval": 200,
            "num_redundant_experts": 16
        }' \
        --seed 1024 \
        --served-model-name dsv41 \
        --max-model-len 1048576 \
        --max-num-batched-tokens 8192 \
        --max-num-seqs 16 \
        --speculative-config '{"num_speculative_tokens":5,"method":"dspark"}' \
        --trust-remote-code \
        --block-size 128 \
        --tokenizer-mode deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --safetensors-load-strategy lazy \
        --gpu-memory-utilization 0.9 \
        --quantization ascend \
        --enforce-eager \
        --swa-bounded-replay \
        --enable-prefix-caching \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --additional-config '{
            "enable_cpu_binding": true,
            "weight_nz_mode": 2,
            "enable_fused_mc2": 3,
            "enable_flashcomm1": false,
            "multistream_overlap_shared_expert": false,
            "enable_shared_expert_dp": true
        }' \
        --kv-transfer-config '{
            "kv_connector":"MooncakeConnectorV2",
            "kv_role":"kv_producer",
            "kv_port":"30000"
        }'
    ```

    Start four DP4/PCP4/TP1 Prefill engines. `--dp-address` uses the Prefill node IP.

    ```shell
    PREFILL_NODE_IP="<PREFILL_NODE_IP>"

    python launch_online_dp.py \
        --dp-size 4 \
        --tp-size 1 \
        --pcp-size 4 \
        --dp-size-local 4 \
        --dp-rank-start 0 \
        --dp-address "$PREFILL_NODE_IP" \
        --dp-rpc-port 12321 \
        --vllm-start-port 7100
    ```

    #### 5.2.1.3 Start the Decode Node {: #5213-start-the-decode-node }

    On the Decode node, save the following script as `run_dp_template.sh`. Set
    `LOCAL_IP`, `NIC_NAME`, and `MODEL_PATH` to the Decode node's service IP,
    network interface, and the same local checkpoint path used on the Prefill
    node.

    ```shell
    #!/usr/bin/env bash

    unset https_proxy
    unset http_proxy
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib/"

    NIC_NAME="<NETWORK_INTERFACE>"
    LOCAL_IP="<DECODE_NODE_IP>"
    MODEL_PATH="<YOUR_MODEL_PATH>"

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_ENGINE_READY_TIMEOUT_S=36000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_BUFFSIZE=4096
    export ASCEND_RT_VISIBLE_DEVICES=$1

    # Ensure the model path matches the directory recorded during download
    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port $2 \
        --data-parallel-size $3 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --enable-expert-parallel \
        --seed 1024 \
        --served-model-name dsv41 \
        --max-model-len 1048576 \
        --max-num-batched-tokens 432 \
        --max-num-seqs 72 \
        --async-scheduling \
        --block-size 128 \
        --no-enable-prefix-caching \
        --no-swa-bounded-replay \
        --trust-remote-code \
        --tokenizer-mode deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --safetensors-load-strategy lazy \
        --gpu-memory-utilization 0.95 \
        --quantization ascend \
        --speculative-config '{"num_speculative_tokens":5,"method":"dspark"}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --kv-transfer-config '{
            "kv_connector":"MooncakeConnectorV2",
            "kv_role":"kv_consumer",
            "kv_port":"30100"
        }' \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --additional-config '{
            "ascend_compilation_config": {
                "enable_npugraph_ex": true,
                "enable_static_kernel": false
            },
            "enable_cpu_binding": true,
            "weight_nz_mode": 2,
            "recompute_scheduler_enable": true,
            "enable_fused_mc2": 3
        }'
    ```

    Start sixteen DP16/TP1 Decode engines. `--dp-address` uses the Decode node IP.

    ```shell
    DECODE_NODE_IP="<DECODE_NODE_IP>"

    python launch_online_dp.py \
        --dp-size 16 \
        --tp-size 1 \
        --pcp-size 1 \
        --dp-size-local 16 \
        --dp-rank-start 0 \
        --dp-address "$DECODE_NODE_IP" \
        --dp-rpc-port 12321 \
        --vllm-start-port 7100
    ```

    <a id="deepseek-v41-a3-proxy"></a>

    #### 5.2.1.4 Deploy the PD Proxy {: #5214-deploy-the-pd-proxy }

    After all Prefill and Decode engines are ready, run the following command
    in a separate Bash terminal on the Prefill node. Set `P_IP` and `D_IP` to
    the actual node IP addresses. This deployment uses the non-layerwise proxy
    with four Prefill endpoints and sixteen Decode endpoints:

    ```shell
    P_IP="<PREFILL_IP>"
    D_IP="<DECODE_IP>"

    python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
        --host "$P_IP" \
        --port 1999 \
        --workers 4 \
        --prefiller-hosts "$P_IP" "$P_IP" "$P_IP" "$P_IP" \
        --prefiller-ports {7100..7103} \
        --decoder-hosts "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
                        "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
                        "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
                        "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
        --decoder-ports {7100..7115}
    ```

    Alternatively, use the MindIE-Motor Coordinator as the inference proxy for PD disaggregation.

    ```shell
    P_IP="<PREFILL_IP>"
    D_IP="<DECODE_IP>"
    unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY ALL_PROXY all_proxy

    python3 -m coord \
        --host "$P_IP" \
        --port 1999 \
        --prefill "${P_IP}:7100,7101,7102,7103" \
        --decode "${D_IP}:7100,7101,7102,7103,7104,7105,7106,7107,7108,7109,7110,7111,7112,7113,7114,7115"
    ```

    `--workers 4` starts four proxy worker processes with shared scheduling
    state. This does not change the number of Prefill or Decode engines.
    For more details, see
    [Prefill-Decode Disaggregation (DeepSeek)](../features/pd_disaggregation_mooncake_multi_node.md).

    #### 5.2.1.5 Key Parameter Descriptions

    - `VLLM_ENGINE_READY_TIMEOUT_S=36000` gives every Prefill and Decode engine up
      to 36,000 seconds to finish startup. This includes weight loading and Decode
      graph preparation.
    - On slow storage, set `--cpu-distributed-timeout-seconds` above the longest
      weight-loading time of the deployment. The ranks that do not stream the
      shared Engram tables wait on a CPU (Gloo) collective with this timeout; the
      default is 30 minutes.
    - `VLLM_USE_V2_MODEL_RUNNER=1` selects model runner V2 on both roles.
    - `VLLM_USE_FASTOKENS=1` enables the fastokens tokenizer backend. Both
      containers must include `fastokens>=0.3.6`.
    - `--enable-eplb` enables expert parallel load balancing on Prefill.
      `--eplb-config` configures the following parameters:

        - `window_size: 100`: Number of recent steps used to record expert load.
        - `step_interval: 200`: Number of steps between expert rearrangement
          attempts. When this exceeds `window_size`, only metrics from the last
          `window_size` steps are used.
        - `num_redundant_experts: 16`: Total number of redundant physical experts
          across the EP group, not per rank. Redundant experts consume additional
          device memory, and `(num_experts + num_redundant_experts)` must be
          divisible by the expert-parallel size.

        As in Section 5.2.1.2, `window_size: 100` and `step_interval: 200` are
        intended for short benchmark runs, providing faster load feedback and
        more opportunities for expert rearrangement. For production deployments,
        use `window_size: 1000` and `step_interval: 3000` for more stable behavior.
        See [Expert Parallel Load Balancing](../../user_guide/feature_guide/expert_parallelism_load_balancer.md).

    - `--data-parallel-size`, `--prefill-context-parallel-size`, and
      `--tensor-parallel-size` define DP4/PCP4/TP1 on Prefill and DP16/PCP1/TP1
      on Decode. The launcher assigns four logical devices to each Prefill
      rank and one logical device to each Decode rank.
    - Prefill uses `--swa-bounded-replay` to enable SWA bounded replay and
      `--enforce-eager` to run the target model in eager mode.
    - `--data-parallel-address` and `--data-parallel-rpc-port` coordinate DP ranks
      within one role. Prefill and Decode use their respective node IPs; port
      `12321` can be reused because the roles run on different hosts.
    - `--vllm-start-port 7100` assigns API ports `7100-7103` on Prefill and
      `7100-7115` on Decode. These endpoints must be reachable by the PD proxy.
    - Both roles use `--max-model-len 1048576`. Prefill uses
      `--max-num-batched-tokens 8192` and `--max-num-seqs 16` to favor prompt
      throughput, while Decode uses `432` and `72` respectively to limit the
      per-step token budget and active sequences. Tune these role-specific
      scheduler limits independently for the workload's latency and throughput.
    - `MooncakeConnectorV2` transfers KV cache between the two roles using its
      default non-layerwise pull mode.
      `kv_role` must be `kv_producer` on Prefill and `kv_consumer` on Decode.
      `kv_port` must be reachable and must not conflict with another service.
    - Both roles use DSpark with five speculative tokens. Prefill runs the target
      model in eager mode. Decode uses `FULL_DECODE_ONLY` for the target model
      and allows graph execution for the DSpark draft model as well.
    - `--engram-config '{"cpu_offload":true,"dp_shared_memory":true}'` keeps the
      Engram table in host memory and lets local DP ranks share the host-memory
      allocation. `dp_shared_memory` is required on A3 when `cpu_offload` is
      enabled and either the DP or PCP size exceeds 1. Under MRV2, dummy DP
      ranks skip Engram hash computation. If the tables were sharded across
      DP ranks, even dummy ranks would have to participate in each lookup
      collective. Sharing the host tables across local DP and PCP ranks avoids
      per-step lookup collectives and redundant host-side copies. In this
      Prefill configuration (DP4/PCP4/TP1), the 24 hash columns per Engram
      layer (8 each for 2-, 3-, and 4-grams) also cannot be evenly distributed
      across 16 ranks. Both A3
      containers use `--ipc=host` so the local DP ranks can share the allocation.
    - `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` captures the
      Decode path while Prefill remains outside the captured graph.
    - Prefix caching is enabled only on Prefill. Decode disables it and enables
      `recompute_scheduler_enable` so Prefill can recompute unavailable KV cache.
    - Both roles set `weight_nz_mode: 2` to allow NZ conversion for supported
      FP16/BF16 weights as well as quantized weights. This is a runtime weight
      format setting; continue to use the same W4A8 checkpoint on both roles.
    - Prefill uses the following `--additional-config` options:

        - `enable_cpu_binding: true` enables Ascend-native CPU affinity for worker
        processes and runtime threads.
        - `enable_fused_mc2: 3` requests MegaMoE with shared-expert fusion.
        - `enable_flashcomm1: false` disables FlashComm for compatibility with SWA bounded replay.
        - `multistream_overlap_shared_expert: false` disables shared-expert
        multistream overlap on Prefill, where MegaMoE is enabled.
        - `enable_shared_expert_dp: true` requests shared-expert data parallelism.

    - Decode uses the following `--additional-config` options:

        - `ascend_compilation_config.enable_npugraph_ex: true` enables the enhanced
        ACL Graph compilation and execution path used by `FULL_DECODE_ONLY`.
        - `ascend_compilation_config.enable_static_kernel: false` disables static
        kernel generation while retaining the enhanced ACL Graph path.
        - `enable_cpu_binding: true` enables Ascend-native CPU affinity for worker
        processes and runtime threads.
        - `enable_fused_mc2: 3` requests MegaMoE with shared-expert fusion.
        - `recompute_scheduler_enable: true` enables the PD Decode recomputation
        scheduler. When the Decode-side KV cache is unavailable, the request can be
        sent back to Prefill to recompute it. Enable this option only on Decode.

      The Prefill and Decode configurations are role-specific. Validate the
      topology and performance before changing the Prefill PCP settings or the
      Decode graph and recomputation settings.

      `HCCL_IF_IP` and the socket interface variables must select the same high-speed
      service network used by the configured node IPs. `HCCL_BUFFSIZE` is `1024` on
      Prefill and `4096` on Decode; retain these role-specific values unless another
      setting has been validated. The DP RPC, engine, Mooncake, and proxy ports must
      be allowed by the host firewall.
      Wait until every engine finishes loading weights and Decode finishes graph
      capture. A successful startup includes output similar to:

      ```output
      INFO:     Started server process
      INFO:     Waiting for application startup.
      INFO:     Application startup complete.
      ```

=== "A2 series"

    This example uses two Atlas 800I A2 servers: one Prefill server and one
    Decode server. The Prefill role runs two DP ranks with TP1 and PCP4
    (DP2/TP1/PCP4), so each DP rank uses four logical devices. The Decode
    role runs eight DP ranks with TP1 (DP8/TP1), so each DP rank uses one
    logical device. Both layouts consume all 8 logical devices on their
    server. Mooncake transfers KV cache from the Prefill engines to the
    Decode engines. Each DP rank exposes its own API port.

    Example IP mapping used below:

    | Role | Server | Local DP ranks | Devices per rank | API ports |
    |------|--------|----------------|------------------|--------------|
    | Prefill | `<PREFILL_NODE_IP>` | 0, 1 | 4 (TP1 × PCP4 × PP1) | 7100, 7101 |
    | Decode | `<DECODE_NODE_IP>` | 0-7 | 1 (TP1 × PP1) | 7100-7107 |

    #### 5.2.2.1 Prepare the DP Launcher {: #5221-prepare-the-dp-launcher }

    Save the DP launcher from
    [Section 5.2.1.1](#5211-prepare-the-dp-launcher) as `launch_online_dp.py`
    on both nodes. It divides the node's visible devices among local DP ranks,
    allocates `tp-size * pcp-size * pp-size` devices to each rank, and starts
    one vLLM process per rank.

    The launcher arguments are:

    | Parameter | Description |
    |-----------|-------------|
    | `--dp-size` | Global DP size within the Prefill or Decode node group. |
    | `--tp-size` | Tensor-parallel size within each DP rank. |
    | `--pcp-size` | Prefill context-parallel size; each DP rank uses `tp-size * pcp-size * pp-size` logical devices. Defaults to `1`. |
    | `--pp-size` | Pipeline parallel size. Defaults to `1` and is forwarded to the template as `$9`. |
    | `--dp-size-local` | Number of DP ranks started on the current node. |
    | `--dp-rank-start` | First DP rank assigned to this node. It is `0` for both node groups in this 1P1D example. |
    | `--dp-address` | IP address of the node that coordinates the corresponding DP group. Use the Prefill IP on the Prefill node and the Decode IP on the Decode node. |
    | `--dp-rpc-port` | DP coordination port. It must be unused and reachable within the node group. |
    | `--vllm-start-port` | First API port; the launcher increments it for each local DP rank. |
    | `--template`, `--script` | Path to the shell template. Defaults to `./run_dp_template.sh`. |

    The launcher passes nine positional arguments to `run_dp_template.sh`:
    `visible_devices`, `vllm_engine_port` (the API port of this rank),
    `dp_size`, `dp_rank`,
    `dp_address`, `dp_rpc_port`, `tp_size`, `pcp_size`, and `pp_size`.

    The A2 templates below forward `$9` as `--pipeline-parallel-size` with a
    default of `1`. This recipe uses PP=1: the
    layouts keep `dp_size_local × tp_size × pcp_size × pp_size` within the
    eight devices of each server. Enabling PP requires reducing DP or PCP and
    re-validating the feature set.

    #### 5.2.2.2 Start the Prefill Node {: #5222-start-the-prefill-node }

    On the Prefill node, save the following script as `run_dp_template.sh`.
    Set `LOCAL_IP`, `NIC_NAME`, and `MODEL_PATH` to the Prefill node's service
    IP, network interface, and local checkpoint path.

    ```shell
    #!/usr/bin/env bash
    set -euo pipefail
    unset https_proxy
    unset http_proxy
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib/"

    NIC_NAME="<NETWORK_INTERFACE>"
    LOCAL_IP="<PREFILL_NODE_IP>"
    MODEL_PATH="<YOUR_MODEL_PATH>"

    export no_proxy="127.0.0.1,localhost,<PREFILL_NODE_IP>,<DECODE_NODE_IP>"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=36000
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_INTRA_ROCE_ENABLE=1
    export HCCL_OP_EXPANSION_MODE="AIV"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_RT_VISIBLE_DEVICES=$1

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port $2 \
        --data-parallel-size $3 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --pipeline-parallel-size ${9:-1} \
        --enable-expert-parallel \
        --seed 1024 \
        --served-model-name dsv41 \
        --max-model-len 1048576 \
        --max-num-batched-tokens 4096 \
        --max-num-seqs 16 \
        --speculative-config '{"num_speculative_tokens":5,"method":"dspark"}' \
        --trust-remote-code \
        --block-size 128 \
        --tokenizer-mode deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --safetensors-load-strategy lazy \
        --gpu-memory-utilization 0.97 \
        --kv-cache-memory-bytes 4900000000 \
        --quantization ascend \
        --enforce-eager \
        --swa-bounded-replay \
        --enable-prefix-caching \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --additional-config '{
            "enable_cpu_binding":true,
            "enable_flashcomm1":false,
            "enable_shared_expert_dp":true
        }' \
        --kv-transfer-config '{
            "kv_connector":"MooncakeConnectorV2",
            "kv_role":"kv_producer",
            "kv_port":"30000",
            "kv_connector_extra_config":{
                "pull_transfer_mode":"batch"
            }
        }'
    ```

    Start two DP2/TP1/PCP4 Prefill engines on the Prefill node:

    ```shell
    PREFILL_NODE_IP="<PREFILL_NODE_IP>"

    python launch_online_dp.py \
        --dp-size 2 \
        --tp-size 1 \
        --pcp-size 4 \
        --dp-size-local 2 \
        --dp-rank-start 0 \
        --dp-address "$PREFILL_NODE_IP" \
        --dp-rpc-port 12321 \
        --vllm-start-port 7100
    ```

    #### 5.2.2.3 Start the Decode Node {: #5223-start-the-decode-node }

    On the Decode node, save the following script as `run_dp_template.sh`.
    Set `LOCAL_IP`, `NIC_NAME`, and `MODEL_PATH` to the Decode node's service
    IP, network interface, and the same checkpoint path used on the Prefill
    node.

    ```shell
    #!/usr/bin/env bash
    set -euo pipefail
    unset https_proxy
    unset http_proxy
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib/"

    NIC_NAME="<NETWORK_INTERFACE>"
    LOCAL_IP="<DECODE_NODE_IP>"
    MODEL_PATH="<YOUR_MODEL_PATH>"

    export no_proxy="127.0.0.1,localhost,<PREFILL_NODE_IP>,<DECODE_NODE_IP>"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=36000
    export HCCL_BUFFSIZE=1800
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_INTRA_ROCE_ENABLE=1
    export HCCL_OP_EXPANSION_MODE="AIV"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_RT_VISIBLE_DEVICES=$1

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port $2 \
        --data-parallel-size $3 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --pipeline-parallel-size ${9:-1} \
        --enable-expert-parallel \
        --seed 1024 \
        --served-model-name dsv41 \
        --max-model-len 1048576 \
        --max-num-batched-tokens 512 \
        --max-num-seqs 72 \
        --async-scheduling \
        --block-size 128 \
        --no-enable-prefix-caching \
        --no-swa-bounded-replay \
        --trust-remote-code \
        --tokenizer-mode deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --safetensors-load-strategy lazy \
        --gpu-memory-utilization 0.97 \
        --kv-cache-memory-bytes 4600000000 \
        --quantization ascend \
        --speculative-config '{"num_speculative_tokens":5,"method":"dspark","enforce_eager":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --kv-transfer-config '{
            "kv_connector":"MooncakeConnectorV2",
            "kv_role":"kv_consumer",
            "kv_port":"30100",
            "kv_connector_extra_config":{
                "pull_transfer_mode":"batch"
            }
        }' \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --additional-config '{
            "ascend_compilation_config":{
                "enable_npugraph_ex":true,
                "enable_static_kernel":false
            },
            "enable_cpu_binding":true,
            "enable_flashcomm1":false,
            "multistream_overlap_shared_expert":true,
            "recompute_scheduler_enable":true
        }'
    ```

    Start eight DP8/TP1 Decode engines on the Decode node:

    ```shell
    DECODE_NODE_IP="<DECODE_NODE_IP>"

    python launch_online_dp.py \
        --dp-size 8 \
        --tp-size 1 \
        --pcp-size 1 \
        --dp-size-local 8 \
        --dp-rank-start 0 \
        --dp-address "$DECODE_NODE_IP" \
        --dp-rpc-port 12321 \
        --vllm-start-port 7100
    ```

    #### 5.2.2.4 Deploy the PD Proxy {: #5224-deploy-the-pd-proxy }

    After all ten engines are ready (two Prefill and eight Decode), deploy
    the proxy as described in
    [Prefill-Decode Disaggregation (DeepSeek)](../features/pd_disaggregation_mooncake_multi_node.md).
    Configure the proxy with Prefill endpoints `<PREFILL_NODE_IP>:7100` and
    `<PREFILL_NODE_IP>:7101`, and Decode endpoints `<DECODE_NODE_IP>:7100`
    through `<DECODE_NODE_IP>:7107`. Set `PREFILL_NODE_IP` and
    `DECODE_NODE_IP` to the actual node IP addresses. For example, run the
    load-balancing proxy on the Prefill node:

    ```shell
    PREFILL_NODE_IP="<PREFILL_NODE_IP>"
    DECODE_NODE_IP="<DECODE_NODE_IP>"

    cd "<vllm_ascend_repo>/examples/disaggregated_prefill_v1"

    python3 load_balance_proxy_server_example.py \
        --host 0.0.0.0 --port 2999 \
        --prefiller-hosts "$PREFILL_NODE_IP" "$PREFILL_NODE_IP" \
        --prefiller-ports 7100 7101 \
        --decoder-hosts "$DECODE_NODE_IP" "$DECODE_NODE_IP" "$DECODE_NODE_IP" "$DECODE_NODE_IP" "$DECODE_NODE_IP" "$DECODE_NODE_IP" "$DECODE_NODE_IP" "$DECODE_NODE_IP" \
        --decoder-ports 7100 7101 7102 7103 7104 7105 7106 7107
    ```

    Alternatively, use the MindIE-Motor Coordinator as the inference proxy for PD disaggregation.

    ```shell
    P_IP="<PREFILL_IP>"
    D_IP="<DECODE_IP>"
    unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY ALL_PROXY all_proxy

    python3 -m coord \
        --host 0.0.0.0 --port 2999 \
        --prefill "${P_IP}:7100,7101" \
        --decode "${D_IP}:7100,7101,7102,7103,7104,7105,7106,7107"
    ```

    #### 5.2.2.5 Key Parameter Descriptions

    - The A2 layout is 1P1D on two servers: the Prefill server runs
      DP2/TP1/PCP4/PP1 and the Decode server runs DP8/TP1/PP1. On each
      server, local DP ranks multiplied by `tp_size * pcp_size * pp_size`
      consume all 8 devices: 2 × 4 × 1 on Prefill and 8 × 1 × 1 on Decode.
    - `--max-num-batched-tokens` is a per-DP-rank budget, not a per-node
      budget. Because PCP4 leaves only two Prefill ranks, `4096` keeps the
      node-level chunk size comparable to a four-rank layout and is the
      validated value for the A2 1M-context configuration. Lowering it to
      `2048` roughly halves Prefill throughput. Raising it above `4096`
      increases Prefill activation and workspace pressure at 1M
      context and has not been validated.
    - `VLLM_ENGINE_READY_TIMEOUT_S=36000` gives every Prefill and Decode
      engine up to 36,000 seconds to finish startup, including weight loading
      and graph preparation.
    - On slow storage, set `--cpu-distributed-timeout-seconds` above the longest
      weight-loading time of the deployment. With Engram `dp_shared_memory`, rank 0
      of each node streams the Engram tables into shared memory while the other
      ranks wait on a CPU (Gloo) collective. That wait uses this timeout. The
      default is 30 minutes, and a slower read fails with
      `Timed out waiting 1800000ms for recv operation to complete`.
    - `VLLM_USE_V2_MODEL_RUNNER=1` selects model runner V2 on both roles.
    - Both roles use `--engram-config '{"cpu_offload":true,"dp_shared_memory":true}'`.
      The Engram table is kept in host memory and shared by the local DP
      ranks of each server. With TP1, the model's 24 Engram heads are split
      across the DP ranks (12 heads per Prefill rank and 3 heads per Decode
      rank), and the host-memory table must still be shared across the node's
      local DP ranks. That requires the container to run with `--ipc=host`
      or a `/dev/shm` of at least 320 GiB.
    - Prefill uses `--kv-cache-memory-bytes 4900000000` (about 4.56 GiB) to
      fix the KV cache budget. A 1M-token request needs about 4.49 GiB per
      device, so the fixed budget keeps 1M support with about 1.5% headroom.
      Without the explicit budget, `0.97` utilization leaves too little free
      HBM for the eager dummy batch, and
      idle DP ranks can fail during dummy-batch execution.
    - The Decode role uses `--kv-cache-memory-bytes 4600000000` (about
      4.28 GiB) for the same reason. On A2 with DP8/TP1 a device holds about
      53.6 GiB of weights, so at `0.97` utilization the KV cache would
      otherwise consume nearly all remaining HBM and leave no room for the
      eager dummy batch that idle DP ranks run while other ranks execute.
      A 1M-token request needs about 4.18 GiB of KV cache per device, so the
      fixed budget keeps 1M support with about 2% headroom. When these
      options are set, vLLM skips KV memory profiling and
      `--gpu-memory-utilization` no longer determines the KV cache size; it
      still applies to the other memory budgeting logic.
    - Prefix caching is enabled only on Prefill. Decode disables it and
      enables `recompute_scheduler_enable` so requests can be recomputed when
      the Prefill-side KV cache is unavailable.
    - Prefill uses `--enforce-eager` with `--swa-bounded-replay`. Decode uses
      `--async-scheduling`, captures the Decode path with `FULL_DECODE_ONLY`,
      and sets `--no-swa-bounded-replay` because its
      `recompute_scheduler_enable` path cannot perform bounded replay.
    - Both roles set `enable_flashcomm1` to `false`; on Prefill this is required
      for compatibility with SWA bounded replay. `enable_fused_mc2` keeps its
      default value `0` on both roles, so the fused MC2 path is disabled.
      Prefill sets `enable_shared_expert_dp: true`. Mode `2` selects CANN
      MegaMoE and mode `3` adds shared-expert fusion; mode `1` selects the
      legacy dispatch/FFN-combine path. None of these modes is enabled in
      this configuration.
      Decode uses `multistream_overlap_shared_expert` instead.
    - Both roles use `MooncakeConnectorV2` with
      `"pull_transfer_mode": "batch"`. The default `request` mode can trigger
      `507001` on idle DP-rank dummy-batch graph replay; batch mode was used
      for the validated 16K, 128K, and 1M matrix, including high-concurrency
      pure-Decode and PD runs.
    - `HCCL_IF_IP` and the socket interface variables must select the same
      high-speed service network used by the configured node IPs.
      `HCCL_INTRA_ROCE_ENABLE=1` enables RoCE transport for intra-node HCCL
      on A2. `HCCL_BUFFSIZE` is `1024` on Prefill and `1800` on Decode;
      retain these role-specific values unless another setting has been
      validated. Both roles set `HCCL_OP_EXPANSION_MODE="AIV"`; leaving
      Decode unset selects the default `AI_CPU` expansion, which can stall
      its DP AllGather.
    Wait until every engine finishes loading weights and Decode finishes graph
    capture. A successful startup includes output similar to:

    ```output
    INFO:     Started server process
    INFO:     Waiting for application startup.
    INFO:     Application startup complete.
    ```

### 5.3 1P1D Deployment with a KV Cache Pool {: #53-1p1d-deployment-with-memcache-kv-cache-pool }

Select the tab for the target hardware.

=== "950DT products"

    #### 5.3.1 Memcache KV Cache Pool {: #531-memcache-kv-cache-pool }

    This example adds a DRAM KV Cache Pool to the two-server DP8 Prefill / DP8
    Decode deployment in [950DT DP8 Prefill and DP8 Decode](#950dt-dp8-prefill-and-dp8-decode). The model layout and ports are
    the same as ordinary PD deployment.

    `MultiConnector` combines `MooncakeConnectorV2` for P-to-D transfer with
    `AscendStoreConnector` for Memcache access. Prefill looks up, loads, and
    stores reusable prefixes; Decode receives KV from Prefill. Set
    `use_layerwise` in the `AscendStoreConnector` child to `true` on Prefill
    and `false` on Decode.

    Both roles retain the MegaMoE, fastokens, and renderer settings from ordinary
    PD deployment. Prefill uses the same EPLB settings. Keep
    `--max-num-batched-tokens` at `8192`, enable local prefix caching and
    `--swa-bounded-replay`, and keep `multistream_engram_overlap: false`.
    On Decode, set `--max-num-batched-tokens` to `1024` and `--max-num-seqs` to
    `86`. Keep local prefix caching and the recompute scheduler enabled,
    and disable SWA bounded replay.
    Local Prefill hits can bypass the external pool; use the verification
    procedure below to distinguish them.

    ##### 5.3.1.1 Prepare Memcache

    On both nodes, create a separate working directory for the pooled deployment:

    ```shell
    mkdir -p ~/dsv41-memcache
    cd ~/dsv41-memcache
    ```

    Reuse `launch_online_dp.py` from
    [Prepare the 950DT DP Launcher](#prepare-the-950dt-dp-launcher). Save it
    beside the corresponding pooled `run_dp_template.sh` below. Both roles
    use the same nine-argument template convention, including PP through `$9`.

    Install `memfabric-hybrid` and `memcache-hybrid` on both nodes using the
    [Memcache backend guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend).
    Use `device_urma` for Device UB, or `device_uboe` for UBOE.

    Create `meta.conf` on the MetaService node:

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
    ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:6000
    ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:18000
    ock.mmc.log_level = error
    ```

    Create `mmc-local.conf` on both Prefill and Decode nodes, using the same
    MetaService IP:

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:6000
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_urma
    ock.mmc.local_service.dram.size = 25GB
    ock.mmc.local_service.max.dram.size = 128GB
    ock.mmc.local_service.hbm.size = 0GB
    ock.mmc.local_service.max.hbm.size = 0GB
    ock.mmc.local_service.storage.enabled = false
    ock.mmc.log_level = error
    ```

    Each vLLM worker starts an embedded LocalService. `dram.size` is the DRAM
    contributed by each LocalService. With eight workers per node, `25GB`
    reserves about 200 GiB per node, or 400 GiB across the two servers.
    `max.dram.size` must be at least the largest `dram.size` contributed by any
    LocalService; it does not limit the total pool capacity. Adjust both values
    to the host memory available after Engram offloading and model loading.
    `world_size` is the maximum number of LocalServices in the pool, not the DP
    size. No standalone LocalService is needed for this configuration.

    For optional SSD caching, replace the `storage.enabled` entry above and
    add the following settings to each node's `mmc-local.conf`:

    ```ini
    ock.mmc.local_service.storage.enabled = true
    ubsio.disk.path = <DEDICATED_NVME_DEVICE>
    ubsio.mem.size_in_gb = 5
    ubsio.standalone.device_count = 8
    ubsio.standalone.force_new_disk = true
    ```

    Use a dedicated cache device: `force_new_disk: true` clears its contents
    whenever the service starts. The eight LocalServices allocate another
    40 GiB per node for UBS IO in addition to the 200 GiB DRAM pool. Check node
    memory and disk capacity before enabling this tier. See the
    [Memcache backend guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend)
    for supported limits. Each LocalService contributes `25GB` of DRAM even
    though `max.dram.size` allows up to `128GB`.

    On each host, run `lsblk -o NAME,PATH,TYPE,SIZE,FSTYPE,MOUNTPOINTS` to find an
    unassigned NVMe disk with no partitions or mount points. Run
    `sudo wipefs --no-act '<DEDICATED_NVME_DEVICE>'` with the candidate disk's
    path to check for existing signatures. If the check succeeds and lists no
    signatures, set `ubsio.disk.path` to the disk's absolute device path.

    Start one MetaService before starting vLLM:

    ```shell
    export MMC_META_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/meta.conf"
    python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'
    ```

    Keep MetaService running in its terminal. After MetaService is ready,
    Prefill and Decode can start concurrently in separate terminals.

    ##### 5.3.1.2 Start the Decode Node with Pooling

    On Decode, save the following as `~/dsv41-memcache/run_dp_template.sh`,
    beside `launch_online_dp.py`. Set `LOCAL_IP`, `NIC_NAME`, and `MODEL_PATH`
    for this node. Set `MEMCACHE_CONFIG_DIR` to the directory containing
    this node's `mmc-local.conf`.

    ```shell
    #!/usr/bin/env bash

    NIC_NAME="<NETWORK_INTERFACE>"
    LOCAL_IP="<DECODE_NODE_IP>"
    MODEL_PATH="<YOUR_MODEL_PATH>"
    MEMCACHE_CONFIG_DIR="<MEMCACHE_CONFIG_DIR>"

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_HOST_IP="$LOCAL_IP"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_RT_VISIBLE_DEVICES=$1
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

    # Parameters required by the Memcache KV Cache Pool.
    export MMC_LOCAL_CONFIG_PATH="$MEMCACHE_CONFIG_DIR/mmc-local.conf"

    vllm serve "$MODEL_PATH" \
        --host "$LOCAL_IP" \
        --port $2 \
        --served-model-name dsv41 \
        --data-parallel-size $3 \
        --data-parallel-size-local 1 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --pipeline-parallel-size $9 \
        --enable-expert-parallel \
        --max-model-len 1048576 \
        --max-num-batched-tokens 1024 \
        --max-num-seqs 86 \
        --gpu-memory-utilization 0.92 \
        --block-size 128 \
        --quantization deepseek_v4_fp8 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --tokenizer-mode deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --trust-remote-code \
        --renderer-num-workers 4 \
        --enable-prefix-caching \
        --no-swa-bounded-replay \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_decode_cudagraph_capture_requests":86}' \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
        --additional-config '{
            "multistream_overlap_shared_expert": false,
            "enable_fused_mc2": 3,
            "combine_quant_mode": 4,
            "scheduler_config": {
                "recompute_scheduler_enable": true
            }
        }' \
        --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_role": "kv_consumer",
                        "kv_port": 27010
                    },
                    {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {
                            "backend": "memcache",
                            "lookup_rpc_port": "0",
                            "use_layerwise": false
                        }
                    }
                ]
            }
        }'
    ```

    After MetaService is ready, start the eight Decode engines with the
    launcher options from [Start the 950DT Decode Node](#start-the-950dt-decode-node).
    Run from `~/dsv41-memcache` instead of `~/dsv41-pd` so that the default
    template is this node's pooled role script.

    ##### 5.3.1.3 Start the Prefill Node with Pooling

    On Prefill, save the following as `~/dsv41-memcache/run_dp_template.sh`,
    beside its own `launch_online_dp.py`. Set this node's network, model, and
    Memcache paths as described for Decode above. Both nodes must use the same
    MetaService endpoint in `mmc-local.conf`.

    ```shell
    #!/usr/bin/env bash

    NIC_NAME="<NETWORK_INTERFACE>"
    LOCAL_IP="<PREFILL_NODE_IP>"
    MODEL_PATH="<YOUR_MODEL_PATH>"
    MEMCACHE_CONFIG_DIR="<MEMCACHE_CONFIG_DIR>"

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_HOST_IP="$LOCAL_IP"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_RT_VISIBLE_DEVICES=$1
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

    # Parameters required by the Memcache KV Cache Pool.
    export MMC_LOCAL_CONFIG_PATH="$MEMCACHE_CONFIG_DIR/mmc-local.conf"

    vllm serve "$MODEL_PATH" \
        --host "$LOCAL_IP" \
        --port $2 \
        --served-model-name dsv41 \
        --data-parallel-size $3 \
        --data-parallel-size-local 1 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --pipeline-parallel-size $9 \
        --enable-expert-parallel \
        --enable-eplb \
        --eplb-config '{
            "window_size": 64,
            "step_interval": 128,
            "policy": "stair",
            "num_redundant_experts": 16
        }' \
        --max-model-len 1048576 \
        --max-num-batched-tokens 8192 \
        --max-num-seqs 16 \
        --gpu-memory-utilization 0.90 \
        --block-size 128 \
        --quantization deepseek_v4_fp8 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --tokenizer-mode deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --trust-remote-code \
        --renderer-num-workers 4 \
        --enable-prefix-caching \
        --swa-bounded-replay \
        --enforce-eager \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
        --additional-config '{
            "multistream_engram_overlap": false,
            "multistream_overlap_shared_expert": false,
            "enable_fused_mc2": 3
        }' \
        --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_role": "kv_producer",
                        "kv_port": 26010
                    },
                    {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": "kv_producer",
                        "kv_connector_extra_config": {
                            "backend": "memcache",
                            "lookup_rpc_port": "0",
                            "use_layerwise": true
                        }
                    }
                ]
            }
        }'
    ```

    After MetaService is ready, start the eight Prefill engines with the
    launcher options from [Start the 950DT Prefill Node](#start-the-950dt-prefill-node).
    Run from `~/dsv41-memcache` instead of `~/dsv41-pd` so that the default
    template is this node's pooled role script.

    ##### 5.3.1.4 Start the Proxy and Verify Pooling {: #5314-start-the-proxy-and-verify-pooling }

    Each Prefill and Decode engine reports `Application startup complete.` in
    its terminal when startup is complete. Once all engines are ready, start
    the proxy inside the 950DT container in a separate terminal on a node that
    can reach both servers. This proxy serves `MooncakeConnectorV2` in
    non-layerwise pull mode. The command starts four proxy workers on port
    `1999` and registers all eight API endpoints for each role.

    ```shell
    P_IP="<PREFILL_IP>"
    D_IP="<DECODE_IP>"

    python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
        --host 0.0.0.0 \
        --port 1999 \
        --workers 4 \
        --prefiller-hosts "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" \
        --prefiller-ports 7100 7101 7102 7103 7104 7105 7106 7107 \
        --decoder-hosts "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
        --decoder-ports 7100 7101 7102 7103 7104 7105 7106 7107
    ```

    Alternatively, use the MindIE-Motor Coordinator as the inference proxy for PD disaggregation.

    ```shell
    P_IP="<PREFILL_IP>"
    D_IP="<DECODE_IP>"
    unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY ALL_PROXY all_proxy

    python3 -m coord \
        --host 0.0.0.0 \
        --port 1999 \
        --prefill "${P_IP}:7100,7101,7102,7103,7104,7105,7106,7107" \
        --decode "${D_IP}:7100,7101,7102,7103,7104,7105,7106,7107"
    ```

    With Coordinator, check `/v1/models` on port `1999` and skip the example proxy's `/healthcheck` request below.

    Check `GET /health` on every backend API endpoint (`7100-7107` on each
    node) before sending requests through the proxy. The proxy's
    `/healthcheck` reports configured instance counts, not backend readiness.
    Verify the proxy and model entry with:

    ```shell
    export SERVICE_URL="http://<PROXY_IP>:1999"

    curl -sS -o /dev/null -w 'HTTP %{http_code}\n' "$SERVICE_URL/healthcheck"
    curl -sS "$SERVICE_URL/v1/models"
    ```

    The health request should return `HTTP 200`, and the model list should
    contain `dsv41`. Reuse `SERVICE_URL` for the text request in
    [Section 6.1](#61-text-request). Check the P/D logs for successful KV transfer.

    Send a long prompt to populate the pool, then reuse its prefix with a
    different suffix. Local prefix caching is enabled in this recipe, so an
    HBM cache hit alone does not demonstrate Memcache reuse. For an external-pool
    validation run, start all Prefill ranks with `--no-enable-prefix-caching`,
    populate the pool, and then repeat the prefix. Restore
    `--enable-prefix-caching` for the serving configuration after validation.

    Check Prefill external prefix-cache hits and MetaService DRAM get hits:

    ```shell
    P_IP="<PREFILL_IP>"
    META_IP="<META_SERVICE_IP>"

    for port in {7100..7107}; do
        curl --noproxy '*' -fsS "http://$P_IP:$port/metrics" | \
            grep -E 'external_prefix_cache_(hits|queries)_total'
    done
    curl --noproxy '*' -fsS "http://$META_IP:18000/metrics" | \
        grep -E 'memcache_get_hits_dram_total'
    ```

    Check all Prefill ranks because the proxy may
    route requests to different ranks. Confirm that external hit tokens and
    Memcache DRAM get hits increase, and that Prefill logs show a successful
    external load. Decode external hits also include P-to-D transfer, so they
    do not identify a DRAM pool hit by themselves.

=== "950DT DeepInfer"

    #### 5.3.2 Memcache KV Cache Pool {: #deepinfer-memcache }

    This example adds a three-tier KV Cache Pool (HBM, DRAM and SSD) to the
    two-server deployment in [950DT DeepInfer DP8 Prefill and DP8 Decode](#deepinfer-1p1d).
    The model layout and ports are the same as ordinary PD deployment.

    `MultiConnector` combines `MooncakeConnectorV2` for P-to-D transfer with
    `AscendStoreConnector` for Memcache access. Prefill looks up, loads, and
    stores reusable prefixes; Decode receives KV from Prefill. Set
    `use_layerwise` in the `AscendStoreConnector` child to `true` on Prefill
    and `false` on Decode.

    Both roles retain the DeepInfer backends and renderer settings from
    ordinary PD deployment. Prefill uses the same EPLB settings. Keep
    `--max-num-batched-tokens` at `8192`, enable local prefix caching and
    `--swa-bounded-replay`, and keep `multistream_engram_overlap: false`.
    On Decode, set `--max-num-batched-tokens` to `1024` and `--max-num-seqs` to
    `86`. Enable the recompute scheduler and disable both local prefix
    caching and SWA bounded replay.
    Local Prefill hits can bypass the external pool; use the verification
    procedure below to distinguish them.

    ##### 5.3.2.1 Prepare Memcache

    On both nodes, create a separate working directory for the pooled deployment:

    ```shell
    mkdir -p ~/dsv41-memcache
    cd ~/dsv41-memcache
    ```

    Reuse `launch_online_dp.py` from
    [Prepare the 950DT DeepInfer DP Launcher](#prepare-the-950dt-deepinfer-dp-launcher). Save it
    beside the corresponding pooled `run_dp_template.sh` below. Both roles
    use the same nine-argument template convention, including PP through `$9`.

    For the container mounts and host prerequisites, follow the
    [Memcache backend guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend).
    Use `device_urma` for Device UB, or `device_uboe` for UBOE.

    **Reusing a running pool:** Keep the existing MetaService and approved
    configuration files on both hosts. Before starting workers, verify that
    the embedded LocalServices will not reinitialize any SSDs. Skip the rest
    of this subsection and continue with Section 5.3.2.2.

    For a new pool, create `meta.conf` on the MetaService node:

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
    ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:6000
    ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:18000
    ock.mmc.log_level = error
    ```

    For a **new SSD pool**, use the following `mmc-local.conf` template on
    both nodes with the same MetaService IP.
    With `ubsio.standalone.force_new_disk = true`, **each startup reinitializes
    the SSD cache and can erase data on the selected device**. Use only a
    dedicated, disposable NVMe device on each host.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:6000
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_urma
    ock.mmc.local_service.dram.size = 20GB
    ock.mmc.local_service.max.dram.size = 128GB
    ock.mmc.local_service.hbm.size = 0GB
    ock.mmc.local_service.max.hbm.size = 0GB
    ock.mmc.local_service.storage.enabled = true
    ubsio.disk.path = <DEDICATED_NVME_DEVICE>
    ubsio.mem.size_in_gb = 5
    ubsio.standalone.device_count = 8
    ubsio.standalone.force_new_disk = true
    ock.mmc.log_level = error
    ```

    Each vLLM worker starts an embedded LocalService. `dram.size` is the DRAM
    contributed by each LocalService. With eight workers per node, `20GB`
    reserves about 160 GiB per node, or 320 GiB across the two servers.
    `max.dram.size` must be at least the largest `dram.size` contributed by any
    LocalService; it does not limit the total pool capacity. Adjust both values
    to the host memory available after Engram offloading and model loading.
    `world_size` is the maximum number of LocalServices in the pool, not the DP
    size. No standalone LocalService is needed for this configuration.

    The eight LocalServices reserve another 40 GiB per node for disk I/O.
    To use only HBM and DRAM,
    set `ock.mmc.local_service.storage.enabled = false` and comment out all
    `ubsio.*` entries on both nodes.

    On each host, run `lsblk -o NAME,PATH,TYPE,SIZE,FSTYPE,MOUNTPOINTS` to find an
    unassigned NVMe disk with no partitions or mount points. Run
    `sudo wipefs --no-act '<DEDICATED_NVME_DEVICE>'` with the candidate disk's
    path to check for existing signatures. If the check succeeds and lists no
    signatures, set `ubsio.disk.path` to the disk's absolute device path.

    For a new pool, start one MetaService before starting vLLM:

    ```shell
    export MMC_META_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/meta.conf"
    python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'
    ```

    Keep MetaService running in its terminal. After MetaService is ready,
    Prefill and Decode can start concurrently in separate terminals.

    ##### 5.3.2.2 Start the Decode Node with Pooling

    On Decode, save the following as `~/dsv41-memcache/run_dp_template.sh`,
    beside `launch_online_dp.py`. Set `LOCAL_IP`, `NIC_NAME`, and `MODEL_PATH`
    for this node. Set `MEMCACHE_CONFIG_DIR` to the directory containing
    this node's `mmc-local.conf`.

    ```shell
    #!/usr/bin/env bash

    NIC_NAME="<NETWORK_INTERFACE>"
    LOCAL_IP="<DECODE_NODE_IP>"
    # Replace <YOUR_MODEL_PATH> with the checkpoint path recorded in Section 3.1.
    MODEL_PATH="<YOUR_MODEL_PATH>"
    MEMCACHE_CONFIG_DIR="<MEMCACHE_CONFIG_DIR>"

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_HOST_IP="$LOCAL_IP"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=1
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_RT_VISIBLE_DEVICES=$1
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

    # Parameters required by the Memcache KV Cache Pool.
    export MMC_LOCAL_CONFIG_PATH="$MEMCACHE_CONFIG_DIR/mmc-local.conf"

    vllm serve "$MODEL_PATH" \
        --host "$LOCAL_IP" \
        --port $2 \
        --served-model-name dsv41 \
        --data-parallel-size $3 \
        --data-parallel-size-local 1 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --pipeline-parallel-size $9 \
        --enable-expert-parallel \
        --max-model-len 1048576 \
        --max-num-batched-tokens 1024 \
        --max-num-seqs 86 \
        --gpu-memory-utilization 0.92 \
        --block-size 128 \
        --attention-backend FLASHMLA_MEGA_ATTN_DSV41 \
        --linear-backend deep_gemm \
        --sparse-indexer-topk-backend deep_select \
        --kernel-config '{"moe_backend":"deep_gemm_mega_moe_opt","enable_jit_warmup":false}' \
        --quantization deepseek_v4_fp8 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --tokenizer-mode deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --trust-remote-code \
        --renderer-num-workers 4 \
        --no-enable-prefix-caching \
        --no-swa-bounded-replay \
        --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","max_decode_cudagraph_capture_requests":86}' \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
        --additional-config '{
            "multistream_engram_overlap": false,
            "combine_quant_mode": 4,
            "scheduler_config": {
                "recompute_scheduler_enable": true
            }
        }' \
        --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_role": "kv_consumer",
                        "kv_port": 27010
                    },
                    {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {
                            "backend": "memcache",
                            "lookup_rpc_port": "0",
                            "use_layerwise": false
                        }
                    }
                ]
            }
        }'
    ```

    After MetaService is ready, start the eight Decode engines with the
    launcher options from [Start the 950DT DeepInfer Decode Node](#start-the-950dt-deepinfer-decode-node).
    Run from `~/dsv41-memcache` instead of `~/dsv41-pd` so that the default
    template is this node's pooled role script.

    ##### 5.3.2.3 Start the Prefill Node with Pooling

    On Prefill, save the following as `~/dsv41-memcache/run_dp_template.sh`,
    beside its own `launch_online_dp.py`. Set this node's network, model, and
    Memcache paths as described for Decode above. Both nodes must use the same
    MetaService endpoint in `mmc-local.conf`.

    ```shell
    #!/usr/bin/env bash

    NIC_NAME="<NETWORK_INTERFACE>"
    LOCAL_IP="<PREFILL_NODE_IP>"
    # Replace <YOUR_MODEL_PATH> with the checkpoint path recorded in Section 3.1.
    MODEL_PATH="<YOUR_MODEL_PATH>"
    MEMCACHE_CONFIG_DIR="<MEMCACHE_CONFIG_DIR>"

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_HOST_IP="$LOCAL_IP"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=1
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_RT_VISIBLE_DEVICES=$1
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

    # Parameters required by the Memcache KV Cache Pool.
    export MMC_LOCAL_CONFIG_PATH="$MEMCACHE_CONFIG_DIR/mmc-local.conf"

    vllm serve "$MODEL_PATH" \
        --host "$LOCAL_IP" \
        --port $2 \
        --served-model-name dsv41 \
        --data-parallel-size $3 \
        --data-parallel-size-local 1 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --pipeline-parallel-size $9 \
        --enable-expert-parallel \
        --enable-eplb \
        --eplb-config '{
            "window_size": 100,
            "step_interval": 200,
            "policy": "stair",
            "num_redundant_experts": 16,
            "communicator": "torch_gloo"
        }' \
        --max-model-len 1048576 \
        --max-num-batched-tokens 8192 \
        --max-num-seqs 16 \
        --gpu-memory-utilization 0.90 \
        --block-size 128 \
        --attention-backend FLASHMLA_MEGA_ATTN_DSV41 \
        --linear-backend deep_gemm \
        --sparse-indexer-topk-backend deep_select \
        --kernel-config '{"moe_backend":"deep_gemm_mega_moe"}' \
        --quantization deepseek_v4_fp8 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --tokenizer-mode deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --trust-remote-code \
        --renderer-num-workers 4 \
        --enable-prefix-caching \
        --swa-bounded-replay \
        --enforce-eager \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
        --additional-config '{
            "multistream_engram_overlap": false
        }' \
        --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_role": "kv_producer",
                        "kv_port": 26010
                    },
                    {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": "kv_producer",
                        "kv_connector_extra_config": {
                            "backend": "memcache",
                            "lookup_rpc_port": "0",
                            "use_layerwise": true
                        }
                    }
                ]
            }
        }'
    ```

    After MetaService is ready, start the eight Prefill engines with the
    launcher options from [Start the 950DT DeepInfer Prefill Node](#start-the-950dt-deepinfer-prefill-node).
    Run from `~/dsv41-memcache` instead of `~/dsv41-pd` so that the default
    template is this node's pooled role script.

    ##### 5.3.2.4 Start the Proxy and Verify Pooling {: #deepinfer-pool-check }

    Each Prefill and Decode engine reports `Application startup complete.` in
    its terminal when startup is complete. Once all engines are ready, start
    the proxy inside the 950DT container in a separate terminal on a node that
    can reach both servers. This proxy serves `MooncakeConnectorV2` in
    non-layerwise pull mode. The command starts four proxy workers on port
    `1999` and registers all eight API endpoints for each role.

    ```shell
    P_IP="<PREFILL_IP>"
    D_IP="<DECODE_IP>"

    python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
        --host 0.0.0.0 \
        --port 1999 \
        --workers 4 \
        --prefiller-hosts "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" \
        --prefiller-ports 7100 7101 7102 7103 7104 7105 7106 7107 \
        --decoder-hosts "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
        --decoder-ports 7100 7101 7102 7103 7104 7105 7106 7107
    ```

    Alternatively, run MindIE-Motor Coordinator on the Prefill node after
    all Prefill and Decode endpoints pass their `/health` checks.

    ```shell
    P_IP="<PREFILL_IP>"
    D_IP="<DECODE_IP>"
    unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY ALL_PROXY all_proxy

    python3 -u -m coord \
        --host "$P_IP" \
        --port 1999 \
        --dispatch-mode cpcd \
        --prefill "${P_IP}:7100,7101,7102,7103,7104,7105,7106,7107" \
        --decode "${D_IP}:7100,7101,7102,7103,7104,7105,7106,7107"
    ```

    With Coordinator, check `/v1/models` on port `1999` and skip the example proxy's `/healthcheck` request below.

    Check `GET /health` on every backend API endpoint (`7100-7107` on each
    node) before sending requests through the proxy. The proxy's
    `/healthcheck` reports configured instance counts, not backend readiness.
    Verify the proxy and model entry with:

    ```shell
    export SERVICE_URL="http://<PROXY_IP>:1999"

    curl -sS -o /dev/null -w 'HTTP %{http_code}\n' "$SERVICE_URL/healthcheck"
    curl -sS "$SERVICE_URL/v1/models"
    ```

    The health request should return `HTTP 200`, and the model list should
    contain `dsv41`. Reuse `SERVICE_URL` for the text request in
    [Section 6.1](#61-text-request). Check the P/D logs for successful KV transfer.

    Send a long prompt to populate the pool, then reuse its prefix with a
    different suffix. Local prefix caching is enabled on Prefill, so an
    HBM cache hit alone does not demonstrate Memcache reuse. For an external-pool
    validation run, start all Prefill ranks with `--no-enable-prefix-caching`,
    populate the pool, and then repeat the prefix. Restore
    `--enable-prefix-caching` for the serving configuration after validation.

    Check Prefill external prefix-cache hits and MetaService DRAM get hits:

    ```shell
    P_IP="<PREFILL_IP>"
    META_IP="<META_SERVICE_IP>"

    for port in {7100..7107}; do
        curl --noproxy '*' -fsS "http://$P_IP:$port/metrics" | \
            grep -E 'external_prefix_cache_(hits|queries)_total'
    done
    curl --noproxy '*' -fsS "http://$META_IP:18000/metrics" | \
        grep -E 'memcache_get_hits_dram_total'
    ```

    Check all Prefill ranks because the proxy may
    route requests to different ranks. Confirm that external hit tokens and
    Memcache DRAM get hits increase, and that Prefill logs show a successful
    external load. Decode external hits also include P-to-D transfer, so they
    do not identify a DRAM pool hit by themselves.

=== "A3 series"

    #### 5.3.3 Memcache KV Cache Pool

    This configuration extends the A3 1P1D deployment in [Section 5.2](#52-1p1d-pd-disaggregated-deployment) with a
    Memcache KV Cache Pool. `MooncakeConnectorV2` continues to transfer KV
    cache from Prefill to Decode, while `AscendStoreConnector` stores reusable KV
    cache in Memcache. Both connectors are configured as children of
    `MultiConnector`.

    Use the same W4A8 checkpoint as [Section 5.2](#52-1p1d-pd-disaggregated-deployment). This recipe uses
    Prefill DP4/PCP4/TP1 with EPLB, Decode DP16/TP1 with a 432-token budget and
    72 sequences, and `weight_nz_mode: 2` on both roles. Both containers must
    include `fastokens>=0.3.6`.
    The `AscendStoreConnector` child handles pool access. Check connector port allocations
    as described in the [KV transfer configuration guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#kv-transfer-config-common-parameters).

    Before starting vLLM, follow the
    [Memcache backend guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend)
    to install `memfabric-hybrid` and `memcache-hybrid`, configure
    `meta.conf`, `mmc-local.conf`, and `mmc-local-standalone.conf`, and start the
    Memcache MetaService. The
    Prefill and Decode nodes must use the same MetaService endpoint. Keep the
    `/etc/hccn.conf` container mount from [Section 4.1](#41-docker-image-installation).

    This example uses separated Memcache deployment so that the pool reserves host
    memory before vLLM loads the model. Prepare one MetaService configuration and
    two LocalService configurations as described below.

    ##### 5.3.3.1 Prepare the Memcache Services

    Create `meta.conf` on the node that runs MetaService:

    ```ini
    ock.mmc.log_level = error
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
    ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:6000
    ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:7000
    ```

    Create `mmc-local.conf` on both Prefill and Decode nodes for the LocalService
    embedded in vLLM:

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:6000
    ock.mmc.log_level = error
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_sdma
    ock.mmc.local_service.dram.size = 0GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ock.mmc.local_service.storage.enabled = false
    ```

    Create `mmc-local-standalone.conf` on both nodes for the standalone Memcache
    process. It uses the same endpoints, world size, and protocol, but contributes
    the host DRAM used by the pool:

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:6000
    ock.mmc.log_level = error
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_sdma
    ock.mmc.local_service.dram.size = 80GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ock.mmc.local_service.storage.enabled = false
    ```

    For optional **SSD caching**, update or add the following settings
    in `mmc-local-standalone.conf`:

    ```ini
    ock.mmc.local_service.storage.enabled = true
    ubsio.disk.path = <SSD_DEVICE_PATH>
    ubsio.mem.size_in_gb = 50
    ubsio.standalone.device_count = 1
    ubsio.standalone.force_new_disk = true
    ```

    Replace `<SSD_DEVICE_PATH>` with the path to the dedicated block device for
    SSD caching.

    `world_size` is the maximum number of LocalServices that can join the pool, not
    the DP size. Changing it after LocalServices connect requires restarting
    MetaService. `device_sdma` is recommended for A3 HCCS and requires LingQu
    Computing Network 1.5 or later. The `80GB` standalone DRAM value is an example.
    Set it according to the host memory available after reserving capacity for the
    operating system and vLLM. `max.dram.size` must be at least the largest
    `dram.size` contributed by any LocalService.

    Start MetaService with `meta.conf`:

    ```shell
    export MMC_META_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/meta.conf"
    python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'
    ```

    Save the following script as `memcache_standalone.py` on both Prefill and
    Decode nodes:

    ```python
    import time

    from memcache_hybrid import DistributedObjectStore


    store = DistributedObjectStore()
    result = store.init(0)
    if result != 0:
        raise RuntimeError(f"Failed to initialize Memcache: {result}")
    print("Successfully initialized Memcache")

    while True:
        time.sleep(1)
    ```

    After MetaService is ready, start the standalone Memcache process on both
    Prefill and Decode nodes and wait for successful initialization:

    ```shell
    export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-local-standalone.conf"
    python3 memcache_standalone.py
    ```

    For additional parameters and capacity constraints, refer to
    [Memcache and vLLM separated deployment](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#Memcache-and-vLLM-Separated-Deployment).

    Reuse `launch_online_dp.py` from [Section 5.2.1.1](#5211-prepare-the-dp-launcher).
    In each role script below, set `MEMCACHE_INSTALL_PATH` to the `Location`
    reported by `pip show memcache_hybrid`, and `MEMCACHE_CONFIG_DIR` to the
    absolute directory containing the configuration files above.

    <a id="deepseek-v41-a3-memcache-prefill"></a>

    ##### 5.3.3.2 Start the Prefill Node with Pooling

    On the Prefill node, save the following script as `run_dp_template.sh`.
    Set `LOCAL_IP`, `NIC_NAME`, `MODEL_PATH`, `MEMCACHE_INSTALL_PATH`, and
    `MEMCACHE_CONFIG_DIR` for the local environment.

    The `--eplb-config` settings below use `window_size: 100` and
    `step_interval: 200` for short benchmark runs. These smaller values provide
    faster load feedback and more frequent expert rearrangements. For production
    deployments, use `window_size: 1000` and `step_interval: 3000` for more stable
    behavior, as recommended in the [EPLB guide](../../user_guide/feature_guide/expert_parallelism_load_balancer.md).

    ```shell
    #!/usr/bin/env bash

    unset https_proxy
    unset http_proxy

    NIC_NAME="<NETWORK_INTERFACE>"
    LOCAL_IP="<PREFILL_NODE_IP>"
    MODEL_PATH="<YOUR_MODEL_PATH>"
    MEMCACHE_INSTALL_PATH="<MEMCACHE_INSTALL_PATH>"
    MEMCACHE_CONFIG_DIR="<MEMCACHE_CONFIG_DIR>"

    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_ENGINE_READY_TIMEOUT_S=36000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=1024
    export HCCL_OP_EXPANSION_MODE="AIV"
    export ASCEND_RT_VISIBLE_DEVICES=$1

    # Parameters required by the Memcache KV Cache Pool.
    export PYTHONHASHSEED=0
    export MMC_LOCAL_CONFIG_PATH="$MEMCACHE_CONFIG_DIR/mmc-local.conf"
    export LD_LIBRARY_PATH="$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}:/usr/local/lib/"

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port $2 \
        --data-parallel-size $3 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --enable-expert-parallel \
        --enable-eplb \
        --eplb-config '{
            "window_size": 100,
            "step_interval": 200,
            "num_redundant_experts": 16
        }' \
        --seed 1024 \
        --served-model-name dsv41 \
        --max-model-len 1048576 \
        --max-num-batched-tokens 8192 \
        --max-num-seqs 16 \
        --speculative-config '{
            "num_speculative_tokens": 5,
            "method": "dspark"
        }' \
        --trust-remote-code \
        --block-size 128 \
        --tokenizer-mode deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --safetensors-load-strategy lazy \
        --gpu-memory-utilization 0.9 \
        --quantization ascend \
        --enforce-eager \
        --swa-bounded-replay \
        --enable-prefix-caching \
        --engram-config '{
            "cpu_offload": true,
            "dp_shared_memory": true
        }' \
        --additional-config '{
            "enable_cpu_binding": true,
            "weight_nz_mode": 2,
            "enable_fused_mc2": 3,
            "enable_flashcomm1": false,
            "multistream_overlap_shared_expert": false,
            "enable_shared_expert_dp": true
        }' \
        --kv-transfer-config '{
            "kv_connector":"MultiConnector",
            "kv_role":"kv_producer",
            "kv_port":"30000",
            "engine_id":"0",
            "kv_connector_extra_config":{
                "connectors":[
                    {
                        "kv_connector":"MooncakeConnectorV2",
                        "kv_role":"kv_producer",
                        "kv_port":"30000"
                    },
                    {
                        "kv_connector":"AscendStoreConnector",
                        "kv_role":"kv_producer",
                        "kv_connector_extra_config":{
                            "backend":"memcache",
                            "lookup_rpc_port":"0",
                            "use_layerwise":true
                        }
                    }
                ]
            }
        }'
    ```

    Use the PCP-aware launcher from [Section 5.2.1.1](#5211-prepare-the-dp-launcher).
    Start four DP4/PCP4/TP1 Prefill engines. `--dp-address` uses the Prefill node IP.

    ```shell
    PREFILL_NODE_IP="<PREFILL_NODE_IP>"

    python launch_online_dp.py \
        --dp-size 4 \
        --tp-size 1 \
        --pcp-size 4 \
        --dp-size-local 4 \
        --dp-rank-start 0 \
        --dp-address "$PREFILL_NODE_IP" \
        --dp-rpc-port 12321 \
        --vllm-start-port 7100
    ```

    ##### 5.3.3.3 Start the Decode Node with Pooling

    On the Decode node, save the following script as `run_dp_template.sh`.
    Set `LOCAL_IP`, `NIC_NAME`, `MODEL_PATH`, `MEMCACHE_INSTALL_PATH`, and
    `MEMCACHE_CONFIG_DIR` for the local environment.

    ```shell
    #!/usr/bin/env bash

    unset https_proxy
    unset http_proxy

    NIC_NAME="<NETWORK_INTERFACE>"
    LOCAL_IP="<DECODE_NODE_IP>"
    MODEL_PATH="<YOUR_MODEL_PATH>"
    MEMCACHE_INSTALL_PATH="<MEMCACHE_INSTALL_PATH>"
    MEMCACHE_CONFIG_DIR="<MEMCACHE_CONFIG_DIR>"

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_ENGINE_READY_TIMEOUT_S=36000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_BUFFSIZE=4096
    export ASCEND_RT_VISIBLE_DEVICES=$1

    # Parameters required by the Memcache KV Cache Pool.
    export PYTHONHASHSEED=0
    export MMC_LOCAL_CONFIG_PATH="$MEMCACHE_CONFIG_DIR/mmc-local.conf"
    export LD_LIBRARY_PATH="$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}:/usr/local/lib/"

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port $2 \
        --data-parallel-size $3 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --enable-expert-parallel \
        --seed 1024 \
        --served-model-name dsv41 \
        --max-model-len 1048576 \
        --max-num-batched-tokens 432 \
        --max-num-seqs 72 \
        --async-scheduling \
        --block-size 128 \
        --no-enable-prefix-caching \
        --no-swa-bounded-replay \
        --trust-remote-code \
        --tokenizer-mode deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --safetensors-load-strategy lazy \
        --gpu-memory-utilization 0.95 \
        --quantization ascend \
        --speculative-config '{
            "num_speculative_tokens": 5,
            "method": "dspark"
        }' \
        --compilation-config '{
            "cudagraph_mode": "FULL_DECODE_ONLY"
        }' \
        --kv-transfer-config '{
            "kv_connector":"MultiConnector",
            "kv_role":"kv_consumer",
            "kv_port":"30100",
            "engine_id":"1",
            "kv_connector_extra_config":{
                "connectors":[
                    {
                        "kv_connector":"MooncakeConnectorV2",
                        "kv_role":"kv_consumer",
                        "kv_port":"30100"
                    },
                    {
                        "kv_connector":"AscendStoreConnector",
                        "kv_role":"kv_consumer",
                        "kv_connector_extra_config":{
                            "backend":"memcache",
                            "lookup_rpc_port":"0",
                            "use_layerwise":false
                        }
                    }
                ]
            }
        }' \
        --engram-config '{
            "cpu_offload": true,
            "dp_shared_memory": true
        }' \
        --additional-config '{
            "ascend_compilation_config": {
                "enable_npugraph_ex": true,
                "enable_static_kernel": false
            },
            "enable_cpu_binding": true,
            "weight_nz_mode": 2,
            "recompute_scheduler_enable": true,
            "enable_fused_mc2": 3
        }'
    ```

    Start the sixteen DP16/TP1 Decode engines with the launcher command from
    [Section 5.2.1.3](#5213-start-the-decode-node).

    <a id="deepseek-v41-a3-memcache-proxy"></a>

    ##### 5.3.3.4 Startup and Verification

    Start the components in this order: Memcache MetaService, standalone Memcache
    on both Prefill and Decode nodes, Prefill engines, Decode engines, and then the
    PD proxy.

    Wait until both standalone Memcache processes report successful initialization
    before starting the engines.

    After all Prefill and Decode engines are ready, run the following command
    in a separate Bash terminal on the Prefill node. Set `P_IP` and `D_IP` to
    the actual node IP addresses. This deployment uses the non-layerwise proxy
    with four Prefill endpoints and sixteen Decode endpoints:

    ```shell
    P_IP="<PREFILL_IP>"
    D_IP="<DECODE_IP>"

    python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
        --host "$P_IP" \
        --port 1999 \
        --workers 4 \
        --prefiller-hosts "$P_IP" "$P_IP" "$P_IP" "$P_IP" \
        --prefiller-ports {7100..7103} \
        --decoder-hosts "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
                        "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
                        "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
                        "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
        --decoder-ports {7100..7115}
    ```

    Alternatively, use the MindIE-Motor Coordinator as the inference proxy for PD disaggregation.

    ```shell
    P_IP="<PREFILL_IP>"
    D_IP="<DECODE_IP>"
    unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY ALL_PROXY all_proxy

    python3 -m coord \
        --host "$P_IP" \
        --port 1999 \
        --prefill "${P_IP}:7100,7101,7102,7103" \
        --decode "${D_IP}:7100,7101,7102,7103,7104,7105,7106,7107,7108,7109,7110,7111,7112,7113,7114,7115"
    ```

    `--workers 4` starts four proxy worker processes with shared scheduling
    state. This does not change the number of Prefill or Decode engines.
    For more details, see
    [Prefill-Decode Disaggregation (DeepSeek)](../features/pd_disaggregation_mooncake_multi_node.md).

    Send a long prompt to populate the pool, then reuse its prefix with a
    different suffix. Check all Prefill ranks for increased
    `external_prefix_cache_hits_total` and successful Memcache get/load activity.
    Confirm that Decode logs still show normal Prefill-to-Decode KV transfer.

    Key pooling parameters:

    - `MultiConnector` combines live P-to-D transfer through
      `MooncakeConnectorV2` with persistent prefix reuse through
      `AscendStoreConnector`.
    - `backend: "memcache"` selects Memcache as the KV Cache Pool backend.

    For Memcache configuration, capacity tuning, and troubleshooting, refer to the
    [Memcache backend guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend).

=== "A2 series"

    #### 5.3.4 Memcache KV Cache Pool

    This configuration extends the A2 1P1D deployment in
    [Section 5.2](#52-1p1d-pd-disaggregated-deployment) with a Memcache KV
    Cache Pool. `MultiConnector` combines `MooncakeConnectorV2` with
    `pull_transfer_mode: batch` for P-to-D transfer and
    `AscendStoreConnector` for Memcache access. Both roles use the
    non-layerwise pool path.

    This recipe uses Prefill DP2/PCP4/TP1, Decode DP8/TP1, and
    the same W4A8 checkpoint and scheduling parameters as the A2 1P1D
    deployment.

    ##### 5.3.4.1 Prepare Memcache

    On both nodes, create a working directory for the pooled deployment:

    ```shell
    mkdir -p ~/dsv41-memcache
    cd ~/dsv41-memcache
    ```

    Reuse `launch_online_dp.py` from
    [Section 5.2.2.1](#5221-prepare-the-dp-launcher). Save it beside the
    corresponding pooled `run_dp_template.sh` below. Set
    `MEMCACHE_INSTALL_PATH` to the `Location` reported by
    `pip show memcache_hybrid`, and `MEMCACHE_CONFIG_DIR` to the absolute
    directory containing `mmc-local.conf`.

    Install `memfabric-hybrid` and `memcache-hybrid` on both nodes using the
    [Memcache backend guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend).
    A2 uses `device_rdma`. If `libbio_sdk.so` cannot load
    `libboundscheck.so`, add the `memfabric_hybrid/lib` directory from
    `pip show memfabric_hybrid` to `LD_LIBRARY_PATH` for both roles.

    Create `meta.conf` on the MetaService node:

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
    ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:6000
    ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:8000
    ock.mmc.log_level = info
    ock.mmc.evict_threshold_high = 70
    ock.mmc.evict_threshold_low = 60
    ```

    Create `mmc-local.conf` on both Prefill and Decode nodes, using the same
    MetaService IP. This configuration uses 200 GB of L2 DRAM per node and a
    200 GB dedicated SSD device for the L3 tier.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:6000
    ock.mmc.log_level = info
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_rdma
    ock.mmc.local_service.dram.size = 25GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ock.mmc.local_service.storage.enabled = true
    ubsio.disk.path = <DEDICATED_SSD_DEVICE>
    ubsio.mem.size_in_gb = 10
    ubsio.standalone.device_count = 8
    ubsio.standalone.force_new_disk = true
    ```

    Each vLLM worker starts an embedded LocalService. `dram.size` is the
    DRAM contributed by each LocalService. With eight workers per node,
    `25GB` per worker contributes 200 GB per node. `10` GiB of UBS IO per
    worker reserves another 80 GiB per node; reserve host memory for Engram,
    model loading, and the operating system on top of that. `max.dram.size`
    must be at least the largest `dram.size` contributed by any LocalService;
    it does not limit total pool capacity. `world_size` is the maximum number
    of LocalServices in the pool, not the DP size; changing it after
    LocalServices connect requires restarting MetaService. No standalone
    LocalService is needed for this configuration.

    For a DRAM-only pool, set `storage.enabled = false` and remove the
    `ubsio.*` entries. For the three-tier configuration, use a 200 GB
    dedicated device per node.

    On each host, run `lsblk -o NAME,PATH,TYPE,SIZE,FSTYPE,MOUNTPOINTS` to
    find an unassigned SSD device with no partitions or mount points. Run
    `sudo wipefs --no-act '<DEDICATED_SSD_DEVICE>'` with the candidate
    device's path to check for existing signatures. `force_new_disk: true`
    clears the device whenever the service starts. The container must be
    able to see the device; pass it at container creation, for example
    `--device <DEDICATED_SSD_DEVICE>`.

    Start one MetaService before starting vLLM:

    ```shell
    export MMC_META_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/meta.conf"
    python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'
    ```

    Keep MetaService running in its terminal. Wait until ports `5000`,
    `6000`, and `8000` are listening before starting the engines.

    ##### 5.3.4.2 Start the Prefill Node with Pooling

    On the Prefill node, save the following as
    `~/dsv41-memcache/run_dp_template.sh`, beside `launch_online_dp.py`.
    Set `LOCAL_IP`, `NIC_NAME`, `MODEL_PATH`, `MEMCACHE_INSTALL_PATH`, and
    `MEMCACHE_CONFIG_DIR` for the local environment.

    ```shell
    #!/usr/bin/env bash
    set -euo pipefail
    unset https_proxy
    unset http_proxy

    NIC_NAME="<NETWORK_INTERFACE>"
    LOCAL_IP="<PREFILL_NODE_IP>"
    MODEL_PATH="<YOUR_MODEL_PATH>"
    MEMCACHE_INSTALL_PATH="<MEMCACHE_INSTALL_PATH>"
    MEMCACHE_CONFIG_DIR="<MEMCACHE_CONFIG_DIR>"

    export no_proxy="127.0.0.1,localhost,<PREFILL_NODE_IP>,<DECODE_NODE_IP>"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=36000
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_INTRA_ROCE_ENABLE=1
    export HCCL_OP_EXPANSION_MODE="AIV"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_RT_VISIBLE_DEVICES=$1

    # Parameters required by the Memcache KV Cache Pool.
    export PYTHONHASHSEED=0
    export MMC_LOCAL_CONFIG_PATH="$MEMCACHE_CONFIG_DIR/mmc-local.conf"
    export LD_LIBRARY_PATH="$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}:/usr/local/lib/"

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port $2 \
        --data-parallel-size $3 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --pipeline-parallel-size ${9:-1} \
        --enable-expert-parallel \
        --seed 1024 \
        --served-model-name dsv41 \
        --max-model-len 1048576 \
        --max-num-batched-tokens 4096 \
        --max-num-seqs 16 \
        --speculative-config '{"num_speculative_tokens":5,"method":"dspark"}' \
        --trust-remote-code \
        --block-size 128 \
        --tokenizer-mode deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --safetensors-load-strategy lazy \
        --gpu-memory-utilization 0.97 \
        --kv-cache-memory-bytes 4900000000 \
        --quantization ascend \
        --enforce-eager \
        --swa-bounded-replay \
        --enable-prefix-caching \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --additional-config '{
            "enable_cpu_binding":true,
            "enable_flashcomm1":false,
            "enable_shared_expert_dp":true
        }' \
        --kv-transfer-config '{
            "kv_connector":"MultiConnector",
            "kv_role":"kv_producer",
            "kv_connector_extra_config":{
                "connectors":[
                    {
                        "kv_connector":"MooncakeConnectorV2",
                        "kv_role":"kv_producer",
                        "kv_port":"30000",
                        "kv_connector_extra_config":{"pull_transfer_mode":"batch"}
                    },
                    {
                        "kv_connector":"AscendStoreConnector",
                        "kv_role":"kv_producer",
                        "kv_connector_extra_config":{
                            "backend":"memcache",
                            "lookup_rpc_port":"0",
                            "use_layerwise":false
                        }
                    }
                ]
            }
        }'
    ```

    Start the two DP2/PCP4/TP1 Prefill engines with the launcher command
    from [Section 5.2.2.2](#5222-start-the-prefill-node).

    ##### 5.3.4.3 Start the Decode Node with Pooling

    On the Decode node, save the following as
    `~/dsv41-memcache/run_dp_template.sh`, beside its own
    `launch_online_dp.py`. Set `LOCAL_IP`, `NIC_NAME`, `MODEL_PATH`,
    `MEMCACHE_INSTALL_PATH`, and `MEMCACHE_CONFIG_DIR` for this node.

    ```shell
    #!/usr/bin/env bash
    set -euo pipefail
    unset https_proxy
    unset http_proxy

    NIC_NAME="<NETWORK_INTERFACE>"
    LOCAL_IP="<DECODE_NODE_IP>"
    MODEL_PATH="<YOUR_MODEL_PATH>"
    MEMCACHE_INSTALL_PATH="<MEMCACHE_INSTALL_PATH>"
    MEMCACHE_CONFIG_DIR="<MEMCACHE_CONFIG_DIR>"

    export no_proxy="127.0.0.1,localhost,<PREFILL_NODE_IP>,<DECODE_NODE_IP>"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=36000
    export HCCL_BUFFSIZE=1800
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_INTRA_ROCE_ENABLE=1
    export HCCL_OP_EXPANSION_MODE="AIV"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_RT_VISIBLE_DEVICES=$1

    # Parameters required by the Memcache KV Cache Pool.
    export PYTHONHASHSEED=0
    export MMC_LOCAL_CONFIG_PATH="$MEMCACHE_CONFIG_DIR/mmc-local.conf"
    export LD_LIBRARY_PATH="$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}:/usr/local/lib/"

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port $2 \
        --data-parallel-size $3 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --pipeline-parallel-size ${9:-1} \
        --enable-expert-parallel \
        --seed 1024 \
        --served-model-name dsv41 \
        --max-model-len 1048576 \
        --max-num-batched-tokens 512 \
        --max-num-seqs 72 \
        --block-size 128 \
        --no-enable-prefix-caching \
        --no-swa-bounded-replay \
        --trust-remote-code \
        --tokenizer-mode deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --safetensors-load-strategy lazy \
        --gpu-memory-utilization 0.97 \
        --kv-cache-memory-bytes 4600000000 \
        --quantization ascend \
        --speculative-config '{"num_speculative_tokens":5,"method":"dspark","enforce_eager":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --kv-transfer-config '{
            "kv_connector":"MultiConnector",
            "kv_role":"kv_consumer",
            "kv_connector_extra_config":{
                "connectors":[
                    {
                        "kv_connector":"MooncakeConnectorV2",
                        "kv_role":"kv_consumer",
                        "kv_port":"30100",
                        "kv_connector_extra_config":{"pull_transfer_mode":"batch"}
                    },
                    {
                        "kv_connector":"AscendStoreConnector",
                        "kv_role":"kv_consumer",
                        "kv_connector_extra_config":{
                            "backend":"memcache",
                            "lookup_rpc_port":"1",
                            "save_decode_cache":true,
                            "use_layerwise":false
                        }
                    }
                ]
            }
        }' \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --additional-config '{
            "ascend_compilation_config":{
                "enable_npugraph_ex":true,
                "enable_static_kernel":false
            },
            "enable_cpu_binding":true,
            "enable_flashcomm1":false,
            "multistream_overlap_shared_expert":true,
            "recompute_scheduler_enable":true
        }'
    ```

    Start the eight DP8/TP1 Decode engines with the launcher command from
    [Section 5.2.2.3](#5223-start-the-decode-node).

    > The Decode script below omits `--async-scheduling`: with the Memcache
    > `MultiConnector`, the A2 build can finish the KV transfer but stall
    > before decoding when async scheduling is enabled. The non-pooled A2
    > Decode recipe in [Section 5.2](#52-1p1d-pd-disaggregated-deployment)
    > keeps its setting.

    ##### 5.3.4.4 Startup and Verification

    Start the components in this order: MetaService, Prefill engines, Decode
    engines, and then the PD proxy. Decode must not start until MetaService
    is ready; starting it earlier can leave the Decode DP group stuck in
    `shm_broadcast` during initialization. After both roles are ready, start
    the proxy with the endpoint mapping from
    [Section 5.2.2.4](#5224-deploy-the-pd-proxy).

    Verify the service using [Section 5.5](#55-service-verification).
    Send a long prompt to populate the pool, then reuse its prefix with a
    different suffix. Local prefix caching is enabled on Prefill, so an HBM
    hit alone does not demonstrate Memcache reuse. For an external-pool
    validation run, start all Prefill ranks with
    `--no-enable-prefix-caching`, populate the pool, and then repeat the
    prefix. Restore `--enable-prefix-caching` for the serving configuration.

    Check Prefill external prefix-cache hits and MetaService DRAM get hits:

    ```shell
    P_IP="<PREFILL_NODE_IP>"
    META_IP="<META_SERVICE_IP>"

    for port in 7100 7101; do
        curl --noproxy '*' -fsS "http://$P_IP:$port/metrics" | \
            grep -E 'external_prefix_cache_(hits|queries)_total'
    done
    curl --noproxy '*' -fsS "http://$META_IP:8000/metrics" | \
        grep -E 'memcache_get_hits_dram_total|get_hits_ssd_total|rewarm_total'
    ```

    Confirm that external hit tokens and Memcache DRAM get hits increase, and
    that Prefill logs show a successful external load. Decode external hits
    also include P-to-D transfer, so they do not identify a DRAM pool hit by
    themselves.

    Key pooling parameters:

    - `MultiConnector` combines live P-to-D transfer through
      `MooncakeConnectorV2` with persistent prefix reuse through
      `AscendStoreConnector`.
    - `backend: "memcache"` selects Memcache as the KV Cache Pool backend.
    - Prefill uses `lookup_rpc_port: "0"`; Decode uses `"1"` and sets
      `save_decode_cache: true` so decode-time KV increments are also stored.
    - Both roles set `PYTHONHASHSEED=0`. The pool key is derived from block
      hashes; if the two sides disagree, lookups never hit.
    - Keep `use_layerwise` at `false` on A2. The A2 recipe uses the
      non-layerwise pool path.
    - Eight workers per node each contribute 25 GB of DRAM, for 200 GB per
      node. `world_size` is the maximum number of LocalServices, not the DP
      size.

#### 5.3.5 Mooncake KV Cache Pool on 950DT {: #deepseek-v41-950dt-mooncake-pool }

Start with the [950DT DP8 Prefill and DP8 Decode](#950dt-dp8-prefill-and-dp8-decode)
templates and launcher. This two-node example uses the original MXFP checkpoint,
eight NPUs per node and block size 128. `MooncakeConnectorV2` transfers KV from
Prefill to Decode. A second connector, `AscendStoreConnector`, lets Prefill
save and load prefixes layer by layer in Mooncake Store. This layerwise
configuration is experimental on 950DT.

When creating the 950DT containers on both nodes, follow the
[Mooncake environment preparation](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#environment-preparation).
Expose `/dev/ummu` and `/dev/uburma` and mount the host's `/usr/bin/urma_admin`,
`/etc/hccn.conf`, `/lib/route.conf` and `/etc/hccl_rootinfo.json` at the same paths.

**Start one Mooncake master.** Install the Mooncake NPU client with the
layerwise session and range APIs on both nodes (see the
[Mooncake layerwise requirements](../../user_guide/feature_guide/mooncake_layerwise_adaptation_and_optimization.md#constraints-and-limitations)).
On a host reachable from both containers, run:

```shell
mooncake_master --rpc_port=50088 --metrics_port=19003 --default_kv_lease_ttl=300000
```

The last flag gives KV objects a five-minute read lease (300,000 ms) across
this master. Prefill opens the read session before it submits all the layer
reads. On a cold worker, first-use operator compilation can delay a later read
past a short lease. For example, a range read issued after 24 seconds returned
`LEASE_EXPIRED` (`-707`) with a 10-second lease and succeeded with the
five-minute lease. Choose a duration that covers the interval from session
start to the last read. A longer lease can also delay eviction under memory
pressure. Verify `default_kv_lease_ttl=300000` in the master startup log.

**Configure the clients.** Save the following as `~/dsv41-pd/mooncake.json`
in each container. Replace `<MASTER_IP>` with the master's reachable address.
Size `global_segment_size` for the available host memory on each contributing
rank. The example contributes 25 GB per contributing rank.

```json
{
    "metadata_server": "P2PHANDSHAKE",
    "protocol": "ascend",
    "device_name": "",
    "master_server_address": "<MASTER_IP>:50088",
    "global_segment_size": "25GB"
}
```

In **both** `run_dp_template.sh` files, add these lines before `vllm serve`:

```shell
export MOONCAKE_CONFIG_PATH="$HOME/dsv41-pd/mooncake.json"
export PYTHONHASHSEED=0
```

**Configure the two roles.** In each 950DT template, replace the existing
`--kv-transfer-config` value with the JSON for that role. For this pool
verification run, set `--no-enable-prefix-caching` on both roles so repeated
requests exercise the external pool. Keep `--swa-bounded-replay` on Prefill
and `--no-swa-bounded-replay` on Decode.

Prefill:

```json
{
    "kv_connector": "MultiConnector",
    "kv_role": "kv_producer",
    "kv_load_failure_policy": "fail",
    "kv_connector_extra_config": {
        "connectors": [
            {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer", "kv_port": 26010},
            {"kv_connector": "AscendStoreConnector", "kv_role": "kv_producer",
             "kv_connector_extra_config": {"backend": "mooncake", "lookup_rpc_port": "0", "use_layerwise": true}}
        ]
    }
}
```

Decode:

```json
{
    "kv_connector": "MultiConnector",
    "kv_role": "kv_consumer",
    "kv_load_failure_policy": "fail",
    "kv_connector_extra_config": {
        "connectors": [
            {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer", "kv_port": 27010},
            {"kv_connector": "AscendStoreConnector", "kv_role": "kv_consumer",
             "kv_connector_extra_config": {"backend": "mooncake", "lookup_rpc_port": "0", "use_layerwise": false}}
        ]
    }
}
```

**Verify a pool hit.** Launch Decode, Prefill and the proxy using the 950DT
commands in [Section 5.2](#52-1p1d-pd-disaggregated-deployment). After all
backend endpoints pass `/health`, run the check on an idle pool. Record the
master's counters, then send a request with a fresh prefix longer than one block.

```shell
export SERVICE_URL="http://<PROXY_IP>:1999"
MASTER_METRICS="http://<MASTER_IP>:19003/metrics"
pool_puts() {
    curl -fsS "$MASTER_METRICS" | grep -E '^master_batch_put_end_(items|failed_items)_total '
}
RUN_ID=$(date +%s%N)
send_request() {
    python3 - "$RUN_ID" "$1" <<'PY' | curl -fsS "$SERVICE_URL/v1/chat/completions" -H 'Content-Type: application/json' --data-binary @-
import json
import sys

prompt = sys.argv[1] + " The calibration log shows a stable reading." * 128 + " " + sys.argv[2]
print(json.dumps({"model": "dsv41", "messages": [{"role": "user", "content": prompt}], "max_tokens": 16}))
PY
}

pool_puts
send_request first
```

The first response can arrive while Prefill is still saving the prefix.
Run `pool_puts` again. Once `master_batch_put_end_items_total` has increased
and `master_batch_put_end_failed_items_total` is unchanged, Mooncake has
committed blocks. In the same shell, reuse the prefix with a different suffix.

```shell
send_request second
```

Both requests should complete. For the second request, check the Prefill
rank logs for positive `kvpool hit tokens` and `need to load` counts. Check
all eight ranks because the proxy can route the requests to different ones.
A positive hit confirms reuse from Mooncake Store. After verification, restore
`--enable-prefix-caching` in both role templates and restart the services
to enable local prefix reuse for serving.

### 5.4 Multi-Node Colocated Deployment

=== "A2 series"

    This two-node colocated configuration uses two Atlas 800 A2 servers with one
    local DP rank per server and a global DP2/TP8/EP16 topology. It uses the
    W4A8 checkpoint and model runner V2 with DSpark speculative decoding and
    `FULL_DECODE_ONLY` ACL Graph. This configuration has been validated for
    startup, text and image smoke requests, and 16k-input serving; long-context
    and high-concurrency performance has not been qualified.

    Run this script on both A2 servers. Set `NODE_RANK` to `0` or
    `1` on the corresponding node. Set `NODE0_IP` to the IP address of Node 0 and
    set `LOCAL_IP`, `NIC_NAME`, and `MODEL_PATH` for each node.

    ```bash
    #!/usr/bin/env bash
    set -euo pipefail
    NODE_RANK=0

    NODE0_IP="<NODE0_IP>"
    LOCAL_IP="<LOCAL_IP>"
    NIC_NAME="<NETWORK_INTERFACE>"
    MODEL_PATH="<YOUR_MODEL_PATH>"

    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_INTRA_ROCE_ENABLE=1
    export VLLM_ENGINE_READY_TIMEOUT_S=36000
    export VLLM_USE_V2_MODEL_RUNNER=1
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

    HEADLESS_ARGS=()
    if [[ "$NODE_RANK" != "0" ]]; then
      HEADLESS_ARGS+=(--headless --data-parallel-start-rank "$NODE_RANK")
    fi

    vllm serve "$MODEL_PATH" \
      --host 0.0.0.0 \
      --port 8000 \
      "${HEADLESS_ARGS[@]}" \
      --data-parallel-address "$NODE0_IP" \
      --data-parallel-rpc-port 13399 \
      --data-parallel-size 2 \
      --data-parallel-size-local 1 \
      --tensor-parallel-size 8 \
      --enable-expert-parallel \
      --seed 1024 \
      --served-model-name dsv41 \
      --max-model-len 1048576 \
      --max-num-batched-tokens 8192 \
      --max-num-seqs 32 \
      --async-scheduling \
      --block-size 128 \
      --enable-prefix-caching \
      --trust-remote-code \
      --tokenizer-mode deepseek_v41 \
      --reasoning-parser deepseek_v41 \
      --tool-call-parser deepseek_v41 \
      --enable-auto-tool-choice \
      --safetensors-load-strategy lazy \
      --gpu-memory-utilization 0.9 \
      --quantization ascend \
      --speculative-config '{"num_speculative_tokens":5,"method":"dspark","enforce_eager":true}' \
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
      --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
      --additional-config '{
          "ascend_compilation_config":{
              "enable_npugraph_ex":true,
              "enable_static_kernel":false
          },
          "enable_cpu_binding":true,
          "enable_flashcomm1":true,
          "enable_shared_expert_dp":true
      }'
    ```

    Omit `--data-parallel-start-rank` on Node 0. Start Node 0 first, then start Node 1. Only Node 0 exposes the API endpoint. Each server contributes one TP8 rank to the global DP2 topology.

### 5.5 Service Verification {: #55-service-verification }

Set `SERVICE_URL` to the host and port configured when starting the service.
Choose the probe for that endpoint. Use `health` for a colocated vLLM API,
`healthcheck` for the example PD proxy or `v1/models` for MindIE-Motor Coordinator.

```shell
export SERVICE_URL="http://<SERVICE_IP>:<SERVICE_PORT>"
export HEALTH_PATH=health  # Set to healthcheck or v1/models for the selected proxy.

curl -sS -o /dev/null -w 'HTTP %{http_code}\n' \
  "$SERVICE_URL/$HEALTH_PATH"
curl -sS "$SERVICE_URL/v1/models"
```

Expect `HTTP 200` and a model entry whose `id` matches `--served-model-name`
(`dsv41` in these examples). A proxy's `/healthcheck` reports configured
instances; also check `GET /health` on each backend API endpoint to confirm
readiness. Reuse `SERVICE_URL` for the requests in [Section 6](#6-functional-verification).

## 6 Functional Verification

### 6.1 Text Request {: #61-text-request }

Use `SERVICE_URL` from [Section 5.5](#55-service-verification). To set
reasoning effort to an integer from 1 to 100, pass it through
`chat_template_kwargs.reasoning_effort`. The following example uses `50`.

```shell
curl -sS -w '\nHTTP %{http_code}\n' "$SERVICE_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "dsv41",
    "messages": [{"role": "user", "content": "What is 1 + 1? Answer briefly."}],
    "chat_template_kwargs": {"reasoning_effort": 50},
    "temperature": 0,
    "max_completion_tokens": 1024
  }'
```

Expected result: the service returns `HTTP 200` and a JSON response with
the answer `2` in `choices[0].message.content`. With the reasoning parser
enabled, `choices[0].message.reasoning` contains the reasoning text.

### 6.2 Image Request

Set `IMAGE_URL` to an HTTP(S) image URL reachable from the node that executes
Prefill, and send a multimodal request:

```shell
export IMAGE_URL="<YOUR_IMAGE_URL>"

curl -sS -w '\nHTTP %{http_code}\n' "$SERVICE_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"dsv41\",
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"${IMAGE_URL}\"}},
        {\"type\": \"text\", \"text\": \"Describe this image.\"}
      ]
    }],
    \"temperature\": 0,
    \"max_completion_tokens\": 1024
  }"
```

Expected result: the service returns `HTTP 200` and describes the supplied
image in `choices[0].message.content`. Check that the description matches
the image, including its main objects or scene.

## 7 Accuracy Evaluation

### 7.1 Using AISBench

Refer to [Using AISBench](../../developer_guide/evaluation/using_ais_bench.md)
to evaluate the deployed service.

### 7.2 Accuracy Results

The following table lists accuracy results for A3 W4A8 and 950DT MXFP
deployments of DeepSeek-V4.1-Flash-1017.

| Dataset | Hardware | Score | generation_kwargs |
|---------|----------|-------|-------------------|
| GPQA | A3 series | 92.42 | `temperature=1.0, top_p=1.0, max_tokens=131072` |
| GPQA | 950DT products | 91.92 | `temperature=1.0, top_p=1.0` |

## 8 Performance Evaluation

Refer to the
[AISBench performance evaluation guide](../../developer_guide/evaluation/using_ais_bench.md#execute-performance-evaluation)
or the [vLLM benchmark guide](https://github.com/vllm-project/vllm/blob/84030bbe3d74d99bad477a3d2e37a973ccd8865c/docs/benchmarking/README.md).
No production performance baseline is published for this configuration.

### 8.1 A3 DSpark Draft Graph Evaluation

The A3 validation snapshot compares eager and graph execution for the draft
model on DeepSeek-V4.1-Flash-1017-HW-W8A8 (`20261020_01`). Both runs used colocated
prefill and decode on 16 logical devices with DP4/TP4 and expert parallelism,
Model Runner V2, five speculative tokens with adaptive verification,
target `FULL_DECODE_ONLY` with capture size 192, async scheduling, disabled
prefix caching, the same frozen adaptive verification cost tables,
`ACLNN_CACHE_LIMIT=100000`, and `TASK_QUEUE_ENABLE=1`. Only the draft
`enforce_eager` setting differed. The table reports the median of three
rounds of 256 requests at concurrency 10, with a 128-token input target and
100 output tokens per request. See the
[benchmark setup in PR #22369](https://github.com/vllm-project/vllm-ascend/pull/22369).

| Metric | Draft eager | Draft graph |
| --- | --- | --- |
| Mean time per output token (TPOT) | 34.30 ms | 33.07 ms |
| Output throughput | 270.07 tokens/s | 279.56 tokens/s |

In a separate graph-only comparison on that workload, setting
`ACLNN_CACHE_LIMIT=100000` instead of leaving it unset reduced mean TPOT
from 36.57 ms to 33.02 ms and increased estimated peak whole-host memory
use by about 88.3 GiB.
Treat the cache setting as optional workload-specific tuning and check
available host memory before using it.

## 9 Performance Tuning

The values in [Section 5.1](#51-single-node-colocated-deployment) and [Section 5.2](#52-1p1d-pd-disaggregated-deployment) are starting points rather than globally
optimal settings. Tune `--max-num-seqs`, `--max-num-batched-tokens`, and
`--gpu-memory-utilization` together for the target input length, image sizes,
output length, and concurrency. Keep DP4/TP4 for A3 single-node deployment.
For A3 W4A8 PD deployment, the defaults are DP4/PCP4/TP1 for Prefill and
DP16/TP1 for Decode. [DP16/PCP1/TP1](#922-a3-prefill-dp16) is an optional
peak-performance Prefill configuration that improved performance in the
128K-token input benchmark.

For A2 PD deployment, keep
Prefill DP2/TP1/PCP4 with `--max-num-batched-tokens` at `4096`, Prefill KV
fixed with `--kv-cache-memory-bytes`, and Decode DP8/TP1 with its KV budget
fixed, until an alternative configuration has been validated. On A2,
`--max-num-batched-tokens` is a per-DP-rank budget; raising it above `4096`
increases Prefill activation and workspace pressure at 1M context and
is not validated. For the A2 two-node colocated deployment,
keep `--gpu-memory-utilization` at `0.9`: each 64GB device already reports
about 61.4 GiB of HBM in use at that setting, so higher values leave no
headroom for the KV cache.

### 9.1 Tool-Assisted Tuning with msModeling

The msModeling tool (MindStudio-Modeling) optimizes serving and benchmark
parameters together, combining measured results with knowledge-base experience
to determine a better parameter set in one run and push performance toward the
hardware limit.
For the complete, step-by-step usage guide, please refer to
**[Optix-for-PD-disaggregation](https://gitcode.com/Ascend/msmodeling/blob/master/docs/en/quick_start/optix_agent_pd_disaggregation.md)**.

### 9.2 Peak-Performance Benchmark Configurations

Use the following optional configurations to benchmark peak performance.
Apply each option to the role and hardware specified below.

#### 9.2.1 Decode lm_head Tensor Parallelism

For peak-performance benchmarking on the A3 Decode node, use four-way tensor
parallelism for `lm_head`. Merge the following entry into the existing
`--additional-config` JSON object:

```json
{
    "finegrained_tp_config": {
        "lmhead_tensor_parallel_size": 4
    }
}
```

Use these Decode scheduling limits with the configuration above:

```shell
--max-num-seqs 24 \
--max-num-batched-tokens 168
```

See [Fine-Grained Tensor Parallelism](../../user_guide/feature_guide/Fine_grained_TP.md)
for parameter details.

#### 9.2.2 A3 Prefill DP16

The A3 W4A8 Prefill node supports DP16/PCP1/TP1 for peak-performance
benchmarks. DP16 can deliver larger gains on long-sequence workloads.
In our benchmark with 128K-token inputs, Prefill performance improved
compared with the default DP4/PCP4/TP1 configuration.

Use the A3 Prefill script from [standard 1P1D](#deepseek-v41-a3-prefill)
or [Memcache 1P1D](#deepseek-v41-a3-memcache-prefill). Replace its
Prefill launcher command with the following to start sixteen engines:

```shell
PREFILL_NODE_IP="<PREFILL_NODE_IP>"

python launch_online_dp.py \
    --dp-size 16 \
    --tp-size 1 \
    --pcp-size 1 \
    --dp-size-local 16 \
    --dp-rank-start 0 \
    --dp-address "$PREFILL_NODE_IP" \
    --dp-rpc-port 12321 \
    --vllm-start-port 7100
```

In the proxy command for [standard 1P1D](#deepseek-v41-a3-proxy) or
[Memcache 1P1D](#deepseek-v41-a3-memcache-proxy), replace the Prefill host and
port options with the following. Decode uses its existing DP16/TP1 topology
and endpoints.

```shell
--prefiller-hosts "$P_IP" "$P_IP" "$P_IP" "$P_IP" \
                  "$P_IP" "$P_IP" "$P_IP" "$P_IP" \
                  "$P_IP" "$P_IP" "$P_IP" "$P_IP" \
                  "$P_IP" "$P_IP" "$P_IP" "$P_IP" \
--prefiller-ports {7100..7115} \
```

To use MindIE-Motor Coordinator for the 552B model with A3 DP16, start it on the Prefill host after all 32 APIs are ready. Both hosts use ports `7100-7115`. Send requests to port `1999` on the Prefill host.

```bash
P_IP="<PREFILL_IP>"
D_IP="<DECODE_IP>"
unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY ALL_PROXY all_proxy
PORTS=$(seq -s, 7100 7115)

python3 -m coord \
    --host "$P_IP" --port 1999 \
    --prefill "${P_IP}:${PORTS}" \
    --decode "${D_IP}:${PORTS}"
```

### 9.3 DeepSelect for C1/C2 indexing

On Ascend 950, use `--sparse-indexer-topk-backend deep_select`
to select the optional C1/C2 MQA path. Install the `deep-select-ascend` wheel
from [deep-build](https://github.com/vllm-ascend/deep-build) in the A5 image. The
MQA path also requires the matching Ascend DeepGEMM runtime and PP=PCP=DCP=1.
With multiple pipeline stages or context parallelism enabled, the indexer uses QLI/QSLI.

For disaggregated serving, set this option on the Prefill worker to enable
MQA and DeepSelect for eager, causal Prefill-only batches. C2 can use
non-paged MQA for long batches. Mixed Prefill/Decode batches use QLI/QSLI.

vLLM Ascend includes the C1 candidate-block kernels from
[DeepInfer a679bb86](https://github.com/deepseek-ai/DeepInfer/tree/a679bb86ce36e883a98a97733492b686e5b9a08e).
Install the Ascend builds of TileLang and TileKernels on each C1 worker.

## 10 FAQ

### 10.1 How do I enable tool calling and reasoning parsing?

Keep the following options in the serving command:

```shell
--tokenizer-mode deepseek_v41 \
--tool-call-parser deepseek_v41 \
--reasoning-parser deepseek_v41 \
--enable-auto-tool-choice
```

### 10.2 Which shared Engram table is still registering on 950DT&950PR products?

With `--engram-config '{"cpu_offload":true,"dp_shared_memory":true}'`, these
events come only from the local `SharedUvaBuffer` path, where DP or PCP peers
map the same TP shard. With four-card TP4/DP1/PCP1 and local host offload,
each shard has no sharing peer and uses a private `HostUvaBuffer`. The remote
Engram path on these products skips local table allocation. Skip this check
for both paths.

Each participating worker logs `Shared Engram registration start` before
entering `aclrtHostRegisterV2`. Match it to the `end` event by global rank,
checkpoint layer, table (`codes` or `scales`), bytes and shared memory name (`shm`).
An unmatched start identifies the last call entered by that worker. The end
event gives the time inside the call in seconds and the CANN return code.
For the 1017 checkpoint, compare the maximum `elapsed` across ranks for
`layer=14 table=codes`. Each rank registers each table in one call.

To check a mapping's backing, wait for its matching `end` with `rc=0` and
sample while that worker still holds the mapping. In the single-node 950DT
run of the 1017 checkpoint with DP4/TP1/PCP1, all four ranks registered
codes and scales for layers 1 and 14. We sampled after all 16 calls succeeded
(4 ranks × 2 layers × 2 tables). From the worker's PID namespace, use its PID
and the exact `shm` name from its log. This reads mapping metadata without
touching table contents.

```bash
pid=1234       # worker PID
shm=psm_abcd   # shm from the corresponding event
if ! awk -v path="/dev/shm/$shm" '
    /^[[:xdigit:]]+-[[:xdigit:]]+ / { match_vma = ($6 == path); vmas += match_vma }
    match_vma && $1 == "Size:"           { size += $2; sizes++ }
    match_vma && $1 == "ShmemPmdMapped:" { pmd += $2; pmds++ }
    END {
        if (!vmas || !size || sizes != vmas || pmds != vmas) exit 1
        printf "ShmemPmdMapped=%d KiB Size=%d KiB coverage=%.5f%%\n", pmd, size, 100*pmd/size
    }' "/proc/$pid/smaps"; then
    echo 'PMD coverage unknown'
fi
```

For Docker, a private tmpfs with `huge=advise` lets Linux honor the existing
`MADV_HUGEPAGE` request when shmem transparent huge pages are available.
The four-rank 1017 experiment used a 208 GiB volume for 188.8 GiB of shared
tables plus other IPC. Size the volume for your own replica.

```bash
docker volume create --driver local --opt type=tmpfs --opt device=tmpfs \
    --opt 'o=size=208g,huge=advise' engram-shm
```

Pass `-v engram-shm:/dev/shm` to `docker run`. Check coverage on each rank
because the kernel can fall back to smaller pages under memory pressure.

For common environment, installation, and parameter issues, refer to the
[Public FAQs](../../faqs.md).

### 10.3 Container Start Fails with a Glibc Version Error {: #docker-runtime-glibc-faq }

{% include "getting_started/installation/ascend_docker_runtime_glibc_faq.inc.md" %}

## 11 Limitations

- The documented A3 deployments use either one server in colocated mode or two
  servers in 1P1D mode, with an Ascend W4A8 checkpoint and INT8 Engram storage.
- The documented A2 deployments use two servers: one Prefill and one Decode
  server in 1P1D mode with an Ascend W4A8 checkpoint, or two servers in
  DP2/TP8/EP16 colocated mode. The A2 two-node colocated configuration has been
  validated with W4A8 weights for startup, smoke requests, and 16k-input
  serving only; long-context and high-concurrency performance remain
  unqualified. The A2 Memcache KV Cache Pool variant has been validated with
  W4A8 weights for startup, smoke requests, and 128K multi-prefix serving at
  concurrency 30; higher concurrency and other workloads are not qualified.
- In the A2 PD example, both Prefill and Decode fix the KV cache with
  `--kv-cache-memory-bytes`, so `--gpu-memory-utilization` does not determine
  the KV cache size there.
- In the A3 PD example, Prefill runs in eager mode. Decode uses
  `FULL_DECODE_ONLY` ACL Graph with DSpark draft graph execution enabled.
- Production performance qualification and task-level accuracy evaluation are
  not complete.
- On 950DT, verify external prefix hits on Prefill for the selected pool backend:
  [Memcache](#5314-start-the-proxy-and-verify-pooling) or [Mooncake Store](#deepseek-v41-950dt-mooncake-pool).
