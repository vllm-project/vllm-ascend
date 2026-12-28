# GLM-5.4 (Experimental)

## 1 Introduction

!!! note

    1. You can also use [vLLM Recipes](https://recipes.vllm.ai/zai-org/GLM-5.4) to generate launch commands for the same deployment configurations shown in this tutorial. For Prefill-Decode (PD) disaggregation with a 1M context window, select the [Ascend 950DT (MXFP8)](https://recipes.vllm.ai/zai-org/GLM-5.4?hardware=ascend_950dt&strategy=pd_cluster&preset=ascend_950dt_mxfp8_1m_pd) or [Ascend A3 (W8A8)](https://recipes.vllm.ai/zai-org/GLM-5.4?hardware=ascend_910c&variant=ascend_w8a8&strategy=pd_cluster&preset=ascend_a3_w8a8_1m_pd) preset.

    2. The "PD Separation Deployment" mentioned in this document is provided only as an example/reference design to demonstrate the basic process of deploying Prefill and Decode in separated mode. It is not recommended for use in the production environment.

        **For the production environment on the customer side, [MindIE Motor](https://www.hiascend.com/document/detail/en/mindie/latest/quickstart/docs/en/user_guide/quick_start.md) + vLLM Ascend is recommended.**

GLM-5.4 is the first flagship model in the GLM-5 series built on the Loop Transformer architecture. A Loop Transformer runs the same group of layers repeatedly, reusing their weights on each pass. This allows GLM-5.4 to reason more deeply without increasing its parameter count and achieve results comparable to those of a larger model.

This document describes how to deploy and verify GLM-5.4 on [Ascend 950DT products](#glm54-1m-950dt), [A3 series](#glm54-1m-a3) and [A2 series](#glm54-1m-a2). It covers supported features, environment preparation, multi-node Prefill-Decode (PD) disaggregation with a 1M context window, MemCache KV pooling, HiSparse offloading, and accuracy and performance evaluation.

GLM-5.4 support in vLLM Ascend is **experimental**. Use the [container image](#4-installation) for your hardware to evaluate the configurations in this guide. These images include the GLM-5.4 implementation required by the examples.

## 2 Supported Features

Refer to the [Supported Features List](../../user_guide/support_matrix/supported_models.md) for the GLM-5.4 feature matrix.

Refer to [Feature Guide](../../user_guide/feature_guide/index.md) to get the feature's configuration.

### Experimental heterogeneous pipeline for text generation

The [Fireworks heterogeneous layout](https://fireworks.ai/research/pipeline-parallelism-for-looped-transformers#hetero-one-two-gpu-loop-stage) maps three computation stages to four physical pipeline ranks. With tensor parallel size `T`, launch `4 * T` workers. Use the following options on the main branch with the matching vLLM revision, an Ascend-compatible checkpoint and enough memory for resident weights.

```bash
vllm serve "$MODEL_PATH" \
  --language-model-only --dtype bfloat16 --enforce-eager \
  --tensor-parallel-size 4 --pipeline-parallel-size 4 \
  --enable-expert-parallel --enable-chunked-prefill \
  --max-model-len 16384 --max-num-batched-tokens 4096 --block-size 128
```

| Physical PP ranks | Physical layers (zero-based) | Query shards | Expert group size |
| --- | --- | --- | --- |
| 0 | 0–25 | 1 | T |
| 1 and 2 together | 26–53, twice | 2 | 2T |
| 3 | 54–77 | 1 | T |

Keep global DP, PCP and DCP at 1. The loop workers split each batch using PCP, retain the first pass's Top-K for their own queries and synchronize KV writes within the pair. Both hold the loop KV history. The second worker restores the original token order for the final stage. Budget for both KV replicas and the prelude's full expert weights when choosing `T`.

Use eager, colocated inference. Disable FlashComm1, speculative decoding, HiSparse, EPLB, LoRA and dual batch overlap. The PD examples below use separate configurations. Hardware capacity, accuracy and throughput for this experimental layout still need validation.

## 3 Prerequisites

### 3.1 Model Weight

Choose the checkpoint for your hardware. The 950DT example uses MXFP8 weights. The A3 and A2 examples require INT8 weights.

| Weight Version | Hardware Requirements | Download Links |
| --- | --- | --- |
| `GLM-5.4` (MXFP8) | 4 nodes with 8 Ascend 950DT NPUs each | [Hugging Face](https://huggingface.co/zai-org/GLM-5.4/tree/main) or [ModelScope](https://www.modelscope.cn/models/ZhipuAI/GLM-5.4) |
| `GLM-5.4` (INT8) | 4 A3 series nodes (16 NPUs per node) or 8 A2 series nodes (8 NPUs per node) | [ModelScope](https://www.modelscope.cn/models/Eco-Tech/GLM-5.4-w8a8) |

Place the checkpoint under `/root/.cache/` on every node. Section 4 mounts this directory at the same path inside the container.

> Replace `<YOUR_MODEL_PATH>` in the startup commands with the absolute path to the checkpoint directory inside the container.

### 3.2 Verify Multi-node Communication (Optional)

Use `ifconfig -a` and `route -n` to identify the local address and interface
for communication between nodes.

Before starting Decode containers on 950DT products, check the huge page size and
available memory on D0 and D1. Reserve at least 255,000 huge pages on
each host and configure the container runtime with an unlimited hard
memlock limit. The Decode scripts expect these resources at startup.

## 4 Installation

### 4.1 Docker Image Installation

{% include "getting_started/installation/ascend_docker_runtime.inc.md" %}

Select the ARM64 image for your hardware and start a container on each node.
Refer to [Using Docker](../../getting_started/installation.md#installation-prebuilt-image) for details.

For 950DT products PD deployment, prepare the platform-generated HCCL/HIXL configuration at `/etc/hccl_rootinfo.json` and `/etc/hixlep/` before mounting it into the containers.

=== "950DT products"

    Start the Docker container on each node.

    ```shell
    export IMAGE=quay.io/ascend/vllm-ascend:glm5.4-a5
    export NAME=vllm-ascend

    docker run --rm \
    -e ASCEND_VISIBLE_DEVICES=0-7 \
    --name $NAME \
    --net=host \
    --shm-size=1g \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
    -v /etc/hixlep/:/etc/hixlep/ \
    -v /root/.cache:/root/.cache \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /lib/route.conf:/lib/route.conf \
    -itd $IMAGE bash
    ```

=== "A3 series"

    Start the Docker container on each node.

    ```shell

    export IMAGE=quay.io/ascend/vllm-ascend:glm5.4-a3
    export NAME=vllm-ascend

    # Run the container using the defined variables
    # If you use Docker bridge networking, expose the required ports for multi-node communication in advance.
    docker run --rm \
    -e ASCEND_VISIBLE_DEVICES=0-15 \
    --name $NAME \
    --net=host \
    --shm-size=1g \
    -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
    -v /root/.cache:/root/.cache \
    -it $IMAGE bash
    ```

=== "A2 series"

    Replace `<CACHE_DEVICE>` with the absolute path of a dedicated, empty,
    unmounted block device on each host. Use the same path in
    [`mmc-local.conf`](#glm54-a2-memcache). With `force_new_disk=true`,
    MemCache clears this device at every service start.

    ```shell

    export IMAGE=quay.io/ascend/vllm-ascend:glm5.4
    export NAME=vllm-ascend

    docker run --rm \
    -e ASCEND_VISIBLE_DEVICES=0-7 \
    --name $NAME \
    --net=host \
    --shm-size=500g \
    --device="<CACHE_DEVICE>" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
    -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /etc/hccn.conf:/etc/hccn.conf:ro \
    -v /root/.cache:/root/.cache \
    -it $IMAGE bash
    ```

From a second terminal on each host, verify that `vllm-ascend` is running
and that the container can see all local NPUs.

```shell
docker ps --filter name=vllm-ascend
docker exec vllm-ascend npu-smi info
```

The container status should be `Up`. Expect 8 NPUs on 950DT products or A2
and 16 on A3. For the detached 950DT container, run `docker exec -it vllm-ascend bash`
to open a shell.

### 4.2 Source Code Installation

These examples require the GLM-5.4 build packaged in the
[platform-specific images](#41-docker-image-installation). Use the matching
image for this experimental deployment. The standard source installation
procedure does not reproduce these builds.

## 5 Online Service Deployment {: #5-online-service-deployment }

### 5.1 Single-Node Online Deployment

The 1M examples require separate Prefill and Decode nodes. Each node
runs one role. To test the complete service, start all nodes in
[Section 5.2](#52-multi-node-pd-separation-deployment) and send requests to the proxy.

### 5.2 Multi-Node PD Separation Deployment

Select your hardware tab and follow the steps on each node.
All three platforms use Mooncake for layerwise KV transfer, MemCache on
Prefill and HiSparse on Decode.

Run either the vLLM Ascend layerwise proxy or the MindIE Motor Coordinator
on port `8000`. Set `<PROXY_IP>` to an IPv4 address reachable from all
Decode nodes. The layerwise proxy rejects `0.0.0.0`.

For the vLLM Ascend layerwise proxy, reserve TCP ports `8000`–`8004` on
the proxy host. Clients use `8000`. With the default four workers, allow
every Decode node to reach the worker metaserver ports `8001`–`8004`.
For `--workers N` with `N > 1`, the callback ports range from `--port + 1`
through `--port + N`. With `--workers 1` or a single-worker proxy,
callbacks use port `8000`.

For the Coordinator, install `mindie-motor-coord` on the proxy host and
use `--dispatch-mode cdp` for layerwise KV transfer. All Decode nodes
must be able to reach the worker metaserver ports on `<PROXY_IP>`, or
on `POD_IP` if that environment variable is set.

<a id="glm54-dp-launcher"></a>

Save `examples/external_online_dp/launch_online_dp.py` as `launch_online_dp.py`
on the 950DT Decode nodes and all A2 nodes. It starts one process per local
DP rank. A3 uses the built-in vLLM launcher.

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

=== "950DT products"

    #### 950DT products {: #glm54-1m-950dt }

    ##### Topology and Prerequisites

    The 1M configuration spans four eight-device nodes. P0 and P1 form one
    DP2/PCP8 Prefill group. D0 and D1 form one DP16 Decode group. Each role
    uses a maximum model length of 1,048,576 tokens.

    Prefill combines `MooncakeConnectorV2` with `AscendStoreConnector` for
    layerwise transfer and MemCache storage. Decode places `HiSparseConnector`
    before `MooncakeConnectorV2` and allocates a 60 GiB host pool per rank.
    Budget 480 GiB per Decode node for these eight pools alone.

    | Node | Global DP ranks | Local devices | HTTP ports | DP master |
    | --- | --- | --- | --- | --- |
    | P0 | 0 | 0–7 | 8000 | P0, port 29564 |
    | P1 | 1 | 0–7 | Headless | P0, port 29564 |
    | D0 | 0–7 | 0–7 | 8000–8007 | D0, port 16600 |
    | D1 | 8–15 | 0–7 | 8000–8007 | D0, port 16600 |

    Replace `<P0_IP>`, `<P1_IP>`, `<D0_IP>`, `<D1_IP>` and `<PROXY_IP>` with
    the corresponding communication addresses. Replace `<NETWORK_INTERFACE>`
    with the interface identified in Section 3.2. Use the vLLM Ascend proxy
    and Decode launcher from the source tree in the container image.

    Use the installation paths inside each container.

    - `<ASCEND_TOOLKIT_DIR>` and `<ATB_INSTALL_DIR>` are the toolkit and ATB
      directories containing their respective `set_env.sh` scripts.
    - `<CANN_INSTALL_DIR>` is the CANN directory containing `share/info/ascendnpu-ir`.
    - The examples use the repository at `/vllm-workspace/vllm-ascend` for the
      custom operators and proxy. Adjust this path if your checkout is elsewhere.

    ##### Prepare MemCache

    Replace `<META_SERVICE_IP>` in both files with the address of the metadata
    host. Use the same metadata and configuration store endpoints on every
    node.

    Use the following `mmc-local.conf` for the local service.

    ```ini
    ock.mmc.log_level = info

    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:39100
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:39101

    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_urma
    ock.mmc.local_service.dram.size = 64GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ock.mmc.local_service.storage.enabled = false
    ```

    Use the following `mmc-meta.conf` for the metadata service.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:39100
    ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:39101
    ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:39102
    ock.mmc.meta.ha.enable = false
    ock.mmc.log_level = info
    ```

    On the metadata host, point `MMC_META_CONFIG_PATH` to `mmc-meta.conf`
    and start MetaService in a separate terminal.

    ```shell
    export MMC_META_CONFIG_PATH="<PATH_TO_MMC_META_CONF>"
    python3 -c "from memcache_hybrid import MetaService; MetaService.main()"
    ```

    Keep MetaService running. On P0 and P1, set `MMC_LOCAL_CONFIG_PATH` to
    the absolute path of `mmc-local.conf` inside the container. Both nodes
    use `device_urma`. See the [MemCache deployment guide](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md)
    for pool configuration and verification.

    ##### Prepare the Scripts

    1. Save [`launch_online_dp.py`](#glm54-dp-launcher) on each Decode node.

    2. Prefill node 0 (DP rank 0). Save as `run_1m_p0.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail
        ulimit -n 65535

        local_ip="<P0_IP>"
        nic_name="<NETWORK_INTERFACE>"

        export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the absolute path to mmc-local.conf}"
        unset PYTHONPATH
        source "<ASCEND_TOOLKIT_DIR>/set_env.sh"
        source "<CANN_INSTALL_DIR>/share/info/ascendnpu-ir/bin/set_env.sh"
        source "<ATB_INSTALL_DIR>/set_env.sh" --cxx_abi=1

        custom_opp=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        export ASCEND_CUSTOM_OPP_PATH="$custom_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

        pylib=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$custom_opp/op_api/lib:$pylib/torch/lib:$pylib/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

        unset http_proxy
        unset https_proxy
        unset ftp_proxy
        unset all_proxy
        unset HTTP_PROXY
        unset HTTPS_PROXY
        unset FTP_PROXY
        unset ALL_PROXY
        unset VLLM_CACHE_ROOT
        unset VLLM_KV_CACHE_LAYOUT
        unset HCCL_INTRA_ROCE_ENABLE
        unset VLLM_PP_LAYER_PARTITION

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export VLLM_WORKER_MULTIPROC_METHOD=spawn
        export VLLM_HOST_IP="$local_ip"
        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=1800
        export HCCL_EXEC_TIMEOUT=3600
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
        export OMP_NUM_THREADS=1
        export ASCEND_LOCAL_COMM_RES='{"version": "1.3"}'
        export PYTHONUNBUFFERED=1
        export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
        export QLI_V2_S1_FP32_QK=1
        export GLM54_PD_PAGEABLE_STAGING=1

        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
        mkdir -p "$PROMETHEUS_MULTIPROC_DIR"

        dir="$PWD/$(date +%Y%m%d_%H%M%S)/plog"
        mkdir -p "$dir"
        export ASCEND_PROCESS_LOG_PATH="$dir"

        vllm serve "$MODEL_PATH" \
          --served-model-name glm54 \
          --api-server-count 1 \
          --host 0.0.0.0 \
          --port 8000 \
          --distributed-executor-backend mp \
          --data-parallel-backend mp \
          --data-parallel-size 2 \
          --data-parallel-size-local 1 \
          --data-parallel-address "$local_ip" \
          --data-parallel-rpc-port 29564 \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 8 \
          --decode-context-parallel-size 1 \
          --pipeline-parallel-size 1 \
          --enable-expert-parallel \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --quantization mxfp8 \
          --kv-cache-dtype fp8 \
          --attention_config.indexer_kv_dtype mxfp8 \
          --max-model-len 1048576 \
          --enable-chunked-prefill \
          --max-num-seqs 32 \
          --max-num-batched-tokens 16384 \
          --skip-mm-profiling \
          --enforce-eager \
          --gpu-memory-utilization 0.9 \
          --enable-prefix-caching \
          --enable-auto-tool-choice \
          --tool-call-parser glm47 \
          --reasoning-parser glm47 \
          --limit-mm-per-prompt '{"image": 1, "video": 0}' \
          --speculative-config '{
            "num_speculative_tokens": 1,
            "method": "deepseek_mtp",
            "enforce_eager": false,
            "quantization": "mxfp8"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "engine_id": "glm54-1m-p0",
            "kv_port": 30100,
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_producer",
                  "kv_port": 29100,
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "device_urma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 2, "pp_size": 1, "pcp_size": 8, "dcp_size": 1, "tp_size": 1},
                    "decode": {"dp_size": 16, "pp_size": 1, "pcp_size": 1, "dcp_size": 1, "tp_size": 1}
                  }
                },
                {
                  "kv_connector": "AscendStoreConnector",
                  "kv_role": "kv_producer",
                  "kv_connector_extra_config": {
                    "backend": "memcache",
                    "lookup_rpc_port": "1550",
                    "use_layerwise": true,
                    "layerwise_num_shared_buffers": 4,
                    "layerwise_prefetch_layers": 3,
                    "layerwise_independent_layers": [0]
                  }
                }
              ]
            }
          }' \
          --additional-config '{
            "ascend_fusion_config": {
              "fusion_ops_two_bank_mla": false,
              "fusion_ops_catlass_qsfa": true,
              "fusion_ops_catlass_qsmla_csa": true,
              "fusion_ops_catlass_qli": true
            },
            "enable_cpu_binding": "True",
            "enable_flashcomm1": true,
            "enable_fused_mc2": 3,
            "megamoe_backend": "cann",
            "enable_pcp_o_proj_weight_sharding": false,
            "multistream_overlap_shared_expert": false,
            "enable_shared_expert_dp": true
          }'
        ```

    3. Prefill node 1 (DP rank 1, headless). Save as `run_1m_p1.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail
        ulimit -n 65535

        local_ip="<P1_IP>"
        nic_name="<NETWORK_INTERFACE>"

        export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the absolute path to mmc-local.conf}"
        unset PYTHONPATH
        source "<ASCEND_TOOLKIT_DIR>/set_env.sh"
        source "<CANN_INSTALL_DIR>/share/info/ascendnpu-ir/bin/set_env.sh"
        source "<ATB_INSTALL_DIR>/set_env.sh" --cxx_abi=1

        custom_opp=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        export ASCEND_CUSTOM_OPP_PATH="$custom_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

        pylib=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$custom_opp/op_api/lib:$pylib/torch/lib:$pylib/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

        unset http_proxy
        unset https_proxy
        unset ftp_proxy
        unset all_proxy
        unset HTTP_PROXY
        unset HTTPS_PROXY
        unset FTP_PROXY
        unset ALL_PROXY
        unset VLLM_CACHE_ROOT
        unset VLLM_KV_CACHE_LAYOUT
        unset HCCL_INTRA_ROCE_ENABLE
        unset VLLM_PP_LAYER_PARTITION

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export VLLM_WORKER_MULTIPROC_METHOD=spawn
        export VLLM_HOST_IP="$local_ip"
        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=1800
        export HCCL_EXEC_TIMEOUT=3600
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
        export OMP_NUM_THREADS=1
        export ASCEND_LOCAL_COMM_RES='{"version": "1.3"}'
        export PYTHONUNBUFFERED=1
        export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
        export QLI_V2_S1_FP32_QK=1
        export GLM54_PD_PAGEABLE_STAGING=1

        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
        mkdir -p "$PROMETHEUS_MULTIPROC_DIR"

        dir="$PWD/$(date +%Y%m%d_%H%M%S)/plog"
        mkdir -p "$dir"
        export ASCEND_PROCESS_LOG_PATH="$dir"

        vllm serve "$MODEL_PATH" \
          --served-model-name glm54 \
          --headless \
          --data-parallel-start-rank 1 \
          --host 0.0.0.0 \
          --port 8000 \
          --distributed-executor-backend mp \
          --data-parallel-backend mp \
          --data-parallel-size 2 \
          --data-parallel-size-local 1 \
          --data-parallel-address "<P0_IP>" \
          --data-parallel-rpc-port 29564 \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 8 \
          --decode-context-parallel-size 1 \
          --pipeline-parallel-size 1 \
          --enable-expert-parallel \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --quantization mxfp8 \
          --kv-cache-dtype fp8 \
          --attention_config.indexer_kv_dtype mxfp8 \
          --max-model-len 1048576 \
          --enable-chunked-prefill \
          --max-num-seqs 32 \
          --max-num-batched-tokens 16384 \
          --skip-mm-profiling \
          --enforce-eager \
          --gpu-memory-utilization 0.9 \
          --enable-prefix-caching \
          --enable-auto-tool-choice \
          --tool-call-parser glm47 \
          --reasoning-parser glm47 \
          --limit-mm-per-prompt '{"image": 1, "video": 0}' \
          --speculative-config '{
            "num_speculative_tokens": 1,
            "method": "deepseek_mtp",
            "enforce_eager": false,
            "quantization": "mxfp8"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "engine_id": "glm54-1m-p1",
            "kv_port": 30100,
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_producer",
                  "kv_port": 29100,
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "device_urma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 2, "pp_size": 1, "pcp_size": 8, "dcp_size": 1, "tp_size": 1},
                    "decode": {"dp_size": 16, "pp_size": 1, "pcp_size": 1, "dcp_size": 1, "tp_size": 1}
                  }
                },
                {
                  "kv_connector": "AscendStoreConnector",
                  "kv_role": "kv_producer",
                  "kv_connector_extra_config": {
                    "backend": "memcache",
                    "lookup_rpc_port": "1550",
                    "use_layerwise": true,
                    "layerwise_num_shared_buffers": 4,
                    "layerwise_prefetch_layers": 3,
                    "layerwise_independent_layers": [0]
                  }
                }
              ]
            }
          }' \
          --additional-config '{
            "ascend_fusion_config": {
              "fusion_ops_two_bank_mla": false,
              "fusion_ops_catlass_qsfa": true,
              "fusion_ops_catlass_qsmla_csa": true,
              "fusion_ops_catlass_qli": true
            },
            "enable_cpu_binding": "True",
            "enable_flashcomm1": true,
            "enable_fused_mc2": 3,
            "megamoe_backend": "cann",
            "enable_pcp_o_proj_weight_sharding": false,
            "multistream_overlap_shared_expert": false,
            "enable_shared_expert_dp": true
          }'
        ```

    4. Decode node 0 (DP ranks 0–7). Save as `run_1m_d0.sh`.

        ```shell
        #!/usr/bin/env bash

        source /root/.bashrc
        set -eo pipefail

        ulimit -n 65535
        unset PYTHONPATH
        source "<ASCEND_TOOLKIT_DIR>/set_env.sh"
        source "<CANN_INSTALL_DIR>/share/info/ascendnpu-ir/bin/set_env.sh"
        source "<ATB_INSTALL_DIR>/set_env.sh" --cxx_abi=1

        custom_opp=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        export ASCEND_CUSTOM_OPP_PATH="$custom_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

        pylib=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$custom_opp/op_api/lib:$pylib/torch/lib:$pylib/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

        # Environment for 950DT products
        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
        mkdir -p "$PROMETHEUS_MULTIPROC_DIR"

        export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
        export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1

        unset ftp_proxy
        unset https_proxy
        unset http_proxy
        unset all_proxy
        unset FTP_PROXY
        unset HTTPS_PROXY
        unset HTTP_PROXY
        unset ALL_PROXY
        unset HCCL_INTRA_ROCE_ENABLE

        nic_name="<NETWORK_INTERFACE>"
        local_ip="<D0_IP>"

        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"

        export HCCL_ALGO=level0:fullmesh

        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=1800
        export HCCL_CONNECT_TIMEOUT=1800
        export HCCL_BUFFSIZE=1800

        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True

        export TASK_QUEUE_ENABLE=1

        run_id="$(date +%Y%m%d_%H%M%S)_dp$4"
        run="$PWD/$run_id"
        export ASCEND_PROCESS_LOG_PATH="$run/plog"
        mkdir -p "$ASCEND_PROCESS_LOG_PATH"

        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export VLLM_USE_FASTOKENS=1
        export VLLM_DISABLE_COMPILE_CACHE=1
        export ASCEND_LOCAL_COMM_RES='{"version": "1.3"}'

        # GLM-5.4 Decode environment
        unset VLLM_CACHE_ROOT
        unset VLLM_PP_LAYER_PARTITION
        # Use the default KV cache layout.
        unset VLLM_KV_CACHE_LAYOUT

        export VLLM_WORKER_MULTIPROC_METHOD=spawn
        export VLLM_HOST_IP="$local_ip"
        export PYTHONUNBUFFERED=1
        export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
        export QLI_V2_S1_FP32_QK=1
        export GLM54_PD_PAGEABLE_STAGING=1

        ulimit -l unlimited
        read -r nr_hugepages < /proc/sys/vm/nr_hugepages
        if (( nr_hugepages < 255000 )); then
          printf '255000\n' > /proc/sys/vm/nr_hugepages
        fi

        cd "$run"

        vllm serve "$MODEL_PATH" \
          --host 0.0.0.0 \
          --port "$2" \
          --data-parallel-size "$3" \
          --data-parallel-rank "$4" \
          --data-parallel-address "$5" \
          --data-parallel-rpc-port "$6" \
          --tensor-parallel-size "$7" \
          --distributed-executor-backend mp \
          --data-parallel-backend mp \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 1 \
          --pipeline-parallel-size 1 \
          --served-model-name glm54 \
          --enable-expert-parallel \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --quantization mxfp8 \
          --kv-cache-dtype fp8 \
          --max-model-len 1048576 \
          --enable-chunked-prefill \
          --max-num-seqs 60 \
          --max-num-batched-tokens 360 \
          --skip-mm-profiling \
          --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
          --gpu-memory-utilization 0.92 \
          --enable-auto-tool-choice \
          --tool-call-parser glm47 \
          --reasoning-parser glm47 \
          --limit-mm-per-prompt '{"image": 1, "video": 0}' \
          --speculative-config '{
            "num_speculative_tokens": 5,
            "method": "deepseek_mtp",
            "enforce_eager": false,
            "quantization": "mxfp8"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "kv_port": 30800,
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "HiSparseConnector",
                  "kv_role": "kv_consumer",
                  "kv_connector_extra_config": {"host_pool_gib": 60, "tp_shared_pool": false}
                },
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_consumer",
                  "kv_port": 30800,
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "device_urma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 2, "tp_size": 1, "pp_size": 1, "pcp_size": 8, "dcp_size": 1},
                    "decode": {"dp_size": 16, "tp_size": 1, "pp_size": 1, "pcp_size": 1, "dcp_size": 1}
                  }
                }
              ]
            }
          }' \
          --attention-config '{
            "indexer_kv_dtype": "mxfp8",
            "hisparse_config": {"eager_host_mirror": true}
          }' \
          --additional-config '{
            "ascend_fusion_config": {
              "fusion_ops_two_bank_mla": false,
              "fusion_ops_catlass_qsfa": true,
              "fusion_ops_catlass_qsmla_csa": true,
              "fusion_ops_catlass_qli": true
            },
            "finegrained_tp_config": {"lmhead_tensor_parallel_size": 8},
            "weight_nz_mode": 1,
            "enable_cpu_binding": "True",
            "ascend_compilation_config": {
              "enable_npugraph_ex": true,
              "enable_static_kernel": false,
              "enable_super_kernel": false
            },
            "recompute_scheduler_enable": "True",
            "multistream_overlap_shared_expert": "True",
            "enable_mlapo": true,
            "enable_shared_expert_dp": true
          }'
        ```

    5. Decode node 1 (DP ranks 8–15). Save as `run_1m_d1.sh`.

        ```shell
        #!/usr/bin/env bash

        source /root/.bashrc
        set -eo pipefail

        ulimit -n 65535
        unset PYTHONPATH
        source "<ASCEND_TOOLKIT_DIR>/set_env.sh"
        source "<CANN_INSTALL_DIR>/share/info/ascendnpu-ir/bin/set_env.sh"
        source "<ATB_INSTALL_DIR>/set_env.sh" --cxx_abi=1

        custom_opp=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        export ASCEND_CUSTOM_OPP_PATH="$custom_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

        pylib=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$custom_opp/op_api/lib:$pylib/torch/lib:$pylib/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

        # Environment for 950DT products
        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
        mkdir -p "$PROMETHEUS_MULTIPROC_DIR"

        export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
        export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1

        unset ftp_proxy
        unset https_proxy
        unset http_proxy
        unset all_proxy
        unset FTP_PROXY
        unset HTTPS_PROXY
        unset HTTP_PROXY
        unset ALL_PROXY
        unset HCCL_INTRA_ROCE_ENABLE

        nic_name="<NETWORK_INTERFACE>"
        local_ip="<D1_IP>"

        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"

        export HCCL_ALGO=level0:fullmesh

        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=1800
        export HCCL_CONNECT_TIMEOUT=1800
        export HCCL_BUFFSIZE=1800

        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True

        export TASK_QUEUE_ENABLE=1

        run_id="$(date +%Y%m%d_%H%M%S)_dp$4"
        run="$PWD/$run_id"
        export ASCEND_PROCESS_LOG_PATH="$run/plog"
        mkdir -p "$ASCEND_PROCESS_LOG_PATH"

        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export VLLM_USE_FASTOKENS=1
        export VLLM_DISABLE_COMPILE_CACHE=1
        export ASCEND_LOCAL_COMM_RES='{"version": "1.3"}'

        # GLM-5.4 Decode environment
        unset VLLM_CACHE_ROOT
        unset VLLM_PP_LAYER_PARTITION
        # Use the default KV cache layout.
        unset VLLM_KV_CACHE_LAYOUT

        export VLLM_WORKER_MULTIPROC_METHOD=spawn
        export VLLM_HOST_IP="$local_ip"
        export PYTHONUNBUFFERED=1
        export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
        export QLI_V2_S1_FP32_QK=1
        export GLM54_PD_PAGEABLE_STAGING=1

        ulimit -l unlimited
        read -r nr_hugepages < /proc/sys/vm/nr_hugepages
        if (( nr_hugepages < 255000 )); then
          printf '255000\n' > /proc/sys/vm/nr_hugepages
        fi

        cd "$run"

        vllm serve "$MODEL_PATH" \
          --host 0.0.0.0 \
          --port "$2" \
          --data-parallel-size "$3" \
          --data-parallel-rank "$4" \
          --data-parallel-address "$5" \
          --data-parallel-rpc-port "$6" \
          --tensor-parallel-size "$7" \
          --distributed-executor-backend mp \
          --data-parallel-backend mp \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 1 \
          --pipeline-parallel-size 1 \
          --served-model-name glm54 \
          --enable-expert-parallel \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --quantization mxfp8 \
          --kv-cache-dtype fp8 \
          --max-model-len 1048576 \
          --enable-chunked-prefill \
          --max-num-seqs 60 \
          --max-num-batched-tokens 360 \
          --skip-mm-profiling \
          --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
          --gpu-memory-utilization 0.92 \
          --enable-auto-tool-choice \
          --tool-call-parser glm47 \
          --reasoning-parser glm47 \
          --limit-mm-per-prompt '{"image": 1, "video": 0}' \
          --speculative-config '{
            "num_speculative_tokens": 5,
            "method": "deepseek_mtp",
            "enforce_eager": false,
            "quantization": "mxfp8"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "kv_port": 30800,
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "HiSparseConnector",
                  "kv_role": "kv_consumer",
                  "kv_connector_extra_config": {"host_pool_gib": 60, "tp_shared_pool": false}
                },
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_consumer",
                  "kv_port": 30800,
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "device_urma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 2, "tp_size": 1, "pp_size": 1, "pcp_size": 8, "dcp_size": 1},
                    "decode": {"dp_size": 16, "tp_size": 1, "pp_size": 1, "pcp_size": 1, "dcp_size": 1}
                  }
                }
              ]
            }
          }' \
          --attention-config '{
            "indexer_kv_dtype": "mxfp8",
            "hisparse_config": {"eager_host_mirror": true}
          }' \
          --additional-config '{
            "ascend_fusion_config": {
              "fusion_ops_two_bank_mla": false,
              "fusion_ops_catlass_qsfa": true,
              "fusion_ops_catlass_qsmla_csa": true,
              "fusion_ops_catlass_qli": true
            },
            "finegrained_tp_config": {"lmhead_tensor_parallel_size": 8},
            "weight_nz_mode": 1,
            "enable_cpu_binding": "True",
            "ascend_compilation_config": {
              "enable_npugraph_ex": true,
              "enable_static_kernel": false,
              "enable_super_kernel": false
            },
            "recompute_scheduler_enable": "True",
            "multistream_overlap_shared_expert": "True",
            "enable_mlapo": true,
            "enable_shared_expert_dp": true
          }'
        ```

    ##### Start the Engines

    Run each command in its own node's container from the directory containing
    the scripts. Replace the IP placeholders in both the scripts and the
    commands. Start all four nodes before waiting for the APIs to become ready.

    1. Prefill node 0 (DP rank 0)

        ```shell
        export MODEL_PATH="<YOUR_MODEL_PATH>"
        export MMC_LOCAL_CONFIG_PATH="<PATH_TO_MMC_LOCAL_CONF>"
        bash run_1m_p0.sh
        ```

    2. Prefill node 1 (DP rank 1, headless)

        ```shell
        export MODEL_PATH="<YOUR_MODEL_PATH>"
        export MMC_LOCAL_CONFIG_PATH="<PATH_TO_MMC_LOCAL_CONF>"
        bash run_1m_p1.sh
        ```

    3. Decode node 0 (DP ranks 0–7)

        ```shell
        export MODEL_PATH="<YOUR_MODEL_PATH>"
        D0_IP="<D0_IP>"
        python launch_online_dp.py \
            --script ./run_1m_d0.sh \
            --dp-size 16 --dp-size-local 8 --dp-rank-start 0 \
            --dp-address "$D0_IP" --dp-rpc-port 16600 \
            --tp-size 1 --pcp-size 1 --pp-size 1 --vllm-start-port 8000
        ```

    4. Decode node 1 (DP ranks 8–15)

        ```shell
        export MODEL_PATH="<YOUR_MODEL_PATH>"
        D0_IP="<D0_IP>"
        python launch_online_dp.py \
            --script ./run_1m_d1.sh \
            --dp-size 16 --dp-size-local 8 --dp-rank-start 8 \
            --dp-address "$D0_IP" --dp-rpc-port 16600 \
            --tp-size 1 --pcp-size 1 --pp-size 1 --vllm-start-port 8000
        ```

    ##### Start the Proxy

    Wait for P0 and all 16 Decode APIs to become healthy. P1 is headless,
    so register only P0 for Prefill. Run the proxy on a separate host.

    ```shell
    PROXY_IP="<PROXY_IP>"
    P0_IP="<P0_IP>"
    D0_IP="<D0_IP>"
    D1_IP="<D1_IP>"

    python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py \
        --host "$PROXY_IP" --port 8000 \
        --prefiller-hosts "$P0_IP" --prefiller-ports 8000 \
        --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
            "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
            "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
            "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
        --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007 \
            8000 8001 8002 8003 8004 8005 8006 8007
    ```

    Alternatively, use the MindIE Motor Coordinator. D0 and D1 form one
    DP16 group, so list both nodes in a single quoted `--decode` argument.

    ```shell
    PROXY_IP="<PROXY_IP>"
    P0_IP="<P0_IP>"
    D0_IP="<D0_IP>"
    D1_IP="<D1_IP>"

    python3 -m coord \
        --host "$PROXY_IP" \
        --port 8000 \
        --dispatch-mode cdp \
        --prefill "${P0_IP}:8000" \
        --decode "${D0_IP}:8000,8001,8002,8003,8004,8005,8006,8007;${D1_IP}:8000,8001,8002,8003,8004,8005,8006,8007"
    ```

    **Key Parameter Descriptions — 950DT products**

    - Prefill uses one MTP token and up to 32 sequences. Decode uses five MTP tokens and up to 60 sequences per rank.
    - The Mooncake base KV ports are `29100` on Prefill and `30800` on Decode. The outer Prefill `MultiConnector` uses `30100`.
    - MemCache uses port `39100` for metadata, `39101` for the configuration store and `39102` for metrics. The Prefill lookup RPC port is `1550`.

=== "A3 series"

    #### A3 series {: #glm54-1m-a3 }

    ##### Topology and Prerequisites

    Use four A3 nodes with 16 devices each. Prefill uses DP2/TP1/PCP16.
    Decode uses DP32/TP1 with 16 ranks per node. The built-in vLLM launcher
    starts the local ranks on each node. Both nodes in each group specify
    the same `--port`. Only P0 and D0 serve HTTP requests. P1 and D1 run
    in headless mode.

    | Node | DP ranks | DP master and RPC port | API endpoint |
    | --- | --- | --- | --- |
    | P0 | 0 | `<P0_IP>:41000` | `<P0_IP>:18056` |
    | P1 | 1 | `<P0_IP>:41000` | Headless |
    | D0 | 0–15 | `<D0_IP>:29557` | `<D0_IP>:18057` |
    | D1 | 16–31 | `<D0_IP>:29557` | Headless |

    Both roles use a 1,048,576-token limit and allow up to seven images per
    prompt. Replace `<LOCAL_MEDIA_DIR>` with the absolute path to a directory
    containing only files the service may read. Use the same path on all nodes.

    ##### Prepare MemCache

    Use the [standalone MemCache deployment](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#Memcache-and-vLLM-Separated-Deployment).
    Replace `<P0_IP>` in all three files with P0's communication address.
    Start the metadata service on P0 with `mmc-meta.conf`, then start the
    standalone pool with `mmc-standalone.conf`. Wait for the pool to initialize
    before starting vLLM. On P0 and P1, set `MMC_LOCAL_CONFIG_PATH` to the
    local copy of `mmc-local.conf`.

    vLLM client `mmc-local.conf`

    ```ini
    ock.mmc.log_level = info

    ock.mmc.meta_service_url = tcp://<P0_IP>:24182
    ock.mmc.local_service.config_store_url = tcp://<P0_IP>:24183

    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_sdma
    ock.mmc.local_service.dram.size = 0GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ock.mmc.local_service.storage.enabled = false
    ```

    Standalone pool `mmc-standalone.conf`

    ```ini
    ock.mmc.log_level = info

    ock.mmc.meta_service_url = tcp://<P0_IP>:24182
    ock.mmc.local_service.config_store_url = tcp://<P0_IP>:24183

    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_sdma
    ock.mmc.local_service.dram.size = 256GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ock.mmc.local_service.storage.enabled = false
    ```

    Metadata service `mmc-meta.conf`

    ```ini
    ock.mmc.meta_service_url = tcp://<P0_IP>:24182
    ock.mmc.meta_service.config_store_url = tcp://<P0_IP>:24183
    ock.mmc.meta_service.metrics_url = http://<P0_IP>:24184
    ock.mmc.meta.ha.enable = false
    ock.mmc.log_level = info
    ```

    ##### Prepare the Scripts

    Replace `<P0_IP>`, `<P1_IP>`, `<D0_IP>` and `<D1_IP>` with the addresses
    of the corresponding nodes. The proxy must be able to reach P0 and D0
    at these addresses. On each node, replace the following placeholders.

    - `<NETWORK_INTERFACE>` is the interface identified in Section 3.2.
    - `<PYTHON_INSTALL_DIR>` is the Python installation directory containing `bin/vllm`.
    - `<CANN_INSTALL_DIR>` is the CANN installation directory containing `set_env.sh`.
    - `<RUN_DIRECTORY>` is a writable absolute path for this node's temporary files,
      sockets and caches.

    1. Prefill node 0 (P0). Save as `run_a3_1m_p0.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail

        local_ip="<P0_IP>"
        nic_name="<NETWORK_INTERFACE>"

        PYTHON_HOME="<PYTHON_INSTALL_DIR>"
        export PATH="$PYTHON_HOME/bin:$PATH"
        unset PYTHONPATH
        source "<CANN_INSTALL_DIR>/set_env.sh"

        unset http_proxy
        unset https_proxy
        unset ftp_proxy
        unset all_proxy
        unset HTTP_PROXY
        unset HTTPS_PROXY
        unset FTP_PROXY
        unset ALL_PROXY

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export VLLM_BATCH_INVARIANT=0
        export VLLM_HOST_IP="$local_ip"
        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=120
        export HCCL_EXEC_TIMEOUT=1200
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
        export ASCEND_ENABLE_USE_FABRIC_MEM=1
        export GLM54_PD_PAGEABLE_STAGING=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
        export USE_LIBUV=0
        export OMP_NUM_THREADS=1
        export PYTHONUNBUFFERED=1
        export PYTHONDONTWRITEBYTECODE=1
        export PYTHONHASHSEED=0
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1

        RUN_DIR="<RUN_DIRECTORY>"
        export TMPDIR="$RUN_DIR/tmp"
        export VLLM_RPC_BASE_PATH="$RUN_DIR/rpc"
        export XDG_CACHE_HOME="$RUN_DIR/cache"
        export TRITON_CACHE_DIR="$RUN_DIR/cache/triton"
        export ASCEND_CACHE_PATH="$RUN_DIR/cache"
        export ASCEND_WORK_PATH="$RUN_DIR/cache"
        mkdir -p "$TMPDIR" "$VLLM_RPC_BASE_PATH" "$XDG_CACHE_HOME"

        export ASCEND_PROCESS_LOG_PATH="$PWD/plog"
        mkdir -p "$ASCEND_PROCESS_LOG_PATH"

        vllm serve "$MODEL_PATH" \
          --served-model-name "glm5.4" \
          --port 18056 \
          --host "$local_ip" \
          --api-server-count 1 \
          --distributed-executor-backend mp \
          --data-parallel-backend mp \
          --data-parallel-size 2 \
          --data-parallel-size-local 1 \
          --data-parallel-address "<P0_IP>" \
          --data-parallel-rpc-port "41000" \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 16 \
          --decode-context-parallel-size 1 \
          --enable-expert-parallel \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --attention-config '{"indexer_kv_dtype":"int8"}' \
          --safetensors-load-strategy prefetch \
          --max-model-len 1048576 \
          --enable-chunked-prefill \
          --max-num-seqs 32 \
          --max-num-batched-tokens 16384 \
          --enforce-eager \
          --gpu-memory-utilization 0.95 \
          --enable-prefix-caching \
          --limit-mm-per-prompt '{"image":7,"video":0}' \
          --mm-encoder-tp-mode data \
          --allowed-local-media-path "<LOCAL_MEDIA_DIR>" \
          --speculative-config '{"num_speculative_tokens":1,"method":"mtp","enforce_eager":true,"quantization":"ascend"}' \
          --additional-config '{"enable_fused_mc2":2}' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "30100",
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_producer",
                  "kv_port": "30100",
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "sdma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 2, "pcp_size": 16, "tp_size": 1},
                    "decode": {"dp_size": 32, "pcp_size": 1, "tp_size": 1}
                  }
                },
                {
                  "kv_connector": "AscendStoreConnector",
                  "kv_role": "kv_producer",
                  "kv_connector_extra_config": {
                    "backend": "memcache",
                    "lookup_rpc_port": "0",
                    "use_layerwise": true,
                    "layerwise_num_shared_buffers": 4,
                    "layerwise_prefetch_layers": 3,
                    "layerwise_independent_layers": [0]
                  }
                }
              ]
            }
          }'
        ```

    2. Prefill node 1 (P1). Save as `run_a3_1m_p1.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail

        local_ip="<P1_IP>"
        nic_name="<NETWORK_INTERFACE>"

        PYTHON_HOME="<PYTHON_INSTALL_DIR>"
        export PATH="$PYTHON_HOME/bin:$PATH"
        unset PYTHONPATH
        source "<CANN_INSTALL_DIR>/set_env.sh"

        unset http_proxy
        unset https_proxy
        unset ftp_proxy
        unset all_proxy
        unset HTTP_PROXY
        unset HTTPS_PROXY
        unset FTP_PROXY
        unset ALL_PROXY

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export VLLM_BATCH_INVARIANT=0
        export VLLM_HOST_IP="$local_ip"
        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=120
        export HCCL_EXEC_TIMEOUT=1200
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
        export ASCEND_ENABLE_USE_FABRIC_MEM=1
        export GLM54_PD_PAGEABLE_STAGING=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
        export USE_LIBUV=0
        export OMP_NUM_THREADS=1
        export PYTHONUNBUFFERED=1
        export PYTHONDONTWRITEBYTECODE=1
        export PYTHONHASHSEED=0
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1

        RUN_DIR="<RUN_DIRECTORY>"
        export TMPDIR="$RUN_DIR/tmp"
        export VLLM_RPC_BASE_PATH="$RUN_DIR/rpc"
        export XDG_CACHE_HOME="$RUN_DIR/cache"
        export TRITON_CACHE_DIR="$RUN_DIR/cache/triton"
        export ASCEND_CACHE_PATH="$RUN_DIR/cache"
        export ASCEND_WORK_PATH="$RUN_DIR/cache"
        mkdir -p "$TMPDIR" "$VLLM_RPC_BASE_PATH" "$XDG_CACHE_HOME"

        export ASCEND_PROCESS_LOG_PATH="$PWD/plog"
        mkdir -p "$ASCEND_PROCESS_LOG_PATH"

        vllm serve "$MODEL_PATH" \
          --served-model-name "glm5.4" \
          --port 18056 \
          --headless \
          --data-parallel-start-rank 1 \
          --distributed-executor-backend mp \
          --data-parallel-backend mp \
          --data-parallel-size 2 \
          --data-parallel-size-local 1 \
          --data-parallel-address "<P0_IP>" \
          --data-parallel-rpc-port "41000" \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 16 \
          --decode-context-parallel-size 1 \
          --enable-expert-parallel \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --attention-config '{"indexer_kv_dtype":"int8"}' \
          --safetensors-load-strategy prefetch \
          --max-model-len 1048576 \
          --enable-chunked-prefill \
          --max-num-seqs 32 \
          --max-num-batched-tokens 16384 \
          --enforce-eager \
          --gpu-memory-utilization 0.95 \
          --enable-prefix-caching \
          --limit-mm-per-prompt '{"image":7,"video":0}' \
          --mm-encoder-tp-mode data \
          --allowed-local-media-path "<LOCAL_MEDIA_DIR>" \
          --speculative-config '{"num_speculative_tokens":1,"method":"mtp","enforce_eager":true,"quantization":"ascend"}' \
          --additional-config '{"enable_fused_mc2":2}' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "30100",
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_producer",
                  "kv_port": "30100",
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "sdma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 2, "pcp_size": 16, "tp_size": 1},
                    "decode": {"dp_size": 32, "pcp_size": 1, "tp_size": 1}
                  }
                },
                {
                  "kv_connector": "AscendStoreConnector",
                  "kv_role": "kv_producer",
                  "kv_connector_extra_config": {
                    "backend": "memcache",
                    "lookup_rpc_port": "0",
                    "use_layerwise": true,
                    "layerwise_num_shared_buffers": 4,
                    "layerwise_prefetch_layers": 3,
                    "layerwise_independent_layers": [0]
                  }
                }
              ]
            }
          }'
        ```

    3. Decode node 0 (D0). Save as `run_a3_1m_d0.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail

        local_ip="<D0_IP>"
        nic_name="<NETWORK_INTERFACE>"

        PYTHON_HOME="<PYTHON_INSTALL_DIR>"
        export PATH="$PYTHON_HOME/bin:$PATH"
        unset PYTHONPATH
        source "<CANN_INSTALL_DIR>/set_env.sh"

        unset http_proxy
        unset https_proxy
        unset ftp_proxy
        unset all_proxy
        unset HTTP_PROXY
        unset HTTPS_PROXY
        unset FTP_PROXY
        unset ALL_PROXY

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export VLLM_BATCH_INVARIANT=0
        export VLLM_HOST_IP="$local_ip"
        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=120
        export HCCL_EXEC_TIMEOUT=1200
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
        export ASCEND_ENABLE_USE_FABRIC_MEM=1
        export GLM54_PD_PAGEABLE_STAGING=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
        export MF_CONFIG_STORE_HEARTBEAT_TIMEOUT_S=180
        export VLLM_ASCEND_HISPARSE_QSMLA_LOGICAL_INDICES=1
        export USE_LIBUV=0
        export OMP_NUM_THREADS=1
        export PYTHONUNBUFFERED=1
        export PYTHONDONTWRITEBYTECODE=1
        export PYTHONHASHSEED=0
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1

        RUN_DIR="<RUN_DIRECTORY>"
        export TMPDIR="$RUN_DIR/tmp"
        export VLLM_RPC_BASE_PATH="$RUN_DIR/rpc"
        export XDG_CACHE_HOME="$RUN_DIR/cache"
        export TRITON_CACHE_DIR="$RUN_DIR/cache/triton"
        export ASCEND_CACHE_PATH="$RUN_DIR/cache"
        export ASCEND_WORK_PATH="$RUN_DIR/cache"
        mkdir -p "$TMPDIR" "$VLLM_RPC_BASE_PATH" "$XDG_CACHE_HOME" "$RUN_DIR/profile"

        export ASCEND_PROCESS_LOG_PATH="$PWD/plog"
        mkdir -p "$ASCEND_PROCESS_LOG_PATH"

        vllm serve "$MODEL_PATH" \
          --served-model-name "glm5.4" \
          --port 18057 \
          --host "$local_ip" \
          --api-server-count 1 \
          --distributed-executor-backend mp \
          --data-parallel-backend mp \
          --data-parallel-size 32 \
          --data-parallel-size-local 16 \
          --data-parallel-address "<D0_IP>" \
          --data-parallel-rpc-port "29557" \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 1 \
          --enable-expert-parallel \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --safetensors-load-strategy prefetch \
          --max-model-len 1048576 \
          --enable-chunked-prefill \
          --max-num-seqs 24 \
          --max-num-batched-tokens 144 \
          --gpu-memory-utilization 0.94 \
          --enable-prefix-caching \
          --limit-mm-per-prompt '{"image":7,"video":0}' \
          --mm-encoder-tp-mode data \
          --allowed-local-media-path "<LOCAL_MEDIA_DIR>" \
          --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
          --per-request-spec-decode-metrics detailed \
          --speculative-config '{"num_speculative_tokens":5,"method":"mtp","enforce_eager":false,"quantization":"ascend"}' \
          --attention-config '{"indexer_kv_dtype":"int8","hisparse_config":{"device_buffer_size":14336,"eager_host_mirror":true}}' \
          --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"finegrained_tp_config":{"lmhead_tensor_parallel_size":8},"enable_fused_mc2":0,"multistream_overlap_shared_expert":true}' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "engine_id": "1",
            "kv_port": "30800",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "HiSparseConnector",
                  "kv_role": "kv_consumer",
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "host_pool_gib": 52,
                    "tp_shared_pool": true
                  }
                },
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_consumer",
                  "kv_port": "30800",
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "sdma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 2, "pcp_size": 16, "tp_size": 1},
                    "decode": {"dp_size": 32, "pcp_size": 1, "tp_size": 1}
                  }
                }
              ]
            }
          }'
        ```

    4. Decode node 1 (D1). Save as `run_a3_1m_d1.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail

        local_ip="<D1_IP>"
        nic_name="<NETWORK_INTERFACE>"

        PYTHON_HOME="<PYTHON_INSTALL_DIR>"
        export PATH="$PYTHON_HOME/bin:$PATH"
        unset PYTHONPATH
        source "<CANN_INSTALL_DIR>/set_env.sh"

        unset http_proxy
        unset https_proxy
        unset ftp_proxy
        unset all_proxy
        unset HTTP_PROXY
        unset HTTPS_PROXY
        unset FTP_PROXY
        unset ALL_PROXY

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export VLLM_BATCH_INVARIANT=0
        export VLLM_HOST_IP="$local_ip"
        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=120
        export HCCL_EXEC_TIMEOUT=1200
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
        export ASCEND_ENABLE_USE_FABRIC_MEM=1
        export GLM54_PD_PAGEABLE_STAGING=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
        export MF_CONFIG_STORE_HEARTBEAT_TIMEOUT_S=180
        export VLLM_ASCEND_HISPARSE_QSMLA_LOGICAL_INDICES=1
        export USE_LIBUV=0
        export OMP_NUM_THREADS=1
        export PYTHONUNBUFFERED=1
        export PYTHONDONTWRITEBYTECODE=1
        export PYTHONHASHSEED=0
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1

        RUN_DIR="<RUN_DIRECTORY>"
        export TMPDIR="$RUN_DIR/tmp"
        export VLLM_RPC_BASE_PATH="$RUN_DIR/rpc"
        export XDG_CACHE_HOME="$RUN_DIR/cache"
        export TRITON_CACHE_DIR="$RUN_DIR/cache/triton"
        export ASCEND_CACHE_PATH="$RUN_DIR/cache"
        export ASCEND_WORK_PATH="$RUN_DIR/cache"
        mkdir -p "$TMPDIR" "$VLLM_RPC_BASE_PATH" "$XDG_CACHE_HOME" "$RUN_DIR/profile"

        export ASCEND_PROCESS_LOG_PATH="$PWD/plog"
        mkdir -p "$ASCEND_PROCESS_LOG_PATH"

        vllm serve "$MODEL_PATH" \
          --served-model-name "glm5.4" \
          --port 18057 \
          --headless \
          --data-parallel-start-rank 16 \
          --distributed-executor-backend mp \
          --data-parallel-backend mp \
          --data-parallel-size 32 \
          --data-parallel-size-local 16 \
          --data-parallel-address "<D0_IP>" \
          --data-parallel-rpc-port "29557" \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 1 \
          --enable-expert-parallel \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --safetensors-load-strategy prefetch \
          --max-model-len 1048576 \
          --enable-chunked-prefill \
          --max-num-seqs 24 \
          --max-num-batched-tokens 144 \
          --gpu-memory-utilization 0.94 \
          --enable-prefix-caching \
          --limit-mm-per-prompt '{"image":7,"video":0}' \
          --mm-encoder-tp-mode data \
          --allowed-local-media-path "<LOCAL_MEDIA_DIR>" \
          --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
          --per-request-spec-decode-metrics detailed \
          --speculative-config '{"num_speculative_tokens":5,"method":"mtp","enforce_eager":false,"quantization":"ascend"}' \
          --attention-config '{"indexer_kv_dtype":"int8","hisparse_config":{"device_buffer_size":14336,"eager_host_mirror":true}}' \
          --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"finegrained_tp_config":{"lmhead_tensor_parallel_size":8},"enable_fused_mc2":0,"multistream_overlap_shared_expert":true}' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "engine_id": "1",
            "kv_port": "30800",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "HiSparseConnector",
                  "kv_role": "kv_consumer",
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "host_pool_gib": 52,
                    "tp_shared_pool": true
                  }
                },
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_consumer",
                  "kv_port": "30800",
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "sdma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 2, "pcp_size": 16, "tp_size": 1},
                    "decode": {"dp_size": 32, "pcp_size": 1, "tp_size": 1}
                  }
                }
              ]
            }
          }'
        ```

    ##### Start the Engines

    Run one command per node in separate containers. The built-in vLLM
    launcher starts all local ranks via `--data-parallel-size-local`.
    Start all four nodes before waiting for P0 and D0 to become healthy.

    1. Prefill node 0 (P0)

        ```shell
        export MODEL_PATH="<YOUR_MODEL_PATH>"
        export MMC_LOCAL_CONFIG_PATH="<PATH_TO_MMC_LOCAL_CONF>"
        bash run_a3_1m_p0.sh
        ```

    2. Prefill node 1 (P1)

        ```shell
        export MODEL_PATH="<YOUR_MODEL_PATH>"
        export MMC_LOCAL_CONFIG_PATH="<PATH_TO_MMC_LOCAL_CONF>"
        bash run_a3_1m_p1.sh
        ```

    3. Decode node 0 (D0)

        ```shell
        export MODEL_PATH="<YOUR_MODEL_PATH>"
        bash run_a3_1m_d0.sh
        ```

    4. Decode node 1 (D1)

        ```shell
        export MODEL_PATH="<YOUR_MODEL_PATH>"
        bash run_a3_1m_d1.sh
        ```

    ##### Start the Proxy

    Run the proxy on a separate host. Register only P0 and D0 because P1
    and D1 are headless.

    ```shell
    PROXY_IP="<PROXY_IP>"
    P0_IP="<P0_IP>"
    D0_IP="<D0_IP>"

    python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py \
        --host "$PROXY_IP" --port 8000 \
        --prefiller-hosts "$P0_IP" --prefiller-ports 18056 \
        --decoder-hosts "$D0_IP" --decoder-ports 18057
    ```

    Alternatively, use the MindIE-Motor Coordinator with the same two APIs.

    ```shell
    PROXY_IP="<PROXY_IP>"
    P0_IP="<P0_IP>"
    D0_IP="<D0_IP>"

    python3 -m coord \
        --host "$PROXY_IP" \
        --port 8000 \
        --dispatch-mode cdp \
        --prefill "${P0_IP}:18056" \
        --decode "${D0_IP}:18057"
    ```

    **Key Parameter Descriptions — A3 series**

    - Prefill uses one MTP token and up to 32 sequences. Decode uses five MTP tokens and up to 24 sequences per engine.
    - The Mooncake base KV ports are `30100` on Prefill and `30800` on Decode.
    - Each role uses INT8 KV cache and an INT8 indexer. Decode sets `device_buffer_size` to `14336` and `host_pool_gib` to `52`.

=== "A2 series"

    #### A2 series {: #glm54-1m-a2 }

    ##### Topology and Prerequisites

    Use eight A2 nodes with eight NPUs each. Prefill runs one DP rank per
    node with PCP8. Decode runs two DP ranks per node with TP4. Both roles
    use text-only mode and a 1,000,000-token context window.

    | Node | Global DP ranks | Local devices | HTTP ports | DP master |
    | --- | --- | --- | --- | --- |
    | P0 | 0 | 0–7 | 8000 | P0, port 29564 |
    | P1 | 1 | 0–7 | 8000 | P0, port 29564 |
    | P2 | 2 | 0–7 | 8000 | P0, port 29564 |
    | P3 | 3 | 0–7 | 8000 | P0, port 29564 |
    | D0 | 0–1 | 0–3, 4–7 | 8000, 8001 | D0, port 16600 |
    | D1 | 2–3 | 0–3, 4–7 | 8000, 8001 | D0, port 16600 |
    | D2 | 4–5 | 0–3, 4–7 | 8000, 8001 | D0, port 16600 |
    | D3 | 6–7 | 0–3, 4–7 | 8000, 8001 | D0, port 16600 |

    Replace `<P0_IP>` through `<P3_IP>` and `<D0_IP>` through `<D3_IP>` with
    the nodes' communication addresses. Each script reads its local IP and
    interface from the route to a peer on the same network.

    ##### Prepare MemCache {: #glm54-a2-memcache }

    Use the same `<META_SERVICE_IP>` in both files. Set `ubsio.disk.path` to
    the device path passed to `docker run` in [Section 4.1](#41-docker-image-installation).
    With `force_new_disk=true`, MemCache clears the device on every service start.

    `mmc-local.conf`

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:6000
    ock.mmc.log_level = info
    ock.mmc.local_service.world_size = 64
    ock.mmc.local_service.protocol = device_rdma
    ock.mmc.local_service.dram.size = 10GB
    ock.mmc.local_service.max.dram.size = 64GB
    ock.mmc.local_service.storage.enabled = true
    ubsio.disk.path = <CACHE_DEVICE>
    ubsio.mem.size_in_gb = 10
    ubsio.standalone.device_count = 8
    ubsio.standalone.force_new_disk = true
    ```

    `mmc.conf`

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
    ock.mmc.log_level = info
    ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:6000
    ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:8009
    ock.mmc.local_service.protocol = host_rdma
    ock.mmc.local_service.deployment_mode = in_process
    ock.mmc.local_service.dram.size = 1GB
    ock.mmc.meta.lease_ttl_ms = 300000
    ```

    Start the metadata service on the metadata host.

    ```shell
    export MMC_META_CONFIG_PATH="<PATH_TO_MMC_CONF>"
    python3 -c "from memcache_hybrid import MetaService; MetaService.main()"
    ```

    ##### Prepare the Scripts

    Save [`launch_online_dp.py`](#glm54-dp-launcher) alongside each node
    script. Replace `<PYTHON_INSTALL_DIR>` with the Python installation
    directory containing `bin/vllm`.

    1. Prefill node 0 (DP rank 0). Save as `run_a2_1m_p0.sh`.

        ```shell
        #!/usr/bin/env bash
        set -euo pipefail

        route=$(ip -o -4 route get "<P1_IP>")
        nic_name=$(awk '{for (i=1; i<NF; i++) if ($i=="dev") {print $(i+1); exit}}' <<< "$route")
        local_ip=$(awk '{for (i=1; i<NF; i++) if ($i=="src") {print $(i+1); exit}}' <<< "$route")

        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export USE_LIBUV=0
        export HCCL_BUFFSIZE=3072
        export HCCL_CONNECT_TIMEOUT=7200
        export HCCL_EXEC_TIMEOUT=7200
        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export OMP_NUM_THREADS=1
        export PYTHONUNBUFFERED=1
        export PYTHONDONTWRITEBYTECODE=1
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1
        export PYTHONHASHSEED=0
        export ACL_OP_INIT_MODE=1
        export ASCEND_ENABLE_USE_FABRIC_MEM=1
        export GLM54_PD_PAGEABLE_STAGING=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
        export VLLM_BATCH_INVARIANT=0
        export VLLM_SERVER_DEV_MODE=1

        PYTHON_HOME="<PYTHON_INSTALL_DIR>"
        export PATH="$PYTHON_HOME/bin:$PATH"
        export LD_LIBRARY_PATH="$PYTHON_HOME/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        pylib=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$pylib/memcache_hybrid/lib:$LD_LIBRARY_PATH"

        vllm serve "$MODEL_PATH" \
          --served-model-name "glm5.4" \
          --host 0.0.0.0 \
          --port "$2" \
          --data-parallel-size "$3" \
          --data-parallel-rank "$4" \
          --data-parallel-address "$5" \
          --data-parallel-rpc-port "$6" \
          --tensor-parallel-size "$7" \
          --language-model-only \
          --data-parallel-size-local 1 \
          --data-parallel-backend mp \
          --prefill-context-parallel-size 8 \
          --decode-context-parallel-size 1 \
          --distributed-executor-backend mp \
          --enable-expert-parallel \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --attention-config '{"indexer_kv_dtype":"int8"}' \
          --safetensors-load-strategy lazy \
          --max-num-seqs 32 \
          --max-model-len 1000000 \
          --max-num-batched-tokens 4096 \
          --gpu-memory-utilization 0.95 \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --enable-chunked-prefill \
          --enable-prefix-caching \
          --mm-encoder-tp-mode data \
          --enforce-eager \
          --reasoning-parser glm47 \
          --additional-config '{"enable_fused_mc2":0}' \
          --speculative-config '{"num_speculative_tokens":1,"method":"mtp","enforce_eager":true,"quantization":"ascend"}' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": 30800,
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_producer",
                  "kv_port": 30800,
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "device_rdma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 4, "tp_size": 1, "pcp_size": 8, "dcp_size": 1},
                    "decode": {"dp_size": 8, "tp_size": 4, "pcp_size": 1, "dcp_size": 1}
                  }
                },
                {
                  "kv_connector": "AscendStoreConnector",
                  "kv_role": "kv_producer",
                  "kv_connector_extra_config": {
                    "backend": "memcache",
                    "use_layerwise": true,
                    "enable_lookup": true,
                    "lookup_rpc_port": "0",
                    "layerwise_prefetch_layers": 4,
                    "layerwise_num_shared_buffers": 4,
                    "layerwise_independent_layers": [0]
                  }
                }
              ]
            }
          }'
        ```

    2. Prefill node 1 (DP rank 1). Save as `run_a2_1m_p1.sh`.

        ```shell
        #!/usr/bin/env bash
        set -euo pipefail

        route=$(ip -o -4 route get "<P0_IP>")
        nic_name=$(awk '{for (i=1; i<NF; i++) if ($i=="dev") {print $(i+1); exit}}' <<< "$route")
        local_ip=$(awk '{for (i=1; i<NF; i++) if ($i=="src") {print $(i+1); exit}}' <<< "$route")

        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export USE_LIBUV=0
        export HCCL_BUFFSIZE=3072
        export HCCL_CONNECT_TIMEOUT=7200
        export HCCL_EXEC_TIMEOUT=7200
        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export OMP_NUM_THREADS=1
        export PYTHONUNBUFFERED=1
        export PYTHONDONTWRITEBYTECODE=1
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1
        export PYTHONHASHSEED=0
        export ACL_OP_INIT_MODE=1
        export ASCEND_ENABLE_USE_FABRIC_MEM=1
        export GLM54_PD_PAGEABLE_STAGING=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
        export VLLM_BATCH_INVARIANT=0
        export VLLM_SERVER_DEV_MODE=1

        PYTHON_HOME="<PYTHON_INSTALL_DIR>"
        export PATH="$PYTHON_HOME/bin:$PATH"
        export LD_LIBRARY_PATH="$PYTHON_HOME/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        pylib=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$pylib/memcache_hybrid/lib:$LD_LIBRARY_PATH"

        vllm serve "$MODEL_PATH" \
          --served-model-name "glm5.4" \
          --host 0.0.0.0 \
          --port "$2" \
          --data-parallel-size "$3" \
          --data-parallel-rank "$4" \
          --data-parallel-address "$5" \
          --data-parallel-rpc-port "$6" \
          --tensor-parallel-size "$7" \
          --language-model-only \
          --data-parallel-size-local 1 \
          --data-parallel-backend mp \
          --prefill-context-parallel-size 8 \
          --decode-context-parallel-size 1 \
          --distributed-executor-backend mp \
          --enable-expert-parallel \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --attention-config '{"indexer_kv_dtype":"int8"}' \
          --safetensors-load-strategy lazy \
          --max-num-seqs 32 \
          --max-model-len 1000000 \
          --max-num-batched-tokens 4096 \
          --gpu-memory-utilization 0.95 \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --enable-chunked-prefill \
          --enable-prefix-caching \
          --mm-encoder-tp-mode data \
          --enforce-eager \
          --reasoning-parser glm47 \
          --additional-config '{"enable_fused_mc2":0}' \
          --speculative-config '{"num_speculative_tokens":1,"method":"mtp","enforce_eager":true,"quantization":"ascend"}' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": 30800,
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_producer",
                  "kv_port": 30800,
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "device_rdma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 4, "tp_size": 1, "pcp_size": 8, "dcp_size": 1},
                    "decode": {"dp_size": 8, "tp_size": 4, "pcp_size": 1, "dcp_size": 1}
                  }
                },
                {
                  "kv_connector": "AscendStoreConnector",
                  "kv_role": "kv_producer",
                  "kv_connector_extra_config": {
                    "backend": "memcache",
                    "use_layerwise": true,
                    "enable_lookup": true,
                    "lookup_rpc_port": "0",
                    "layerwise_prefetch_layers": 4,
                    "layerwise_num_shared_buffers": 4,
                    "layerwise_independent_layers": [0]
                  }
                }
              ]
            }
          }'
        ```

    3. Prefill node 2 (DP rank 2). Save as `run_a2_1m_p2.sh`.

        ```shell
        #!/usr/bin/env bash
        set -euo pipefail

        route=$(ip -o -4 route get "<P0_IP>")
        nic_name=$(awk '{for (i=1; i<NF; i++) if ($i=="dev") {print $(i+1); exit}}' <<< "$route")
        local_ip=$(awk '{for (i=1; i<NF; i++) if ($i=="src") {print $(i+1); exit}}' <<< "$route")

        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export USE_LIBUV=0
        export HCCL_BUFFSIZE=3072
        export HCCL_CONNECT_TIMEOUT=7200
        export HCCL_EXEC_TIMEOUT=7200
        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export OMP_NUM_THREADS=1
        export PYTHONUNBUFFERED=1
        export PYTHONDONTWRITEBYTECODE=1
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1
        export PYTHONHASHSEED=0
        export ACL_OP_INIT_MODE=1
        export ASCEND_ENABLE_USE_FABRIC_MEM=1
        export GLM54_PD_PAGEABLE_STAGING=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
        export VLLM_BATCH_INVARIANT=0
        export VLLM_SERVER_DEV_MODE=1

        PYTHON_HOME="<PYTHON_INSTALL_DIR>"
        export PATH="$PYTHON_HOME/bin:$PATH"
        export LD_LIBRARY_PATH="$PYTHON_HOME/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        pylib=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$pylib/memcache_hybrid/lib:$LD_LIBRARY_PATH"

        vllm serve "$MODEL_PATH" \
          --served-model-name "glm5.4" \
          --host 0.0.0.0 \
          --port "$2" \
          --data-parallel-size "$3" \
          --data-parallel-rank "$4" \
          --data-parallel-address "$5" \
          --data-parallel-rpc-port "$6" \
          --tensor-parallel-size "$7" \
          --language-model-only \
          --data-parallel-size-local 1 \
          --data-parallel-backend mp \
          --prefill-context-parallel-size 8 \
          --decode-context-parallel-size 1 \
          --distributed-executor-backend mp \
          --enable-expert-parallel \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --attention-config '{"indexer_kv_dtype":"int8"}' \
          --safetensors-load-strategy lazy \
          --max-num-seqs 32 \
          --max-model-len 1000000 \
          --max-num-batched-tokens 4096 \
          --gpu-memory-utilization 0.95 \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --enable-chunked-prefill \
          --enable-prefix-caching \
          --mm-encoder-tp-mode data \
          --enforce-eager \
          --reasoning-parser glm47 \
          --additional-config '{"enable_fused_mc2":0}' \
          --speculative-config '{"num_speculative_tokens":1,"method":"mtp","enforce_eager":true,"quantization":"ascend"}' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": 30800,
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_producer",
                  "kv_port": 30800,
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "device_rdma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 4, "tp_size": 1, "pcp_size": 8, "dcp_size": 1},
                    "decode": {"dp_size": 8, "tp_size": 4, "pcp_size": 1, "dcp_size": 1}
                  }
                },
                {
                  "kv_connector": "AscendStoreConnector",
                  "kv_role": "kv_producer",
                  "kv_connector_extra_config": {
                    "backend": "memcache",
                    "use_layerwise": true,
                    "enable_lookup": true,
                    "lookup_rpc_port": "0",
                    "layerwise_prefetch_layers": 4,
                    "layerwise_num_shared_buffers": 4,
                    "layerwise_independent_layers": [0]
                  }
                }
              ]
            }
          }'
        ```

    4. Prefill node 3 (DP rank 3). Save as `run_a2_1m_p3.sh`.

        ```shell
        #!/usr/bin/env bash
        set -euo pipefail

        route=$(ip -o -4 route get "<P0_IP>")
        nic_name=$(awk '{for (i=1; i<NF; i++) if ($i=="dev") {print $(i+1); exit}}' <<< "$route")
        local_ip=$(awk '{for (i=1; i<NF; i++) if ($i=="src") {print $(i+1); exit}}' <<< "$route")

        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export USE_LIBUV=0
        export HCCL_BUFFSIZE=3072
        export HCCL_CONNECT_TIMEOUT=7200
        export HCCL_EXEC_TIMEOUT=7200
        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export OMP_NUM_THREADS=1
        export PYTHONUNBUFFERED=1
        export PYTHONDONTWRITEBYTECODE=1
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1
        export PYTHONHASHSEED=0
        export ACL_OP_INIT_MODE=1
        export ASCEND_ENABLE_USE_FABRIC_MEM=1
        export GLM54_PD_PAGEABLE_STAGING=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
        export VLLM_BATCH_INVARIANT=0
        export VLLM_SERVER_DEV_MODE=1

        PYTHON_HOME="<PYTHON_INSTALL_DIR>"
        export PATH="$PYTHON_HOME/bin:$PATH"
        export LD_LIBRARY_PATH="$PYTHON_HOME/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        pylib=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$pylib/memcache_hybrid/lib:$LD_LIBRARY_PATH"

        vllm serve "$MODEL_PATH" \
          --served-model-name "glm5.4" \
          --host 0.0.0.0 \
          --port "$2" \
          --data-parallel-size "$3" \
          --data-parallel-rank "$4" \
          --data-parallel-address "$5" \
          --data-parallel-rpc-port "$6" \
          --tensor-parallel-size "$7" \
          --language-model-only \
          --data-parallel-size-local 1 \
          --data-parallel-backend mp \
          --prefill-context-parallel-size 8 \
          --decode-context-parallel-size 1 \
          --distributed-executor-backend mp \
          --enable-expert-parallel \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --attention-config '{"indexer_kv_dtype":"int8"}' \
          --safetensors-load-strategy lazy \
          --max-num-seqs 32 \
          --max-model-len 1000000 \
          --max-num-batched-tokens 4096 \
          --gpu-memory-utilization 0.95 \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --enable-chunked-prefill \
          --enable-prefix-caching \
          --mm-encoder-tp-mode data \
          --enforce-eager \
          --reasoning-parser glm47 \
          --additional-config '{"enable_fused_mc2":0}' \
          --speculative-config '{"num_speculative_tokens":1,"method":"mtp","enforce_eager":true,"quantization":"ascend"}' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": 30800,
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_producer",
                  "kv_port": 30800,
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "device_rdma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 4, "tp_size": 1, "pcp_size": 8, "dcp_size": 1},
                    "decode": {"dp_size": 8, "tp_size": 4, "pcp_size": 1, "dcp_size": 1}
                  }
                },
                {
                  "kv_connector": "AscendStoreConnector",
                  "kv_role": "kv_producer",
                  "kv_connector_extra_config": {
                    "backend": "memcache",
                    "use_layerwise": true,
                    "enable_lookup": true,
                    "lookup_rpc_port": "0",
                    "layerwise_prefetch_layers": 4,
                    "layerwise_num_shared_buffers": 4,
                    "layerwise_independent_layers": [0]
                  }
                }
              ]
            }
          }'
        ```

    5. Decode node 0 (DP ranks 0–1). Save as `run_a2_1m_d0.sh`.

        ```shell
        #!/usr/bin/env bash
        set -euo pipefail

        route=$(ip -o -4 route get "<D1_IP>")
        nic_name=$(awk '{for (i=1; i<NF; i++) if ($i=="dev") {print $(i+1); exit}}' <<< "$route")
        local_ip=$(awk '{for (i=1; i<NF; i++) if ($i=="src") {print $(i+1); exit}}' <<< "$route")

        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export USE_LIBUV=0
        export HCCL_BUFFSIZE=3072
        export HCCL_CONNECT_TIMEOUT=7200
        export HCCL_EXEC_TIMEOUT=7200
        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export OMP_NUM_THREADS=1
        export PYTHONUNBUFFERED=1
        export PYTHONDONTWRITEBYTECODE=1
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1
        export PYTHONHASHSEED=0
        export ACL_OP_INIT_MODE=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export VLLM_ENGINE_READY_TIMEOUT_S=7200
        export HCCL_INTRA_ROCE_ENABLE=1
        export MF_HOST_SHM_USE_MEMFD=1

        PYTHON_HOME="<PYTHON_INSTALL_DIR>"
        export PATH="$PYTHON_HOME/bin:$PATH"
        export LD_LIBRARY_PATH="$PYTHON_HOME/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        pylib=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$pylib/memcache_hybrid/lib:$LD_LIBRARY_PATH"

        vllm serve "$MODEL_PATH" \
          --served-model-name "glm5.4" \
          --host 0.0.0.0 \
          --port "$2" \
          --data-parallel-size "$3" \
          --data-parallel-rank "$4" \
          --data-parallel-address "$5" \
          --data-parallel-rpc-port "$6" \
          --tensor-parallel-size "$7" \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 1 \
          --distributed-executor-backend mp \
          --enable-expert-parallel \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --language-model-only \
          --safetensors-load-strategy lazy \
          --max-num-seqs 48 \
          --max-model-len 1000000 \
          --max-num-batched-tokens 288 \
          --gpu-memory-utilization 0.95 \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --enable-chunked-prefill \
          --enable-prefix-caching \
          --mm-encoder-tp-mode data \
          --reasoning-parser glm47 \
          --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
          --speculative-config '{"num_speculative_tokens":3,"method":"mtp","enforce_eager":false,"quantization":"ascend"}' \
          --attention-config '{"hisparse_config":{"device_buffer_size":13056,"eager_host_mirror":true},"indexer_kv_dtype":"int8"}' \
          --additional-config '{"enable_fused_mc2":0,"multistream_overlap_shared_expert":true}' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "HiSparseConnector",
                  "kv_role": "kv_consumer",
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "host_pool_gib": 50,
                    "tp_shared_pool": true
                  }
                },
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_consumer",
                  "kv_port": 31800,
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "device_rdma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 4, "tp_size": 1, "pcp_size": 8, "dcp_size": 1},
                    "decode": {"dp_size": 8, "tp_size": 4, "pcp_size": 1, "dcp_size": 1}
                  }
                }
              ]
            }
          }'
        ```

    6. Decode node 1 (DP ranks 2–3). Save as `run_a2_1m_d1.sh`.

        ```shell
        #!/usr/bin/env bash
        set -euo pipefail

        route=$(ip -o -4 route get "<D0_IP>")
        nic_name=$(awk '{for (i=1; i<NF; i++) if ($i=="dev") {print $(i+1); exit}}' <<< "$route")
        local_ip=$(awk '{for (i=1; i<NF; i++) if ($i=="src") {print $(i+1); exit}}' <<< "$route")

        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export USE_LIBUV=0
        export HCCL_BUFFSIZE=3072
        export HCCL_CONNECT_TIMEOUT=7200
        export HCCL_EXEC_TIMEOUT=7200
        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export OMP_NUM_THREADS=1
        export PYTHONUNBUFFERED=1
        export PYTHONDONTWRITEBYTECODE=1
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1
        export PYTHONHASHSEED=0
        export ACL_OP_INIT_MODE=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export VLLM_ENGINE_READY_TIMEOUT_S=7200
        export HCCL_INTRA_ROCE_ENABLE=1
        export MF_HOST_SHM_USE_MEMFD=1

        PYTHON_HOME="<PYTHON_INSTALL_DIR>"
        export PATH="$PYTHON_HOME/bin:$PATH"
        export LD_LIBRARY_PATH="$PYTHON_HOME/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        pylib=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$pylib/memcache_hybrid/lib:$LD_LIBRARY_PATH"

        vllm serve "$MODEL_PATH" \
          --served-model-name "glm5.4" \
          --host 0.0.0.0 \
          --port "$2" \
          --data-parallel-size "$3" \
          --data-parallel-rank "$4" \
          --data-parallel-address "$5" \
          --data-parallel-rpc-port "$6" \
          --tensor-parallel-size "$7" \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 1 \
          --distributed-executor-backend mp \
          --enable-expert-parallel \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --language-model-only \
          --safetensors-load-strategy lazy \
          --max-num-seqs 48 \
          --max-model-len 1000000 \
          --max-num-batched-tokens 288 \
          --gpu-memory-utilization 0.95 \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --enable-chunked-prefill \
          --enable-prefix-caching \
          --mm-encoder-tp-mode data \
          --reasoning-parser glm47 \
          --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
          --speculative-config '{"num_speculative_tokens":3,"method":"mtp","enforce_eager":false,"quantization":"ascend"}' \
          --attention-config '{"hisparse_config":{"device_buffer_size":13056,"eager_host_mirror":true},"indexer_kv_dtype":"int8"}' \
          --additional-config '{"enable_fused_mc2":0,"multistream_overlap_shared_expert":true}' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "HiSparseConnector",
                  "kv_role": "kv_consumer",
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "host_pool_gib": 50,
                    "tp_shared_pool": true
                  }
                },
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_consumer",
                  "kv_port": 31800,
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "device_rdma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 4, "tp_size": 1, "pcp_size": 8, "dcp_size": 1},
                    "decode": {"dp_size": 8, "tp_size": 4, "pcp_size": 1, "dcp_size": 1}
                  }
                }
              ]
            }
          }'
        ```

    7. Decode node 2 (DP ranks 4–5). Save as `run_a2_1m_d2.sh`.

        ```shell
        #!/usr/bin/env bash
        set -euo pipefail

        route=$(ip -o -4 route get "<D0_IP>")
        nic_name=$(awk '{for (i=1; i<NF; i++) if ($i=="dev") {print $(i+1); exit}}' <<< "$route")
        local_ip=$(awk '{for (i=1; i<NF; i++) if ($i=="src") {print $(i+1); exit}}' <<< "$route")

        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export USE_LIBUV=0
        export HCCL_BUFFSIZE=3072
        export HCCL_CONNECT_TIMEOUT=7200
        export HCCL_EXEC_TIMEOUT=7200
        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export OMP_NUM_THREADS=1
        export PYTHONUNBUFFERED=1
        export PYTHONDONTWRITEBYTECODE=1
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1
        export PYTHONHASHSEED=0
        export ACL_OP_INIT_MODE=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export VLLM_ENGINE_READY_TIMEOUT_S=7200
        export HCCL_INTRA_ROCE_ENABLE=1
        export MF_HOST_SHM_USE_MEMFD=1

        PYTHON_HOME="<PYTHON_INSTALL_DIR>"
        export PATH="$PYTHON_HOME/bin:$PATH"
        export LD_LIBRARY_PATH="$PYTHON_HOME/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        pylib=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$pylib/memcache_hybrid/lib:$LD_LIBRARY_PATH"

        vllm serve "$MODEL_PATH" \
          --served-model-name "glm5.4" \
          --host 0.0.0.0 \
          --port "$2" \
          --data-parallel-size "$3" \
          --data-parallel-rank "$4" \
          --data-parallel-address "$5" \
          --data-parallel-rpc-port "$6" \
          --tensor-parallel-size "$7" \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 1 \
          --distributed-executor-backend mp \
          --enable-expert-parallel \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --language-model-only \
          --safetensors-load-strategy lazy \
          --max-num-seqs 48 \
          --max-model-len 1000000 \
          --max-num-batched-tokens 288 \
          --gpu-memory-utilization 0.95 \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --enable-chunked-prefill \
          --enable-prefix-caching \
          --mm-encoder-tp-mode data \
          --reasoning-parser glm47 \
          --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
          --speculative-config '{"num_speculative_tokens":3,"method":"mtp","enforce_eager":false,"quantization":"ascend"}' \
          --attention-config '{"hisparse_config":{"device_buffer_size":13056,"eager_host_mirror":true},"indexer_kv_dtype":"int8"}' \
          --additional-config '{"enable_fused_mc2":0,"multistream_overlap_shared_expert":true}' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "HiSparseConnector",
                  "kv_role": "kv_consumer",
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "host_pool_gib": 50,
                    "tp_shared_pool": true
                  }
                },
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_consumer",
                  "kv_port": 31800,
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "device_rdma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 4, "tp_size": 1, "pcp_size": 8, "dcp_size": 1},
                    "decode": {"dp_size": 8, "tp_size": 4, "pcp_size": 1, "dcp_size": 1}
                  }
                }
              ]
            }
          }'
        ```

    8. Decode node 3 (DP ranks 6–7). Save as `run_a2_1m_d3.sh`.

        ```shell
        #!/usr/bin/env bash
        set -euo pipefail

        route=$(ip -o -4 route get "<D0_IP>")
        nic_name=$(awk '{for (i=1; i<NF; i++) if ($i=="dev") {print $(i+1); exit}}' <<< "$route")
        local_ip=$(awk '{for (i=1; i<NF; i++) if ($i=="src") {print $(i+1); exit}}' <<< "$route")

        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export USE_LIBUV=0
        export HCCL_BUFFSIZE=3072
        export HCCL_CONNECT_TIMEOUT=7200
        export HCCL_EXEC_TIMEOUT=7200
        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export OMP_NUM_THREADS=1
        export PYTHONUNBUFFERED=1
        export PYTHONDONTWRITEBYTECODE=1
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1
        export PYTHONHASHSEED=0
        export ACL_OP_INIT_MODE=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export VLLM_ENGINE_READY_TIMEOUT_S=7200
        export HCCL_INTRA_ROCE_ENABLE=1
        export MF_HOST_SHM_USE_MEMFD=1

        PYTHON_HOME="<PYTHON_INSTALL_DIR>"
        export PATH="$PYTHON_HOME/bin:$PATH"
        export LD_LIBRARY_PATH="$PYTHON_HOME/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        pylib=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$pylib/memcache_hybrid/lib:$LD_LIBRARY_PATH"

        vllm serve "$MODEL_PATH" \
          --served-model-name "glm5.4" \
          --host 0.0.0.0 \
          --port "$2" \
          --data-parallel-size "$3" \
          --data-parallel-rank "$4" \
          --data-parallel-address "$5" \
          --data-parallel-rpc-port "$6" \
          --tensor-parallel-size "$7" \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 1 \
          --distributed-executor-backend mp \
          --enable-expert-parallel \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --language-model-only \
          --safetensors-load-strategy lazy \
          --max-num-seqs 48 \
          --max-model-len 1000000 \
          --max-num-batched-tokens 288 \
          --gpu-memory-utilization 0.95 \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --enable-chunked-prefill \
          --enable-prefix-caching \
          --mm-encoder-tp-mode data \
          --reasoning-parser glm47 \
          --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
          --speculative-config '{"num_speculative_tokens":3,"method":"mtp","enforce_eager":false,"quantization":"ascend"}' \
          --attention-config '{"hisparse_config":{"device_buffer_size":13056,"eager_host_mirror":true},"indexer_kv_dtype":"int8"}' \
          --additional-config '{"enable_fused_mc2":0,"multistream_overlap_shared_expert":true}' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "HiSparseConnector",
                  "kv_role": "kv_consumer",
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "host_pool_gib": 50,
                    "tp_shared_pool": true
                  }
                },
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_consumer",
                  "kv_port": 31800,
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "device_rdma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 4, "tp_size": 1, "pcp_size": 8, "dcp_size": 1},
                    "decode": {"dp_size": 8, "tp_size": 4, "pcp_size": 1, "dcp_size": 1}
                  }
                }
              ]
            }
          }'
        ```

    ##### Start the Engines

    Run each command in its node's container. Start all eight nodes before
    waiting for the APIs to become healthy.

    1. Prefill node 0 (DP rank 0)

        ```shell
        export MODEL_PATH="<YOUR_MODEL_PATH>"
        export MMC_LOCAL_CONFIG_PATH="<PATH_TO_MMC_LOCAL_CONF>"
        P0_IP="<P0_IP>"
        python3 launch_online_dp.py \
            --script ./run_a2_1m_p0.sh \
            --dp-size 4 --dp-size-local 1 --dp-rank-start 0 \
            --dp-address "$P0_IP" --dp-rpc-port 29564 \
            --tp-size 1 --pcp-size 8 --pp-size 1 --vllm-start-port 8000
        ```

    2. Prefill node 1 (DP rank 1)

        ```shell
        export MODEL_PATH="<YOUR_MODEL_PATH>"
        export MMC_LOCAL_CONFIG_PATH="<PATH_TO_MMC_LOCAL_CONF>"
        P0_IP="<P0_IP>"
        python3 launch_online_dp.py \
            --script ./run_a2_1m_p1.sh \
            --dp-size 4 --dp-size-local 1 --dp-rank-start 1 \
            --dp-address "$P0_IP" --dp-rpc-port 29564 \
            --tp-size 1 --pcp-size 8 --pp-size 1 --vllm-start-port 8000
        ```

    3. Prefill node 2 (DP rank 2)

        ```shell
        export MODEL_PATH="<YOUR_MODEL_PATH>"
        export MMC_LOCAL_CONFIG_PATH="<PATH_TO_MMC_LOCAL_CONF>"
        P0_IP="<P0_IP>"
        python3 launch_online_dp.py \
            --script ./run_a2_1m_p2.sh \
            --dp-size 4 --dp-size-local 1 --dp-rank-start 2 \
            --dp-address "$P0_IP" --dp-rpc-port 29564 \
            --tp-size 1 --pcp-size 8 --pp-size 1 --vllm-start-port 8000
        ```

    4. Prefill node 3 (DP rank 3)

        ```shell
        export MODEL_PATH="<YOUR_MODEL_PATH>"
        export MMC_LOCAL_CONFIG_PATH="<PATH_TO_MMC_LOCAL_CONF>"
        P0_IP="<P0_IP>"
        python3 launch_online_dp.py \
            --script ./run_a2_1m_p3.sh \
            --dp-size 4 --dp-size-local 1 --dp-rank-start 3 \
            --dp-address "$P0_IP" --dp-rpc-port 29564 \
            --tp-size 1 --pcp-size 8 --pp-size 1 --vllm-start-port 8000
        ```

    5. Decode node 0 (DP ranks 0–1)

        ```shell
        export MODEL_PATH="<YOUR_MODEL_PATH>"
        export MMC_LOCAL_CONFIG_PATH="<PATH_TO_MMC_LOCAL_CONF>"
        D0_IP="<D0_IP>"
        python3 launch_online_dp.py \
            --script ./run_a2_1m_d0.sh \
            --dp-size 8 --dp-size-local 2 --dp-rank-start 0 \
            --dp-address "$D0_IP" --dp-rpc-port 16600 \
            --tp-size 4 --pcp-size 1 --pp-size 1 --vllm-start-port 8000
        ```

    6. Decode node 1 (DP ranks 2–3)

        ```shell
        export MODEL_PATH="<YOUR_MODEL_PATH>"
        export MMC_LOCAL_CONFIG_PATH="<PATH_TO_MMC_LOCAL_CONF>"
        D0_IP="<D0_IP>"
        python3 launch_online_dp.py \
            --script ./run_a2_1m_d1.sh \
            --dp-size 8 --dp-size-local 2 --dp-rank-start 2 \
            --dp-address "$D0_IP" --dp-rpc-port 16600 \
            --tp-size 4 --pcp-size 1 --pp-size 1 --vllm-start-port 8000
        ```

    7. Decode node 2 (DP ranks 4–5)

        ```shell
        export MODEL_PATH="<YOUR_MODEL_PATH>"
        export MMC_LOCAL_CONFIG_PATH="<PATH_TO_MMC_LOCAL_CONF>"
        D0_IP="<D0_IP>"
        python3 launch_online_dp.py \
            --script ./run_a2_1m_d2.sh \
            --dp-size 8 --dp-size-local 2 --dp-rank-start 4 \
            --dp-address "$D0_IP" --dp-rpc-port 16600 \
            --tp-size 4 --pcp-size 1 --pp-size 1 --vllm-start-port 8000
        ```

    8. Decode node 3 (DP ranks 6–7)

        ```shell
        export MODEL_PATH="<YOUR_MODEL_PATH>"
        export MMC_LOCAL_CONFIG_PATH="<PATH_TO_MMC_LOCAL_CONF>"
        D0_IP="<D0_IP>"
        python3 launch_online_dp.py \
            --script ./run_a2_1m_d3.sh \
            --dp-size 8 --dp-size-local 2 --dp-rank-start 6 \
            --dp-address "$D0_IP" --dp-rpc-port 16600 \
            --tp-size 4 --pcp-size 1 --pp-size 1 --vllm-start-port 8000
        ```

    ##### Start the Proxy

    Register all four Prefill APIs and eight Decode APIs on a separate proxy host.

    ```shell
    PROXY_IP="<PROXY_IP>"
    P0_IP="<P0_IP>"
    P1_IP="<P1_IP>"
    P2_IP="<P2_IP>"
    P3_IP="<P3_IP>"
    D0_IP="<D0_IP>"
    D1_IP="<D1_IP>"
    D2_IP="<D2_IP>"
    D3_IP="<D3_IP>"

    python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py \
        --host "$PROXY_IP" --port 8000 \
        --prefiller-hosts "$P0_IP" "$P1_IP" "$P2_IP" "$P3_IP" \
        --prefiller-ports 8000 8000 8000 8000 \
        --decoder-hosts "$D0_IP" "$D0_IP" "$D1_IP" "$D1_IP" \
            "$D2_IP" "$D2_IP" "$D3_IP" "$D3_IP" \
        --decoder-ports 8000 8001 8000 8001 8000 8001 8000 8001
    ```

    Alternatively, use the MindIE-Motor Coordinator with one DP group per role.

    ```shell
    PROXY_IP="<PROXY_IP>"
    P0_IP="<P0_IP>"
    P1_IP="<P1_IP>"
    P2_IP="<P2_IP>"
    P3_IP="<P3_IP>"
    D0_IP="<D0_IP>"
    D1_IP="<D1_IP>"
    D2_IP="<D2_IP>"
    D3_IP="<D3_IP>"

    python3 -m coord \
        --host "$PROXY_IP" \
        --port 8000 \
        --dispatch-mode cdp \
        --prefill "${P0_IP}:8000;${P1_IP}:8000;${P2_IP}:8000;${P3_IP}:8000" \
        --decode "${D0_IP}:8000,8001;${D1_IP}:8000,8001;${D2_IP}:8000,8001;${D3_IP}:8000,8001"
    ```

    **Key Parameter Descriptions — A2 series**

    - Prefill uses one MTP token and up to 32 sequences. Decode uses three MTP tokens and up to 48 sequences per engine.
    - The Mooncake base KV ports are `30800` on Prefill and `31800` on Decode.
    - MemCache uses port `5000` for metadata, `6000` for the configuration store and `8009` for metrics.

If an engine fails to start, check the visible NPUs and the DP master
address for that role. If KV transfer stalls, check that each Decode node
can reach the proxy callback ports and that the proxy lists only active
API endpoints. See the [public FAQs](../../faqs.md) for troubleshooting.

## 6 Functional Verification {: #6-functional-verification }

Send a completion request to the proxy for your platform.

=== "950DT products"

    ```shell
    BASE_URL="http://<PROXY_IP>:8000"
    curl --fail-with-body -sS -i "$BASE_URL/v1/completions" \
        -H "Content-Type: application/json" \
        -d '{
            "model": "glm54",
            "prompt": "The future of AI is",
            "max_tokens": 50,
            "temperature": 0
        }'
    ```

=== "A3 series"

    ```shell
    BASE_URL="http://<PROXY_IP>:8000"
    curl --fail-with-body -sS -i "$BASE_URL/v1/completions" \
        -H "Content-Type: application/json" \
        -d '{
            "model": "glm5.4",
            "prompt": "The future of AI is",
            "max_tokens": 50,
            "temperature": 0
        }'
    ```

=== "A2 series"

    ```shell
    BASE_URL="http://<PROXY_IP>:8000"
    curl --fail-with-body -sS -i "$BASE_URL/v1/completions" \
        -H "Content-Type: application/json" \
        -d '{
            "model": "glm5.4",
            "prompt": "The future of AI is",
            "max_tokens": 50,
            "temperature": 0
        }'
    ```

Check for HTTP 200, generated text in `choices[0].text` and token counts
in `usage`. Check the Prefill and Decode logs for successful KV transfer.
Repeat a request with the same prefix and check that MemCache stores the
prefix on the first request and finds it on the next one.

## 7 Accuracy Evaluation

### 7.1 Using AISBench

Follow [Using AISBench](../../developer_guide/evaluation/using_ais_bench.md)
and point the client at the proxy. Use `glm54` on 950DT products and `glm5.4` on A3 and A2.

### 7.2 GLM-5.4 PD Reference

Each platform used 64 NPUs for PD disaggregation with vLLM Ascend.
The generation settings were `temperature=1`, `top_p=0.95` and
`reasoning_effort="max"`.

| Dataset | Model | Hardware | Deployment | NPUs | Accuracy (%) |
| --- | --- | --- | --- | ---: | ---: |
| GPQA | GLM-5.4 | 950DT products | PD disaggregation | 64 | 90.40 |
| GPQA | GLM-5.4 | A3 | PD disaggregation | 64 | 90.91 |
| GPQA | GLM-5.4 | A2 | PD disaggregation | 64 | 89.39 |
| AIME 2026 | GLM-5.4 | 950DT products | PD disaggregation | 64 | 93.33 |
| AIME 2026 | GLM-5.4 | A3 | PD disaggregation | 64 | 93.33 |
| AIME 2026 | GLM-5.4 | A2 | PD disaggregation | 64 | 93.33 |
| MMMU-Pro | GLM-5.4 | 950DT products | PD disaggregation | 64 | 83.41 |

The 950DT evaluation
used 64 NPUs, while the [950DT deployment example](#glm54-1m-950dt)
in Section 5 uses 32 NPUs across four nodes.

### 7.3 GLM Verify Validation Records

GLM Verify, Zhipu's official accuracy tool, showed that GLM-5.4 on
950DT products matched the official reference. For both short and long
questions, first-token agreement was 100% for Top-1 and above 80% for
Top-5. The long-trajectory check passed.

## 8 Performance Evaluation

### 8.1 Using AISBench

Use the [AISBench performance evaluation procedure](../../developer_guide/evaluation/using_ais_bench.md#execute-performance-evaluation).
Record input length, output length, concurrency and prefix reuse for each run.

### 8.2 Using vLLM Benchmark

Run `vllm bench serve` against the proxy on port `8000`. Set the served
model name to `glm54` on 950DT products or `glm5.4` on A3 and A2. Use the same
request distribution across runs and report time to first token,
inter-token latency and throughput separately for each platform.

## 9 Performance Tuning

### 9.1 Recommended Configurations {: #91-detailed-node-configuration }

These reference settings apply to the 1M deployments in [Section 5](#5-online-service-deployment).
They are not globally optimal. Tune them for your hardware and workload
using [Section 9.2](#92-performance-workloads). Sequence and batched-token
limits apply to each engine.

| Platform | Context | Role | DP | TP | PCP | Max sequences | Batched tokens | Memory utilization | MTP tokens |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 950DT products | 1M | Prefill | 2 | 1 | 8 | 32 | 16,384 | 0.90 | 1 |
| 950DT products | 1M | Decode | 16 | 1 | 1 | 60 | 360 | 0.92 | 5 |
| A3 | 1M | Prefill | 2 | 1 | 16 | 32 | 16,384 | 0.95 | 1 |
| A3 | 1M | Decode | 32 | 1 | 1 | 24 | 144 | 0.94 | 5 |
| A2 | 1M | Prefill | 4 | 1 | 8 | 32 | 4,096 | 0.95 | 1 |
| A2 | 1M | Decode | 8 | 4 | 1 | 48 | 288 | 0.95 | 3 |

The [A3 1M configuration](#glm54-1m-a3) uses layerwise Mooncake transfer
over MemFabric `sdma`. Prefill uses a standalone MemCache pool with
`256GB` of DRAM per standalone service and `0GB` per vLLM client.
Decode sets `host_pool_gib` to `52` and `device_buffer_size` to `14336`.

The [A2 1M configuration](#glm54-1m-a2) sets `--max-model-len` to `1000000`
on both roles and uses layerwise Mooncake transfer over MemFabric `device_rdma`.
Prefill uses four shared MemCache buffers and prefetches four layers.
Decode shares a 50 GiB HiSparse host pool across each TP4 group
(`tp_shared_pool=true`) and sets `device_buffer_size` to `13056` with
`eager_host_mirror=true`.

### 9.2 Tuning Guidelines {: #92-performance-workloads }

On 950DT products, set `--max-model-len` to `135000` for 135K or `1048576`
for 1M on both Prefill and Decode. Reserve room for generated tokens within
this limit.
The two profiles also differ in how they transfer and store the KV cache.

| Setting | 135K | 1M |
| --- | --- | --- |
| Prefill connectors | `MooncakeConnectorV2` | `MooncakeConnectorV2` and `AscendStoreConnector` for MemCache |
| Decode connectors | `MooncakeConnectorV2` | `HiSparseConnector` followed by `MooncakeConnectorV2` |
| HiSparse host pool per Decode rank | Disabled | 60 GiB |
| 950DT Prefill `--additional-config` | `"weight_nz_mode": 0` | `"enable_pcp_o_proj_weight_sharding": false` |

Both 950DT profiles use layerwise transfer and the same proxy. For 135K,
raise Prefill `--max-num-seqs` from 32 to 500 and `--gpu-memory-utilization`
from 0.90 to 0.95. Reduce Decode `num_speculative_tokens` from 5 to 3 in
`--speculative-config`.

Measure cold and repeated prefixes separately. For 1M, monitor both host
and device memory on D0 and D1.

## 10 FAQ

For common installation issues, see the [public FAQs](../../faqs.md).

### Q: Which BIOS version does HiSparse require on A3?

The [A3 1M HiSparse configuration](#glm54-1m-a3) requires BIOS 32.85 or later
only on systems with less than 3 TB of host memory per node. On these systems,
if the BIOS version is earlier than 32.85, use Decode Context Parallelism (DCP)
without HiSparse to support a 1M context.

Systems with 3 TB or more of host memory per node are exempt from this BIOS requirement.

If you need to upgrade the BIOS, restart the server after applying the BIOS patch.
In the BIOS menu, set `Advance/Memory Configuration/MSD Base Address Adjust`
to `enable` to apply the new DRAM address space configuration.
For upgrade instructions and steps to verify that the change took effect, see the
[MemCache guide for A3 systems](https://gitcode.com/Ascend/memcache/wiki/MemCache%E6%89%A9%E5%A4%A7A3%E5%8F%AF%E7%94%A8%E5%86%85%E5%AD%98%E7%A9%BA%E9%97%B4.md#32-%E9%80%9A%E8%BF%87ibmc%E5%8D%87%E7%BA%A7bios%E8%A1%A5%E4%B8%81).

### Q: How do I enable function calling for GLM-5.4?

The scripts for 950DT products set
`--enable-auto-tool-choice`, `--tool-call-parser glm47` and
`--reasoning-parser glm47`. The A3 1M scripts omit these flags.
The A2 scripts set only `--reasoning-parser glm47`.

### Q: Which quantization settings match the GLM-5.4 checkpoint?

On A3 and A2, use the INT8 checkpoint with INT8 KV cache and indexer. On 950DT products,
use `--quantization mxfp8` with the [GLM-5.4 checkpoint](#31-model-weight). The KV
cache uses FP8 and the indexer uses MXFP8 on both Prefill and Decode.

### Q: Can thinking be disabled for GLM-5.4?

The examples do not establish whether the checkpoints support disabling thinking.
