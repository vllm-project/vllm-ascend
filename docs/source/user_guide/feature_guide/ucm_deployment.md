# UCM Deployment

## Feature Introduction

[Unified Cache Manager (UCM)](https://github.com/ModelEngine-Group/unified-cache-management) is a unified external KV cache and multimodal encoder cache layer between inference engines and external storage. By offloading and reusing KV blocks across a three-tier hierarchy (`HBM -> DRAM -> Storage Backend`) and caching multimodal encoder outputs, UCM breaks device memory capacity limits, persists cache across restarts, and significantly reduces Time To First Token (TTFT) on repeated-prefix and repeated-media workloads.

!!! info "Document Baseline"
    - **UCM Version**: `v0.11.0`
    - **vLLM Ascend Version**: `release/0.34.0`

| Core Function | Description |
| --- | --- |
| **KV Cache Prefix Caching** | Persists and reuses KV cache blocks across requests, instances, and restarts via `UCMConnector` and `UcmPipelineStore` (`Cache\|Posix`). |
| **Multimodal Encoder Cache Reuse** | Offloads and reuses multimodal encoder (ViT) outputs via `UCMECConnector` to skip redundant media encoding in single-instance (`ec_both`) or EPD disaggregated deployments. |

### Usage Scenarios

| Scenario | Deployment Mode | Applicable Conditions |
| --- | --- | --- |
| **PD-Mixed Deployment** | Single-node colocated (`UCMConnector`, `kv_role: kv_both`) | Standard serving workloads with shared prefixes or multi-turn dialogue requiring external KV cache capacity and persistence. |
| **PD Disaggregation Deployment** | Disaggregated 1P1D (`MultiConnector` chaining `MooncakeConnectorV2` + `UCMConnector` on Prefill) | Prefill-Decode disaggregated clusters where Prefill reuses external prefix cache while Decode receives KV directly over Mooncake. |
| **Multimodal Encoder Cache Reuse** | `UCMECConnector` (`ec_role: ec_both`, standalone or alongside `UCMConnector`, or EPD) | Multimodal workloads repeatedly referencing the same images or videos (multi-turn visual Q&A, repeated asset review). |

### Constraints and Limitations

| Category | Description |
| --- | --- |
| **Hardware** | UCM supports Ascend NPUs (Atlas A2, A3, and A5 / 950DT & 950PR) and NVIDIA GPUs (e.g., H100, H20, L40, L20). The examples on this page target Ascend A5 (950DT); see the [UCM Support Matrix](https://ucm.readthedocs.io/en/latest/user-guide/support-matrix/) for the complete hardware and platform matrix. |
| **Deployment Scenario** | Supports PD-Mixed, PD Disaggregation (Prefill-side UCM prefix caching), and Multimodal Encoder Cache Reuse (`ec_both` and EPD). |
| **Model** | Demonstrated with `GLM-5.3-Flash` (`GLM-5.3-Flash-w8a8-mxfp8` on A5). For other verified models and hardware combinations, see the [UCM Model Tour](https://ucm.readthedocs.io/en/latest/user-guide/model-tour/vllm/) and [UCM Support Matrix](https://ucm.readthedocs.io/en/latest/user-guide/support-matrix/). |
| **Software Dependencies** | Verified with UCM `v0.11.0` and vLLM Ascend `release/0.34.0` (matching upstream vLLM `v0.34.0`). Requires `ENABLE_UCM_PATCH=1`. |
| **Other Limitations** | When running `UCMConnector` and `UCMECConnector` together, use two separate YAML files and separate `storage_backends` directories. Set `posix_capacity_gb` within the usable capacity of the mounted filesystem. |

## Feature Usage

### Environment Preparation

1. **Install UCM or pull a prebuilt UCM image**: Follow the [UCM Quickstart for vLLM-Ascend](https://ucm.readthedocs.io/en/latest/user-guide/quick_start/#vllm-ascend) to select a prebuilt UCM image or install the UCM wheel inside a standard vLLM Ascend `release/0.34.0` container.
2. **Prepare model weights and start the A5 container**: Download `GLM-5.3-Flash-w8a8-mxfp8` and start the Ascend A5 (950DT) container as described in the [GLM-5.3-Flash Tutorial](../../tutorials/models/GLM5.3-Flash.md). Mount the model directory to `/data/weights/GLM-5.3-Flash-w8a8-mxfp8` and a writable storage directory (local SSD or shared filesystem) to `/data/ucm`.
3. **Prepare the UCM KV configuration file**: Inside the container, ensure the cache and log directories exist (for example, `/data/ucm/cache` and `/data/ucm/log`) and save the following configuration to `/workspace/ucm_config_example.yaml` (used in Scenario 1, Scenario 2, and the KV path of Scenario 3):

```yaml
ucm_connectors:
  - ucm_connector_name: "UcmPipelineStore"
    ucm_connector_config:
      store_pipeline: "Cache|Posix"
      storage_backends: "/data/ucm/cache"
      posix_capacity_gb: 10240
      posix_io_engine: "psync"
      posix_data_trans_concurrency: 32
```

!!! note
    `posix_capacity_gb` must fit within the actual usable capacity of the filesystem mounted at `storage_backends` (garbage collection starts at roughly 70% usage). For advanced store pipelines and tuning options, refer to the [UCM Pipeline Store Guide](https://ucm.readthedocs.io/en/latest/developer-guide/cache-configuration/pipeline/) and [UCM Configuration Parameters](https://ucm.readthedocs.io/en/latest/reference/config-parameters/).

### Usage Example

The deployment scripts below follow the upstream [GLM-5.3-Flash Tutorial](../../tutorials/models/GLM5.3-Flash.md) and the [UCM GLM-5.3-Flash Guide (A5 / 0.34.0rc1)](https://ucm.readthedocs.io/en/latest/user-guide/model-tour/vllm/glm/glm-5.3-flash/?device=a5&version=0.34.0rc1).

#### Scenario 1: PD-Mixed Deployment

Deploy `GLM-5.3-Flash-w8a8-mxfp8` with UCM KV cache on a single Ascend A5 (950DT) node (`TP8`). Run inside the container:

```bash
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE="AIV"

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port 7800 \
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
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": true}' \
  --kv-transfer-config '{
      "kv_connector": "UCMConnector",
      "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
      "kv_role": "kv_both",
      "kv_connector_extra_config": {
        "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
      }
  }'
```

Expected startup log contains `create UcmPipelineStore with config:` with the configured storage path.

#### Scenario 2: PD Disaggregation Deployment

Deploy `GLM-5.3-Flash-w8a8-mxfp8` in 1P1D mode across two Ascend A5 (950DT) nodes: Prefill (`TP1/PCP8/DP1`) and Decode (`TP1/PCP1/DP8`). UCM is chained with `MooncakeConnectorV2` via `MultiConnector` on the **Prefill** node only; the Decode node remains unaware of UCM.

1. Prepare `launch_online_dp.py` on both nodes following the [GLM-5.3-Flash PD Disaggregation Tutorial](../../tutorials/models/GLM5.3-Flash.md#53-1p1d-pd-disaggregated-deployment).
2. Save the **Prefill** template as `run_dp_template.sh` on the Prefill node (replace `<P0_IP>` and `<NETWORK_INTERFACE>`):

```bash
#!/usr/bin/env bash

local_ip="<P0_IP>"
nic_name="<NETWORK_INTERFACE>"
MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=3072
export HCCL_OP_EXPANSION_MODE="AIV"
export ASCEND_RT_VISIBLE_DEVICES="$1"
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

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
    "enable_flashcomm1": true,
    "enable_fused_mc2": 2,
    "enable_shared_expert_dp": true
  }' \
  --kv-transfer-config '{
      "kv_connector": "MultiConnector",
      "kv_role": "kv_producer",
      "engine_id": "0",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "30100",
            "kv_connector_extra_config": {
              "prefill": {
                "dp_size": 1,
                "tp_size": 1,
                "pcp_size": 8
              },
              "decode": {
                "dp_size": 8,
                "tp_size": 1,
                "pcp_size": 1
              }
            }
          },
          {
            "kv_connector": "UCMConnector",
            "kv_role": "kv_both",
            "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
            "kv_connector_extra_config": {
              "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
            }
          }
        ]
      }
  }'
```

3. Save the **Decode** template as `run_dp_template.sh` on the Decode node (replace `<D0_IP>` and `<NETWORK_INTERFACE>`):

```bash
#!/usr/bin/env bash

local_ip="<D0_IP>"
nic_name="<NETWORK_INTERFACE>"
MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=2048
export HCCL_OP_EXPANSION_MODE="AIV"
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

4. Start the Prefill engine on the Prefill node, then start the Decode engines on the Decode node:

```bash
# On the Prefill node
P0_IP="<P0_IP>"
python3 launch_online_dp.py --template ./run_dp_template.sh \
    --dp-size 1 --tp-size 1 --pcp-size 8 --dp-size-local 1 \
    --dp-rank-start 0 --dp-address "$P0_IP" --dp-rpc-port 12325 \
    --vllm-start-port 8000
```

```bash
# On the Decode node
D0_IP="<D0_IP>"
python3 launch_online_dp.py --template ./run_dp_template.sh \
    --dp-size 8 --tp-size 1 --dp-size-local 8 \
    --dp-rank-start 0 --dp-address "$D0_IP" --dp-rpc-port 12325 \
    --vllm-start-port 8000
```

5. On a separate host other than the Prefill and Decode nodes (their API ports `8000`-`8007` are already in use), once all Prefill and Decode endpoints are healthy, start the load-balancing proxy:

```bash
P0_IP="<P0_IP>"
D0_IP="<D0_IP>"

python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
    --host 0.0.0.0 --port 8000 \
    --prefiller-hosts "$P0_IP" --prefiller-ports 8000 \
    --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
        "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
    --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007
```

For general PD topology details and alternative proxy options (such as MindIE Motor), refer to the [GLM-5.3-Flash PD Disaggregation Tutorial](../../tutorials/models/GLM5.3-Flash.md#glm53-flash-5-3-950dt) and [UCM PD Disaggregation Guide](https://ucm.readthedocs.io/en/latest/user-guide/capabilities/pd-disaggregation/).

#### Scenario 3: Multimodal Encoder Cache Reuse (UCM EC Connector)

`UCMECConnector` stores and reuses multimodal encoder outputs (e.g., ViT embeddings) in UCM's tiered storage (`Cache|Posix`). It can run standalone or alongside `UCMConnector` on the same instance, and also supports EPD disaggregated deployment.

1. Ensure a dedicated cold-tier directory exists (for example, `/data/ucm/ec_cache`, separate from the KV cache directory) and save the following EC configuration to `/workspace/ucm_ec_config.yaml` (cannot reuse the KV YAML, as EC uses the top-level `ucm_ec_connector` section):

```yaml
ucm_ec_connector:
  ucm_connector_name: "UcmPipelineStore"
  ucm_connector_config:
    store_pipeline: "Cache|Posix"
    storage_backends: "/data/ucm/ec_cache"
    posix_capacity_gb: 10240
    posix_io_engine: "psync"
    posix_data_trans_concurrency: 128
  encoder_cache_config:
    chunk_bytes_kb: 512
```

2. Launch `GLM-5.3-Flash-w8a8-mxfp8` on an Ascend A5 node with both `UCMConnector` and `UCMECConnector` enabled:

```bash
export ENABLE_UCM_PATCH=1
export VLLM_SERVER_DEV_MODE=1
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTHONHASHSEED=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE="AIV"

MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port 7800 \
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
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": true}' \
  --kv-transfer-config '{
      "kv_connector": "UCMConnector",
      "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
      "kv_role": "kv_both",
      "kv_connector_extra_config": {
        "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
      }
  }' \
  --ec-transfer-config '{
      "ec_connector": "UCMECConnector",
      "ec_connector_module_path": "ucm.integration.vllm.ucm_ec_connector",
      "ec_role": "ec_both",
      "ec_connector_extra_config": {
        "UCM_CONFIG_FILE": "/workspace/ucm_ec_config.yaml"
      }
  }'
```

!!! note
    On vLLM `v0.34.0`, setting a fixed `PYTHONHASHSEED` (such as `PYTHONHASHSEED=0`) ensures all TP workers probe multimodal encoder output widths in the same modality order during startup. For EPD disaggregated deployment, video pruning, and detailed EC configuration options, refer to the [UCM Encoder Cache Reuse Guide](https://ucm.readthedocs.io/en/latest/developer-guide/features/ec-connector/).

Expected startup logs include `Initialized UCMECConnector` (once for `SCHEDULER` and once for `WORKER`) alongside `Creating UCM EC store UcmPipelineStore`.

### Verifying the Feature

Once the service is ready, send a request from a second terminal (use `<NODE_IP>:7800` for Scenarios 1 & 3, or `<PROXY_IP>:8000` for Scenario 2):

```bash
export SERVICE_URL="http://<HOST>:<PORT>"

curl --fail "$SERVICE_URL/v1/models"

curl --fail-with-body "$SERVICE_URL/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "glm",
        "messages": [
            {
                "role": "user",
                "content": "Explain the role of KV cache in large language model inference."
            }
        ],
        "max_completion_tokens": 256,
        "temperature": 0
    }'
```

Expected output: HTTP 200 with `glm` listed in `/v1/models` and a valid `choices` payload from `/v1/chat/completions`.

- **KV cache verification**: Replay the same prompt after clearing local prefix cache or restarting the engine and check `/metrics` (`ucm:` prefix) or logs; see [UCM Verify External Cache](https://ucm.readthedocs.io/en/latest/user-guide/observability/verify-cache/).
- **EC cache verification**: Send the same image request twice (clearing `/reset_prefix_cache`, `/reset_mm_cache`, and `/reset_encoder_cache` between rounds with `VLLM_SERVER_DEV_MODE=1`) and confirm `ucm_hits` in `EC request summary` logs; see [UCM EC Connector Verification](https://ucm.readthedocs.io/en/latest/developer-guide/features/ec-connector/#verify-the-effect).

## Configuration Parameters

For the full reference of UCM KV cache, store pipeline, and multimodal encoder cache configuration parameters, refer to:

- [UCM Configuration Parameters](https://ucm.readthedocs.io/en/latest/reference/config-parameters/)
- [UCM Encoder Cache Reuse Guide](https://ucm.readthedocs.io/en/latest/developer-guide/features/ec-connector/)

## Benchmark and References

For standardized prefix-cache performance and accuracy evaluation methodology with UCM, refer to the [UCM AISBench Benchmark Guide](https://ucm.readthedocs.io/en/latest/benchmark/aisbench/).

Additional official UCM documentation:

- [UCM Quickstart (vLLM-Ascend)](https://ucm.readthedocs.io/en/latest/user-guide/quick_start/#vllm-ascend)
- [UCM Support Matrix](https://ucm.readthedocs.io/en/latest/user-guide/support-matrix/)
- [UCM GLM-5.3-Flash Model Tour (A5 / 0.34.0rc1)](https://ucm.readthedocs.io/en/latest/user-guide/model-tour/vllm/glm/glm-5.3-flash/?device=a5&version=0.34.0rc1)
- [UCM Pipeline Store Configuration](https://ucm.readthedocs.io/en/latest/developer-guide/cache-configuration/pipeline/)
- [UCM Encoder Cache Reuse (EC Connector & EPD)](https://ucm.readthedocs.io/en/latest/developer-guide/features/ec-connector/)
- [UCM Troubleshooting](https://ucm.readthedocs.io/en/latest/reference/troubleshooting/)
