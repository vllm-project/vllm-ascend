# MiniMax M3.1 Flash A3 1P2D

## 1. 环境变量

三台机器使用相同的代码、模型和镜像。本次验证使用 A3、CANN 9.3.0.P253、vLLM `15ed2a49` 和基于 vLLM-Ascend `3f890258a` 合入 #27946、#27947、#27969、#27974、#28026 的源码。请先在三台机器上安装相同版本，确认 Motor 和 Mooncake 可用。请将模型路径、节点 IP 和网卡名称替换为实际值。分别在 P、两个 D 和 Motor 的启动终端执行本节的两段命令。

```bash
export M31_R26_ROOT=/vllm-workspace/vllm-ascend
export MODEL_PATH=/path/to/Minimax-M3.1-Flash-w4a8c8
export P_IP="<P节点IP>"
export D0_IP="<D节点0 IP>"
export D1_IP="<D节点1 IP>"
export NIC_NAME="<HCCL/Gloo网卡名>"
export LOG_DIR=/opt/logs
export HF_HUB_OFFLINE=1
```

每台机器执行：

```bash
source /usr/local/Ascend/cann/set_env.sh
cd "$M31_R26_ROOT"

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export PYTHONUNBUFFERED=1
export ASCEND_TOOLKIT_LATEST_HOME=/usr/local/Ascend/cann
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export HCCL_OP_EXPANSION_MODE=AIV
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export NO_PROXY="127.0.0.1,localhost,$P_IP,$D0_IP,$D1_IP"
export no_proxy="$NO_PROXY"

vendor="$PWD/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$vendor/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$LOG_DIR"
```

公共配置：MegaMoE FC3、C8 跳过层 `0 1 2 57 58 59`、Indexer CP、`weight_nz_mode=2`、最大长度 `133000`、DSpark 7、草稿 KV BF16。

## 2. P 服务

在 P 节点执行。

```bash
export VLLM_HOST_IP="$P_IP"
export HCCL_IF_IP="$P_IP"
export HCCL_BUFFSIZE=512
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_ASCEND_MSA_INDEX_A8C8=1
export M31_DRAFT_KV=bfloat16
export M31_INDEXER_CP=1
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_FASTOKENS=1
export VLLM_PP_LAYER_PARTITION=16,15,15,14
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export P_PP_MIN_TOKENS=0
export P_CHUNK=16384
export P_PARTITION=16,15,15,14

vllm serve "$MODEL_PATH" \
  --host "$P_IP" \
  --port 39100 \
  --served-model-name minimax-m3.1-flash \
  --trust-remote-code \
  --quantization ascend \
  --dtype bfloat16 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 4 \
  --enable-expert-parallel \
  --distributed-executor-backend mp \
  --seed 1024 \
  --max-model-len 133000 \
  --block-size 128 \
  --kv-cache-dtype int8 \
  --kv-cache-dtype-skip-layers 0 1 2 57 58 59 \
  --enable-chunked-prefill \
  --disable-hybrid-kv-cache-manager \
  --enable-prefix-caching \
  --max-num-seqs 16 \
  --max-num-batched-tokens "$P_CHUNK" \
  --max-num-scheduled-tokens "$P_CHUNK" \
  --long-prefill-token-threshold "$P_CHUNK" \
  --pp-microbatch-min-tokens "$P_PP_MIN_TOKENS" \
  --gpu-memory-utilization 0.86 \
  --kernel-config '{"enable_jit_warmup":false}' \
  --enforce-eager \
  --reasoning-parser minimax_m3 \
  --enable-request-id-headers \
  --enable-eplb \
  --eplb-config '{"num_redundant_experts":4,"window_size":200,"step_interval":200,"use_async":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","rejection_sample_method":"standard","enforce_eager":true}' \
  --additional-config '{"eplb_config":{"mode":"dynamic","load_collection_phase":"all"},"enable_cpu_binding":true,"enable_shared_expert_dp":true,"weight_nz_mode":2,"enable_flashcomm1":true,"enable_fused_mc2":3,"multistream_overlap_shared_expert":false}' \
  --kv-transfer-config "{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"kv_producer\",\"kv_port\":44000,\"engine_id\":\"m31-p\",\"kv_load_failure_policy\":\"fail\",\"kv_connector_extra_config\":{\"use_ascend_direct\":true,\"use_layerwise\":false,\"prefill\":{\"dp_size\":1,\"tp_size\":4,\"pp_size\":4,\"pp_layer_partition\":\"$P_PARTITION\"},\"decode\":{\"dp_size\":8,\"tp_size\":4,\"pp_size\":1}}}" \
  >"$LOG_DIR/prefill.log" 2>&1
```

## 3. D 服务

在两台 D 节点分别执行。每台启动 4 个 TP4 rank。

文本性能测试时，两台 D 节点均使用 `--language-model-only`。仅在 D 端配置细粒度 TP，Embedding 和 LM Head 的并行度均设为 4。P 端使用 PP4，不设置细粒度 TP。

B 节点：

```bash
export NODE_IP="$D0_IP"
export DP_OFFSET=0
```

C 节点：

```bash
export NODE_IP="$D1_IP"
export DP_OFFSET=4
```

然后在对应节点执行：

```bash
export HCCL_IF_IP="$NODE_IP"
export VLLM_HOST_IP="$NODE_IP"
export HCCL_BUFFSIZE=128
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_ASCEND_MSA_INDEX_A8C8=1
export M31_DRAFT_KV=bfloat16
export M31_INDEXER_CP=1
export VLLM_USE_V2_MODEL_RUNNER=1
MAX_SEQS=64
MAX_BATCH=1024
GPU_UTIL=0.94
CAPTURE=512
SPEC='{"method":"dspark","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","rejection_sample_method":"standard","enforce_eager":false}'

EXTRA='{"eplb_config":{"mode":"dynamic","load_collection_phase":"all"},"enable_cpu_binding":true,"enable_shared_expert_dp":true,"weight_nz_mode":2,"enable_flashcomm1":true,"enable_fused_mc2":3,"multistream_overlap_shared_expert":false,"finegrained_tp_config":{"lmhead_tensor_parallel_size":4,"embedding_tensor_parallel_size":4}}'
TOPOLOGY='{"use_ascend_direct":true,"use_layerwise":false,"prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"16,15,15,14"},"decode":{"dp_size":8,"tp_size":4,"pp_size":1}}'

for lane in 0 1 2 3; do
  rank=$((DP_OFFSET + lane))
  device=$((lane * 4))
  port=$((45000 + 32 * rank))

  ASCEND_RT_VISIBLE_DEVICES="$device,$((device+1)),$((device+2)),$((device+3))" \
  vllm serve "$MODEL_PATH" \
    --host "$NODE_IP" \
    --port "$((39200 + lane))" \
    --served-model-name minimax-m3.1-flash \
    --language-model-only \
    --trust-remote-code \
    --quantization ascend \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --pipeline-parallel-size 1 \
    --enable-expert-parallel \
    --distributed-executor-backend mp \
    --seed 1024 \
    --max-model-len 133000 \
    --block-size 128 \
    --kv-cache-dtype int8 \
    --kv-cache-dtype-skip-layers 0 1 2 57 58 59 \
    --enable-chunked-prefill \
    --disable-hybrid-kv-cache-manager \
    --no-enable-prefix-caching \
    --max-num-seqs "$MAX_SEQS" \
    --max-num-batched-tokens "$MAX_BATCH" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --data-parallel-size 8 \
    --data-parallel-size-local 1 \
    --data-parallel-rank "$rank" \
    --data-parallel-address "$D0_IP" \
    --data-parallel-rpc-port 36920 \
    --attention-config '{"indexer_decode_cp":true}' \
    --cp-kv-cache-interleave-size 128 \
    --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"max_cudagraph_capture_size\":$CAPTURE}" \
    --enable-eplb \
    --eplb-config '{"num_redundant_experts":32,"window_size":200,"step_interval":200,"use_async":true}' \
    --speculative-config "$SPEC" \
    --additional-config "$EXTRA" \
    --no-enable-batch-sharded-sampling \
    --kv-transfer-config "{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"kv_consumer\",\"kv_port\":$port,\"engine_id\":\"m31-d-$rank\",\"kv_load_failure_policy\":\"fail\",\"kv_connector_extra_config\":$TOPOLOGY}" \
    >"$LOG_DIR/decode-$rank.log" 2>&1 &
done
wait
```

## 4. 完整 PD 使用 Coordinator Motor

在 P 节点另开终端，执行第 1 节的公共配置后启动 Motor。完整 PD 压测请求只发到 Motor，不直接发 P 或 D。

```bash
export COORDINATOR_IP="$P_IP"
export PREFILL_IP="$P_IP"
export DECODE0_IP="$D0_IP"
export DECODE1_IP="$D1_IP"

export no_proxy="localhost,127.0.0.1,$COORDINATOR_IP,$PREFILL_IP,$DECODE0_IP,$DECODE1_IP"
export NO_PROXY="$no_proxy"

python3 -m coord \
  --host "$COORDINATOR_IP" \
  --port 19080 \
  --dispatch-mode cpcd \
  --startup-timeout 1800 \
  --prefill "$PREFILL_IP:39100" \
  --decode "$DECODE0_IP:39200;$DECODE0_IP:39201;$DECODE0_IP:39202;$DECODE0_IP:39203;$DECODE1_IP:39200;$DECODE1_IP:39201;$DECODE1_IP:39202;$DECODE1_IP:39203"
```

Motor 启动后，完整 PD 的服务地址是：

```text
http://$COORDINATOR_IP:19080
```

`python3 -m coord` 来自 `mindie-motor-coord`。开始压测前，确认 Motor 的 `19080` 端口可用，且 P 的 `39100` 和 D 的 8 个 `39200–39203` 端点都返回健康状态。纯 P、非完整纯 D 诊断不需要 Motor。

## 5. 特殊 case

启动前按下表修改对应脚本。两台 D 节点使用相同配置。未列出的参数沿用默认值。

| Case | 节点 | 替换内容 |
|---|---|---|
| P-4K | P | `export P_PP_MIN_TOKENS=6144` |
| D-128K-30、D-128K-50 | D | `MAX_SEQS=16`、`MAX_BATCH=128`、`GPU_UTIL=0.95`、`CAPTURE=128`，关闭动态 EPLB |

仅在纯 D 的两个 128K case 中，从 D 启动命令删除 `--enable-eplb` 和整行 `--eplb-config`，同时用下面的赋值替换 `EXTRA`，去掉 `eplb_config`。P 端仍开启动态 EPLB。

```bash
EXTRA='{"enable_cpu_binding":true,"enable_shared_expert_dp":true,"weight_nz_mode":2,"enable_flashcomm1":true,"enable_fused_mc2":3,"multistream_overlap_shared_expert":false,"finegrained_tp_config":{"lmhead_tensor_parallel_size":4,"embedding_tensor_parallel_size":4}}'
```

所有纯 D 性能测试（含上述两个 128K case）还需将 D 脚本中的 `SPEC` 替换为以下配置，固定 7 个草稿和 4.67 的合成接受长度。

```bash
SPEC='{"method":"dspark","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","rejection_sample_method":"synthetic","synthetic_acceptance_length":4.67,"enforce_eager":false}'
```

切回 PD 端到端测试（含 PD-128K）、业务验证或 Profiling 时，恢复第 2、3 节的默认配置并重启相关服务。D 端恢复动态 EPLB 和标准拒绝采样，移除 `synthetic_acceptance_length`。

## 6. TPS 目标

纯 P 单卡输入 TPS：

| Case | 目标 |
|---|---:|
| P-4K | 4347.48 |
| P-16K | 5895.12 |
| P-64K | 2492.19 |
| P-128K | 3865.95 |
| P-64K-warm90 | 36753.78 |
| P-128K-warm90 | 54050.88 |

纯 D 单卡输出 TPS：

| Case | 目标 |
|---|---:|
| D-4K-20 | 1209.664 |
| D-4K-50 | 1469.216 |
| D-16K-20 | 1111.472 |
| D-16K-50 | 1080.000 |
| D-64K-20 | 815.008 |
| D-64K-50 | 815.008 |
| D-128K-30 | 569.760 |
| D-128K-50 | 569.760 |

> **多模态场景**：请移除 `--language-model-only`，并根据每个请求允许的图片、视频等多模态输入数量设置 `--limit-mm-per-prompt`。
