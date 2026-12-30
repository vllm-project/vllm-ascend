# MiniMax M3.1 Flash A3 1P2D

## 1. 环境变量

三台机器使用相同的代码、模型和镜像。

```bash
export M31_R26_ROOT=/path/to/vllm-ascend
export MODEL_PATH=/path/to/Minimax-M3.1-Flash-w4a8c8
export P_IP=<P节点IP>
export D0_IP=<D节点0 IP>
export D1_IP=<D节点1 IP>
export NIC_NAME=<HCCL/Gloo网卡名>
export LOG_DIR="/tmp/m31-repro"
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

公共配置：动态 EPLB、MegaMoE FC3、C8 跳过层 `0 1 2 57 58 59`、Indexer CP、`weight_nz_mode=1`、最大长度 `133000`、DSpark 7、草稿 KV BF16。

## 2. P 服务

在 P 节点执行。普通 case 的 `P_PP_MIN_TOKENS=0`。P-4K 设置为 `6144`。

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
export P_PP_MIN_TOKENS=${P_PP_MIN_TOKENS:-0}
export P_CHUNK=${P_CHUNK:-16384}
export P_PARTITION=${P_PARTITION:-16,15,15,14}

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
  --enforce-eager \
  --reasoning-parser minimax_m3 \
  --enable-request-id-headers \
  --enable-eplb \
  --eplb-config '{"num_redundant_experts":4,"window_size":200,"step_interval":200,"use_async":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","rejection_sample_method":"standard","enforce_eager":true}' \
  --additional-config '{"eplb_config":{"mode":"dynamic","load_collection_phase":"all"},"enable_cpu_binding":true,"enable_shared_expert_dp":true,"weight_nz_mode":1,"enable_flashcomm1":true,"enable_fused_mc2":3,"multistream_overlap_shared_expert":false}' \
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
export HCCL_BUFFSIZE=256
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_ASCEND_MSA_INDEX_A8C8=1
export M31_DRAFT_KV=bfloat16
export M31_INDEXER_CP=1
export VLLM_USE_V2_MODEL_RUNNER=1
export D_128K=${D_128K:-0}
export D_SYNTHETIC=${D_SYNTHETIC:-0}

if [[ "$D_128K" == 1 ]]; then
  MAX_SEQS=16; MAX_BATCH=256; GPU_UTIL=0.97; CAPTURE=128
else
  MAX_SEQS=64; MAX_BATCH=1024; GPU_UTIL=0.94; CAPTURE=512
fi

if [[ "$D_SYNTHETIC" == 1 ]]; then
  SPEC='{"method":"dspark","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","rejection_sample_method":"synthetic","synthetic_acceptance_length":4.67,"enforce_eager":false}'
else
  SPEC='{"method":"dspark","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","rejection_sample_method":"standard","enforce_eager":false}'
fi

EXTRA='{"eplb_config":{"mode":"dynamic","load_collection_phase":"all"},"enable_cpu_binding":true,"enable_shared_expert_dp":true,"weight_nz_mode":1,"enable_flashcomm1":true,"enable_fused_mc2":3,"multistream_overlap_shared_expert":false,"finegrained_tp_config":{"lmhead_tensor_parallel_size":4,"embedding_tensor_parallel_size":4}}'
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

P 和 8 个 D 端点全部健康后，在独立路由节点启动 Motor。完整 PD 压测请求只发到 Motor，不直接发 P 或 D。

```bash
export COORDINATOR_IP=<Motor路由节点IP>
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

`python3 -m coord` 来自 `mindie-motor-coord`。先确认 P 的 `39100` 和 D 的 8 个 `39200–39203` 端点都返回健康状态，再启动 Motor。纯 P、非完整纯 D 诊断不需要 Motor。

## 5. 特殊 case

- P-4K：`P_PP_MIN_TOKENS=6144`，其他 P case 为 `0`。
- D-128K：`D_128K=1`，使用 `max-num-seqs=16`、`max-num-batched-tokens=256`、显存利用率 `0.97`、图捕获上限 `128`。
- 其他 D case：`max-num-seqs=64`、`max-num-batched-tokens=1024`、显存利用率 `0.94`、图捕获上限 `512`。
- D 纯性能测量设置 `D_SYNTHETIC=1`，固定 7 个草稿和 `synthetic_acceptance_length=4.67`。完整 PD、业务验证和 Profiling 保持默认标准拒绝采样。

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
