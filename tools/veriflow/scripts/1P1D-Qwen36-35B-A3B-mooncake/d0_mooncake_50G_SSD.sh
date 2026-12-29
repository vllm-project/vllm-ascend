nic_name="enp162s0f0" # change to your own nic name

export HCCL_IF_IP="127.0.0.1"   # single-host; use the host service IP for multi-host
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export ASCEND_RT_VISIBLE_DEVICES=$1

# Qwen3.6-35B-A3B Decode (MoE, qwen3_5_moe)
# --quantization ascend (ModelSlim) requires quant_model_description.json, so a
# quantized checkpoint must be used.
export NETWORK_CARD_NAME=$nic_name
MODEL_PATH="/mnt/weight/Qwen3.6-35B-A3B-w8a8"   # e.g. Qwen3.6-35B-A3B-w8a8

export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=1
sysctl -w vm.swappiness=0 || true
sysctl -w kernel.numa_balancing=0 || true
sysctl -w kernel.sched_migration_cost_ns=50000 || true  # no-op on EEVDF (Linux 6.6+), which removed this parameter
export TASK_QUEUE_ENABLE=1

# HCCL_OP_EXPANSION_MODE="AIV" is the Decode-side setting.
export HCCL_OP_EXPANSION_MODE="AIV"

# Single-host deployment; use the host service IP for multi-host deployment
export HCCL_BUFFSIZE=512
export ASCEND_BUFFER_POOL="0:0"

# --- A3 HCCS HIXL UB (fabric memory) path for AscendStore/Mooncake store ---
# 800 I/T A3 + HCCS: switch the AscendStore TransferEngine from the HCCS/IPC
# path (aclrtIpcMemImportByKey + HIXL auto-connect) to unified fabric memory
# direct transmission. This is the A3 "UB" pooling recipe from the KV-pool
# feature guide (A3 HCCS branch). Requires HDK >= 26.0, CANN >= 9.0, LingQu >= 1.5.
export ACL_OP_INIT_MODE=1
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'

# Uniform hash across P/D nodes (KV pool requirement).
export PYTHONHASHSEED=0
# Under fabric mem every allocation must be a 1GB multiple. The SSD offload
# read/write buffer defaults to 1280MB (not aligned) and segfaults in
# FileStorage init, so pin it to 1GB. local_buffer_size in the JSON is ignored.
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=1073741824
# /data2 (1.5T) is shared by P/D ranks (rank_0, rank_1 under each path);
# cap each rank so the sum stays well under real free space.
export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=$((250 * 1024 * 1024 * 1024))
export MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=$((250 * 1024 * 1024 * 1024))
export MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru

# MooncakeConnectorV1 initializes its TransferEngine with P2PHANDSHAKE/ascend
# and the host IP obtained from get_ip(), so this config file is not consumed
# by the connector itself. It is kept for AscendStore/Mooncake pooling setups.
export MOONCAKE_CONFIG_PATH="./mooncake_50G_SSD_D.json"

# e.g. enp48s3u1u1; find the active NIC with "ip a" (do not use "lo",
# or Mooncake transfer setup fails). Fall back to the installed location when
# the toolkit copy is absent.
MOONCAKE_LIB_DIR="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake"
if [ ! -d "$MOONCAKE_LIB_DIR" ]; then
    MOONCAKE_LIB_DIR="$(python -c 'import mooncake, os; print(os.path.dirname(mooncake.__file__))' 2>/dev/null)"
fi
export LD_LIBRARY_PATH="${MOONCAKE_LIB_DIR}:${LD_LIBRARY_PATH:-}"

# The external-DP flags below turn on external load balancing, which vLLM only
# allows when data-parallel-size > 1 (ParallelConfig validation). Add them only
# in that case, so the same script works both for a single local DP rank
# (dp_size=1 -> no external LB) and for external-LB multi-rank launches.
DP_ARGS=()
if [ "${3:-1}" -gt 1 ]; then
    DP_ARGS=(--data-parallel-rank "$4" --data-parallel-address "$5" --data-parallel-rpc-port "$6")
fi

vllm serve "${MODEL_PATH}" \
    --host 0.0.0.0 \
    --port $2 \
    --data-parallel-size $3 \
    "${DP_ARGS[@]}" \
    --tensor-parallel-size $7 \
    --served-model-name "qwen3.6" \
    --max-model-len 262144 \
    --max-num-batched-tokens 512 \
    --max-num-seqs 32 \
    --gpu-memory-utilization 0.90 \
    --dtype bfloat16 \
    --quantization ascend \
    --compilation-config '{"cudagraph_capture_sizes": [4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,96,100,104,108,112,116,120,124,128], "cudagraph_mode": "FULL_DECODE_ONLY"}' \
    --trust-remote-code \
    --speculative-config '{"method": "qwen3_5_mtp", "num_speculative_tokens": 3}' \
    --additional-config '{"enable_cpu_binding": true, "scheduler_config": {"recompute_scheduler_enable": true}}' \
    --kv-transfer-config '{
    "kv_connector": "MultiConnector",
    "kv_role": "kv_consumer",
    "engine_id": "10",
    "kv_connector_extra_config": {
        "connectors": [
        {
            "kv_connector": "MooncakeHybridConnector",
            "kv_role": "kv_consumer",
            "kv_port": "58080",
            "kv_connector_extra_config": {
            "use_ascend_dir": true,
            "prefill": {"dp_size": 1, "tp_size": 2},
            "decode":  {"dp_size": 1, "tp_size": 2}
            }
        },
        {
            "kv_connector":"AscendStoreConnector",
            "kv_role": "kv_consumer",
            "kv_connector_extra_config": {
            "backend": "mooncake",
            "lookup_rpc_port": "4"
            }
        }
        ]
    }
    }'  

# External-DP launch form, applied only when $3 (data-parallel-size) > 1:
#   --data-parallel-rank $4 --data-parallel-address $5 --data-parallel-rpc-port $6
# With data-parallel-size 1 these flags are omitted: setting them would imply
# external LB, which vLLM rejects for data_parallel_size <= 1.
