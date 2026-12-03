#!/usr/bin/env bash
# Dual-Mode Real-Weight 4-Node EP32 (tp=8, dp=4) GSM8K Accuracy Gate
# Runs real weights, real MoE routing (enable_force_eplb=False), real KV cache
# (NO DecodeBenchConnector), and greedy decoding (temperature=0.0) for:
#   - Mode A (draft7):   Draft-7 without HiSparse
#   - Mode B (hisparse): Draft-3 with standalone HiSparseConnector (kv_role="kv_both")
#
# Usage:
#   MODE=draft7   NODE_IPS="ip1,ip2,ip3,ip4" bash scripts/kimi_k31_ep64_repro/04_run_gsm8k_dual_mode.sh
#   MODE=hisparse NODE_IPS="ip5,ip6,ip7,ip8" bash scripts/kimi_k31_ep64_repro/04_run_gsm8k_dual_mode.sh
#   MODE=both     NODE_IPS="ip1,ip2,ip3,ip4" bash scripts/kimi_k31_ep64_repro/04_run_gsm8k_dual_mode.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to Kimi K3.1 Pro W4A8_MXFP checkpoint path}"
DRAFT_MODEL_DIR="${DRAFT_MODEL_DIR:?Set DRAFT_MODEL_DIR to DSpark C8 draft checkpoint path}"
DATASET_PATH="${DATASET_PATH:?Set DATASET_PATH to GSM8K.jsonl path}"
TILELANG_ROOT="${TILELANG_ROOT:-}"
WORK_DIR="${WORK_DIR:-${PWD}/repro_runs/gsm8k_dual_mode}"
NODE_IPS="${NODE_IPS:?Set NODE_IPS to comma-separated list of 4 node IPs}"
CONTAINER_NAME="${CONTAINER_NAME:-vllm-ascend-a5}"
NET_IFNAME="${NET_IFNAME:-data0.3001}"
MODE="${MODE:-both}"
GSM8K_LIMIT="${GSM8K_LIMIT:-64}"
GSM8K_CONCURRENCY="${GSM8K_CONCURRENCY:-32}"
GSM8K_MAX_TOKENS="${GSM8K_MAX_TOKENS:-2048}"
OPROJ_PIPE_MODE="${OPROJ_PIPE_MODE:-hybrid}"

IFS=',' read -r -a NODES <<< "${NODE_IPS}"
NUM_NODES="${#NODES[@]}"
MASTER_IP="${NODES[0]}"

stop_nodes() {
  for ip in "${NODES[@]}"; do
    ssh -o BatchMode=yes -o ConnectTimeout=5 "${ip}" \
      "docker exec ${CONTAINER_NAME} bash -lc 'pkill -9 -f \"vllm serve\" 2>/dev/null || true; pkill -9 -f \"VLLM::\" 2>/dev/null || true'" \
      >/dev/null 2>&1 || true
  done
}

run_one_mode() {
  local run_mode="$1" # draft7 | hisparse
  local port="$2"
  local rpc_port="$3"
  local mode_dir="${WORK_DIR}/${run_mode}"
  local log_dir="${mode_dir}/logs"
  local out_dir="${mode_dir}/results"
  mkdir -p "${log_dir}" "${out_dir}"

  local num_spec=7
  local block_size=1536
  local buckets_json="[8, 32, 64]"
  local host_pool_gib=24
  if [[ "${run_mode}" == "hisparse" ]]; then
    num_spec=3
    block_size=128
    buckets_json="[4, 32, 64]"
  fi

  local kv_bytes
  kv_bytes="$(python3 -c "print(int(20.0 * (1024**3)))")"

  local extra_cfg
  extra_cfg="$(python3 - <<'PY'
import json
print(json.dumps({
    "enable_flashcomm1": False,
    "enable_shared_expert_dp": False,
    "multistream_overlap_shared_expert": True,
    "enable_fused_mc2": 0,
    "enable_force_eplb": False,
    "kda_backend_config": {"backend": "native"},
}))
PY
)"
  local spec_cfg
  spec_cfg="$(python3 - <<PY
import json
print(json.dumps({
    "method": "dspark",
    "model": "${DRAFT_MODEL_DIR}",
    "num_speculative_tokens": ${num_spec},
    "draft_tensor_parallel_size": 1,
    "draft_sample_method": "greedy",
    "enforce_eager": False,
    "kv_cache_dtype": "fp8",
    "quantization": "ascend",
}))
PY
)"
  local comp_cfg
  comp_cfg="$(python3 - <<PY
import json
print(json.dumps({
    "cudagraph_mode": "FULL_DECODE_ONLY",
    "cudagraph_num_of_warmups": 1,
    "cudagraph_capture_sizes": ${buckets_json},
}))
PY
)"
  local attn_flag='--attention-config.indexer_kv_dtype fp8'
  local prefix_flag='--enable-prefix-caching'
  local kv_flag=''
  if [[ "${run_mode}" == "hisparse" ]]; then
    local attn_json
    attn_json="$(python3 - <<'PY'
import json
print(json.dumps({
    "indexer_kv_dtype": "fp8",
    "hisparse_config": {"eager_host_mirror": True, "device_buffer_size": 8192},
}))
PY
)"
    local kv_json
    kv_json="$(python3 - <<PY
import json
print(json.dumps({
    "kv_connector": "HiSparseConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {"host_pool_gib": ${host_pool_gib}},
}))
PY
)"
    attn_flag="--attention-config '${attn_json}'"
    prefix_flag='--no-enable-prefix-caching'
    kv_flag="--kv-transfer-config '${kv_json}'"
  fi

  stop_nodes
  echo "=== [${run_mode}] Launching ${NUM_NODES}-Node EP$((NUM_NODES * 8)) (tp=8, dp=${NUM_NODES}) real-weight server ==="
  for idx in "${!NODES[@]}"; do
    local ip="${NODES[$idx]}"
    local logf="${log_dir}/node_${idx}_${ip}.log"
    local launch_sh="${mode_dir}/launch_node_${idx}.sh"
    local pp="${REPO_DIR}"
    cat > "${launch_sh}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
unset TORCH_DEVICE_BACKEND_AUTOLOAD || true
unset TILELANG_ASCEND_ROOT || true
export ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export VLLM_HOST_IP="${ip}"
export HCCL_IF_IP="${ip}"
export HCCL_SOCKET_IFNAME="${NET_IFNAME}"
export GLOO_SOCKET_IFNAME="${NET_IFNAME}"
export TP_SOCKET_IFNAME="${NET_IFNAME}"
export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
export HCCL_BUFFSIZE=512
export HCCL_EXEC_TIMEOUT=600
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export OMP_NUM_THREADS=8
export OMP_PROC_BIND=false
export TASK_QUEUE_ENABLE=1
export VLLM_RANDOMIZE_DP_DUMMY_INPUTS=0
export PYTHONDONTWRITEBYTECODE=1
export VLLM_ASCEND_OPROJ_PIPE_MODE="${OPROJ_PIPE_MODE}"
export PYTHONPATH="${pp}:\${PYTHONPATH:-}"

exec vllm serve "${MODEL_DIR}" \\
  --host 0.0.0.0 --port "${port}" \\
  --served-model-name kimi \\
  --trust-remote-code \\
  --tensor-parallel-size 8 \\
  --prefill-context-parallel-size 1 \\
  --decode-context-parallel-size 1 \\
  --data-parallel-size "${NUM_NODES}" \\
  --data-parallel-size-local 1 \\
  --data-parallel-start-rank "${idx}" \\
  --data-parallel-address "${MASTER_IP}" \\
  --data-parallel-rpc-port "${rpc_port}" \\
  --data-parallel-hybrid-lb \\
  --api-server-count 1 \\
  --enable-expert-parallel \\
  --enable-ep-weight-filter \\
  --safetensors-load-strategy lazy \\
  --max-num-seqs 16 \\
  --max-model-len 16384 \\
  --max-num-batched-tokens 4096 \\
  --gpu-memory-utilization 0.93 \\
  --kv-cache-memory-bytes "${kv_bytes}" \\
  ${prefix_flag} \\
  --enable-prompt-tokens-details \\
  --use-replayssm \\
  --block-size "${block_size}" \\
  --skip-mm-profiling \\
  --quantization ascend \\
  --kv-cache-dtype fp8 \\
  ${attn_flag} \\
  --tokenizer-mode kimi_k3 \\
  --mm-processor-cache-gb 0 \\
  --mm-encoder-tp-mode data \\
  --no-mm-device-do-normalize \\
  --additional-config '${extra_cfg}' \\
  --speculative-config '${spec_cfg}' \\
  ${kv_flag} \\
  --compilation-config '${comp_cfg}' \\
  > "${logf}" 2>&1
EOF
    chmod +x "${launch_sh}"
    ssh -o BatchMode=yes -o ConnectTimeout=10 "${ip}" \
      "docker exec -d ${CONTAINER_NAME} bash '${launch_sh}'"
    echo "  launched node ${idx} (${ip}) -> ${logf}"
  done

  echo "=== [${run_mode}] Waiting for ${NUM_NODES}/${NUM_NODES} /health on port ${port} ==="
  local t0
  t0="$(date +%s)"
  while true; do
    local ready=0
    for ip in "${NODES[@]}"; do
      if curl -sf --max-time 2 "http://${ip}:${port}/health" >/dev/null 2>&1; then
        ready=$((ready + 1))
      fi
    done
    local elapsed=$(($(date +%s) - t0))
    echo "  [${elapsed}s] healthy=${ready}/${NUM_NODES}"
    if [[ "${ready}" -eq "${NUM_NODES}" ]]; then
      echo "=== [${run_mode}] ${NUM_NODES}/${NUM_NODES} HEALTHY in ${elapsed}s ==="
      break
    fi
    if [[ "${elapsed}" -gt 900 ]]; then
      echo "ERROR: [${run_mode}] timed out after ${elapsed}s" >&2
      stop_nodes
      exit 1
    fi
    sleep 10
  done

  echo "=== [${run_mode}] Running GSM8K (${GSM8K_LIMIT} questions, concurrency=${GSM8K_CONCURRENCY}) ==="
  docker exec "${CONTAINER_NAME}" python3 "${SCRIPT_DIR}/eval_gsm8k.py" \
    --dataset "${DATASET_PATH}" \
    --node-ips "${NODE_IPS}" \
    --port "${port}" \
    --limit "${GSM8K_LIMIT}" \
    --concurrency "${GSM8K_CONCURRENCY}" \
    --max-tokens "${GSM8K_MAX_TOKENS}" \
    --out "${out_dir}/gsm8k_${run_mode}_${GSM8K_LIMIT}.json"

  echo "=== [${run_mode}] Live Speculative Acceptance Metrics ==="
  curl -sf --max-time 5 "http://${MASTER_IP}:${port}/metrics" > "${out_dir}/metrics_master.txt" || true
  grep -E 'spec_decode_num_accepted_tokens_total|spec_decode_num_drafts_total|spec_decode_num_draft_tokens_total' \
    "${out_dir}/metrics_master.txt" || true

  stop_nodes
  echo "=== [${run_mode}] DONE -> ${out_dir}/gsm8k_${run_mode}_${GSM8K_LIMIT}.json ==="
}

case "${MODE}" in
  draft7)   run_one_mode draft7   "${PORT:-21264}" "${RPC_PORT:-22264}" ;;
  hisparse) run_one_mode hisparse "${PORT:-21265}" "${RPC_PORT:-22265}" ;;
  both)
    run_one_mode draft7   "${PORT:-21264}" "${RPC_PORT:-22264}"
    run_one_mode hisparse "${PORT_HS:-21265}" "${RPC_PORT_HS:-22265}"
    ;;
  *) echo "Usage: MODE=draft7|hisparse|both $0" >&2; exit 2 ;;
esac
