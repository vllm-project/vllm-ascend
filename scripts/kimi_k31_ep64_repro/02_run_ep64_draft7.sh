#!/usr/bin/env bash
# 8-Node EP64 (DP64 + localTP8) Mode A: Draft-7 (T=8, L=128K+1K, In-HBM)
# Reproduces Steady TPOT ~15.81 ms (< 16.0 ms) at bs=4 (GBS=256), acc=3.99.
#
# Usage:
#   bash scripts/kimi_k31_ep64_repro/02_run_ep64_draft7.sh            # Launch + bench + profile + stop
#   bash scripts/kimi_k31_ep64_repro/02_run_ep64_draft7.sh --launch   # Launch 8-node cluster & wait healthy
#   bash scripts/kimi_k31_ep64_repro/02_run_ep64_draft7.sh --bench    # Run warm E2E benchmark (+ optional profile)
#   bash scripts/kimi_k31_ep64_repro/02_run_ep64_draft7.sh --stop     # Stop all 8 nodes cleanly
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to Kimi K3.1 Pro W4A8_MXFP checkpoint path}"
DRAFT_MODEL_DIR="${DRAFT_MODEL_DIR:?Set DRAFT_MODEL_DIR to DSpark C8 draft checkpoint path}"
TILELANG_ROOT="${TILELANG_ROOT:-}"
WORK_DIR="${WORK_DIR:-${PWD}/repro_runs/ep64_draft7}"
NODE_IPS="${NODE_IPS:?Set NODE_IPS to comma-separated list of 8 node IPs}"
CONTAINER_NAME="${CONTAINER_NAME:-vllm-ascend-a5}"
NET_IFNAME="${NET_IFNAME:-data0.3001}"
PORT="${PORT:-21264}"
RPC_PORT="${RPC_PORT:-22264}"

# Tuned Mode A Draft-7 parameters
KV_GIB="${KV_GIB:-31.0}"
HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-512}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-128}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-143360}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.93}"
EMBEDDING_TP="${EMBEDDING_TP:-1}"
OPROJ_PIPE_MODE="${OPROJ_PIPE_MODE:-hybrid}"
CUDAGRAPH_BUCKETS="${CUDAGRAPH_BUCKETS:-8 16 24 32 40 48 56 64}"
SYNTHETIC_ACC_LEN="${SYNTHETIC_ACC_LEN:-4.0}"
CONNECTOR_MODULE="${CONNECTOR_MODULE:-vllm_ascend.models.kimi_k3.decode_bench_connector}"
BENCH_BS="${BENCH_BS:-4}"
INPUT_LEN="${INPUT_LEN:-131072}"
OUTPUT_LEN="${OUTPUT_LEN:-1024}"
ENABLE_PROFILE="${ENABLE_PROFILE:-1}"
BENCH_SCRIPT="${BENCH_SCRIPT:-}"

IFS=',' read -r -a NODES <<< "${NODE_IPS}"
NUM_NODES="${#NODES[@]}"
DP_SIZE=$((NUM_NODES * 8))
MASTER_IP="${NODES[0]}"
LOG_DIR="${WORK_DIR}/logs"
PROF_DIR="${WORK_DIR}/profiling"
BENCH_DIR="${WORK_DIR}/benchmarks"
mkdir -p "${LOG_DIR}" "${PROF_DIR}" "${BENCH_DIR}"

stop_all() {
  echo "=== Stopping vLLM servers across ${NUM_NODES} nodes ==="
  for ip in "${NODES[@]}"; do
    ssh -o BatchMode=yes -o ConnectTimeout=5 "${ip}" \
      "docker exec ${CONTAINER_NAME} bash -lc 'pkill -9 -f \"vllm serve\" 2>/dev/null || true; pkill -9 -f \"VLLM::\" 2>/dev/null || true'" \
      >/dev/null 2>&1 || true
  done
}

launch_cluster() {
  echo "=== Launching ${NUM_NODES}-Node EP${DP_SIZE} Mode A Draft-7 (master=${MASTER_IP}) ==="
  local kv_bytes
  kv_bytes="$(python3 -c "print(int(float('${KV_GIB}') * (1024**3)))")"
  local buckets_json
  buckets_json="$(python3 -c "print([int(x) for x in '${CUDAGRAPH_BUCKETS}'.split()])")"

  local extra_cfg
  extra_cfg="$(python3 - <<PY
import json
print(json.dumps({
    "enable_flashcomm1": False,
    "enable_shared_expert_dp": False,
    "multistream_overlap_shared_expert": True,
    "enable_fused_mc2": 0,
    "enable_force_eplb": True,
    "kda_backend_config": {"backend": "native"},
    "scheduler_config": {"recompute_scheduler_enable": True},
    "finegrained_tp_config": {
        "qkv_iproj_tensor_parallel_size": 8,
        "gproj_tensor_parallel_size": 8,
        "oproj_tensor_parallel_size": 8,
        "shared_expert_tensor_parallel_size": 8,
        "embedding_tensor_parallel_size": int("${EMBEDDING_TP}"),
        "lmhead_tensor_parallel_size": 8,
        "mlp_tensor_parallel_size": 8,
    },
}))
PY
)"
  local spec_cfg
  spec_cfg="$(python3 - <<PY
import json
print(json.dumps({
    "method": "dspark",
    "model": "${DRAFT_MODEL_DIR}",
    "num_speculative_tokens": 7,
    "draft_tensor_parallel_size": 1,
    "draft_sample_method": "greedy",
    "enforce_eager": False,
    "kv_cache_dtype": "fp8",
    "quantization": "ascend",
    "rejection_sample_method": "synthetic",
    "synthetic_acceptance_length": float("${SYNTHETIC_ACC_LEN}"),
}))
PY
)"
  local kv_cfg
  kv_cfg="$(python3 - <<PY
import json
print(json.dumps({
    "kv_connector": "DecodeBenchConnector",
    "kv_connector_module_path": "${CONNECTOR_MODULE}",
    "kv_role": "kv_consumer",
    "kv_connector_extra_config": {"fill_mean": 0.0, "fill_std": 0.0},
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
  local prof_cfg
  prof_cfg="$(python3 - <<PY
import json
print(json.dumps({
    "profiler": "torch",
    "torch_profiler_dir": "${PROF_DIR}",
    "ignore_frontend": True,
    "torch_profiler_with_stack": False,
    "torch_profiler_with_memory": False,
}))
PY
)"

  for idx in "${!NODES[@]}"; do
    local ip="${NODES[$idx]}"
    local start_rank=$((idx * 8))
    local logf="${LOG_DIR}/node_${idx}_${ip}.log"
    local launch_sh="${WORK_DIR}/launch_node_${idx}.sh"
    local pp="${REPO_DIR}"
    if [[ -n "${TILELANG_ROOT}" ]]; then
      pp="${pp}:${TILELANG_ROOT}"
    fi

    cat > "${launch_sh}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
unset TORCH_DEVICE_BACKEND_AUTOLOAD || true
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
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE}"
export HCCL_EXEC_TIMEOUT=600
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export OMP_NUM_THREADS=8
export OMP_PROC_BIND=false
export TASK_QUEUE_ENABLE=1
export VLLM_RANDOMIZE_DP_DUMMY_INPUTS=0
export PYTHONDONTWRITEBYTECODE=1
export VLLM_ASCEND_OPROJ_PIPE_MODE="${OPROJ_PIPE_MODE}"
export PYTHONPATH="${pp}:\${PYTHONPATH:-}"
$( [[ -n "${TILELANG_ROOT}" ]] && echo "export TILELANG_ASCEND_ROOT=\"${TILELANG_ROOT}\"" )
$( [[ -n "${TILELANG_ROOT}" ]] && echo "export TILELANG_CACHE_DIR=\"/tmp/tl_cache_draft7_${idx}\"" )
$( [[ "${idx}" -eq 0 ]] && echo "export VLLM_SERVER_DEV_MODE=1" )

exec vllm serve "${MODEL_DIR}" \\
  --host 0.0.0.0 --port "${PORT}" \\
  --served-model-name kimi \\
  --trust-remote-code \\
  --tensor-parallel-size 1 \\
  --prefill-context-parallel-size 1 \\
  --decode-context-parallel-size 1 \\
  --data-parallel-size "${DP_SIZE}" \\
  --data-parallel-size-local 8 \\
  --data-parallel-start-rank "${start_rank}" \\
  --data-parallel-address "${MASTER_IP}" \\
  --data-parallel-rpc-port "${RPC_PORT}" \\
  --data-parallel-hybrid-lb \\
  --api-server-count 1 \\
  --enable-expert-parallel \\
  --enable-ep-weight-filter \\
  --safetensors-load-strategy lazy \\
  --max-num-seqs "${MAX_NUM_SEQS}" \\
  --max-model-len "${MAX_MODEL_LEN}" \\
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \\
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \\
  --kv-cache-memory-bytes "${kv_bytes}" \\
  --enable-prefix-caching \\
  --enable-prompt-tokens-details \\
  --use-replayssm \\
  --block-size 1536 \\
  --skip-mm-profiling \\
  --quantization ascend \\
  --kv-cache-dtype fp8 \\
  --attention-config.indexer_kv_dtype fp8 \\
  --tokenizer-mode kimi_k3 \\
  --mm-processor-cache-gb 0 \\
  --mm-encoder-tp-mode data \\
  --no-mm-device-do-normalize \\
  --additional-config '${extra_cfg}' \\
  --speculative-config '${spec_cfg}' \\
  --kv-transfer-config '${kv_cfg}' \\
  --compilation-config '${comp_cfg}' \\
$( [[ "${idx}" -eq 0 ]] && echo "  --profiler-config '${prof_cfg}' \\" )
  > "${logf}" 2>&1
EOF
    chmod +x "${launch_sh}"
    ssh -o BatchMode=yes -o ConnectTimeout=10 "${ip}" \
      "docker exec -d ${CONTAINER_NAME} bash '${launch_sh}'"
    echo "  launched node ${idx} (${ip}, start_rank=${start_rank}) -> ${logf}"
  done

  echo "=== Waiting for ${NUM_NODES}/${NUM_NODES} /health endpoints on port ${PORT} ==="
  local t0
  t0="$(date +%s)"
  while true; do
    local ready=0
    for ip in "${NODES[@]}"; do
      if curl -sf --max-time 2 "http://${ip}:${PORT}/health" >/dev/null 2>&1; then
        ready=$((ready + 1))
      fi
    done
    local elapsed=$(($(date +%s) - t0))
    echo "  [${elapsed}s] healthy=${ready}/${NUM_NODES}"
    if [[ "${ready}" -eq "${NUM_NODES}" ]]; then
      echo "=== ${NUM_NODES}/${NUM_NODES} Mode A Draft-7 servers READY in ${elapsed}s ==="
      break
    fi
    if [[ "${elapsed}" -gt 1200 ]]; then
      echo "ERROR: timed out waiting for health after ${elapsed}s" >&2
      exit 1
    fi
    sleep 15
  done
}

run_bench() {
  local gbs=$((BENCH_BS * DP_SIZE))
  echo "=== Benchmarking Mode A Draft-7: bs=${BENCH_BS}/rank (GBS=${gbs}, L=${INPUT_LEN}+${OUTPUT_LEN}) ==="
  if [[ -n "${BENCH_SCRIPT}" ]]; then
    python3 -u "${BENCH_SCRIPT}" "dp${DP_SIZE}_tp1" "${BENCH_DIR}/bs${BENCH_BS}_warm" \
      --concurrency "${gbs}" --input "${INPUT_LEN}" --output "${OUTPUT_LEN}" \
      --rounds 1 --warmup-output 64
    if [[ "${ENABLE_PROFILE}" == "1" ]]; then
      python3 -u "${BENCH_SCRIPT}" "dp${DP_SIZE}_tp1" "${BENCH_DIR}/bs${BENCH_BS}_profile" \
        --concurrency "${gbs}" --input "${INPUT_LEN}" --output "${OUTPUT_LEN}" \
        --rounds 1 --warmup-output 64 --profile
    fi
  else
    # Standard vLLM benchmark client fallback (self-contained, works out of the box)
    vllm bench serve \
      --backend openai-chat \
      --base-url "http://${MASTER_IP}:${PORT}" \
      --model kimi \
      --dataset-name random \
      --random-input-len "${INPUT_LEN}" \
      --random-output-len "${OUTPUT_LEN}" \
      --num-prompts "${gbs}" \
      --max-concurrency "${gbs}" \
      --ignore-eos \
      --save-result --result-dir "${BENCH_DIR}" \
      --result-filename "draft7_bs${BENCH_BS}_gbs${gbs}.json"
    if [[ "${ENABLE_PROFILE}" == "1" ]]; then
      echo "=== Capturing Rank 0 Ascend profiler trace (/start_profile -> /stop_profile) ==="
      curl -sf -X POST "http://${MASTER_IP}:${PORT}/start_profile" >/dev/null
      vllm bench serve \
        --backend openai-chat \
        --base-url "http://${MASTER_IP}:${PORT}" \
        --model kimi \
        --dataset-name random \
        --random-input-len "${INPUT_LEN}" \
        --random-output-len 128 \
        --num-prompts "${gbs}" \
        --max-concurrency "${gbs}" \
        --ignore-eos >/dev/null
      curl -sf -X POST "http://${MASTER_IP}:${PORT}/stop_profile" >/dev/null
    fi
  fi
  if [[ "${ENABLE_PROFILE}" == "1" ]]; then
    docker exec "${CONTAINER_NAME}" python3 - <<PY
from pathlib import Path
from torch_npu.profiler.profiler import analyse
sessions = sorted(p for p in Path("${PROF_DIR}").glob("*_ascend_pt") if p.is_dir())
for s in sessions[-1:]:
    csv_p = s / "ASCEND_PROFILER_OUTPUT" / "kernel_details.csv"
    if not csv_p.is_file():
        print(f"Exporting Rank 0 profile: {s}")
        analyse(str(s), max_process_number=4, export_type=["text"])
    print(f"Rank 0 kernel_details.csv: {csv_p}")
PY
  fi
}

case "${1:-all}" in
  --stop)   stop_all ;;
  --launch) launch_cluster ;;
  --bench)  run_bench ;;
  all)      stop_all; launch_cluster; run_bench; stop_all ;;
  *)        echo "Usage: $0 [--launch|--bench|--stop|all]" >&2; exit 2 ;;
esac
