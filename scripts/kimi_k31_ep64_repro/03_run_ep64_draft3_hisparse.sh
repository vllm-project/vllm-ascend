#!/usr/bin/env bash
# 8-Node EP64 (DP64 + localTP8) Mode B: Draft-3 + HiSparse UB Offloading (T=4, L=128K+1K)
# Reproduces Steady TPOT 30.09 ms (bs=10, GBS=640) through 47.39 ms (bs=19, GBS=1,216, 409 tok/s/NPU peak).
#
# Usage:
#   bash scripts/kimi_k31_ep64_repro/03_run_ep64_draft3_hisparse.sh           # Launch + sweep + profile + stop
#   bash scripts/kimi_k31_ep64_repro/03_run_ep64_draft3_hisparse.sh --launch  # Launch 8-node HiSparse cluster
#   bash scripts/kimi_k31_ep64_repro/03_run_ep64_draft3_hisparse.sh --sweep   # Run sweep over SWEEP_BS_LIST
#   bash scripts/kimi_k31_ep64_repro/03_run_ep64_draft3_hisparse.sh --stop    # Stop all 8 nodes cleanly
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to Kimi K3.1 Pro W4A8_MXFP checkpoint path}"
DRAFT_MODEL_DIR="${DRAFT_MODEL_DIR:?Set DRAFT_MODEL_DIR to DSpark C8 draft checkpoint path}"
TILELANG_ROOT="${TILELANG_ROOT:-}"
WORK_DIR="${WORK_DIR:-${PWD}/repro_runs/ep64_draft3_hisparse}"
NODE_IPS="${NODE_IPS:?Set NODE_IPS to comma-separated list of 8 node IPs}"
CONTAINER_NAME="${CONTAINER_NAME:-vllm-ascend-a5}"
NET_IFNAME="${NET_IFNAME:-data0.3001}"
PORT="${PORT:-21264}"
RPC_PORT="${RPC_PORT:-22264}"

# Tuned Mode B Draft-3 + HiSparse parameters
KV_GIB="${KV_GIB:-34.0}"
HOST_POOL_GIB="${HOST_POOL_GIB:-72}"
DEVICE_BUFFER_SIZE="${DEVICE_BUFFER_SIZE:-8192}"
HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-20}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-80}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-143360}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.93}"
OPROJ_PIPE_MODE="${OPROJ_PIPE_MODE:-hybrid}"
CUDAGRAPH_BUCKETS="${CUDAGRAPH_BUCKETS:-4 32 40 48 56 64 72 80}"
SYNTHETIC_ACC_LEN="${SYNTHETIC_ACC_LEN:-2.8}"
SWEEP_BS_LIST="${SWEEP_BS_LIST:-10 14 16 18 19}"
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
  echo "=== Stopping vLLM HiSparse servers across ${NUM_NODES} nodes ==="
  for ip in "${NODES[@]}"; do
    ssh -o BatchMode=yes -o ConnectTimeout=5 "${ip}" \
      "docker exec ${CONTAINER_NAME} bash -lc 'pkill -9 -f \"vllm serve\" 2>/dev/null || true; pkill -9 -f \"VLLM::\" 2>/dev/null || true'" \
      >/dev/null 2>&1 || true
  done
}

launch_cluster() {
  echo "=== Launching ${NUM_NODES}-Node EP${DP_SIZE} Mode B Draft-3 + HiSparse (kv=${KV_GIB}G, host=${HOST_POOL_GIB}G) ==="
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
        "embedding_tensor_parallel_size": 8,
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
    "num_speculative_tokens": 3,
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
  local attn_cfg
  attn_cfg="$(python3 - <<PY
import json
print(json.dumps({
    "indexer_kv_dtype": "fp8",
    "hisparse_config": {
        "eager_host_mirror": True,
        "device_buffer_size": int("${DEVICE_BUFFER_SIZE}"),
    },
}))
PY
)"
  local kv_cfg
  kv_cfg="$(python3 - <<PY
import json
print(json.dumps({
    "kv_connector": "MultiConnector",
    "kv_role": "kv_consumer",
    "kv_connector_extra_config": {
        "connectors": [
            {
                "kv_connector": "DecodeBenchConnector",
                "kv_role": "kv_consumer",
                "kv_connector_extra_config": {
                    "fill_mean": 0.015,
                    "fill_std": 0.0,
                    "startup_fill": False,
                },
            },
            {
                "kv_connector": "HiSparseConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "host_pool_gib": int("${HOST_POOL_GIB}"),
                },
            },
        ]
    },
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
export VLLM_ASCEND_HISPARSE_META_DEDUP=1
export PYTHONPATH="${pp}:\${PYTHONPATH:-}"
$( [[ -n "${TILELANG_ROOT}" ]] && echo "export TILELANG_ASCEND_ROOT=\"${TILELANG_ROOT}\"" )
$( [[ -n "${TILELANG_ROOT}" ]] && echo "export TILELANG_CACHE_DIR=\"/tmp/tl_cache_hisparse_${idx}\"" )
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
  --no-enable-prefix-caching \\
  --enable-prompt-tokens-details \\
  --use-replayssm \\
  --block-size 128 \\
  --skip-mm-profiling \\
  --quantization ascend \\
  --kv-cache-dtype fp8 \\
  --attention-config '${attn_cfg}' \\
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
      echo "=== ${NUM_NODES}/${NUM_NODES} Mode B HiSparse servers READY in ${elapsed}s ==="
      break
    fi
    if [[ "${elapsed}" -gt 1200 ]]; then
      echo "ERROR: timed out waiting for health after ${elapsed}s" >&2
      exit 1
    fi
    sleep 15
  done
}

run_sweep() {
  for bs in ${SWEEP_BS_LIST}; do
    local gbs=$((bs * DP_SIZE))
    echo "=== Running Mode B Draft-3 + HiSparse: bs=${bs}/rank (GBS=${gbs}, L=${INPUT_LEN}+${OUTPUT_LEN}) ==="
    if [[ -n "${BENCH_SCRIPT}" ]]; then
      python3 -u "${BENCH_SCRIPT}" "dp${DP_SIZE}_tp1" "${BENCH_DIR}/bs${bs}_warm" \
        --concurrency "${gbs}" --input "${INPUT_LEN}" --output "${OUTPUT_LEN}" \
        --rounds 1 --warmup-output 64
      if [[ "${ENABLE_PROFILE}" == "1" ]]; then
        python3 -u "${BENCH_SCRIPT}" "dp${DP_SIZE}_tp1" "${BENCH_DIR}/bs${bs}_profile" \
          --concurrency "${gbs}" --input "${INPUT_LEN}" --output "${OUTPUT_LEN}" \
          --rounds 1 --warmup-output 64 --profile
      fi
    else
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
        --result-filename "draft3_hisparse_bs${bs}_gbs${gbs}.json"
      if [[ "${ENABLE_PROFILE}" == "1" ]]; then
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
  done

  if [[ "${ENABLE_PROFILE}" == "1" ]]; then
    docker exec "${CONTAINER_NAME}" python3 - <<PY
from pathlib import Path
from torch_npu.profiler.profiler import analyse
for s in sorted(p for p in Path("${PROF_DIR}").glob("*_ascend_pt") if p.is_dir()):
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
  --sweep)  run_sweep ;;
  all)      stop_all; launch_cluster; run_sweep; stop_all ;;
  *)        echo "Usage: $0 [--launch|--sweep|--stop|all]" >&2; exit 2 ;;
esac
