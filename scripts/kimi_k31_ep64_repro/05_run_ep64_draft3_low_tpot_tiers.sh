#!/usr/bin/env bash
# 8-Node EP64 (DP64 + localTP8) Draft-3 (T=4, L=128K+1K) Low-TPOT Tier Sweep
# Targets User TPS 60 / 50 / 40 / 30 tok/s (Steady TPOT <= 16.7 / 20.0 / 25.0 / 33.3 ms).
#
# Modes:
#   RUN_MODE=pure_hbm      (Default & Recommended for 16.7 / 20.0 / 25.0 / 33.3 ms):
#                          Draft-3 WITHOUT HiSparse (kv_gib=41.5, max_num_seqs=12,
#                          max_model_len=132096, buckets 4..48, sweeps bs=1..12 bottom-up
#                          and stops cleanly on first KV preemption/waiting).
#   RUN_MODE=hisparse_33ms (Optional fallback for 33.3 ms bs=11..12 ONLY if Pure-HBM caps at bs=11):
#                          Draft-3 WITH HiSparse (kv_gib=34.0, host_pool=72 GiB,
#                          max_model_len=143360, trimmed buckets 40 44 48, sweeps bs=10..12).
#
# Usage:
#   bash scripts/kimi_k31_ep64_repro/05_run_ep64_draft3_low_tpot_tiers.sh                   # Launch + sweep + stop
#   bash scripts/kimi_k31_ep64_repro/05_run_ep64_draft3_low_tpot_tiers.sh --profile-winners # Launch + sweep + profile tier winners + stop
#   bash scripts/kimi_k31_ep64_repro/05_run_ep64_draft3_low_tpot_tiers.sh --launch          # Launch cluster only
#   bash scripts/kimi_k31_ep64_repro/05_run_ep64_draft3_low_tpot_tiers.sh --sweep           # Sweep only (cluster running)
#   bash scripts/kimi_k31_ep64_repro/05_run_ep64_draft3_low_tpot_tiers.sh --stop            # Stop all 8 nodes cleanly
#   RUN_MODE=hisparse_33ms bash scripts/kimi_k31_ep64_repro/05_run_ep64_draft3_low_tpot_tiers.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to Kimi K3.1 Pro W4A8_MXFP checkpoint path}"
DRAFT_MODEL_DIR="${DRAFT_MODEL_DIR:?Set DRAFT_MODEL_DIR to DSpark C8 draft checkpoint path}"
TILELANG_ROOT="${TILELANG_ROOT:-}"
RUN_MODE="${RUN_MODE:-pure_hbm}" # pure_hbm | hisparse_33ms
WORK_DIR="${WORK_DIR:-${PWD}/repro_runs/ep64_draft3_${RUN_MODE}}"
NODE_IPS="${NODE_IPS:?Set NODE_IPS to comma-separated list of 8 node IPs}"
CONTAINER_NAME="${CONTAINER_NAME:-vllm-ascend-a5}"
NET_IFNAME="${NET_IFNAME:-data0.3001}"
PORT="${PORT:-21264}"
RPC_PORT="${RPC_PORT:-22264}"

# Mode-dependent defaults (all overridable via env vars)
if [[ "${RUN_MODE}" == "pure_hbm" ]]; then
  KV_GIB="${KV_GIB:-41.5}"
  HOST_POOL_GIB="${HOST_POOL_GIB:-0}"
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-12}"
  MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-48}"
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-132096}"
  CUDAGRAPH_BUCKETS="${CUDAGRAPH_BUCKETS:-4 8 12 16 20 24 28 32 36 40 44 48}"
  SWEEP_BS="${SWEEP_BS:-1 2 3 4 5 6 7 8 9 10 11 12}"
elif [[ "${RUN_MODE}" == "hisparse_33ms" ]]; then
  KV_GIB="${KV_GIB:-34.0}"
  HOST_POOL_GIB="${HOST_POOL_GIB:-72}"
  DEVICE_BUFFER_SIZE="${DEVICE_BUFFER_SIZE:-8192}"
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-12}"
  MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-48}"
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-143360}"
  CUDAGRAPH_BUCKETS="${CUDAGRAPH_BUCKETS:-40 44 48}"
  SWEEP_BS="${SWEEP_BS:-10 11 12}"
else
  echo "ERROR: RUN_MODE must be 'pure_hbm' or 'hisparse_33ms' (got: ${RUN_MODE})" >&2
  exit 1
fi

HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-768}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.93}"
OPROJ_PIPE_MODE="${OPROJ_PIPE_MODE:-hybrid}"
SYNTHETIC_ACC_LEN="${SYNTHETIC_ACC_LEN:-2.8}"
INPUT_LEN="${INPUT_LEN:-131072}"
OUTPUT_LEN="${OUTPUT_LEN:-1024}"
PROFILE_OUTPUT_LEN="${PROFILE_OUTPUT_LEN:-128}"
PROFILE_WINNERS="${PROFILE_WINNERS:-0}"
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
  echo "=== Stopping vLLM servers across ${NUM_NODES} nodes (RUN_MODE=${RUN_MODE}) ==="
  for ip in "${NODES[@]}"; do
    ssh -o BatchMode=yes -o ConnectTimeout=5 "${ip}" \
      "docker exec ${CONTAINER_NAME} bash -lc 'pkill -9 -f \"vllm serve\" 2>/dev/null || true; pkill -9 -f \"VLLM::\" 2>/dev/null || true'" \
      >/dev/null 2>&1 || true
  done
}

preflight_ssh() {
  echo "=== Pre-flight SSH check across ${NUM_NODES} nodes ==="
  for ip in "${NODES[@]}"; do
    if ! ssh -o BatchMode=yes -o ConnectTimeout=8 "${ip}" "echo ok" >/dev/null 2>&1; then
      echo "ERROR: SSH unreachable on node ${ip}. Fix node connectivity or update NODE_IPS." >&2
      exit 1
    fi
  done
  echo "  all ${NUM_NODES}/${NUM_NODES} nodes SSH reachable"
}

launch_cluster() {
  preflight_ssh
  echo "=== Launching ${NUM_NODES}-Node EP${DP_SIZE} Draft-3 Low-TPOT Tier Cluster (RUN_MODE=${RUN_MODE}, kv=${KV_GIB}G, max_num_seqs=${MAX_NUM_SEQS}) ==="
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
        "embedding_tensor_parallel_size": 1,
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

  local attn_cfg kv_cfg
  if [[ "${RUN_MODE}" == "pure_hbm" ]]; then
    attn_cfg="$(python3 - <<PY
import json
print(json.dumps({"indexer_kv_dtype": "fp8"}))
PY
)"
    kv_cfg="$(python3 - <<PY
import json
print(json.dumps({
    "kv_connector": "DecodeBenchConnector",
    "kv_role": "kv_consumer",
    "kv_connector_extra_config": {
        "fill_mean": 0.015,
        "fill_std": 0.0,
        "startup_fill": False,
    },
}))
PY
)"
  else
    attn_cfg="$(python3 - <<PY
import json
print(json.dumps({
    "indexer_kv_dtype": "fp8",
    "hisparse_config": {
        "eager_host_mirror": True,
        "device_buffer_size": int("${DEVICE_BUFFER_SIZE:-8192}"),
    },
}))
PY
)"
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
  fi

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
$( [[ "${RUN_MODE}" == "hisparse_33ms" ]] && echo "export VLLM_ASCEND_HISPARSE_META_DEDUP=1" )
export PYTHONPATH="${pp}:\${PYTHONPATH:-}"
$( [[ -n "${TILELANG_ROOT}" ]] && echo "export TILELANG_ASCEND_ROOT=\"${TILELANG_ROOT}\"" )
$( [[ -n "${TILELANG_ROOT}" ]] && echo "export TILELANG_CACHE_DIR=\"/tmp/tl_cache_ds3_${RUN_MODE}_${idx}\"" )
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
      echo "=== ${NUM_NODES}/${NUM_NODES} Draft-3 (${RUN_MODE}) servers READY in ${elapsed}s ==="
      break
    fi
    if [[ "${elapsed}" -gt 1200 ]]; then
      echo "ERROR: timed out waiting for health after ${elapsed}s" >&2
      exit 1
    fi
    sleep 15
  done
}

get_preemptions() {
  curl -sf --max-time 5 "http://${MASTER_IP}:${PORT}/metrics" 2>/dev/null \
    | awk '/^vllm:num_preemptions_total/{sum+=$NF} END{printf "%.0f", sum+0}'
}

run_sweep() {
  local summary_jsonl="${BENCH_DIR}/sweep_${RUN_MODE}_summary.jsonl"
  : > "${summary_jsonl}"

  for bs in ${SWEEP_BS}; do
    local gbs=$((bs * DP_SIZE))
    local pre_before pre_after pre_delta res_file
    pre_before="$(get_preemptions)"
    res_file="${BENCH_DIR}/draft3_${RUN_MODE}_bs${bs}_gbs${gbs}.json"
    echo "=== Sweeping Draft-3 (${RUN_MODE}): bs=${bs}/rank (GBS=${gbs}, L=${INPUT_LEN}+${OUTPUT_LEN}) ==="

    if [[ -n "${BENCH_SCRIPT}" ]]; then
      if ! python3 -u "${BENCH_SCRIPT}" "dp${DP_SIZE}_tp1" "${BENCH_DIR}/bs${bs}_warm" \
        --concurrency "${gbs}" --input "${INPUT_LEN}" --output "${OUTPUT_LEN}" \
        --rounds 1 --warmup-output 64; then
        echo "STOP: bs=${bs} failed benchmark — halting bottom-up sweep cleanly."
        break
      fi
    else
      if ! vllm bench serve \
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
        --result-filename "$(basename "${res_file}")"; then
        echo "STOP: bs=${bs} returned non-zero — halting bottom-up sweep cleanly."
        break
      fi
    fi

    pre_after="$(get_preemptions)"
    pre_delta=$((pre_after - pre_before))
    if [[ "${pre_delta}" -gt 0 ]]; then
      echo "STOP: KV preemption detected at bs=${bs} (delta=${pre_delta}) — reached Pure-HBM KV ceiling."
      break
    fi

    if [[ -f "${res_file}" ]]; then
      python3 - "${res_file}" "${bs}" "${gbs}" "${pre_delta}" "${summary_jsonl}" <<'PY'
import json, sys
res_file, bs, gbs, pre, out_path = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
d = json.load(open(res_file))
tpot = float(d.get("mean_tpot_ms") or d.get("median_tpot_ms") or 0.0)
otps = float(d.get("output_throughput") or 0.0)
completed = int(d.get("completed") or 0)
failed = int(d.get("failed") or 0)
row = {
    "bs": bs, "gbs": gbs, "completed": completed, "failed": failed,
    "preemptions": pre, "tpot_ms": round(tpot, 3),
    "user_tps": round(1000.0 / tpot, 2) if tpot > 0 else 0.0,
    "output_tok_s": round(otps, 1),
}
with open(out_path, "a") as f:
    f.write(json.dumps(row) + "\n")
print("  RESULT:", json.dumps(row))
PY
    fi
  done

  if [[ -s "${summary_jsonl}" ]]; then
    echo "=== Tier Winner Selection (16.7 / 20.0 / 25.0 / 33.3 ms -> User TPS 60 / 50 / 40 / 30) ==="
    local winners
    winners="$(python3 - "${summary_jsonl}" "${BENCH_DIR}/tier_winners_${RUN_MODE}.json" <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
valid = [r for r in rows if r["failed"] == 0 and r["preemptions"] == 0 and r["tpot_ms"] > 0]
tiers = [("16.7ms_60tps", 16.7), ("20.0ms_50tps", 20.0), ("25.0ms_40tps", 25.0), ("33.3ms_30tps", 33.3)]
picked = {}
uniq_bs = []
for name, limit in tiers:
    cands = [r for r in valid if r["tpot_ms"] <= limit]
    if cands:
        best = max(cands, key=lambda r: (r["output_tok_s"], r["bs"]))
        picked[name] = best
        if best["bs"] not in uniq_bs:
            uniq_bs.append(best["bs"])
    else:
        picked[name] = None
json.dump({"tiers": picked, "unique_winner_bs": uniq_bs, "all_rows": rows}, open(sys.argv[2], "w"), indent=2)
for k, v in picked.items():
    if v:
        print(f"  {k}: bs={v['bs']} (GBS={v['gbs']}) TPOT={v['tpot_ms']} ms ({v['user_tps']} tok/s/user) Sys={v['output_tok_s']} tok/s", file=sys.stderr)
    else:
        print(f"  {k}: no passing point in sweep", file=sys.stderr)
print(" ".join(str(x) for x in uniq_bs))
PY
)"
    if [[ "${PROFILE_WINNERS}" == "1" && -n "${winners}" ]]; then
      echo "=== Profiling Unique Tier Winners on Rank 0: bs=[${winners}] ==="
      for bs in ${winners}; do
        local gbs=$((bs * DP_SIZE))
        echo "  profiling bs=${bs} (GBS=${gbs}) -> ${PROF_DIR}"
        curl -sf -X POST "http://${MASTER_IP}:${PORT}/start_profile" >/dev/null
        vllm bench serve \
          --backend openai-chat \
          --base-url "http://${MASTER_IP}:${PORT}" \
          --model kimi \
          --dataset-name random \
          --random-input-len "${INPUT_LEN}" \
          --random-output-len "${PROFILE_OUTPUT_LEN}" \
          --num-prompts "${gbs}" \
          --max-concurrency "${gbs}" \
          --ignore-eos \
          --save-result --result-dir "${BENCH_DIR}" \
          --result-filename "draft3_${RUN_MODE}_bs${bs}_profile.json"
        curl -sf -X POST "http://${MASTER_IP}:${PORT}/stop_profile" >/dev/null
      done
    fi
  fi
}

ACTION="all"
for arg in "$@"; do
  case "${arg}" in
    --launch)          ACTION="launch" ;;
    --sweep)           ACTION="sweep" ;;
    --stop)            ACTION="stop" ;;
    --profile-winners) PROFILE_WINNERS="1" ;;
    *) echo "Unknown flag: ${arg}" >&2; exit 1 ;;
  esac
done

case "${ACTION}" in
  launch) launch_cluster ;;
  sweep)  run_sweep ;;
  stop)   stop_all ;;
  all)    trap stop_all EXIT; launch_cluster; run_sweep ;;
esac
