#!/bin/bash
# coding=utf-8
# Launch offline prefill/decode single-side benchmarks for vLLM (Ascend NPU).
#
# Usage (on the host):
#   bash run_bench.sh prefill            # prefill-only baseline
#   bash run_bench.sh decode             # decode-only baseline (skip_prefill)
#   bash run_bench.sh all                # both, sequentially
#   bash run_bench.sh decode --batch-size 16 --input-max-len 4096
#
# Extra args after the mode are forwarded to vllm_infer.py.
# Inside the container (/.dockerenv exists) the script runs locally instead of
# docker-exec'ing into itself.
#
# Overridable via environment:
#   CONTAINER          docker container to exec into when run on the host (default: vllm-ascend-bench)
#   PREFILL_YAML       prefill config (default: config/kimi_k3_prefill_only_8p.yaml)
#   DECODE_YAML        decode  config (default: config/kimi_k3_decode_only_8p.yaml)
#   HCCL_SOCKET_IFNAME / GLOO_SOCKET_IFNAME  NIC used by HCCL/Gloo (default: enp34s0f1)

set -euo pipefail

CONTAINER="${CONTAINER:-vllm-ascend-bench}"
MODE="${1:-all}"
shift || true
EXTRA_ARGS=("$@")

WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFILL_YAML="${PREFILL_YAML:-config/kimi_k3_prefill_only_8p.yaml}"
DECODE_YAML="${DECODE_YAML:-config/kimi_k3_decode_only_8p.yaml}"

run_case() {
    local yaml_file="$1"
    shift
    local cmd=(
        bash -lc "
        set -e
        cd '${WORK_DIR}'
        source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
        source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_WORKER_MULTIPROC_METHOD=spawn
        export VLLM_ENABLE_V1_MULTIPROCESSING=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1
        export HCCL_CONNECT_TIMEOUT=3600
        export HCCL_SOCKET_IFNAME=\${HCCL_SOCKET_IFNAME:-enp34s0f1}
        export GLOO_SOCKET_IFNAME=\${GLOO_SOCKET_IFNAME:-enp34s0f1}
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        mkdir -p logs
        python3 vllm_infer.py --config '${yaml_file}' $*
        "
    )
    local tag
    tag="$(basename "${yaml_file}" .yaml)_$(date +%Y%m%d_%H%M%S)"

    if [ -f /.dockerenv ]; then
        echo "====> running inside container: ${cmd[*]}"
        "${cmd[@]}" 2>&1 | tee "logs/${tag}.log"
    else
        echo "====> running in container ${CONTAINER}"
        docker exec -w "${WORK_DIR}" "${CONTAINER}" "${cmd[@]}" 2>&1 | tee "logs/${tag}.log"
    fi
}

case "${MODE}" in
    prefill) run_case "${PREFILL_YAML}" "${EXTRA_ARGS[*]:-}" ;;
    decode)  run_case "${DECODE_YAML}"  "${EXTRA_ARGS[*]:-}" ;;
    all)     run_case "${PREFILL_YAML}" "${EXTRA_ARGS[*]:-}"
             run_case "${DECODE_YAML}"  "${EXTRA_ARGS[*]:-}" ;;
    *)       echo "Usage: $0 {prefill|decode|all} [extra vllm_infer.py args]"
             exit 1 ;;
esac
