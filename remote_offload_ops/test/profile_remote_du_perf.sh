#!/usr/bin/env bash
# Pool DU W1 原实现采样；不使用旧 Torch ProcessRequest/线程名过滤器。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CAPTURE="${CLASSIFY_CAPTURE:-${ROOT}/test/urma_mock_pool/du_real.bin}"
BINARY="${CLASSIFY_PERF_BINARY:-${ROOT}/test/remote_du_replay}"
OUTPUT="${CLASSIFY_PERF_DIR:-classify_perf}"
PERF="${CLASSIFY_PERF_BIN:-perf}"
WORKER_CPU="${CLASSIFY_WORKER_CPU:-4}"
MAIN_CPU="${CLASSIFY_MAIN_CPU:-2}"
ALGORITHM="${CLASSIFY_ALGORITHM:-pairwise}"
PREFETCH="${CLASSIFY_PREFETCH:-marks}"
SYMBOL="${CLASSIFY_PERF_SYMBOL:-}"

if [[ $# -gt 1 || ($# -eq 1 && "${1:-}" != "--report-only") ]]; then
  echo "usage: bash test/profile_remote_du_perf.sh [--report-only]" >&2
  exit 2
fi
mkdir -p "${OUTPUT}"
run_log() {
  local path="$1"; shift
  printf 'REPRODUCE_COMMAND: '; printf '%q ' "$@"
  printf '2>&1 | tee %q\n' "${path}"
  "$@" 2>&1 | tee "${path}"
}
run_to() {
  local path="$1"; shift
  printf 'REPRODUCE_COMMAND: '; printf '%q ' "$@"
  printf '> %q\n' "${path}"
  "$@" > "${path}"
}

if [[ $# -eq 0 ]]; then
  if [[ ! -r "${CAPTURE}" ]]; then
    echo "capture 不存在或不可读：${CAPTURE}" >&2
    exit 2
  fi
  if [[ ! -x "${BINARY}" ]]; then
    run_log "${OUTPUT}/build.log" bash "${ROOT}/test/build_remote_du_replay.sh"
  fi
  run_log "${OUTPUT}/record.log" "${PERF}" record -o "${OUTPUT}/perf.data" \
    -e "${CLASSIFY_PERF_EVENT:-cycles:u}" -F "${CLASSIFY_PERF_FREQ:-999}" \
    --sample-cpu --call-graph fp -- \
    "${BINARY}" --capture "${CAPTURE}" --requests 32 --layers 4 \
    --workers 1 --concurrency 1 --cpus "${WORKER_CPU}" --main-cpu "${MAIN_CPU}" \
    --warmup-steps 1 --trials "${CLASSIFY_PERF_TRIALS:-200}" \
    --classify-algorithm "${ALGORITHM}" --classify-prefetch "${PREFETCH}" \
    --prefetch-distance 32 --csv "${OUTPUT}/timings.csv"
fi

run_to "${OUTPUT}/report.txt" "${PERF}" report -i "${OUTPUT}/perf.data" \
  --stdio -C "${WORKER_CPU}" --no-children --show-nr-samples \
  --percentage relative --sort dso,symbol
run_to "${OUTPUT}/source_report.txt" "${PERF}" report -i "${OUTPUT}/perf.data" \
  --stdio -C "${WORKER_CPU}" --no-children --show-nr-samples \
  --percentage relative --sort dso,srcline,symbol
ANNOTATE=(--dsos "$(basename "${BINARY}")")
if [[ -n "${SYMBOL}" ]]; then ANNOTATE+=(--symbol "${SYMBOL}"); fi
run_to "${OUTPUT}/annotate.txt" "${PERF}" annotate -i "${OUTPUT}/perf.data" \
  --stdio -C "${WORKER_CPU}" --source --percent-type local-period "${ANNOTATE[@]}"
printf 'CLASSIFY_PERF_OK report=%s source_report=%s annotate=%s\n' \
  "${OUTPUT}/report.txt" "${OUTPUT}/source_report.txt" "${OUTPUT}/annotate.txt"
