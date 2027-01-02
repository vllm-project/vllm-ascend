#!/usr/bin/env bash
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "usage: CPU_DU_PERF_EVENT=cycles:u $0 python test/remote_offload_656_perf.py ..." >&2
  exit 2
fi

OUTPUT="${CPU_DU_PERF_OUTPUT:-cpu_du_perf.data}"
EVENT="${CPU_DU_PERF_EVENT:-cycles:u}"
FREQUENCY="${CPU_DU_PERF_FREQ:-999}"
ANNOTATE_SYMBOL="${CPU_DU_PERF_ANNOTATE_SYMBOL:-}"
RECORD_EXTRA=()
if [[ "${CPU_DU_PERF_BRANCH_STACK:-0}" == "1" ]]; then
  RECORD_EXTRA+=(-b)
fi
COMMS=""
for worker in {0..31}; do
  printf -v name 'cpu_du_%02d' "${worker}"
  COMMS="${COMMS}${COMMS:+,}${name}"
done

printf 'REPRODUCE_COMMAND:'
printf ' %q' perf record -o "${OUTPUT}" -e "${EVENT}" \
  -F "${FREQUENCY}" -g --call-graph fp "${RECORD_EXTRA[@]}" -- "$@"
printf '\n'
perf record -o "${OUTPUT}" -e "${EVENT}" \
  -F "${FREQUENCY}" -g --call-graph fp "${RECORD_EXTRA[@]}" -- "$@"

printf 'REPRODUCE_REPORT_COMMAND:'
printf ' %q' perf report -i "${OUTPUT}" --stdio \
  --no-children --show-nr-samples --percentage relative \
  --sort comm,dso,symbol --comms "${COMMS}" \
  --symbol-filter ProcessRequest
printf '\n'
perf report -i "${OUTPUT}" --stdio \
  --no-children --show-nr-samples --percentage relative \
  --sort comm,dso,symbol --comms "${COMMS}" \
  --symbol-filter ProcessRequest

printf 'REPRODUCE_SOURCE_REPORT_COMMAND:'
printf ' %q' perf report -i "${OUTPUT}" --stdio \
  --no-children --show-nr-samples --percentage relative \
  --sort comm,srcline,symbol --comms "${COMMS}" \
  --symbol-filter ProcessRequest
printf '\n'
perf report -i "${OUTPUT}" --stdio \
  --no-children --show-nr-samples --percentage relative \
  --sort comm,srcline,symbol --comms "${COMMS}" \
  --symbol-filter ProcessRequest

if [[ -n "${ANNOTATE_SYMBOL}" ]]; then
  printf 'REPRODUCE_ANNOTATE_COMMAND:'
  printf ' %q' perf annotate -i "${OUTPUT}" --stdio \
    --percent-type local-period --symbol "${ANNOTATE_SYMBOL}"
  printf '\n'
  perf annotate -i "${OUTPUT}" --stdio \
    --percent-type local-period --symbol "${ANNOTATE_SYMBOL}"
fi
