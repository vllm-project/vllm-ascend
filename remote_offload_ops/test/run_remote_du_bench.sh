#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${ROOT}/tmp"
BINARY="${ROOT}/tmp/remote_du_bench"
INDEX_PREFETCH="${DU_BENCH_INDEX_PREFETCH:-1}"
case "$INDEX_PREFETCH" in
  0|1) ;;
  *) echo "DU_BENCH_INDEX_PREFETCH 必须为 0 或 1（默认 1）。" >&2; exit 2 ;;
esac
command=("${CXX:-c++}" -std=c++17 -O3 -g -fno-omit-frame-pointer -Wall -Wextra -Werror -pthread
  "-DREMOTE_DU_BENCH_INDEX_PREFETCH=${INDEX_PREFETCH}"
  "${ROOT}/test/remote_du_bench.cpp"
  "${ROOT}/host_offload/remote_kv_store.cpp"
  "${ROOT}/host_offload/remote_store_control.cpp"
  "${ROOT}/host_offload/remote_store_binding.cpp" -o "${BINARY}")
printf 'REPRODUCE_COMMAND:'; printf ' %q' "${command[@]}"; printf '\n'
"${command[@]}"
CSV="${ROOT}/tmp/remote_du_bench.csv"
previous=""
for argument in "$@"; do
  if [[ "$previous" == "--experiment" && "$argument" == "interval-gather" ]]; then
    CSV="${ROOT}/tmp/remote_du_interval_gather.csv"
  fi
  previous="$argument"
done
exec "${BINARY}" --csv "$CSV" "$@"
