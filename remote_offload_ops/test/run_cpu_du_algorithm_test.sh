#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cpu-du-algorithm.XXXXXX")"
trap 'rm -rf "${BUILD_DIR}"' EXIT

CXX_BIN="${CXX:-c++}"
COMMAND=(
  "${CXX_BIN}" -std=c++17 -O3 -Wall -Wextra -Werror -pthread
  -I"${ROOT}/host_offload"
  -I"${ROOT}/test/cpu_du_algorithm"
  "${ROOT}/host_offload/cpu_du.cpp"
  "${ROOT}/test/cpu_du_algorithm/cpu_du_algorithm_candidate.cpp"
  "${ROOT}/test/cpu_du_algorithm/cpu_du_algorithm_test.cpp"
  -o "${BUILD_DIR}/cpu_du_algorithm_test"
)

printf 'REPRODUCE_COMMAND:' >&2
printf ' %q' "${COMMAND[@]}" >&2
printf '\n' >&2
"${COMMAND[@]}"

RUN_COMMAND=("${BUILD_DIR}/cpu_du_algorithm_test" "$@")
printf 'REPRODUCE_COMMAND:' >&2
printf ' %q' "${RUN_COMMAND[@]}" >&2
printf '\n' >&2
"${RUN_COMMAND[@]}"
