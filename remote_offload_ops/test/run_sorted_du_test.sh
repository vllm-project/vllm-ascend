#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sorted-du.XXXXXX")"
trap 'rm -rf "${BUILD_DIR}"' EXIT
COMMAND=("${CXX:-c++}" -std=c++17 -O3 -Wall -Wextra -Werror -pthread
  "${ROOT}/test/test_sorted_du.cpp" -o "${BUILD_DIR}/test_sorted_du")
printf 'REPRODUCE_COMMAND:'
printf ' %q' "${COMMAND[@]}"
printf '\n'
"${COMMAND[@]}"
printf 'REPRODUCE_COMMAND: %q\n' "${BUILD_DIR}/test_sorted_du"
"${BUILD_DIR}/test_sorted_du"
