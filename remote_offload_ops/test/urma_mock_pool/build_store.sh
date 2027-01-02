#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CXX="${CXX:-c++}"
OUT="${STORE_BUILD_DIR:-${ROOT}/tmp/mempool-build}"
mkdir -p "${OUT}"
FLAGS=(-std=c++17 -O2 -g -Wall -Wextra -Werror -pthread)
SOURCES=("${ROOT}/host_offload/remote_kv_store.cpp" "${ROOT}/host_offload/remote_store_control.cpp" "${ROOT}/host_offload/remote_store_binding.cpp")
run() { printf '+ '; printf '%q ' "$@"; printf '\n'; "$@"; }
run "${CXX}" "${FLAGS[@]}" "${ROOT}/test/urma_mock_pool/urma_pool_server.cpp" "${SOURCES[@]}" -o "${OUT}/urma_pool_server"
run "${CXX}" "${FLAGS[@]}" "${ROOT}/test/test_remote_store.cpp" "${SOURCES[@]}" -o "${OUT}/test_remote_store"
run "${OUT}/test_remote_store"
run "${CXX}" "${FLAGS[@]}" "${ROOT}/test/test_remote_store_du.cpp" "${SOURCES[@]}" -o "${OUT}/test_remote_store_du"
run "${OUT}/test_remote_store_du"
