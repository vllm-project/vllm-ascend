#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CXX="${CXX:-c++}"
FLAGS=(-std=c++17 -O3 -g -fno-omit-frame-pointer -Wall -Wextra -Werror -pthread)
for source in remote_du_replay test_remote_du_parallel; do
  command=("${CXX}" "${FLAGS[@]}" "${ROOT}/test/${source}.cpp" -o "${ROOT}/test/${source}")
  printf 'REPRODUCE_COMMAND: '; printf '%q ' "${command[@]}"; printf '\n'
  "${command[@]}"
done
