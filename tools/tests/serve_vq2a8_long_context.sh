#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Shared EP2 presets; existing wrappers retain their command-line overrides.
set -euo pipefail
preset="${1:?Use 64k, 256k or 1m}"
shift
case "$preset" in
  64k) context=66560; budget=128 ;;
  256k) context=263168; budget=4096 ;;
  1m) context=1049600; budget=128 ;;
  *) echo "Unknown context preset: $preset" >&2; exit 2 ;;
esac
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1}"
export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER-1}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

assets=()
if [[ -n "${GS32_OUTPUT:-}" ]]; then assets+=(--model "$GS32_OUTPUT"); fi
if [[ -n "${GS32_EP_LIBRARY:-}" || -n "${GS32_EP_BINARY:-}" ]]; then
  echo "GS32_EP_LIBRARY/GS32_EP_BINARY are obsolete; install the standard vllm-ascend ACLNN operators." >&2
  exit 2
fi

# The engine validates that this manual KV budget can accommodate the requested context.
exec python3 -u tools/serve_vq2a8.py "${assets[@]}" \
  --ep-size 2 \
  --max-model-len "$context" \
  --max-num-batched-tokens "$budget" \
  --kv-cache-mib 16384 \
  --reserve-gib 16 \
  --host 127.0.0.1 \
  --port 8003 \
  "$@"
