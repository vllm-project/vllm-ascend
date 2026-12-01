#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run against a single, already running vLLM instance (TP=2, DP=1).
set -eu

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: bash $0 MSBOOST_CHECKOUT [--dry-run|--run|--print|--restore]" >&2
    exit 2
fi

action=${2:---dry-run}
case "$action" in
    --dry-run|--run|--print|--restore) ;;
    *) echo "Unknown msboost action: $action" >&2; exit 2 ;;
esac

exec python3 "$1/affinity-sched/examples/affinity_vllm.py" --tp-size 2 --dp-size 1 "$action"
