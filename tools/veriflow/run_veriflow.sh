#!/bin/bash
# Veriflow runner
# Usage:
#   ./run_veriflow.sh                     # default: config/project1.yaml
#   ./run_veriflow.sh project1            # by project name -> config/project1.yaml
#   ./run_veriflow.sh config/my.yaml      # by full path
#   ./run_veriflow.sh project2 --test-case perf-baseline --limit 8 -v
#   ./run_veriflow.sh --download-dataset gsm8k      # pre-fetch raw datasets
#   ./run_veriflow.sh evalscope_benchmarks --download-dataset all
# A bare first arg that isn't a flag is treated as a project name or config
# path. Everything after it is forwarded to run_veriflow.py.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Marker file: run_veriflow.py touches it (path in $VF_EXTERNAL_MARKER) when
# the run contains external-server test cases — the model server was started
# manually by the user and must NOT be killed by our exit trap.
VF_EXTERNAL_MARKER="$(mktemp /tmp/veriflow_external.XXXXXX)"
rm -f "$VF_EXTERNAL_MARKER"
export VF_EXTERNAL_MARKER

kill_servers() {
    if [ -f "$VF_EXTERNAL_MARKER" ]; then
        echo "External-server test case detected — leaving serve processes alone."
        rm -f "$VF_EXTERNAL_MARKER"
        return
    fi
    echo "Cleaning up server processes..."
    pkill -f "vllm serve" 2>/dev/null || true
    pkill -f "VLLM::" 2>/dev/null || true
    pkill -f "sglang.launch_server" 2>/dev/null || true
    pkill -f "sglang serve" 2>/dev/null || true
    sleep 2
}
trap kill_servers EXIT

# If the first arg is a project name or config path, hoist it onto --config.
# Heuristic: first arg doesn't start with '-' and isn't empty.
if [ $# -gt 0 ] && [[ "$1" != -* ]]; then
    PROJ="$1"; shift
    if [ -f "$PROJ" ]; then
        CONFIG="$PROJ"                                   # full path
    elif [ -f "config/${PROJ}.yaml" ]; then
        CONFIG="config/${PROJ}.yaml"                     # bare project name
    elif [ -f "config/${PROJ}.yml" ]; then
        CONFIG="config/${PROJ}.yml"
    else
        echo "Error: project config not found for '$PROJ' (looked for $PROJ, config/$PROJ.yaml)" >&2
        exit 2
    fi
    python3 run_veriflow.py --config "$CONFIG" "$@"
else
    # No project arg: use the default config (config/project1.yaml).
    python3 run_veriflow.py "$@"
fi
