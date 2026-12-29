#!/bin/bash
# Stop the single-host 1P1D Qwen3.6-35B-A3B services started by start.sh.
# Reverse of start.sh's launch order: the client-facing proxy goes down
# first, then the P/D engines with their launcher trees, and the mooncake
# master last.
#
# Processes are matched by exact command-line substrings so unrelated
# ones are never touched — e.g. an editor open on p0_mooncake_50G_SSD.sh
# ("vim p0_mooncake_50G_SSD.sh") does NOT match the service pattern
# "bash ./p0_mooncake_50G_SSD.sh" below.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}" || exit 1

MODEL_PATH="/mnt/weight/Qwen3.6-35B-A3B-w8a8"
PROXY_PORT=8000
ENGINE_PORTS="8081 8088"   # P, D
MASTER_PORT=50088

# stop_by_pattern <pgrep -f pattern> [wait_secs]
# TERM first (vLLM then shuts its EngineCore/Worker children down and
# releases the NPU memory), KILL the survivors after the wait.
stop_by_pattern() {
    local pattern="$1" timeout="${2:-20}" pids
    pids="$(pgrep -f "${pattern}" || true)"
    if [ -z "${pids}" ]; then
        echo "no process for '${pattern}', skip."
        return 0
    fi
    echo "TERM -> ${pattern} (pid $(echo ${pids} | tr '\n' ' '))"
    kill -TERM ${pids} 2>/dev/null || true
    for _ in $(seq 1 "${timeout}"); do
        sleep 1
        pids="$(pgrep -f "${pattern}" || true)"
        [ -z "${pids}" ] && return 0
    done
    echo "KILL -> ${pattern} (still alive after ${timeout}s)"
    kill -KILL ${pids} 2>/dev/null || true
}

echo "=== stopping 1P1D Qwen3.6-35B-A3B services ==="

# 1) Load-balance proxy (client entry): stop accepting new traffic first.
stop_by_pattern "load_balance_proxy_server_example.py --prefiller-hosts"

# 2) P/D engines: the vllm serve main processes first, then any
#    EngineCore/Worker children that outlived them.
stop_by_pattern "vllm serve ${MODEL_PATH}"
stop_by_pattern "VLLM::EngineCore"
stop_by_pattern "VLLM::Worker_TP"

# 3) Launcher trees (normally already gone with 2 — killed here for
#    completeness, e.g. after a KILLed engine).
stop_by_pattern "bash \./p0_mooncake_50G_SSD.sh"
stop_by_pattern "bash \./d0_mooncake_50G_SSD.sh"
stop_by_pattern "launch_online_dp_p0_mooncake_50G_SSD.py"
stop_by_pattern "launch_online_dp_d0_mooncake_50G_SSD.py"

# 4) Mooncake master.
stop_by_pattern "mooncake_master --port ${MASTER_PORT}"

echo
echo "=== verification ==="
all_closed=1
for p in ${PROXY_PORT} ${ENGINE_PORTS} ${MASTER_PORT}; do
    if netstat -ltn 2>/dev/null | grep -q ":${p} "; then
        echo "port ${p}: STILL LISTENING"
        all_closed=0
    else
        echo "port ${p}: closed"
    fi
done

residual="$(pgrep -f "load_balance_proxy_server_example.py|VLLM::|launch_online_dp_[pd]0_mooncake|mooncake_master --port|vllm serve ${MODEL_PATH}" || true)"
if [ -n "${residual}" ]; then
    echo "residual processes: $(echo ${residual} | tr '\n' ' ')"
    all_closed=0
else
    echo "no residual service processes."
fi

if [ "${all_closed}" -eq 1 ]; then
    echo "all services stopped."
else
    echo "WARN: something is still up — see above."
    exit 1
fi
