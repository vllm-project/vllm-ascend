#!/bin/bash
# Single-host 1P1D launch for Qwen3.6-35B-A3B.
# Prefill runs on NPU 12,13 (port 8081); Decode runs on NPU 14,15 (port 8088).
# On a multi-node deployment, run this file on each node and adapt the device
# offset / local IP / HCCL base port to that node.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}" || exit 1

LOCAL_IP="10.246.63.49"    # change to the local service IP
PREFILL_DEVICE_OFFSET=12
DECODE_DEVICE_OFFSET=14

# Mooncake master (KV store service). Start it before the P/D engines.
# Skip if the RPC port is already listening, so re-running start.sh does not
# spawn a duplicate master.
MOONCAKE_MASTER_PORT=50088
if (ss -ltn 2>/dev/null || netstat -ltn 2>/dev/null) | grep -q ":${MOONCAKE_MASTER_PORT} "; then
    echo "mooncake_master already listening on ${MOONCAKE_MASTER_PORT}, skip."
else
    export MOONCAKE_CONFIG_PATH="${SCRIPT_DIR}/mooncake_50G_SSD_P_31.json"
    nohup mooncake_master \
        --port "${MOONCAKE_MASTER_PORT}" \
        --eviction_high_watermark_ratio 0.9 \
        --eviction_ratio 0.1 \
        --default_kv_lease_ttl 11000 \
        --enable_offload=true \
        --client_ttl=120 > /mntd/work/mooncake_master.log 2>&1 &
    echo "mooncake_master started on ${MOONCAKE_MASTER_PORT} (pid $!)."
fi

nohup python launch_online_dp_p0_mooncake_50G_SSD.py \
    --dp-size 1 \
    --tp-size 2 \
    --dp-size-local 1 \
    --dp-rank-start 0 \
    --dp-address "${LOCAL_IP}" \
    --dp-rpc-port 12321 \
    --vllm-start-port 8081 \
    --device-offset "${PREFILL_DEVICE_OFFSET}" \
    --hccl-base-port 60000 > /mntd/work/launch-p.log 2>&1 &

nohup python launch_online_dp_d0_mooncake_50G_SSD.py \
    --dp-size 1 \
    --tp-size 2 \
    --dp-size-local 1 \
    --dp-rank-start 0 \
    --dp-address "${LOCAL_IP}" \
    --dp-rpc-port 12321 \
    --vllm-start-port 8088 \
    --device-offset "${DECODE_DEVICE_OFFSET}" \
    --hccl-base-port 61000 > /mntd/work/launch-d.log 2>&1 &

# Load-balance proxy: clients hit :8000 and it routes prefill to 8081 / decode
# to 8088. Start it after P/D. Skip if :8000 is already listening.
# The http(s)_proxy env vars must be cleared for this process: otherwise the
# proxy inherits a corporate proxy and its prefill/decode forwarding to
# LOCAL_IP gets hijacked (403 from the corporate gateway).
PROXY_DIR="/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1"
PROXY_PORT=8000
if (ss -ltn 2>/dev/null || netstat -ltn 2>/dev/null) | grep -q ":${PROXY_PORT} "; then
    echo "load balance proxy already listening on ${PROXY_PORT}, skip."
elif [ -f "${PROXY_DIR}/load_balance_proxy_server_example.py" ]; then
    ( cd "${PROXY_DIR}" && \
      env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy \
          -u ALL_PROXY -u all_proxy NO_PROXY="*" no_proxy="*" \
      nohup python3 load_balance_proxy_server_example.py \
          --prefiller-hosts "${LOCAL_IP}" \
          --prefiller-ports 8081 \
          --decoder-hosts "${LOCAL_IP}" \
          --decoder-ports 8088 \
          --host "${LOCAL_IP}" \
          --port "${PROXY_PORT}" > /mntd/work/proxy.log 2>&1 & )
    echo "load balance proxy started on ${PROXY_PORT}."
else
    echo "WARN: ${PROXY_DIR}/load_balance_proxy_server_example.py not found, skip proxy."
fi
