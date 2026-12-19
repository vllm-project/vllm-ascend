#!/bin/bash
# Own one local server at a time. Never attach a test client to another server.
set -euo pipefail
cd /tmp/ckpt
umask 077
ulimit -c 0
mode=${1:?driver, native, rebuild, proof or dp-proof}
run="results/$mode"
method=$mode
extension=verify_weights.Verify
args=()
cards=2
client=(measure.py "$run" 10)
case "$mode" in
    driver|native) ;;
    rebuild) args+=(--distributed-executor-backend checkpoint_executor.NPUCheckpointExecutor) ;;
    proof|dp-proof)
        method=driver
        extension=proof_worker.Verify
        client=(check_weights.py "$run" 2s 1)
        if [[ $mode == dp-proof ]]; then
            cards=4
            args+=(--data-parallel-size 2 --enable-expert-parallel --api-server-count 1)
            client=(check_weights.py "$run" 1 1s)
        fi ;;
    *) exit 2 ;;
esac
test -z "${LD_PRELOAD:-}"
test "${TASK_QUEUE_ENABLE:-}" = 1
test -z "${ACLNN_CACHE_LIMIT+x}"
python -c 'import socket,sys; sys.flags.optimize == 0 or sys.exit("Python assertions required"); socket.socket().bind(("127.0.0.1",38612))'
mkdir "$run"
ln -sT "$run" current
if [[ $mode == proof && ${2:-} == trace ]]; then touch "$run/trace_qli"; fi
for i in 0 1 2; do
    npu-smi info >"$run/idle$i.txt"
    test "$(grep -c 'No running processes found' "$run/idle$i.txt")" = "$cards"
    python -c 'import card,sys; assert list(card.usage(open(sys.argv[1]).read())) == list(range(4 if sys.argv[2]=="2" else 0,8))' "$run/idle$i.txt" "$cards"
done
src=/vllm-workspace/vllm-ascend
if [[ $method == driver ]]; then src=/tmp/ckpt/overlay; fi
(
    cd "$src"
    sha256sum vllm_ascend/worker/worker.py vllm_ascend/device_allocator/camem.py /tmp/ckpt/{lib*.so,*.py,*.sh}
) >"$run/sources.txt"
printf 'CKPT_METHOD=%s\nTASK_QUEUE_ENABLE=%s\n' "$method" "$TASK_QUEUE_ENABLE" >"$run/env"
bash serve.sh "$method" "$extension" "${args[@]}" >"$run/server.log" 2>&1 &
server=$!
echo "$server" >"$run/pid"
stop_server() {
    if [[ -r /proc/$server/cmdline ]] && grep -qa 'DeepSeek-V4-Flash-w4a8-mtp' "/proc/$server/cmdline"; then
        kill -TERM "$server" || true
    fi
}
trap stop_server EXIT
rc=0
timeout -k 15s 4100 python -u "${client[@]}" >"$run/test.log" 2>&1 || rc=$?
echo "$rc" >"$run/test.status"
stop_server
trap - EXIT
for _ in {1..90}; do
    [[ -e /proc/$server ]] || break
    sleep 1
done
test ! -e "/proc/$server"
wait "$server" || true
npu-smi info >"$run/post.txt"
sleep 12
npu-smi info >"$run/settled.txt"
test "$(grep -c 'No running processes found' "$run/settled.txt")" = "$cards"
unlink current
tail -5 "$run/test.log"
exit "$rc"
