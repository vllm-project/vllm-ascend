#!/bin/bash
# Run inside the specified A3 image. The dev API is for an isolated test host.
set -eu
method=$1
extension=$2
shift 2
cd /tmp/ckpt
export VLLM_SERVER_DEV_MODE=1 OMP_NUM_THREADS=4 OMP_PROC_BIND=false
export HCCL_BUFFSIZE=200 HCCL_OP_EXPANSION_MODE=AIV
export HCCL_DETERMINISTIC=true LCCL_DETERMINISTIC=1
export ATB_MATMUL_SHUFFLE_K_ENABLE=0 CLOSE_MATMUL_K_SHIFT=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
ulimit -c 0

export PYTHONPATH="/tmp/ckpt${PYTHONPATH:+:$PYTHONPATH}"
if [[ $method == driver ]]; then
    export PYTHONPATH="/tmp/ckpt/overlay:$PYTHONPATH"
    export LD_PRELOAD=/tmp/ckpt/libtorch_checkpoint.so
fi
export VLLM_WORKER_MULTIPROC_METHOD=spawn
exec vllm serve \
    /home/vllm/weights/DeepSeek-V4-Flash-w4a8-mtp \
    --host 127.0.0.1 --port 38612 --served-model-name dsv4 \
    --enable-sleep-mode --tensor-parallel-size 4 \
    --gpu-memory-utilization 0.90 --max-model-len 4096 \
    --max-num-batched-tokens 2048 --max-num-seqs 4 \
    --tokenizer-mode deepseek_v4 --quantization ascend --block-size 32 \
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":6}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4]}' \
    --additional-config '{"rl_config":{"enabled":true,"sleep_mode_extra_cleanup":true}}' --worker-extension-cls "$extension" "$@"
