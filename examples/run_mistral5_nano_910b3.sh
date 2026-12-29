#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Tested on 4 x Ascend 910B3 with vLLM b4ba5f853 and the matching Ascend plugin.
# Activate the installed environment first. Use the original Mistral-format snapshot.
set -eo pipefail

: "${MODEL_DIR:?Set MODEL_DIR to the local NemoChonk-Nano-95B-A7B-Preview directory}"
for file in params.json tekken.json consolidated.safetensors.index.json; do
    if [[ ! -s "$MODEL_DIR/$file" ]]; then
        echo "Missing or empty file: $MODEL_DIR/$file" >&2
        exit 1
    fi
done

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}"
export VLLM_VERSION="${VLLM_VERSION:-0.36.0.dev0}"
export OMP_NUM_THREADS="${NANO_OMP_NUM_THREADS:-4}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# mode=0 disables torch.compile. The Ascend V2 runner captures and replays
# whole decode steps as ACL graphs. Chunked prefill runs eagerly.
exec vllm serve "$MODEL_DIR" \
    --served-model-name nano \
    --host 127.0.0.1 --port "${PORT:-18765}" \
    --config-format mistral --load-format mistral --tokenizer-mode mistral \
    --reasoning-parser mistral --language-model-only --dtype bfloat16 \
    --tensor-parallel-size 4 --disable-prefix-caching --enable-chunked-prefill \
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8]}' \
    --max-model-len "${MAX_MODEL_LEN:-4096}" --max-num-batched-tokens 2048 --max-num-seqs 8 \
    --gpu-memory-utilization 0.86 --seed 42 "$@"
