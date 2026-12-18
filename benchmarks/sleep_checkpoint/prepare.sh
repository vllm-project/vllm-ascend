#!/bin/bash
# Run in a fresh, isolated test container. Build in a private scratch directory.
set -euo pipefail
umask 077
src=/vllm-workspace/vllm-ascend
here=$(cd "$(dirname "$0")" && pwd)
driver=${1:?path to the companion source directory}
executor=${2:?path to the reference checkpoint_executor.py}
test "$(git -C "$src" rev-parse HEAD)" = 2bd343b55984c764cc87fb78adde47ec9d3c68c1
mkdir /tmp/ckpt
cp "$here"/*.py "$here"/*.sh "$here"/queue_context.cpp "$here"/worker.patch /tmp/ckpt/
cp "$driver"/{checkpoint.cpp,checkpoint.h,torch_bridge.cpp,torch_events.cpp,build.sh} /tmp/ckpt/
cp "$executor" /tmp/ckpt/checkpoint_executor.py
cd /tmp/ckpt
echo '585636240697e43c6b799c71febeea89c27763954acbd3fb1d0c6c488ccc4253  checkpoint_executor.py' | sha256sum -c -
bash build.sh
bash build_queue.sh
mkdir results overlay
cp -a "$src/vllm_ascend" overlay/
cd overlay
sha256sum -c <<'HASHES'
e28cb99bfe314117a7246105121776aa4394ab9df841537bcc7e76f90db548ba  vllm_ascend/worker/worker.py
21c567fb9da3b6be3bca16196c01534da69405242e65800992b9ec435c3284cb  vllm_ascend/device_allocator/camem.py
HASHES
git apply --no-index ../worker.patch
sha256sum -c <<'HASHES'
764808acd37270eac95a447080a678e38423152158ff4c936300b409b12e80b1  vllm_ascend/worker/worker.py
7b040aaa5e73f3a9975f06d30ff542513fd872ad443bf23f21224ce7b0873a6e  vllm_ascend/device_allocator/camem.py
HASHES
