#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
FROM swr.cn-north-12.myhuaweicloud.com/atlas_inference/cann:9.3.0_20261222201300-910b-ubuntu22.04-py3.12

WORKDIR /workspace

# Install CANN 910B (A2) ops-transformer package.
ARG TARGETPLATFORM
RUN ARCH=${TARGETPLATFORM:-$(uname -m)}; \
    case "$ARCH" in \
        "linux/arm64"|"aarch64") \
            OPS_TRANSFORMER_URL="https://ascend-ci.obs.cn-north-4.myhuaweicloud.com/package/master/20261214/aarch64/cann-910b-ops-transformer_9.3.0_linux-aarch64.run" ;; \
        "linux/amd64"|"x86_64") \
            OPS_TRANSFORMER_URL="https://ascend-ci.obs.cn-north-4.myhuaweicloud.com/package/master/20261214/x86_64/cann-910b-ops-transformer_9.3.0_linux-x86_64.run" ;; \
        *) echo "Skipping unsupported architecture: $ARCH" && exit 0 ;; \
    esac && \
    wget --quiet "$OPS_TRANSFORMER_URL" -O /tmp/cann-910b-ops-transformer.run && \
    chmod +x /tmp/cann-910b-ops-transformer.run && \
    /tmp/cann-910b-ops-transformer.run --full --quiet --install-for-all && \
    rm -f /tmp/cann-910b-ops-transformer.run

# Install clang-15 (for triton-ascend)
RUN apt-get update -y && \
    apt-get install -y git vim wget curl protobuf-compiler libprotobuf-dev net-tools gcc g++ cmake numactl libnuma-dev libibverbs-dev libhiredis-dev clang-15 && \
    update-alternatives --install /usr/bin/clang clang /usr/bin/clang-15 20 && \
    update-alternatives --install /usr/bin/clang++ clang++ /usr/bin/clang++-15 20 && \
    rm -rf /var/cache/apt/* && \
    rm -rf /var/lib/apt/lists/*

# Install modelscope (for fast download) and ray (for multinode)
RUN python3 -m pip install 'modelscope<1.38' 'ray>=2.47.1,<=2.48.0' 'protobuf>3.20.0' && \
    python3 -m pip cache purge

# Install vLLM
ARG VLLM_REPO=https://github.com/vllm-project/vllm.git
ARG VLLM_TAG=v0.35.0
ARG VLLM_COMMIT=""
ARG PYTORCH_INDEX_URL="https://download.pytorch.org/whl/cpu/"
RUN if [ -n "$VLLM_COMMIT" ]; then \
      git init /vllm-workspace/vllm && \
      git -C /vllm-workspace/vllm fetch --depth 1 $VLLM_REPO "$VLLM_COMMIT" && \
      git -C /vllm-workspace/vllm checkout FETCH_HEAD; \
    else \
      git clone --depth 1 -b $VLLM_TAG $VLLM_REPO /vllm-workspace/vllm; \
    fi && \
    VLLM_TARGET_DEVICE="empty" python3 -m pip install -e /vllm-workspace/vllm/[audio] --extra-index-url ${PYTORCH_INDEX_URL} && \
    # In x86, triton will be installed by vllm. But in Ascend, triton doesn't work correctly. we need to uninstall it.
    python3 -m pip uninstall -y triton && \
    # The same step also builds the optional Rust frontend (vllm-rs).
    cd /vllm-workspace/vllm && \
    export PATH="/root/.cargo/bin:$PATH" && \
    export PROTOC_INCLUDE=/usr/include && \
    python3 -m pip install -r requirements/build/rust.txt && \
    bash tools/build_rust.sh && \
    python3 -m pip cache purge

# Install vllm-ascend
# Dependency versions used by the vllm-ascend build.
ARG SOC_VERSION="ascend910b1"
ENV DEBIAN_FRONTEND=noninteractive
# Cap opc/c++/rust build parallelism to bound memory on shared buildkitd nodes:
# the heavy vllm-ascend compile otherwise spawns unbounded jobs and can exhaust
# a 128Gi node (OOM-killing kubelet). CI passes --build-arg MAX_JOBS=32 /
# CARGO_BUILD_JOBS=32; leaving them unset keeps the default nproc parallelism.
ARG MAX_JOBS
ARG CARGO_BUILD_JOBS
ENV SOC_VERSION=$SOC_VERSION \
    TASK_QUEUE_ENABLE=1 \
    OMP_NUM_THREADS=1
COPY . /vllm-workspace/vllm-ascend/
ARG ASCEND_INDEX_URL="https://repo.huaweicloud.com/ascend/repos/pypi \
    https://repo.huaweicloud.com/ascend/repos/pypi/nightly"
ARG COMPILE_CUSTOM_KERNELS=1
RUN export PIP_EXTRA_INDEX_URL="${ASCEND_INDEX_URL}" && \
    export VLLM_BATCH_INVARIANT=1 && \
    source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    source /usr/local/Ascend/nnal/atb/set_env.sh && \
    python3 -m pip install -e /vllm-workspace/vllm-ascend/ --extra-index-url ${PYTORCH_INDEX_URL} && \
    python3 -m pip cache purge

# ===== Install FLA and flash_attn_npu =====
ARG FLA_VERSION="26.11.0.dev20261210"
ARG FLASHINFER_ASCEND_VERSION="0.1.0b4"
ARG FLASH_ATTN_NPU_VERSION="0.6.0.post2"
ARG MOONCAKE_VERSION="0.3.14.post1"
RUN source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    source /usr/local/Ascend/nnal/atb/set_env.sh && \
    source /usr/local/Ascend/cann/set_env.sh && \
    export PIP_EXTRA_INDEX_URL="${ASCEND_INDEX_URL}" && \
    # Install memfabric_hybrid kernels
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 mfcli kernel install --soc-version A2 --install-for-all && \
    # Install flash-linear-attention-npu from the Ascend mirror
    python3 -m pip install "flash-linear-attention-npu-a2==${FLA_VERSION}" --force-reinstall --no-deps && \
    # Keep the CANN env and --no-build-isolation: the isolated build env lacks torch/torch_npu.
    # Avoid PEP 440 selecting +npu950 wheels over +npu910 on the shared Ascend index.
    FLASH_ATTN_SPEC="$(python3 -c '
import platform, re, sys, urllib.request
ver, hits = sys.argv[2], set()
arch, py = platform.machine(), f"cp{sys.version_info.major}{sys.version_info.minor}"
pat = rf"{re.escape(ver)}\+npu910[a-z0-9.]+(?=-{py}-{py}-linux_{re.escape(arch)}\.whl)"
for base in sys.argv[1].split():
    try:
        req = urllib.request.Request(base.rstrip("/") + "/flash-attn-npu/", headers={"User-Agent": "pip/24.0"})
        text = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore").replace("%2B", "+")
        hits.update(re.findall(pat, text))
    except Exception:
        pass
print(f"flash_attn_npu=={sorted(hits)[-1]}" if hits else f"flash_attn_npu=={ver}")
' "${ASCEND_INDEX_URL}" "${FLASH_ATTN_NPU_VERSION}")" && \
    FLASH_ATTN_BUILD_JOBS=$MAX_JOBS FLASH_ATTN_BUILD_NPU=910 python3 -m pip install --no-build-isolation --no-deps "${FLASH_ATTN_SPEC}" && \
    python3 -m pip install "flashinfer-ascend-a2===${FLASHINFER_ASCEND_VERSION}" && \
    # Install mooncake-transfer-engine-npu from the Ascend nightly mirror
    python3 -m pip install "mooncake-transfer-engine-npu===${MOONCAKE_VERSION}" && \
    python3 -m pip cache purge

# Append `libascend_hal.so` path (devlib) to LD_LIBRARY_PATH
RUN echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/lib' >> ~/.bashrc

RUN --mount=type=bind,source=tools/image_versions,target=/run/vllm-image-versions \
    python3 -B /run/vllm-image-versions/collect.py Dockerfile

CMD ["/bin/bash"]
