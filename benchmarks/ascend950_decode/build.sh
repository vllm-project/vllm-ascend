#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
cd "${1:?pass the prepared scratch directory}"
out=$PWD/pkg
cann=${ASCEND_HOME_PATH:?source the CANN environment first}
test -d gemm && test -d "$out/vllm_ascend"
test ! -e ac6
(cd "$cann/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc" && sha256sum -c "$src/qfa/vendor.sha256")
(cd gemm && DG_USE_LOCAL_VERSION=0 MAX_JOBS=2 python setup.py build_ext --inplace)
cp -R gemm/deep_gemm "$out/decode_gemm"
python "$src/qfa/gen_ac.py"
python "$src/qfa/dense_port.py" ac6
(cd ac6/quant_flash_attn/op_kernel &&
    bisheng -O3 -fPIC --shared -x asc --npu-arch=dav-3510 -I. -I../../common -I../../common/op_kernel \
    -I../../common/op_kernel/arch35 q29.asc -o "$out/libq29.so" -L"$cann/lib64" -lascendcl)
torch=$(python -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent)')
npu=$(python -c 'import torch_npu, pathlib; print(pathlib.Path(torch_npu.__file__).parent)')
inc=$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')
compile() {
    g++ -std=c++17 -O2 -fPIC -shared "$@" -I"$cann/include" -I"$torch/include" \
        -I"$torch/include/torch/csrc/api/include" -I"$npu/include" -I"$inc" \
        -I"$npu/include/third_party/acl/inc" -L"$npu/lib" -L"$torch/lib" -L"$cann/lib64" \
        -ltorch_npu -lc10 -ltorch_cpu -lopapi -lascendcl -lnnopbase
}
compile "$src/moe/mx_buffer.cpp" -o "$out/queued.so"
compile "$src/qfa/submit.cpp" -L"$out" -lq29 -Wl,-rpath,'$ORIGIN' -o "$out/submit29.so"
