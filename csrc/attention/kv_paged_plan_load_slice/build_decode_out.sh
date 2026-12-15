#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source "${KV_CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"
cann=${ASCEND_HOME_PATH:?}
common_inc=${KV_ACLNN_COMMON_INC:-"${KV_BF_ORDERED_ROOT:?set KV_BF_ORDERED_ROOT or KV_ACLNN_COMMON_INC}/src/torch_extension/cann_ops_transformer/common"}
readarray -t torch_paths < <(python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path
import sysconfig
import torch
print(Path(torch.__file__).parent)
print(Path(find_spec("torch_npu").origin).parent)
print(sysconfig.get_paths()["include"])
print(int(torch._C._GLIBCXX_USE_CXX11_ABI))
PY
)
torch_dir=${torch_paths[0]}
npu_dir=${torch_paths[1]}
c++ -std=c++17 -O2 -shared -fPIC "-D_GLIBCXX_USE_CXX11_ABI=${torch_paths[3]}" \
    -I"$torch_dir/include" -I"$torch_dir/include/torch/csrc/api/include" -I"${torch_paths[2]}" \
    -I"$cann/include" -I"$npu_dir/include" -I"$common_inc" \
    decode_kv_out.cpp -L"$npu_dir/lib" -ltorch_npu -L"$torch_dir/lib" -ltorch_cpu -lc10 -L"$cann/lib64" -lascendcl \
    -o libkv_decode_out.so
echo "DECODE_KV_OUT_BUILD_DONE"
