#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source "${KV_CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"
cann=${ASCEND_HOME_PATH:?}
"${BISHENG_CXX:-$cann/bin/bisheng}" --npu-arch=dav-3510 -xasc -std=c++17 -fPIC -O3     -Wno-deprecated-declarations -I"$cann/include" -I"$cann/asc/include"     -c plan_load_split.cpp -o plan_load_split.o
c++ -shared plan_load_split.o "${ASCENDC_RUNTIME_LIBRARY:-$cann/aarch64-linux/lib64/libascendc_runtime.a}"     -L"$cann/lib64" -lascendcl -lruntime -o libkv_plan_split_kernel.so

readarray -t torch_paths < <(python3 - <<'PY2'
from importlib.util import find_spec
from pathlib import Path
import sysconfig
import torch
print(Path(torch.__file__).parent)
print(find_spec("torch_npu").submodule_search_locations[0])
print(sysconfig.get_paths()["include"])
print(int(torch._C._GLIBCXX_USE_CXX11_ABI))
PY2
)
torch_dir=${torch_paths[0]}
npu_dir=${torch_paths[1]}
c++ -std=c++17 -O2 -shared -fPIC "-D_GLIBCXX_USE_CXX11_ABI=${torch_paths[3]}"     -I"$torch_dir/include" -I"$torch_dir/include/torch/csrc/api/include"     -I"$npu_dir/include" -I"${torch_paths[2]}" -I"$cann/include" plan_load_split_dispatch.cpp     -L"$PWD" -lkv_plan_split_kernel -L"$torch_dir/lib" -ltorch_cpu -lc10 -L"$npu_dir/lib" -ltorch_npu     -Wl,-rpath,'$ORIGIN' -o libkv_plan_split_dispatch.so
echo "SPLIT_PLAN_LOAD_BUILD_DONE"
