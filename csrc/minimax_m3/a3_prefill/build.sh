#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in an A3 CANN 9.3.0.P253 container after sourcing its environment.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cann=${CANN_ROOT:-/usr/local/Ascend/cann-9.3.0.P253}
ops=${OPS_ROOT:-"$cann/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc"}
ops=$(cd "$ops" && pwd)
inc="$cann/aarch64-linux/tikcpp/tikcfw"
mega="$ops/mega_moe/op_kernel/arch22"
cc=${BISHENG:-bisheng}
target=${1:?usage: bash build.sh OUTPUT_DIRECTORY | --check}
libs=(bf25.so cursor.so fc3.so fc8.so m31_gbsa_padded.so submit.so)
if [[ $target == --check ]]; then
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/a3-check.XXXXXXXX")
else
    mkdir -p "$target"
    out=$(cd "$target" && pwd)
    for lib in "${libs[@]}" SHA256SUMS; do
        [[ ! -e "$out/$lib" ]] || { echo "Already exists: $out/$lib" >&2; exit 1; }
    done
    tmp=$(mktemp -d "$out/.a3-build.XXXXXXXX")
fi
trap 'rm -rf -- "$tmp"' EXIT

# BF16 and INT8 share TopK, but need distinct score and Fixpipe policies.
for dtype in c8 bf16; do
    cp -RL "$ops/msa_index_score/op_kernel" "$tmp/$dtype"
    cp "$here/msa/page16.inc" "$tmp/$dtype/arch22/"
done
mkdir -p "$tmp/gbsa/kernel_tiling"
printf '#pragma once\n' > "$tmp/gbsa/kernel_tiling/kernel_tiling.h"
cp -RL "$ops/generic_block_sparse_attention/op_kernel" "$tmp/gbsa/op_kernel"
python3 -B "$here/specialize.py" "$tmp"
if [[ $target == --check ]]; then
    python3 -B "$here/megamoe/specialize.py" "$mega"
    echo "PASS MSA, GBSA and MegaMoE source digests"
    exit 0
fi

compile_msa() {
    local dtype=$1 bf16=$2 lib=$3
    "$cc" -xasc -O2 --npu-arch=dav-2201 -std=c++17 -shared -fPIC -DMSA_BF16="$bf16" \
        -I"$tmp/$dtype" -I"$cann/include" -I"$cann/include/ascendc" \
        -I"$cann/compiler/tikcpp/tikcfw" -I"$cann/compiler/tikcpp/tikcfw/interface" \
        -I"$cann/compiler/tikcpp/tikcfw/impl" "$here/msa/index_score.asc" \
        -L"$cann/lib64" -lascendcl -lruntime -o "$tmp/$lib"
}

compile_msa c8 0 cursor.so
compile_msa bf16 1 bf25.so

flags=(-xasc -O3 --npu-arch=dav-2201 -std=c++17 -shared -fPIC)
headers=(-I"$inc" -I"$inc/interface" -I"$inc/impl" -I"$inc/lib" -I"$cann/include")
links=(-L"$cann/lib64" -lascendcl -lruntime)
(cd "$tmp/gbsa" && "$cc" "${flags[@]}" -I"$tmp/gbsa" -I"$tmp/gbsa/op_kernel" "${headers[@]}" \
    "$here/gbsa/attention.asc" "${links[@]}" -o "$tmp/m31_gbsa_padded.so")

# Generates and checks both W4 and W8 overlays, then builds fc3.so and fc8.so.
python3 -B "$here/megamoe/specialize.py" "$mega" --output "$tmp" --compiler "$cc" "${flags[@]}" \
    -I"$mega" -I"$mega/utils" -I"$ops/common/op_kernel" -I"$ops/common/catlass/include" \
    "${headers[@]}" "${links[@]}"

package_path() {
    python3 -B -c 'import importlib.util, sys; print(next(iter(importlib.util.find_spec(sys.argv[1]).submodule_search_locations)))' "$1"
}
torch=$(package_path torch)
npu=$(package_path torch_npu)
pyinc=$(python3 -B -c 'import sysconfig; print(sysconfig.get_path("include"))')
"${CXX:-g++}" -std=c++17 -O2 -fPIC -shared -I"$npu/include" -I"$torch/include" \
    -I"$torch/include/torch/csrc/api/include" -I"$pyinc" -I"$cann/include" \
    -I"$cann/opp/built-in/op_impl/ai_core/tbe/impl/ascendc" -L"$npu/lib" -L"$torch/lib" \
    "$here/queue/submit.cpp" -ltorch_npu -ltorch_cpu -lc10 -o "$tmp/submit.so"

check_symbols() {
    local lib=$1 exports symbol
    shift
    exports=$(nm -D --defined-only "$tmp/$lib")
    for symbol in "$@"; do
        grep -qE " $symbol$" <<<"$exports" || { echo "Missing $lib/$symbol" >&2; exit 1; }
    done
}
check_symbols cursor.so launch_msa
check_symbols bf25.so launch_msa
check_symbols m31_gbsa_padded.so m31_launch
check_symbols fc3.so m31_fc3 m31_info
check_symbols fc8.so m31_fc3 m31_info
check_symbols submit.so submit_m submit_g submit_f submit_i
(cd "$tmp" && sha256sum "${libs[@]}" | tee SHA256SUMS && mv "${libs[@]}" SHA256SUMS "$out/")
