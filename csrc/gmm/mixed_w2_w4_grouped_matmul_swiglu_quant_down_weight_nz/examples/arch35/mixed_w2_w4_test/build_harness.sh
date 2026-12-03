#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
vendor_dir="${1:-/home/xxz/ops-transformer-master/pkg/custom_transformer}"
toolkit_dir="${2:-/usr/local/Ascend/cann-9.2.0}"
binary="${3:-${script_dir}/../test_mixed_w2_w4_dynamic}"

header="${vendor_dir}/op_api/include/aclnnop/aclnn_mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz.h"
if [[ ! -f "$header" ]]; then
    printf 'Cannot find operator header: %s\n' "$header" >&2
    exit 2
fi
if [[ ! -f "${toolkit_dir}/x86_64-linux/include/acl/acl.h" ]]; then
    printf 'Cannot find CANN acl/acl.h under: %s\n' "$toolkit_dir" >&2
    exit 2
fi

g++ -std=c++17 -O2 -Wall -Wextra \
    "${script_dir}/test_mixed_w2_w4_dynamic.cpp" -o "$binary" \
    -I"${vendor_dir}/op_api/include/aclnnop" \
    -I"${toolkit_dir}/x86_64-linux/include" \
    -I"${toolkit_dir}/x86_64-linux/include/aclnnop" \
    -L"${vendor_dir}/op_api/lib" -lcust_opapi \
    -Wl,-rpath,"${vendor_dir}/op_api/lib" \
    -L"${toolkit_dir}/x86_64-linux/lib64" -lascendcl -lnnopbase -lpthread \
    -Wl,-rpath,"${toolkit_dir}/x86_64-linux/lib64"

printf 'Built: %s\n' "$binary"
