#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build inside the target Ascend image after installing torch and torch_npu.
set -euo pipefail
cd "$(dirname "$0")/../.."
p=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
target=${1:-vllm_ascend/attention/_mega_gdn_nz.so}
work=$(mktemp -d)
trap 'rm -f "$work/nz_alias.so"; rmdir "$work"' EXIT
g++ -O2 -std=c++17 -fPIC -shared \
    tools/mega_gdn_nz/nz_alias.cpp -o "$work/nz_alias.so" \
    -I"$p/torch/include" -I"$p/torch/include/torch/csrc/api/include" -I"$p/torch_npu/include" \
    -L"$p/torch/lib" -L"$p/torch_npu/lib" -ltorch_npu -ltorch -ltorch_cpu -lc10
install -m 755 "$work/nz_alias.so" "$target"
sha256sum "$target"
