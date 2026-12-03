#!/bin/bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# ----------------------------------------------------------------------------------------------------------
# Build wheel package and optionally install

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

# Auto-detect SoC version from npu-smi if not specified
detect_soc_version() {
    # 优先通过 torch_npu runtime 获取完整 SoC 名称（含子型号，如 Ascend910_9362）
    # npu-smi info 只报告基类名（如 Ascend910），无法区分 910B 和 910_93 子型号
    local torch_soc=$(python3 -c "
import torch, torch_npu
print(torch.npu.get_device_name(0))
" 2>/dev/null)

    if [ -n "${torch_soc}" ]; then
        # 这里的短名是 CANN 的**编译目录短名**（opp/.../kernel/config/<短名>/），
        # 依据 CANN SOC_TO_SHORT_SOC_MAP：Ascend910_9362/9372/9381/9382/9391/9392
        # 均归 ascend910_93（已在 CANN 9.0.0 上用 acl.get_soc_name() 核对）。
        # 注意：勿与 baseline_resolver.py 的逻辑标签 910b2 混淆——那是 baseline
        # 数据的业务硬件名，与编译短名是两套独立体系，不必相等。
        case "${torch_soc}" in
            Ascend910B*)     echo "ascend910b" ; return ;;
            Ascend910_93*)   echo "ascend910_93" ; return ;;
            Ascend950*)      echo "ascend950" ; return ;;
        esac
    fi

    # 兜底: npu-smi info（仅基类名，无法区分子型号时返回空）
    local npu_name=$(npu-smi info 2>/dev/null | grep -oP 'Ascend\S+' | head -1)
    case "${npu_name}" in
        Ascend910B1|Ascend910B2|Ascend910B3|Ascend910B4) echo "ascend910b" ;;
        Ascend910_93*)  echo "ascend910_93" ;;
        Ascend950*)     echo "ascend950" ;;
        *)              echo "" ;;
    esac
}

SOC_VERSION=""
INSTALL=false
while [[ $# -gt 0 ]]; do
    case $1 in
        --soc=*)
            SOC_VERSION="${1#*=}"
            shift
            ;;
        --install)
            INSTALL=true
            shift
            ;;
        *)
            shift
            ;;
    esac
done

if [ -z "${SOC_VERSION}" ]; then
    SOC_VERSION=$(detect_soc_version)
    if [ -z "${SOC_VERSION}" ]; then
        echo "[ERROR] Cannot detect SoC version. Use --soc=<soc_version> to specify."
        echo "Supported values: ascend910b, ascend910_93, ascend950"
        exit 1
    fi
    echo "[INFO] Auto-detected SoC: ${SOC_VERSION}"
fi
export NPU_ARCH="${SOC_VERSION}"

echo "=== Building lplb_npu wheel package ==="
echo "NPU_ARCH: ${NPU_ARCH}"

# Clean dist directory
DIST_DIR="${SCRIPT_DIR}/dist"
rm -rf "${DIST_DIR}"
mkdir -p "${DIST_DIR}"

# Build wheel
bash "${SCRIPT_DIR}/scripts/build_wheel.sh"

if [[ "${INSTALL}" == "true" ]]; then
    echo "=== Installing wheel package ==="
    "${PYTHON:-python3}" -m pip install ${DIST_DIR}/lplb_npu*.whl --force-reinstall --no-deps
fi

echo ""
echo "=== Build complete ==="
ls -la "${DIST_DIR}"