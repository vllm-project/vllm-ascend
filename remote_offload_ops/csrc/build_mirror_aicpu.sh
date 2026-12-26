#!/usr/bin/env bash
# 纯AICPU mirror kernel，不链接Hcomm，不改CANN系统目录/验签设置。
set -euo pipefail
SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KERNEL_ROOT="${SOURCE_ROOT}/src/copy_sfa_mtp_c8/op_kernel_aicpu"
MIRROR_AICPU_OUT_DIR="${MIRROR_AICPU_OUT_DIR:-${SOURCE_ROOT}/../tmp/mirror-aicpu}"
MIRROR_AICPU_COMPILER="${AICPU_CXX_COMPILER:-}"
if [[ -z "${MIRROR_AICPU_COMPILER}" ]]; then
  for candidate in \
    "${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/toolkit/toolchain/hcc/bin/aarch64-target-linux-gnu-g++" \
    "${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/tools/hcc/bin/aarch64-target-linux-gnu-g++" \
    aarch64-target-linux-gnu-g++ aarch64-linux-gnu-g++; do
    if command -v "${candidate}" >/dev/null 2>&1; then
      MIRROR_AICPU_COMPILER="${candidate}"; break
    fi
  done
fi
if [[ -z "${MIRROR_AICPU_COMPILER}" ]] && [[ "$(uname -m)" == aarch64 ]]; then
  MIRROR_AICPU_COMPILER=g++
fi
if [[ -z "${MIRROR_AICPU_COMPILER}" ]] || ! command -v "${MIRROR_AICPU_COMPILER}" >/dev/null 2>&1; then
  echo '[mirror-aicpu] set AICPU_CXX_COMPILER to the CANN aarch64 Linux g++ compiler' >&2
  exit 2
fi
case "$("${MIRROR_AICPU_COMPILER}" -dumpmachine)" in
  aarch64*linux*) ;;
  *) echo '[mirror-aicpu] compiler must target aarch64 Linux (not the Host/macOS target)' >&2; exit 2 ;;
esac
mkdir -p "${MIRROR_AICPU_OUT_DIR}"
"${MIRROR_AICPU_COMPILER}" -std=c++17 -O3 -fPIC -fvisibility=hidden \
  -Wall -Wextra -Werror -shared -Wl,-z,relro,-z,now,-z,noexecstack \
  "${KERNEL_ROOT}/copy_sfa_mirror_aicpu.cpp" -o "${MIRROR_AICPU_OUT_DIR}/libcopy_sfa_mirror_aicpu.so"
cp "${KERNEL_ROOT}/libcopy_sfa_mirror_aicpu.json" "${MIRROR_AICPU_OUT_DIR}/libcopy_sfa_mirror_aicpu.json"
echo "[mirror-aicpu] built ${MIRROR_AICPU_OUT_DIR}/libcopy_sfa_mirror_aicpu.so"
echo "[mirror-aicpu] set COPY_SFA_MIRROR_AICPU_JSON to the absolute path of the sibling .json"
