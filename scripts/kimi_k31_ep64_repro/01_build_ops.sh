#!/usr/bin/env bash
# Build _cann_ops_custom + vllm_ascend_C.so for Kimi K3.1 Pro on Ascend 950DT (dav-3510)
# and verify all custom _C_ascend operator schemas load cleanly (CPU-only, zero NPU needed).
#
# Usage:
#   bash scripts/kimi_k31_ep64_repro/01_build_ops.sh               # Full clean editable build
#   bash scripts/kimi_k31_ep64_repro/01_build_ops.sh --incremental # Fast Ninja rebuild of vllm_ascend_C
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
SOC_VERSION="${SOC_VERSION:-ascend950dt}"
CANN_ENV="${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
BUILD_DIR="${BUILD_DIR:-${REPO_DIR}/build/cmake_950dt}"
MAX_JOBS="${MAX_JOBS:-16}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

INCREMENTAL=0
if [[ "${1:-}" == "--incremental" ]]; then
  INCREMENTAL=1
fi

# Strictly CPU-only build (never occupy NPUs during compilation)
export ASCEND_RT_VISIBLE_DEVICES=""
export SOC_VERSION
export COMPILE_CUSTOM_KERNELS=1
export MAX_JOBS

if [[ -f "${CANN_ENV}" ]]; then
  # shellcheck disable=SC1090
  source "${CANN_ENV}" || true
elif [[ -f "/usr/local/Ascend/cann/set_env.sh" ]]; then
  # shellcheck disable=SC1091
  source "/usr/local/Ascend/cann/set_env.sh" || true
fi

echo "=== [1/3] Build Configuration ==="
echo "  REPO_DIR    = ${REPO_DIR}"
echo "  SOC_VERSION = ${SOC_VERSION}"
echo "  MAX_JOBS    = ${MAX_JOBS}"
echo "  MODE        = $([[ ${INCREMENTAL} -eq 1 ]] && echo incremental || echo full)"

cd "${REPO_DIR}"

if [[ ${INCREMENTAL} -eq 0 ]]; then
  echo "=== [2/3] Full Editable Build (_cann_ops_custom + vllm_ascend_C) ==="
  "${PYTHON_BIN}" -m pip install --no-build-isolation --no-deps -e .
else
  echo "=== [2/3] Incremental Ninja Build (vllm_ascend_C -> ${BUILD_DIR}) ==="
  if [[ ! -f "${BUILD_DIR}/build.ninja" ]]; then
    if [[ ! -d "${REPO_DIR}/vllm_ascend/_cann_ops_custom/vendors/custom_transformer" ]]; then
      echo "Building _cann_ops_custom vendor library first..."
      bash "${REPO_DIR}/csrc/build_aclnn.sh" "${REPO_DIR}" "${SOC_VERSION}"
    fi
    PY_EXE="$("${PYTHON_BIN}" -c 'import sys; print(sys.executable)')"
    TORCH_CMAKE_PREFIX="$("${PYTHON_BIN}" -c 'import torch; print(torch.utils.cmake_prefix_path)')"
    mkdir -p "${BUILD_DIR}"
    cmake -G Ninja -S "${REPO_DIR}" -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DSOC_VERSION="${SOC_VERSION}" \
      -DPython3_EXECUTABLE="${PY_EXE}" \
      -DCMAKE_PREFIX_PATH="${TORCH_CMAKE_PREFIX}"
  fi
  nice -n 10 ninja -C "${BUILD_DIR}" -j "${MAX_JOBS}" vllm_ascend_C

  SO_BUILT="$(find "${BUILD_DIR}" -maxdepth 2 -name 'vllm_ascend_C*.so' | head -n 1)"
  if [[ -z "${SO_BUILT}" ]]; then
    echo "ERROR: vllm_ascend_C*.so not found under ${BUILD_DIR}" >&2
    exit 1
  fi
  SO_NAME="$(basename "${SO_BUILT}")"
  # Atomic rename prevents SIGBUS if another process currently mmaps the .so on NFS
  cp -f "${SO_BUILT}" "${REPO_DIR}/vllm_ascend/${SO_NAME}.new"
  mv -f "${REPO_DIR}/vllm_ascend/${SO_NAME}.new" "${REPO_DIR}/vllm_ascend/${SO_NAME}"
  ls -lh "${REPO_DIR}/vllm_ascend/${SO_NAME}"
fi

echo "=== [3/3] Verifying _cann_ops_custom & _C_ascend Operator Registration ==="
if [[ ! -d "${REPO_DIR}/vllm_ascend/_cann_ops_custom/vendors/custom_transformer" ]]; then
  echo "WARNING: ${REPO_DIR}/vllm_ascend/_cann_ops_custom/vendors/custom_transformer not found." >&2
  echo "         Run full build (without --incremental) if custom vendor ops are required." >&2
fi

PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}" "${PYTHON_BIN}" - <<'PY'
import torch
import vllm_ascend.vllm_ascend_C  # noqa: F401

schemas = sorted(op for op in dir(torch.ops._C_ascend) if not op.startswith("_"))
print(f"Loaded vllm_ascend_C successfully: {len(schemas)} _C_ascend ops registered.")

required_prefixes = (
    "fast_attn_res_fwd",
    "fast_situ_mx_quant",
    "fused_add_argmax_store_embed",
    "commit_kda_state",
    "ub_reduce_scatter",
    "quant_lightning_indexer_sharedk",
    "mega_pre_",
    "quant_flash_mla_nz",
    "qmla_fast_meta",
)
missing = []
for prefix in required_prefixes:
    matches = [s for s in schemas if prefix in s]
    print(f"  {prefix:32s}: {len(matches)} op(s) -> {matches[:4]}")
    if not matches:
        missing.append(prefix)
if missing:
    raise SystemExit(f"ERROR: Missing expected _C_ascend operator prefixes: {missing}")
print("ALL REQUIRED KIMI K3.1 CUSTOM OPS VERIFIED!")
PY
