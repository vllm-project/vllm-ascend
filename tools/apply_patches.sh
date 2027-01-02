#!/usr/bin/env bash
# Apply an ordered patch series to a source tree idempotently.
#
# Usage:
#   PATCH_DIR=/path/to/patches SRC_DIR=/path/to/src bash tools/apply_patches.sh [--check]
#
# The series is expected to contain 0001-*.patch .. 0007-*.patch where the last
# patch is a full-set patch touching files also modified by earlier patches.
# Re-checking 0001 with `git apply --reverse --check` after the full set has
# been applied fails even though every patch is already in place. Detect the
# fully-applied state once via the final patch and short-circuit before the
# per-patch loop.
set -euo pipefail

PATCH_DIR="${PATCH_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/third_party/sglang-patches}"
CHECK_ONLY=0
if [[ "${1:-}" == "--check" ]]; then
  CHECK_ONLY=1
  shift
fi
SRC_DIR="${SRC_DIR:-${1:-}}"

if [[ -z "$SRC_DIR" || ! -d "$SRC_DIR" ]]; then
  echo "[apply] SRC_DIR is required (set SRC_DIR or pass it as an argument)" >&2
  exit 2
fi
if [[ ! -d "$PATCH_DIR" ]]; then
  echo "[apply] PATCH_DIR not found: $PATCH_DIR" >&2
  exit 2
fi

cd "$SRC_DIR"

shopt -s nullglob
patches=("$PATCH_DIR"/*.patch)
shopt -u nullglob
if [[ ${#patches[@]} -eq 0 ]]; then
  echo "[apply] no patches under $PATCH_DIR"
  exit 0
fi
IFS=$'\n' patches=($(printf '%s\n' "${patches[@]}" | sort))
unset IFS

FULL_PATCH="${FULL_PATCH:-}"
if [[ -z "$FULL_PATCH" ]]; then
  for p in "${patches[@]}"; do
    if [[ "$(basename "$p")" == 0007-*.patch ]]; then
      FULL_PATCH="$p"
    fi
  done
fi

# Short-circuit: if the final full-set patch reverse-applies cleanly, the
# whole series is already applied; earlier per-patch reverse checks are not
# meaningful because 0007 rewrites files touched by 0001..0006.
if [[ -n "$FULL_PATCH" ]] && git apply --reverse --check "$FULL_PATCH" >/dev/null 2>&1; then
  echo "[apply] full patch series already applied (detected via $(basename "$FULL_PATCH"))"
  exit 0
fi

for patch in "${patches[@]}"; do
  name="$(basename "$patch")"
  if git apply --reverse --check "$patch" >/dev/null 2>&1; then
    echo "[apply] SKIP already applied: $name"
    continue
  fi
  if [[ "$CHECK_ONLY" == "1" ]]; then
    if git apply --check "$patch" >/dev/null 2>&1; then
      echo "[apply] OK check: $name"
    else
      echo "[apply] FAIL check: $name" >&2
      exit 1
    fi
    continue
  fi
  if ! git apply --check "$patch" >/dev/null 2>&1; then
    echo "[apply] FAIL check: $name" >&2
    exit 1
  fi
  git apply "$patch"
  echo "[apply] applied: $name"
done
echo "[apply] done"
