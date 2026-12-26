#!/usr/bin/env bash
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
# Sync the PR checkout over the image-baked vllm-ascend tree while preserving
# compiled native artifacts when the PR did not change csrc build inputs.
#
# The nightly image ships a pre-compiled vllm-ascend (root Dockerfile builds
# with COMPILE_CUSTOM_KERNELS=1). The old flow deleted the whole tree and
# rebuilt every PR-triggered run. This script instead:
#   1. computes the tracked csrc hash of the PR checkout (same formula as
#      _ensure_csrc_cache.yaml / _selected_tests.yaml:
#      git ls-files -s -- csrc setup.py CMakeLists.txt cmake | sha256sum);
#   2. derives the image-side hash WITHOUT requiring any Dockerfile change:
#      the image-baked tree still carries the .git index of the commit the
#      image was built from (COPY . from a full actions/checkout workspace;
#      no later image step touches the index). An optional stamp file
#      (/vllm-workspace/vllm-ascend-image-csrc-hash.txt) takes precedence
#      when present;
#   3. on match: replaces the tree with PR sources but restores the compiled
#      artifacts (.so, _cann_ops_custom, lib, include), so the install step
#      can run with COMPILE_CUSTOM_KERNELS=0;
#   4. on mismatch, missing .git, or unreadable index: replaces the tree
#      without restoring stale artifacts, so the install step compiles from
#      source (old path).
#
# Outputs (GITHUB_OUTPUT):
#   csrc_unchanged=true|false
#
# Usage: sync_pr_source.sh <source_root> <installed_root>
set -euo pipefail

SRC="${1:?source root required}"        # ./temp-vllm-ascend (PR checkout)
DST="${2:?installed root required}"      # /vllm-workspace/vllm-ascend

# Same tracked-input manifest as the CI csrc cache keys.
csrc_hash_of() {
  local root="$1"
  git -c safe.directory="$root" -C "$root" \
    ls-files -s -- csrc setup.py CMakeLists.txt cmake
}

PR_MANIFEST=$(csrc_hash_of "$SRC")
if [ -z "$PR_MANIFEST" ]; then
  echo "::warning::no tracked csrc inputs found in $SRC; forcing full rebuild."
  PR_CSRC_HASH=""
else
  PR_CSRC_HASH=$(printf '%s\n' "$PR_MANIFEST" | sha256sum | awk '{print $1}')
fi

# Optional explicit stamp takes precedence; otherwise derive the image-side
# hash from the .git index baked into the image (no Dockerfile change needed).
IMAGE_HASH_FILE="/vllm-workspace/vllm-ascend-image-csrc-hash.txt"
if [ -f "$IMAGE_HASH_FILE" ]; then
  IMAGE_CSRC_HASH=$(cat "$IMAGE_HASH_FILE")
elif [ -e "$DST/.git" ]; then
  # The image build copies a full actions/checkout workspace (COPY .) into
  # /vllm-workspace/vllm-ascend, so the shipped .git index reflects exactly
  # the commit the image was built from. (-e covers both a .git directory and
  # a gitfile-style .git pointer; git -C resolves either.)
  image_manifest=$(git -c safe.directory="$DST" -C "$DST" \
    ls-files -s -- csrc setup.py CMakeLists.txt cmake 2>/dev/null || true)
  if [ -n "$image_manifest" ]; then
    IMAGE_CSRC_HASH=$(printf '%s\n' "$image_manifest" | sha256sum | awk '{print $1}')
  else
    IMAGE_CSRC_HASH=""
  fi
else
  IMAGE_CSRC_HASH=""
fi

unchanged=false
if [ -n "$PR_CSRC_HASH" ] && [ -n "$IMAGE_CSRC_HASH" ] && [ "$PR_CSRC_HASH" = "$IMAGE_CSRC_HASH" ]; then
  unchanged=true
fi

echo "PR csrc hash:    ${PR_CSRC_HASH:-<none>}"
echo "Image csrc hash: ${IMAGE_CSRC_HASH:-<missing stamp>}"

# Stash image-built artifacts only when they are still valid for this PR.
if [ "$unchanged" = "true" ]; then
  ARTIFACT_DIR=$(mktemp -d /tmp/va-artifacts.XXXXXX)
  for d in _cann_ops_custom lib include; do
    if [ -d "$DST/$d" ]; then
      cp -a "$DST/$d" "$ARTIFACT_DIR/"
    fi
  done
  find "$DST" -maxdepth 1 -name '*.so' -type f -exec cp -a {} "$ARTIFACT_DIR/" \; || true
else
  ARTIFACT_DIR=""
  echo "::notice::csrc inputs changed (or stamp missing); dropping image-built artifacts and rebuilding from source."
fi

# Replace the tree with the PR checkout.
rm -rf "$DST"
cp -a "$SRC" "$DST"

# Restore the preserved artifacts into the fresh tree.
if [ "$unchanged" = "true" ] && [ -n "$ARTIFACT_DIR" ]; then
  for d in _cann_ops_custom lib include; do
    if [ -d "$ARTIFACT_DIR/$d" ]; then
      rm -rf "$DST/$d"
      cp -a "$ARTIFACT_DIR/$d" "$DST/$d"
    fi
  done
  cp -a "$ARTIFACT_DIR"/*.so "$DST"/ 2>/dev/null || true
  rm -rf "$ARTIFACT_DIR"
fi

echo "csrc_unchanged=$unchanged" >> "${GITHUB_OUTPUT:-/dev/null}"
echo "CSRC_UNCHANGED=$unchanged" >> "${GITHUB_ENV:-/dev/null}"
echo "sync_pr_source: csrc_unchanged=$unchanged"
