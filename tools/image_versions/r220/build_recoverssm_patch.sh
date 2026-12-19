#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Emit a patch for the editable vllm-ascend checkout in the r220 image.
# Run from a full source clone containing both upstream commits:
#   bash tools/image_versions/r220/build_recoverssm_patch.sh > /tmp/recoverssm.patch
# Then, in the image at d610a1b53:
#   git -C /vllm-workspace/vllm-ascend apply --check /tmp/recoverssm.patch
#   git -C /vllm-workspace/vllm-ascend apply /tmp/recoverssm.patch
set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
cd "$(git -C "$script_dir" rev-parse --show-toplevel)"

base=d610a1b537101753367b08e8ecdfd976182d8c4e
operators=49c24a76000d7a2207efde9ff26747f0a9e0a21b
binding=0ec97ef2e43158ee11ea6c9a0308ef8962e7d41b

tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT
export GIT_INDEX_FILE="$tmpdir/index"
git read-tree "$base"

# r220 predates the TileLang README and the HiSparse fixture. Import the
# shared sources directly from the merged PRs. The companion patch supplies
# the r220 versions of the conflicting framework files and the V2 allocator.
git diff --no-ext-diff --binary "$operators^" "$operators" |
    git apply --cached --exclude=vllm_ascend/ops/tilelang/README.md -
git diff --no-ext-diff --binary "$binding^" "$binding" |
    git apply --cached \
        --exclude=vllm_ascend/ops/tilelang/README.md \
        --exclude=tests/ut/models/qwen4_exp/test_hisparse.py \
        --exclude=tests/ut/models/test_qwen4_exp_spec_cpu_length_sync.py \
        --exclude=vllm_ascend/attention/gdn.py \
        --exclude=vllm_ascend/models/qwen4_exp/cache_config.py \
        --exclude=vllm_ascend/models/qwen4_exp/cpu_length_sync.py \
        --exclude=vllm_ascend/models/qwen4_exp/model_state.py \
        --exclude=vllm_ascend/models/qwen4_exp/mtp.py \
        --exclude=vllm_ascend/models/qwen_gdn_recoverssm.py -
git apply --cached "$script_dir/recoverssm.patch"
git diff --no-ext-diff --cached --binary "$base"
