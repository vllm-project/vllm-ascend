#!/usr/bin/env bash

#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
# Adapted from https://github.com/vllm-project/vllm/tree/main/tools
#

show_help() {
    cat <<'EOF'
Usage: bash format.sh [changed|all|ci]

Modes:
  changed  Check uncommitted changes (staged, unstaged and untracked files).
           This is the default. Untracked files ignored by Git are skipped.
  all      Run local hooks on all tracked files.
  ci       Run all tracked files through the manual hook stage used by CI.
EOF
}

if (( $# > 1 )); then
    echo "Expected at most one format mode." >&2
    show_help >&2
    exit 2
fi

mode=${1-changed}
case "$mode" in
    -h|--help|help)
        show_help
        exit 0
        ;;
    changed|all|ci) ;;
    *)
        echo "Unknown format mode: $mode" >&2
        show_help >&2
        exit 2
        ;;
esac

if ! command -v pre-commit &> /dev/null; then
    echo "Error: pre-commit is not installed. Run: pip install -r requirements-lint.txt" >&2
    exit 1
fi

# TODO: cleanup SC exclude
export SHELLCHECK_OPTS="--exclude=SC2046,SC2006,SC2086"
case "$mode" in
    changed)
        if ! command -v git &> /dev/null; then
            echo "Error: git is not installed." >&2
            exit 1
        fi
        repo_root=$(git rev-parse --show-toplevel) || exit 1
        cd "$repo_root" || exit 1

        # Porcelain v1 gives one XY status per path, even for partially staged
        # files. Disable rename detection so each NUL record holds one path.
        set -o pipefail
        git status --porcelain=v1 -z --no-renames --untracked-files=all | {
            changed_files=()
            while IFS= read -r -d '' entry; do
                file=${entry:3}
                case "${entry:0:2}" in
                    DD|AU|UD|UA|DU|AA|UU)
                        echo "Error: resolve Git conflicts before formatting $file." >&2
                        exit 1
                        ;;
                    "D ") continue ;;  # A recreated file has a separate untracked entry.
                esac
                [[ -f $file ]] || continue
                # Keep leading dashes from being parsed as pre-commit options.
                [[ $file == -* ]] && file="./$file"
                changed_files+=("$file")
            done

            if [[ ${#changed_files[@]} -eq 0 ]]; then
                echo "No changed files to format."
                exit 0
            fi
            pre-commit run --files "${changed_files[@]}"
        }
        ;;
    all)
        pre-commit run --all-files
        ;;
    ci)
        pre-commit run --all-files --hook-stage manual
        ;;
esac
