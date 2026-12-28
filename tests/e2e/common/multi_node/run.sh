#!/bin/bash
set -euo pipefail

BISECT_SOC="${1:-}"
MAX_GOOD_AGE_DAYS="${2:-3}"
BISECT_SCENE="${3:-multi_node}"

export VLLM_ASCEND_BUILD_CACHE_DIR="/root/.cache/vllm-ascend/csrc-build-cache/${BISECT_SOC:-unknown}/node-${LWS_WORKER_INDEX:-0}"

# Color definitions
GREEN="\033[0;32m"
BLUE="\033[0;34m"
YELLOW="\033[0;33m"
RED="\033[0;31m"
NC="\033[0m" # No Color

MULTI_NODE_TEST_PATH="${MULTI_NODE_TEST_PATH:-tests/e2e/common/multi_node/test_multi_node.py}"

# Configuration
# Never read or write the pip HTTP cache. It lives on the shared /root/.cache
# volume, where a stale index page cached by another lane hides newly published
# nightly pins. Pod-wide for the whole script, including build-isolation
# subprocesses, and pip will not create /root/.cache/pip.
export PIP_NO_CACHE_DIR=1
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH
# cann and atb environment setup
source /usr/local/Ascend/ascend-toolkit/set_env.sh
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BISECT_ARGS_HELPER="${SCRIPT_DIR}/bisect_args.sh"
if [ ! -f "$BISECT_ARGS_HELPER" ]; then
    BISECT_ARGS_HELPER="${SCRIPT_DIR}/../../nightly/scripts/bisect_args.sh"
fi
# shellcheck source=../../nightly/scripts/bisect_args.sh
source "$BISECT_ARGS_HELPER"
DOWNLOAD_ARCHIVE_HELPER="${SCRIPT_DIR}/download_archive.sh"
# shellcheck source=download_archive.sh
source "$DOWNLOAD_ARCHIVE_HELPER"

# The CANN install directory varies between release (cann-9.1.0) and daily
# (e.g. cann-2026.08.03) images, so discover it dynamically instead of
# hardcoding a version-specific path. The ascendnpu-ir component is optional;
# a missing component must not abort the script.
CANN_DIR=$(ls -d /usr/local/Ascend/cann-* 2>/dev/null | head -1 || true)
CANN_IR_SET_ENV="${CANN_DIR}/share/info/ascendnpu-ir/bin/set_env.sh"
if [ -n "${CANN_DIR}" ] && [ -f "${CANN_IR_SET_ENV}" ]; then
    source "${CANN_IR_SET_ENV}"
else
    echo "WARNING: ascendnpu-ir set_env.sh not found (CANN_DIR=${CANN_DIR:-none}), skipping" >&2
fi

set +eu
if [ -f /usr/local/Ascend/nnal/atb/set_env.sh ]; then
    source /usr/local/Ascend/nnal/atb/set_env.sh
else
    echo "WARNING: /usr/local/Ascend/nnal/atb/set_env.sh not found, skipping" >&2
fi
set -eu

# Home path for aisbench
export BENCHMARK_HOME=${WORKSPACE}/vllm-ascend/benchmark

# Logging configurations
export VLLM_LOGGING_LEVEL="INFO"
# Reduce glog verbosity for mooncake
export GLOG_minloglevel=1
# Set transformers to offline mode to avoid downloading models during tests
export HF_HUB_OFFLINE="1"
# Default is 600s
export VLLM_ENGINE_READY_TIMEOUT_S=1800

# Function to print section headers
print_section() {
    echo -e "\n${BLUE}=== $1 ===${NC}"
}

print_failure() {
    echo -e "${RED}${FAIL_TAG:-test_failed} ✗ ERROR: $1${NC}"
    exit 1
}

# Function to print success messages
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

# Function to print error messages and exit
print_error() {
    echo -e "${RED}✗ ERROR: $1${NC}"
    exit 1
}

show_vllm_info() {
    cd "$WORKSPACE"
    echo "Installed vLLM-related Python packages:"
    pip list | grep vllm || echo "No vllm packages found."

    echo ""
    echo "============================"
    echo "vLLM Git information"
    echo "============================"
    cd vllm
    if [ -d .git ]; then
    echo "Branch:      $(git rev-parse --abbrev-ref HEAD)"
    echo "Commit hash: $(git rev-parse HEAD)"
    echo "Author:      $(git log -1 --pretty=format:'%an <%ae>')"
    echo "Date:        $(git log -1 --pretty=format:'%ad' --date=iso)"
    echo "Message:     $(git log -1 --pretty=format:'%s')"
    echo "Tags:        $(git tag --points-at HEAD || echo 'None')"
    echo "Remote:      $(git remote -v | head -n1)"
    echo ""
    else
    echo "No .git directory found in vllm"
    fi
    cd ..

    echo ""
    echo "============================"
    echo "vLLM-Ascend Git information"
    echo "============================"
    cd vllm-ascend
    if [ -d .git ]; then
    echo "Branch:      $(git rev-parse --abbrev-ref HEAD)"
    echo "Commit hash: $(git rev-parse HEAD)"
    echo "Author:      $(git log -1 --pretty=format:'%an <%ae>')"
    echo "Date:        $(git log -1 --pretty=format:'%ad' --date=iso)"
    echo "Message:     $(git log -1 --pretty=format:'%s')"
    echo "Tags:        $(git tag --points-at HEAD || echo 'None')"
    echo "Remote:      $(git remote -v | head -n1)"
    echo ""
    else
    echo "No .git directory found in vllm-ascend"
    fi
    cd ..
}

check_npu_info() {
    echo "====> Check NPU info"
    npu-smi info
    cat "/usr/local/Ascend/ascend-toolkit/latest/$(uname -i)-linux/ascend_toolkit_install.info"
}

# Git endpoints are tried in order: in-cluster git-cdn, ghfast.top, direct
# GitHub. Each proxy tier can be disabled by setting its variable to an empty
# string, e.g. GIT_CDN_BASE_URL="" GHFAST_BASE_URL="" for a direct connection.
GIT_CDN_DEFAULT_BASE_URL="http://git-cdn-service.git-cdn.svc.cluster.local:8000/"
GHFAST_DEFAULT_BASE_URL="https://ghfast.top/https://github.com/"
GIT_PROBE_REPO="vllm-project/vllm-ascend.git"
GIT_PROBE_TIMEOUT_S="${GIT_PROBE_TIMEOUT_S:-15}"

# Drop insteadOf rewrites this script owns (value == https://github.com/). Runs
# may share a HOME on bare metal, and git would otherwise apply stale entries
# from earlier runs while keeping unrelated rewrites intact.
reset_github_rewrite() {
    local key value
    while read -r key value; do
        if [ -n "$key" ] && [ "$value" = "https://github.com/" ]; then
            git config --global --unset-all "$key" 2>/dev/null || true
        fi
    done < <(git config --global --get-regexp '^url\..*\.insteadof$' 2>/dev/null || true)
}

# base="" means direct GitHub: no rewrite at all.
apply_git_rewrite() {
    local base="${1%/}"
    reset_github_rewrite
    if [ -z "$base" ]; then
        echo "====> git proxy: direct https://github.com (no rewrite)"
        return 0
    fi
    git config --global url."${base}/".insteadOf "https://github.com/"
    echo "====> git proxy: https://github.com/ -> ${base}/"
}

# A bare TCP connect is not enough: the proxy may accept the socket and then
# return 5xx, serve a stale cache, or reject refs. ls-remote checks DNS + TCP +
# HTTP + repo lookup and is cheap.
git_endpoint_reachable() {
    local base="${1%/}" url
    if [ -z "$base" ]; then
        url="https://github.com/${GIT_PROBE_REPO}"
    else
        url="${base}/${GIT_PROBE_REPO}"
    fi
    timeout "${GIT_PROBE_TIMEOUT_S}" \
        git ls-remote --exit-code "$url" HEAD >/dev/null 2>&1
}

select_git_endpoint() {
    local cdn="${GIT_CDN_BASE_URL-$GIT_CDN_DEFAULT_BASE_URL}"
    local ghfast="${GHFAST_BASE_URL-$GHFAST_DEFAULT_BASE_URL}"
    local candidates=() candidate

    if [ -n "$cdn" ]; then
        candidates+=("$cdn")
    fi
    if [ -n "$ghfast" ]; then
        candidates+=("$ghfast")
    fi
    candidates+=("")

    for candidate in "${candidates[@]}"; do
        if git_endpoint_reachable "$candidate"; then
            apply_git_rewrite "$candidate"
            return 0
        fi
        echo "WARNING: git endpoint '${candidate:-direct GitHub}' is unreachable; trying next" >&2
    done

    # Keep the direct path so the real clone reports a normal error instead of
    # hanging on a dead proxy.
    echo "WARNING: no git endpoint passed the probe; using direct GitHub" >&2
    apply_git_rewrite ""
}

check_and_config() {
    echo "====> Configure mirrors and git proxy"
    select_git_endpoint
    # Abort stalled transfers instead of hanging: <1 KB/s for 30 s.
    git config --global http.lowSpeedLimit 1000
    git config --global http.lowSpeedTime 30
    pip config set global.index-url https://mirrors.huaweicloud.com/repository/pypi/simple/
    pip config set global.trusted-host mirrors.huaweicloud.com
    export PIP_EXTRA_INDEX_URL="https://repo.huaweicloud.com/ascend/repos/pypi \
        https://repo.huaweicloud.com/ascend/repos/pypi/nightly \
        https://download.pytorch.org/whl/cpu/"
    pip config set global.timeout 120
}

install_extra_components() {
    echo "====> Installing extra components for DeepSeek-v3.2-exp-bf16"

    if ! wget -q https://vllm-ascend.obs.cn-north-4.myhuaweicloud.com/vllm-ascend/a3/CANN-custom_ops-sfa-linux.aarch64.run; then
        echo "Failed to download CANN-custom_ops-sfa-linux.aarch64.run"
        return 1
    fi
    chmod +x ./CANN-custom_ops-sfa-linux.aarch64.run
    ./CANN-custom_ops-sfa-linux.aarch64.run --quiet

    if ! wget -q https://vllm-ascend.obs.cn-north-4.myhuaweicloud.com/vllm-ascend/a3/custom_ops-1.0-cp311-cp311-linux_aarch64.whl; then
        echo "Failed to download custom_ops wheel"
        return 1
    fi
    pip install custom_ops-1.0-cp311-cp311-linux_aarch64.whl

    export ASCEND_CUSTOM_OPP_PATH="/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
    export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/op_api/lib/${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    source /usr/local/Ascend/ascend-toolkit/set_env.sh

    rm -f CANN-custom_ops-sfa-linux.aarch64.run \
          custom_ops-1.0-cp311-cp311-linux_aarch64.whl
    echo "====> Extra components installation completed"
}

checkout_and_install_vllm() {
    echo "====> Checkout and install vllm from ref: ${VLLM_REF}"
    # The nightly image ships an editable vllm checkout at /vllm-workspace/vllm.
    # Fetch the requested ref into it and refresh the editable install.
    # Mirrors tools/bisect/version_compat.py (_switch_vllm).
    cd "$WORKSPACE/vllm" || {
        echo "ERROR: $WORKSPACE/vllm not found in image, cannot override vllm ref"
        return 1
    }
    git remote add origin https://github.com/vllm-project/vllm.git 2>/dev/null || \
        git remote set-url origin https://github.com/vllm-project/vllm.git
    # Fetch the tag ref itself when the ref names a tag: a plain
    # "git fetch origin <tag>" only fetches the commit object and leaves
    # no local tag ref, so vllm's setuptools_scm falls back to a wrong
    # 0.1.dev1+g<sha> version instead of the release version.
    if ! git fetch --depth 1 origin "+refs/tags/${VLLM_REF}:refs/tags/${VLLM_REF}" 2>/dev/null; then
        if ! git fetch --depth 1 origin "$VLLM_REF"; then
            git fetch --depth 1 origin "refs/heads/$VLLM_REF" || \
                { echo "ERROR: cannot fetch vllm ref '$VLLM_REF' (use a full commit SHA, tag, or branch name)"; return 1; }
        fi
    fi
    git checkout -f FETCH_HEAD
    VLLM_TARGET_DEVICE=empty pip install -e . --no-input --disable-pip-version-check
    # setuptools_scm falls back to 0.1.dev1+g<sha> when the ref carries no tag
    # information (bare SHA / branch); surface it instead of silently
    # misrouting every vllm_version_is() check in vllm-ascend.
    local installed_vllm_version
    installed_vllm_version=$(pip show vllm 2>/dev/null | sed -n 's/^Version: //p')
    if [[ "$installed_vllm_version" == 0.1.dev* ]]; then
        echo "WARNING: vllm version fell back to '$installed_vllm_version': ref '$VLLM_REF' carries no tag info. Version-gated code paths in vllm-ascend may misbehave; prefer a release tag for reliable results."
    fi
}
checkout_src() {
    echo "====> Checkout source code"
    mkdir -p "$WORKSPACE"
    cd "$WORKSPACE"
    pip uninstall -y vllm-ascend || true
    cp -r "$WORKSPACE/vllm-ascend/benchmark" /tmp/aisbench-backup || true

    # Do NOT rm -rf the image-baked tree: when the PR did not change csrc
    # build inputs, the compiled native artifacts (.so/_cann_ops_custom/lib/
    # include) stay valid and are preserved so install_vllm_ascend can skip
    # kernel compilation (COMPILE_CUSTOM_KERNELS=0). Same hash formula as
    # _ensure_csrc_cache.yaml / _selected_tests.yaml and the image stamp
    # written by the root Dockerfile (/vllm-workspace/vllm-ascend-image-csrc-hash.txt).

    if [ ! -d "$WORKSPACE/vllm-ascend" ]; then
        echo "Cloning vllm-ascend from $VLLM_ASCEND_REMOTE_URL"
        git clone --depth 1 --recurse-submodules "$VLLM_ASCEND_REMOTE_URL" "$WORKSPACE/vllm-ascend"
        cd "$WORKSPACE/vllm-ascend"
        # Under `set -euo pipefail` grep exits 1 when VLLM_ASCEND_REF is a
        # branch name (e.g. main) that matches no refs/pull/*/head entry,
        # which silently killed the whole script right after cloning. Add
        # `|| true` so "no PR ref matched" falls through to the branch
        # checkout in the else branch below, as intended.
        PR_REF=$(git ls-remote origin 'refs/pull/*/head' | grep "^${VLLM_ASCEND_REF}" | awk '{print $2}' | head -1 || true)
        if [ -n "$PR_REF" ]; then
            git fetch --depth 1 origin "$PR_REF"
            git checkout FETCH_HEAD
        elif [[ "$VLLM_ASCEND_REF" =~ ^[0-9a-fA-F]{40}$ ]]; then
            # A historical commit may be absent from the shallow clone.
            git fetch --depth 1 origin "$VLLM_ASCEND_REF"
            git checkout --detach "$VLLM_ASCEND_REF"
        else
            git fetch origin '+refs/pull/*/head:refs/remotes/pull/*' 2>/dev/null || true
            git checkout "$VLLM_ASCEND_REF"
        fi
        git submodule update --init --recursive
        export CSRC_UNCHANGED=false
    else
        # The image ships the tree; fetch the PR ref into it instead of
        # re-cloning, then decide artifact preservation by csrc hash.
        cd "$WORKSPACE/vllm-ascend"
        git config --global --add safe.directory "$WORKSPACE/vllm-ascend" || true

        # Capture the IMAGE-side csrc hash BEFORE any git checkout rewrites
        # the index. No Dockerfile change is required: the image-baked tree
        # still carries the .git index of the commit the image was built
        # from (COPY . of a full actions/checkout workspace; no later image
        # step touches the index). An optional stamp file
        # (/vllm-workspace/vllm-ascend-image-csrc-hash.txt) takes precedence.
        local image_manifest image_hash
        image_hash=""
        if [ -f /vllm-workspace/vllm-ascend-image-csrc-hash.txt ]; then
            image_hash=$(cat /vllm-workspace/vllm-ascend-image-csrc-hash.txt)
        else
            image_manifest=$(git ls-files -s -- csrc setup.py CMakeLists.txt cmake 2>/dev/null || true)
            if [ -n "$image_manifest" ]; then
                image_hash=$(printf '%s\n' "$image_manifest" | sha256sum | awk '{print $1}')
            fi
        fi

        git remote add origin "$VLLM_ASCEND_REMOTE_URL" 2>/dev/null || \
            git remote set-url origin "$VLLM_ASCEND_REMOTE_URL"
        PR_REF=$(git ls-remote origin 'refs/pull/*/head' | grep "^${VLLM_ASCEND_REF}" | awk '{print $2}' | head -1 || true)
        if [ -n "$PR_REF" ]; then
            git fetch --depth 1 origin "$PR_REF"
            git checkout -f FETCH_HEAD
        elif [[ "$VLLM_ASCEND_REF" =~ ^[0-9a-fA-F]{40}$ ]]; then
            git fetch --depth 1 origin "$VLLM_ASCEND_REF"
            git checkout --detach "$VLLM_ASCEND_REF"
        else
            git fetch origin '+refs/pull/*/head:refs/remotes/pull/*' 2>/dev/null || true
            git checkout -f "$VLLM_ASCEND_REF"
        fi
        git submodule update --init --recursive

        # csrc-hash gate: PR hash (after checkout) vs image hash (before).
        local pr_manifest pr_hash
        pr_manifest=$(git -C "$WORKSPACE/vllm-ascend" ls-files -s -- csrc setup.py CMakeLists.txt cmake)
        pr_hash=""
        if [ -n "$pr_manifest" ]; then
            pr_hash=$(printf '%s\n' "$pr_manifest" | sha256sum | awk '{print $1}')
        fi
        if [ -n "$pr_hash" ] && [ -n "$image_hash" ] && [ "$pr_hash" = "$image_hash" ]; then
            echo "csrc unchanged (hash=$pr_hash): preserving image-built native artifacts"
            # The tree was updated in place above (git checkout -f), so the
            # compiled artifacts are still on disk; pip uninstall only dropped
            # the egg-link. Nothing to restore, just export the verdict.
            export CSRC_UNCHANGED=true
        else
            echo "csrc changed or image hash unavailable (pr=${pr_hash:-none}, image=${image_hash:-missing}): dropping image-built artifacts for a clean rebuild"
            # Stale artifacts must not survive a csrc change: remove them so
            # the source build below compiles everything from scratch.
            rm -f "$WORKSPACE"/vllm-ascend/*.so
            rm -rf "$WORKSPACE"/vllm-ascend/_cann_ops_custom \
                "$WORKSPACE"/vllm-ascend/lib \
                "$WORKSPACE"/vllm-ascend/include 2>/dev/null || true
            export CSRC_UNCHANGED=false
        fi
    fi
}

install_vllm_ascend() {
    echo "====> Install vllm-ascend"
    pip install -r "$WORKSPACE/vllm-ascend/requirements-nightly.txt"
    # Keep the daily-built packages shipped by the image (torch/torch-npu/
    # torchvision/torchaudio, triton-ascend, memfabric/memcache) while still
    # installing the other runtime dependencies declared by requirements.txt.
    # `|| true` matters: grep returns 1 when every line is filtered out while
    # this script runs with `set -euo pipefail`.
    grep -vE '^(torch|torch-npu|torchvision|torchaudio|triton-ascend|memfabric_hybrid|memcache_hybrid)[=<>!]' \
        "$WORKSPACE/vllm-ascend/requirements.txt" > /tmp/requirements-runtime.txt || true
    pip install -r /tmp/requirements-runtime.txt
    if [ "${CSRC_UNCHANGED:-false}" = "true" ]; then
        echo "csrc unchanged: reuse image-built native artifacts, skip kernel compilation"
        # Same skip path as _selected_tests.yaml on an L0 cache hit.
        COMPILE_CUSTOM_KERNELS=0 pip install -e "$WORKSPACE/vllm-ascend" --no-deps
    else
        echo "csrc changed: compiling kernels from source"
        pip install -e "$WORKSPACE/vllm-ascend" --no-deps
    fi
}

install_aisbench() {
    echo "====> Install AISBench benchmark"

    BENCH_DIR="$WORKSPACE/vllm-ascend/benchmark"

    cp -r /tmp/aisbench-backup "$BENCH_DIR"

    cd "$BENCH_DIR"
    pip install -e . \
        -r requirements/api.txt \
        -r requirements/extra.txt

}

show_triton_ascend_info() {
    echo "====> Check triton ascend info"
    clang -v
    which bishengir-compile
    pip show triton-ascend
}

kill_npu_processes() {
  pgrep python3 | xargs -r kill -9
  pgrep VLLM | xargs -r kill -9

  sleep 4
}

run_tests_with_log() {
    set +e
    kill_npu_processes
    mkdir -p "${LOG_PREFIX}"
    echo "====> Run pytest entry: $MULTI_NODE_TEST_PATH"
    local log_file="${LOG_PREFIX}/node_${LWS_WORKER_INDEX:-?}_pytest.log"
    pytest -sv --show-capture=no "$MULTI_NODE_TEST_PATH" 2>&1 | tee "$log_file"
    ret=$?
    echo "pytest exit code: ret=${ret}"
    # Save every AISBench experiment before AOP can rerun tests or pods are deleted.
    # Each test pod has its own checkout; the destination belongs to this run.
    local outputs_ret=0
    if [ -d outputs ]; then
        local outputs_dest="${LOG_PREFIX}/aisbench_outputs/node-${LWS_WORKER_INDEX:-0}"
        if ! mkdir -p "$outputs_dest" || ! cp -a outputs/. "$outputs_dest/"; then
            echo "::error::Failed to preserve AISBench outputs at $outputs_dest"
            outputs_ret=1
        fi
    fi
    set -e
    if [ "${LWS_WORKER_INDEX:-}" = "0" ]; then
        if [ $ret -eq 0 ]; then
            print_success "All tests passed!"
            touch "${LOG_PREFIX}/aop_done" 2>/dev/null
        else
            echo "Leader: waiting 10s for worker logs..."
            sleep 10
            if [ "${AOP_MULTI_ENABLED:-}" = "true" ]; then
                set +e; aop_pipeline; set -e
            fi
            local done_file="${LOG_PREFIX}/aop_done"
            touch "$done_file"
            echo "Leader: notifying workers (${done_file})"
            echo -e "${RED}${FAIL_TAG:-test_failed} ✗ ERROR: Some tests failed${NC}"
            exit 1
        fi
    elif [ "${AOP_MULTI_ENABLED:-}" = "true" ]; then
        if [ $ret -eq 0 ]; then
            echo "Worker: test passed, waiting for leader..."
            local wait_timeout=30
            while [ $wait_timeout -gt 0 ] && [ ! -f "${LOG_PREFIX}/aop_done" ]; do
                sleep 1
                wait_timeout=$((wait_timeout - 1))
            done
        fi
        if [ ! -f "${LOG_PREFIX}/aop_done" ]; then
            # Per-run coordination dir under LOG_PREFIX (unique per LWS instance).
            # The historical fixed default (/root/.cache/nightly_bisect/coord)
            # lives on the shared PVC, so a leftover or concurrent run's state
            # there would corrupt this run's barrier protocol.
            local coord="${COORD_DIR:-${LOG_PREFIX}/nightly_bisect_coord}"
            if [ -n "${COORD_DIR:-}" ]; then
                coord="${COORD_DIR}/${LOG_PREFIX##*/}"
            fi
            local release="${LOG_PREFIX}/aop_done"
            mkdir -p "$coord" "$LOG_PREFIX"
            # Use the same per-run namespace for the leader's join gate.
            touch "${LOG_PREFIX}/worker_ready_${LWS_WORKER_INDEX}"
            echo "Worker: signalling ready at ${LOG_PREFIX}/worker_ready_${LWS_WORKER_INDEX}"
            echo "Worker: joining bisect as worker node (index ${LWS_WORKER_INDEX})..."
            cd "$WORKSPACE/vllm-ascend"
            build_bisect_extra_args
            BISECT_EXTRA_ARGS+=(--run-scoped-coord)
            # Guard the agent: under `set -e` an uncaught crash would take the
            # whole pod down silently; instead capture the exit code and keep
            # the logs collectable.
            local worker_bisect_rc=0
            python -m tools.bisect.auto_bisect \
                --scene multi_node \
                --config-yaml "${CONFIG_YAML_PATH}" \
                --bad-commit "${BISECT_BAD_COMMIT:-HEAD}" \
                --soc "$BISECT_SOC" \
                --coord-dir "${coord}" \
                --release-file "${release}" \
                "${BISECT_EXTRA_ARGS[@]}" || worker_bisect_rc=$?
            echo "Worker: bisect agent exited (rc=${worker_bisect_rc})"
            if [ "$worker_bisect_rc" -eq 0 ]; then
                # Clean exit (DONE received): wait for the leader's release
                # signal, which appears when its AOP pipeline finishes.
                local release_timeout_s=300
                local release_deadline=$((SECONDS + release_timeout_s))
                while [ ! -f "$release" ]; do
                    if [ "$SECONDS" -ge "$release_deadline" ]; then
                        echo "Worker: timed out waiting for leader release after ${release_timeout_s}s"
                        exit 1
                    fi
                    sleep 5
                done
                echo "Worker: release signal received, exiting"
            else
                # Crashed agent: nothing left to do here -- exit immediately so
                # the failure stays visible instead of holding the pod (and its
                # NPUs) in an endless release wait.
                echo "Worker: bisect agent failed; exiting without waiting for the release signal"
            fi
            exit 1
        else
            echo "Worker: leader finished successfully, exiting"
        fi
    fi
    if [ "$outputs_ret" -ne 0 ]; then
        print_failure "Failed to preserve AISBench outputs"
    fi
}

# Run AOP decision pipeline on failure: classify → check age → bisect-or-exit
# Same logic as _e2e_nightly_multi_node.yaml AOP hooks.
aop_pipeline() {
    local rules="$WORKSPACE/vllm-ascend/tests/e2e/nightly/scripts/rules-env.txt"
    local table="${GOOD_TABLE:-}"
    if [[ -z "$BISECT_SOC" || "$BISECT_SOC" == "unknown" ]]; then
        echo "ERROR: missing or invalid SOC for AOP lookup"
        return 1
    fi
    # Strip branch prefix from BENCHMARK_JOB_NAME (e.g. "main-Qwen3.5-27B-w8a8-A2" → "Qwen3.5-27B-w8a8-A2")
    local case_name="${BENCHMARK_JOB_NAME#*-}"
    if [ -z "$case_name" ] || [ "$case_name" = "$BENCHMARK_JOB_NAME" ]; then
        case_name="${CONFIG_YAML_PATH%.yaml}"
    fi

    echo "============================================"
    echo "  AOP Pipeline (Pod) - START"
    echo "  Config      : ${CONFIG_YAML_PATH}"
    echo "  Case name   : ${case_name}"
    echo "  Rules file  : ${rules}"
    echo "  Table file  : ${table}"
    echo "  Log prefix  : ${LOG_PREFIX}"
    echo "  BENCHMARK_JOB_NAME: ${BENCHMARK_JOB_NAME:-}"
    echo "============================================"

    # ---- Step 1: Classify ----
    echo ""
    echo "--- [1/3] Classify: scanning pod logs for env patterns ---"
    echo "  Rules content:"
    if [ -f "$rules" ]; then
        grep -vE '^[[:space:]]*(#|$)' "$rules" | sed 's/^/    > /'
    else
        echo "    (rules file not found)"
    fi

    echo ""
    echo "  Pod logs found:"
    local found_any=0
    for f in "${LOG_PREFIX}/node_"*"_pytest.log"; do
        if [ -f "$f" ]; then
            echo "    - ${f} ($(wc -l < "$f") lines)"
            found_any=1
        fi
    done
    [ "$found_any" -eq 0 ] && echo "    (no pod logs found)"

    local env_count=0
    if [ -f "$rules" ]; then
        for f in "${LOG_PREFIX}/node_"*"_pytest.log"; do
            if [ -f "$f" ]; then
                local n
                n=$(grep -vE '^[[:space:]]*(#|$)' "$rules" | grep -ciEf - "$f" 2>/dev/null || echo 0)
                n=${n%%[!0-9]*}
                echo "    Scan ${f}: ${n} matches"
                env_count=$((env_count + n))
                if [ "$n" -gt 0 ]; then
                    echo "    Matched lines:"
                    grep -vE '^[[:space:]]*(#|$)' "$rules" | grep -niEf - "$f" | head -5 | sed 's/^/      /'
                fi
            fi
        done
    fi
    echo "  Classify result: env_count=${env_count}"

    if [ "$found_any" -eq 0 ]; then
        echo "  Decision: no pod logs → SKIP"
        echo "=== AOP Pipeline (Pod) - END (no logs) ==="
        return 1
    fi

    if [ "$env_count" -gt 0 ]; then
        echo "  Decision: env_failure → SKIP"
        echo "=== AOP Pipeline (Pod) - END (env skip) ==="
        return 1
    fi

    # ---- Step 2: Check age ----
    echo ""
    echo "--- [2/3] Check commit age ---"
    if [ -n "${BISECT_GOOD_COMMIT:-}" ]; then
        echo "  Explicit good commit supplied; skipping good-table lookup and age gate"
    else
        echo "  Looking up: ${case_name}"
        if [ ! -f "$table" ]; then
            echo "  Table file not found: ${table}"
            echo "  Decision: no table → SKIP"
            echo "=== AOP Pipeline (Pod) - END (age skip) ==="
            return 1
        fi

        # Match the name and, for new-schema rows, the current SoC and scene.
        # Legacy seven-column rows have no dimensions and remain eligible during
        # migration.
        local success_rows
        success_rows=$(awk -F',' -v name="$case_name" -v soc="$BISECT_SOC" -v scene="$BISECT_SCENE" '
            NR > 1 && $1 == name && tolower($4) == "success" &&
            (soc == "" || NF < 9 || $7 == soc) &&
            (scene == "" || NF < 9 || $8 == scene) { print }
        ' "$table")
        if [ -z "$success_rows" ]; then
            echo "  No success row found for '${case_name}'"
            echo "  Decision: no success entry → SKIP"
            echo "=== AOP Pipeline (Pod) - END (age skip) ==="
            return 1
        fi

        # Pick most recent success row
        local best_date=""
        while IFS= read -r row; do
            local d
            d=$(echo "$row" | awk -F',' '{print $NF}' | xargs)
            [ -z "$d" ] && continue
            if [ -z "$best_date" ] || [[ "$d" > "$best_date" ]]; then
                best_date="$d"
            fi
        done <<< "$success_rows"

        if [ -z "$best_date" ]; then
            echo "  No valid date in success rows"
            echo "  Decision: no date → SKIP"
            echo "=== AOP Pipeline (Pod) - END (age skip) ==="
            return 1
        fi

        echo "  Matched row: $(grep -m1 "$best_date" <<< "$success_rows")"
        local last_ts now_ts age_days
        last_ts=$(date -d "$best_date" +%s 2>/dev/null || echo 0)
        if [ "$last_ts" = "0" ] || [ -z "$last_ts" ]; then
            echo "  Date parse failed: ${best_date}"
            echo "  Decision: invalid date → SKIP"
            echo "=== AOP Pipeline (Pod) - END (age skip) ==="
            return 1
        fi
        now_ts=$(date +%s)
        age_days=$(( (now_ts - last_ts) / 86400 ))
        local max_age_days="$MAX_GOOD_AGE_DAYS"
        if ! [[ "$max_age_days" =~ ^[0-9]+$ ]]; then
            echo "  Invalid max good age: ${max_age_days}"
            echo "  Decision: invalid age threshold → SKIP"
            return 1
        fi
        echo "  Last success: ${best_date} (${age_days} days ago, threshold: ${max_age_days} days)"

        if [ "$age_days" -gt "$max_age_days" ]; then
            echo "  Decision: old commit (> ${max_age_days} days) → SKIP"
            echo "=== AOP Pipeline (Pod) - END (age skip) ==="
            return 1
        fi
    fi

    # ---- Step 3: Bisect ----
    echo ""
    echo "--- [3/3] Run bisect ---"
    echo "  Scene       : multi_node"
    echo "  Config      : ${CONFIG_YAML_PATH}"
    echo "  Bad commit  : HEAD"
    echo "  Name        : ${case_name}"
    # Per-run coordination dir under LOG_PREFIX (see the worker branch above).
    local coord="${COORD_DIR:-${LOG_PREFIX}/nightly_bisect_coord}"
    if [ -n "${COORD_DIR:-}" ]; then
        coord="${COORD_DIR}/${LOG_PREFIX##*/}"
    fi
    echo "  Coord dir   : ${coord}"

    # Wait for workers to signal ready. The markers live under LOG_PREFIX
    # (unique per run), NOT in the persistent coord dir: a leftover marker
    # from a previous run would satisfy this gate instantly and the bisect
    # would start while this run's worker has not joined (or never will).
    echo "  Waiting for workers..."
    local ready_count
    for i in $(seq 1 30); do
        ready_count=0
        for f in "${LOG_PREFIX}"/worker_ready_*; do
            [ -e "$f" ] && ready_count=$((ready_count + 1))
        done
        echo "    [${i}/30] ready workers: ${ready_count}"
        if [ "$ready_count" -ge 1 ]; then break; fi
        sleep 2
    done
    if [ "$ready_count" -lt 1 ]; then
        echo "  WARNING: no worker signalled ready within 60s; the bisect master will abort if none joins"
    fi

    cd "$WORKSPACE/vllm-ascend"
    local bisect_rc=0
    build_bisect_extra_args
    python -m tools.bisect.auto_bisect \
        --scene multi_node \
        --config-yaml "${CONFIG_YAML_PATH}" \
        --bad-commit "${BISECT_BAD_COMMIT:-HEAD}" \
        --good-table "${table}" \
        --name "${case_name}" \
        --coord-dir "${coord}" \
        --soc "$BISECT_SOC" \
        "${BISECT_EXTRA_ARGS[@]}" || bisect_rc=$?
    echo "  bisect completed (exit code: ${bisect_rc})"
    echo "=== AOP Pipeline (Pod) - END ==="
    return 1
}

clear_logs() {
    print_section "Clearing logs from previous runs"
    rm -fr "$HOME/ascend/log" || true
}

backup_ascend_logs() {
    if [ -n "${LOG_PREFIX:-}" ]; then
        local dest="${LOG_PREFIX}/node_${LWS_WORKER_INDEX:-unknown}_plogs"
        if [ "${AOP_MULTI_ENABLED:-}" = "true" ]; then
            local backup_timeout_s=120
            if ! timeout --kill-after=5s "${backup_timeout_s}s" mkdir -p "$dest" || \
                ! timeout --kill-after=5s "${backup_timeout_s}s" cp -r /root/ascend/log/. "$dest/" 2>/dev/null; then
                echo "WARNING: Ascend log backup failed or timed out; continuing AOP completion"
                return 0
            fi
        else
            mkdir -p "$dest"
            cp -r /root/ascend/log/. "$dest/" 2>/dev/null || true
        fi
        echo "Ascend logs backed up to $dest"
    fi
}

finish_run() {
    local rc=$?
    if [ "$rc" -ne 0 ]; then
        echo -e "${RED}${FAIL_TAG:-test_failed} ✗ ERROR: run.sh exited with code ${rc}${NC}"
    fi
    backup_ascend_logs || true
    if [ "${AOP_MULTI_ENABLED:-}" = "true" ] && [ "${LWS_WORKER_INDEX:-}" = "0" ]; then
        echo "AOP_RUN_FINISHED:${LOG_PREFIX}:${rc}"
    fi
    backup_requested_directory || true
    return "$rc"
}

finish_without_aop() {
    local rc=$?
    if [ "$rc" -ne 0 ]; then
        echo -e "${RED}${FAIL_TAG:-test_failed} ✗ ERROR: run.sh exited with code ${rc}${NC}"
    fi
    backup_ascend_logs || true
    backup_requested_directory || true
    return "$rc"
}

main() {
    if [ "${AOP_MULTI_ENABLED:-}" = "true" ]; then
        trap finish_run EXIT
        # Keep bisect reports and round logs scoped to this LWS instance so
        # the workflow can upload them without mixing in older PVC runs.
        export BISECT_WORK_DIR="${BISECT_WORK_DIR:-${LOG_PREFIX}/nightly_bisect_runs}"
    else
        trap finish_without_aop EXIT
    fi
    check_npu_info
    clear_logs
    check_and_config
    if [ -n "${VLLM_REF:-}" ]; then
        checkout_and_install_vllm
    fi
    if [[ "$IS_PR_TEST" == "true" ]]; then
        checkout_src
        install_vllm_ascend
        install_aisbench
    fi
    show_vllm_info
    show_triton_ascend_info
    cd "$WORKSPACE/vllm-ascend"
    if [[ "${CONFIG_BASE_PATH:-}" == "${LOG_PREFIX}/recipe" ]]; then
        # Use the same Recipe launcher revision in both Pods, including reused images.
        echo "Multi-node launch path: Recipe (hardware=$BISECT_SOC, node=${LWS_WORKER_INDEX:-?}, config=${CONFIG_YAML_PATH:-})"
        cp "$CONFIG_BASE_PATH"/external_dp/{external_dp_config,runtime}.py \
            tests/e2e/common/multi_node/external_dp/
    else
        echo "Multi-node launch path: SIT (hardware=$BISECT_SOC, node=${LWS_WORKER_INDEX:-?}, config=${CONFIG_YAML_PATH:-})"
    fi
    run_tests_with_log
}

main "$@"
