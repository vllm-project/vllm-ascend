#!/usr/bin/env bash
# Check out and install vllm-ascend/main2main_flow.
#
# The PR-maintenance logic behind /main2main and the externally dispatched
# patrol lives in that repository (main2main_flow/pr_maintenance).  The
# install tracks that repository's main branch, so maintenance fixes take
# effect without a vllm-ascend change; set MAIN2MAIN_FLOW_REF to a branch,
# tag or commit SHA to install a specific version instead, and
# MAIN2MAIN_FLOW_PATH to choose the checkout directory.
set -euo pipefail

MAIN2MAIN_FLOW_REF="${MAIN2MAIN_FLOW_REF:-main}"
MAIN2MAIN_FLOW_PATH="${MAIN2MAIN_FLOW_PATH:-/tmp/main2main_flow}"

# Accept a branch, tag or commit SHA; reject empty or hostile values.
if [[ ! "$MAIN2MAIN_FLOW_REF" =~ ^[0-9a-zA-Z][0-9a-zA-Z._/-]*$ ]]; then
  echo "::error::invalid main2main_flow ref '${MAIN2MAIN_FLOW_REF}'"
  exit 1
fi

pip_install() {
  python3 -m pip install --no-cache-dir --disable-pip-version-check "$@" \
    || python3 -m pip install --no-cache-dir --disable-pip-version-check \
      --break-system-packages "$@"
}

rm -rf "$MAIN2MAIN_FLOW_PATH"
git init -q "$MAIN2MAIN_FLOW_PATH"
git -C "$MAIN2MAIN_FLOW_PATH" remote add origin https://github.com/vllm-ascend/main2main_flow.git
# Shallow-fetch the requested ref and check it out detached; a mirror
# that refuses a shallow SHA fetch gets an unshallowed retry.
if ! git -C "$MAIN2MAIN_FLOW_PATH" fetch --depth=1 origin "$MAIN2MAIN_FLOW_REF"; then
  git -C "$MAIN2MAIN_FLOW_PATH" fetch --no-tags origin "$MAIN2MAIN_FLOW_REF"
fi
git -C "$MAIN2MAIN_FLOW_PATH" checkout -q --detach FETCH_HEAD
# A regular install copies the package into site-packages: the checkout is
# a build input only, so the executed code never depends on the /tmp tree
# the fix chain's agent can write to.
pip_install "$MAIN2MAIN_FLOW_PATH"
