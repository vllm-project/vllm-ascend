#!/usr/bin/env bash
# docs/rtd_blog_build.sh
#
# Clones and builds vllm-ascend/blog into $SITE_DIR/blog during Read the Docs
# builds so the blog is served directly under docs.vllm.ai/projects/ascend/
# (e.g. /projects/ascend/en/latest/blog/ and /projects/ascend/zh-cn/latest/blog/)
# without redirecting readers out to github.io.

set -euo pipefail

if [ "${SKIP_BLOG_BUILD:-false}" = "true" ]; then
    echo "[rtd-blog-build] SKIP_BLOG_BUILD=true; skipping blog build."
    exit 0
fi

SITE_DIR="${SITE_DIR:-${READTHEDOCS_OUTPUT:+${READTHEDOCS_OUTPUT}/html}}"
SITE_DIR="${SITE_DIR:-$(pwd)/site}"

BLOG_REPO_URL="${BLOG_REPO_URL:-https://github.com/vllm-ascend/blog.git}"
BLOG_REPO_BRANCH="${BLOG_REPO_BRANCH:-main}"

if [ -n "${READTHEDOCS_CANONICAL_URL:-}" ]; then
    BLOG_CANONICAL_URL="${READTHEDOCS_CANONICAL_URL%/}/blog/"
elif [ "${READTHEDOCS_PROJECT:-}" = "vllm-ascend-cn" ] || [ "${DOCS_LANG:-}" = "zh" ]; then
    BLOG_CANONICAL_URL="https://docs.vllm.ai/projects/ascend/zh-cn/latest/blog/"
else
    BLOG_CANONICAL_URL="https://docs.vllm.ai/projects/ascend/en/latest/blog/"
fi

WORK_DIR="$(mktemp -d)"
cleanup() {
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

BLOG_SRC_DIR="${WORK_DIR}/blog"

echo "[rtd-blog-build] Cloning ${BLOG_REPO_URL} (${BLOG_REPO_BRANCH})..."
cloned=false
for attempt in 1 2 3; do
    if git clone --depth 1 --branch "${BLOG_REPO_BRANCH}" "${BLOG_REPO_URL}" "${BLOG_SRC_DIR}"; then
        cloned=true
        break
    fi
    echo "[rtd-blog-build] git clone attempt ${attempt} failed; retrying in $((attempt * 3))s..."
    rm -rf "${BLOG_SRC_DIR}"
    sleep "$((attempt * 3))"
done

if [ "${cloned}" != "true" ]; then
    echo "[rtd-blog-build] ERROR: Failed to clone ${BLOG_REPO_URL} after 3 attempts." >&2
    exit 1
fi

echo "[rtd-blog-build] Installing blog dependencies..."
installed=false
for attempt in 1 2 3; do
    if (cd "${BLOG_SRC_DIR}" && npm ci --no-audit --no-fund); then
        installed=true
        break
    fi
    echo "[rtd-blog-build] npm ci attempt ${attempt} failed; retrying in $((attempt * 3))s..."
    sleep "$((attempt * 3))"
done

if [ "${installed}" != "true" ]; then
    echo "[rtd-blog-build] ERROR: npm ci failed after 3 attempts." >&2
    exit 1
fi

echo "[rtd-blog-build] Building blog for ${BLOG_CANONICAL_URL}..."
(
    cd "${BLOG_SRC_DIR}"
    unset READTHEDOCS_OUTPUT
    export READTHEDOCS_CANONICAL_URL="${BLOG_CANONICAL_URL}"
    node scripts/rtd-build.mjs
)

rm -rf "${SITE_DIR:?}/blog"
mkdir -p "${SITE_DIR}/blog"
cp -a "${BLOG_SRC_DIR}/dist/." "${SITE_DIR}/blog/"

echo "[rtd-blog-build] Published verified blog static site to ${SITE_DIR}/blog"
