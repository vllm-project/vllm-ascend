#!/usr/bin/env bash
#
# Resolve a pull request number into the git ref the image builds check out.
#
# This is the single place that turns a user-facing "pr_number" dispatch input
# into the internal "source_ref"/"source_sha" consumed by the reusable image
# build workflows. It deliberately uses only git; no GitHub REST API call is
# made, so the flow works without API tokens/rate limits and stays consistent
# with the git-ref based checkout used by the rest of CI.
#
# Inputs (environment variables):
#   PR_NUMBER     Pull request number. Must be a positive integer.
#   BASE_REF      Branch the preview is based on (default: main). It decides
#                 the published tag and the base image.
#   GITHUB_OUTPUT File the step outputs are appended to (set by Actions).
#
# Outputs:
#   source_ref  Git ref to fetch/build, i.e. refs/pull/<n>/head.
#   source_sha  Immutable PR head commit resolved once from FETCH_HEAD.
#   base_ref    Branch used for tag/base-image selection.
set -euo pipefail

PR_NUMBER="${PR_NUMBER:-}"
BASE_REF="${BASE_REF:-main}"
GITHUB_OUTPUT="${GITHUB_OUTPUT:-/dev/stdout}"

if ! [[ "$PR_NUMBER" =~ ^[0-9]+$ ]] || [ "$PR_NUMBER" = "0" ]; then
  echo "::error::pr_number must be a positive integer, got '${PR_NUMBER}'"
  exit 1
fi

if [ -z "$BASE_REF" ]; then
  echo "::error::base_ref must not be empty"
  exit 1
fi

SOURCE_REF="refs/pull/${PR_NUMBER}/head"
LOCAL_REF="refs/remotes/origin/pr/${PR_NUMBER}/head"

if ! git fetch --no-tags origin "+${SOURCE_REF}:${LOCAL_REF}"; then
  echo "::error::failed to fetch ${SOURCE_REF}; check that PR #${PR_NUMBER} exists and is visible to this repository"
  exit 1
fi

SOURCE_SHA=$(git rev-parse "${LOCAL_REF}")
if ! git cat-file -e "${SOURCE_SHA}^{commit}"; then
  echo "::error::${SOURCE_REF} did not resolve to a commit (got '${SOURCE_SHA}')"
  exit 1
fi

if ! git fetch --no-tags origin "${BASE_REF}"; then
  echo "::error::base_ref '${BASE_REF}' cannot be fetched from origin"
  exit 1
fi
BASE_SHA=$(git rev-parse FETCH_HEAD)
if ! git cat-file -e "${BASE_SHA}^{commit}"; then
  echo "::error::base_ref '${BASE_REF}' did not resolve to a commit"
  exit 1
fi

{
  echo "source_ref=${SOURCE_REF}"
  echo "source_sha=${SOURCE_SHA}"
  echo "base_ref=${BASE_REF}"
  echo "base_sha=${BASE_SHA}"
} >> "$GITHUB_OUTPUT"

COMMIT_SUBJECT=$(git log -1 --format=%s "${SOURCE_SHA}")
{
  echo "### Previewing PR #${PR_NUMBER}"
  echo ""
  echo "- ref: \`${SOURCE_REF}\`"
  echo "- commit: \`${SOURCE_SHA}\`"
  echo "- base branch: \`${BASE_REF}\`"
  echo "- commit subject: ${COMMIT_SUBJECT}"
} >> "${GITHUB_STEP_SUMMARY:-/dev/null}"

echo "Resolved PR #${PR_NUMBER}: ${SOURCE_REF} (base=${BASE_REF}, head=${SOURCE_SHA})"
