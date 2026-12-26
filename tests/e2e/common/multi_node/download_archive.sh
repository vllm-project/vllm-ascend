#!/bin/bash
set -euo pipefail

# Called from run.sh on exit and by CI before deleting running pods.
backup_requested_directory() {
    [ -n "${DOWNLOAD_SPEC:-}" ] || [ "${DEFAULT_DOWNLOAD_PATHS:-[]}" != "[]" ] || return 0
    local node="node${LWS_WORKER_INDEX:-0}"
    if [ -z "${LOG_PREFIX:-}" ]; then
        echo "WARNING: LOG_PREFIX is not set on $node" >&2
        return 1
    fi
    local archive="$LOG_PREFIX/${node}_download.tar.gz"
    local marker="/tmp/${node}_download.archived"
    local lock_file="/tmp/${node}_download.lock"
    local total_timeout_s="${DOWNLOAD_TOTAL_TIMEOUT_S:-450}"
    local archive_timeout_s="${DOWNLOAD_ARCHIVE_TIMEOUT_S:-300}"
    local copy_timeout_s="${DOWNLOAD_COPY_TIMEOUT_S:-120}"
    local now deadline
    now=$(date +%s)
    deadline=$((now + total_timeout_s))
    local script_dir collector
    script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
    collector="$script_dir/collect_download.py"
    if [ ! -f "$collector" ]; then
        # run.sh can also be invoked directly from a source checkout.
        collector="$script_dir/../../../../.github/workflows/scripts/collect_download.py"
    fi

    # Run inside a subshell so the lock FD and cleanup traps stay isolated
    # from run.sh's own EXIT trap when this file is sourced.
    (
        temporary_archive=""
        shared_archive=""
        cleanup_staging() {
            if [ -n "$temporary_archive" ]; then
                rm -f "$temporary_archive" || true
            fi
            if [ -n "$shared_archive" ]; then
                rm -f "$shared_archive" || true
            fi
        }
        remaining_budget() {
            local current
            current=$(date +%s)
            echo $((deadline - current))
        }
        trap 'cleanup_staging; exit 130' INT
        trap 'cleanup_staging; exit 143' TERM
        trap cleanup_staging EXIT

        if command -v flock >/dev/null 2>&1; then
            lock_budget=$(remaining_budget)
            if [ "$lock_budget" -le 0 ] || ! flock -w "$lock_budget" 9; then
                echo "WARNING: Timed out waiting for archive lock on $node within ${total_timeout_s}s total budget" >&2
                exit 1
            fi
        fi

        # EXIT and CI finalization run in the same container. Reuse only
        # an archive produced successfully by this container; retry failed attempts.
        if [ -f "$marker" ] && [ -f "$archive" ]; then
            echo "Requested path already archived on $node"
            exit 0
        fi
        if ! requested=$(python3 "$collector" "${DOWNLOAD_SPEC:-}" \
            --defaults-json "${DEFAULT_DOWNLOAD_PATHS:-[]}" --path-for-node --node "$node"); then
            echo "WARNING: Invalid download request for $node" >&2
            exit 1
        fi
        if [ -z "$requested" ]; then
            mkdir -p "$LOG_PREFIX" && touch "$LOG_PREFIX/${node}_download.empty" || true
            echo "No configured download paths present on $node"
            exit 0
        fi
        if ! mkdir -p "$LOG_PREFIX"; then
            echo "WARNING: Could not create shared log directory on $node" >&2
            exit 1
        fi
        if ! temporary_archive=$(mktemp "/tmp/${node}-download.XXXXXX.tar.gz"); then
            temporary_archive=""
            echo "WARNING: Could not create temporary archive on $node" >&2
            exit 1
        fi
        budget=$(remaining_budget)
        if [ "$budget" -le 0 ]; then
            echo "WARNING: No time budget left to archive requested path on $node (${total_timeout_s}s total)" >&2
            exit 1
        fi
        step_timeout_s=$archive_timeout_s
        if [ "$budget" -lt "$step_timeout_s" ]; then
            step_timeout_s=$budget
        fi
        rc=0
        timeout --kill-after=10s "${step_timeout_s}s" \
            python3 "$collector" "${DOWNLOAD_SPEC:-}" \
            "$temporary_archive" --defaults-json "${DEFAULT_DOWNLOAD_PATHS:-[]}" --node "$node" || rc=$?
        if [ "$rc" -ne 0 ]; then
            if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
                echo "WARNING: Archiving requested path on $node timed out after ${step_timeout_s}s" >&2
            else
                echo "WARNING: Could not archive requested path on $node (exit code $rc)" >&2
            fi
            exit 1
        fi
        if ! shared_archive=$(mktemp "$LOG_PREFIX/.${node}_download.XXXXXX.tar.gz"); then
            shared_archive=""
            echo "WARNING: Could not stage requested archive on shared storage for $node" >&2
            exit 1
        fi
        budget=$(remaining_budget)
        if [ "$budget" -le 0 ]; then
            echo "WARNING: No time budget left to copy requested archive on $node (${total_timeout_s}s total)" >&2
            exit 1
        fi
        step_timeout_s=$copy_timeout_s
        if [ "$budget" -lt "$step_timeout_s" ]; then
            step_timeout_s=$budget
        fi
        rc=0
        timeout --kill-after=10s "${step_timeout_s}s" cp "$temporary_archive" "$shared_archive" || rc=$?
        if [ "$rc" -ne 0 ]; then
            if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
                echo "WARNING: Copying requested archive to shared storage for $node timed out after ${step_timeout_s}s" >&2
            else
                echo "WARNING: Could not copy requested archive to shared storage for $node (exit code $rc)" >&2
            fi
            exit 1
        fi
        rm -f "$temporary_archive"
        temporary_archive=""
        if ! mv "$shared_archive" "$archive"; then
            echo "WARNING: Could not publish requested archive on shared storage for $node" >&2
            exit 1
        fi
        shared_archive=""
        touch "$marker"
        echo "Archived requested path on $node: $requested -> $archive"
    ) 9>>"$lock_file"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    if [ "${1:-}" = "--strict" ]; then
        backup_requested_directory
    else
        backup_requested_directory || true
    fi
fi
