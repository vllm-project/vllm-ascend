#!/usr/bin/env python3
#
# Copyright (c) 2026 vLLM Ascend contributors.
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
"""Fail the job when this PR introduces new CodeQL alerts.

CodeQL always analyzes the full tree (diff-only analysis is not supported and
would produce unreliable results), so "what did this PR introduce" is decided
at the alert level: the SARIF reports saved locally by
``github/codeql-action/analyze`` (its ``output:`` directory) are compared
against the alerts already open on the base branch, and only findings that
are new relative to the base ref block the gate. The exclusion key is
``(rule id, file path)`` - deliberately line-independent, so a pre-existing
alert whose line moved because of the PR is not re-reported, at the price of
not flagging a *second* instance of the same rule in the same file.

Findings are surfaced three ways: a readable line per finding in the job log,
a ``::error file=...,line=...,title=...::`` annotation on the source file for
each blocking finding, and a Markdown table in the GitHub step summary
(``GITHUB_STEP_SUMMARY``). The workflow also uploads the raw SARIF directory
as an artifact. Note that ``github/codeql-action/analyze`` runs with
``upload: never``, so findings are not sent to the code scanning page (the
repository's default setup keeps covering main push/schedule scans).

Zero-tolerance policy: any alert that is new relative to the base ref fails
the job, regardless of severity. ``main`` currently has no open code
scanning alerts, so a new alert is a regression by definition.

``--all`` skips the base-ref diff and treats every finding in the full
analysis as new. That also blocks PRs on alerts already open on the base
branch, which is useful for temporarily forcing existing debt to be cleared
or for verifying what the full analysis reports; it is not the steady-state
mode.

Fail-open policy: if the base-ref alert list cannot be fetched (transient
API errors), the job passes with a ``::warning::`` instead of blocking every
PR on an outage, following the same precedent as the nightly-failure label
check in the ``ci-gate`` job.

Usage: ``python3 codeql_gate.py <sarif-dir> [--all]``
Environment: ``GITHUB_REPOSITORY`` (owner/name), ``BASE_REF`` (e.g. main),
``GH_TOKEN``; ``GITHUB_STEP_SUMMARY`` is used when set.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

PAGE_SIZE = 100
HTTP_TIMEOUT_SECONDS = 30
MAX_ATTEMPTS = 2
RETRY_DELAY_SECONDS = 2
MAX_RETRY_AFTER_SECONDS = 60
TRANSIENT_HTTP_CODES = frozenset({403, 429})


def collect_sarif_results(sarif_dir):
    """Collect (rule id, path, line, message, level) from every SARIF report."""
    results = []
    for name in sorted(os.listdir(sarif_dir)):
        if not name.endswith(".sarif"):
            continue
        with open(os.path.join(sarif_dir, name), encoding="utf-8") as handle:
            report = json.load(handle)
        for run in report.get("runs", []):
            for result in run.get("results", []):
                locations = result.get("locations", [])
                if not locations:
                    continue
                physical = locations[0].get("physicalLocation", {})
                path = physical.get("artifactLocation", {}).get("uri", "")
                line = physical.get("region", {}).get("startLine", 0)
                results.append(
                    {
                        "rule": result.get("ruleId", ""),
                        "path": path,
                        "line": line,
                        "message": result.get("message", {}).get("text", ""),
                        "level": result.get("level", ""),
                    }
                )
    return results


def fetch_open_alert_keys(repo, ref, token):
    """Return {(rule id, path)} of alerts open on the base ref, or None.

    Retries once on transient errors (5xx, throttling 403/429); any other
    failure returns None so the caller can fail open with a warning.
    """
    page = 1
    keys = set()
    while True:
        url = (
            f"https://api.github.com/repos/{repo}/code-scanning/alerts"
            f"?ref={urllib.parse.quote(ref, safe='')}"
            f"&state=open&per_page={PAGE_SIZE}&page={page}"
        )
        request = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
                    batch = json.load(response)
                break
            except urllib.error.HTTPError as error:
                # Throttling (403/429) and 5xx are transient; retry once,
                # honoring Retry-After when GitHub provides one.
                transient = 500 <= error.code < 600 or error.code in TRANSIENT_HTTP_CODES
                if transient and attempt < MAX_ATTEMPTS:
                    retry_after = (error.headers.get("Retry-After") or "").strip()
                    if retry_after.isdigit():
                        delay = min(int(retry_after), MAX_RETRY_AFTER_SECONDS)
                    else:
                        delay = RETRY_DELAY_SECONDS
                    time.sleep(delay)
                    continue
                print(f"::warning::reading base-ref code scanning alerts failed with HTTP {error.code}")
                return None
            except Exception as error:  # noqa: BLE001 - fail open, keep the gate running
                if attempt < MAX_ATTEMPTS:
                    time.sleep(RETRY_DELAY_SECONDS)
                    continue
                print(f"::warning::could not read base-ref code scanning alerts ({error})")
                return None
        for alert in batch:
            rule = alert.get("rule", {}).get("id", "")
            location = alert.get("most_recent_instance", {}).get("location", {})
            keys.add((rule, location.get("path", "")))
        if len(batch) < PAGE_SIZE:
            return keys
        page += 1


def first_line(message):
    return message.splitlines()[0] if message else ""


def md_cell(text):
    """Escape text for a Markdown table cell."""
    return " ".join(text.split()).replace("|", "\\|")


def log_findings(results, new_results, diffed=True):
    """Log every finding as a readable line, then annotate blocking ones."""
    new_keys = {(result["rule"], result["path"]) for result in new_results}
    for result in results:
        if not diffed:
            state = "not diffed"
        elif (result["rule"], result["path"]) in new_keys:
            state = "new"
        else:
            state = "pre-existing on base"
        print(
            f"CodeQL finding ({state}): {result['rule']} at "
            f"{result['path']}:{result['line']} - {first_line(result['message'])}"
        )
    for result in new_results:
        # file=/line= puts the annotation on the offending source line; title=
        # shows the rule id in the annotations list.
        properties = f"file={result['path']}"
        if result["line"]:
            properties += f",line={result['line']}"
        properties += f",title={result['rule']}"
        print(f"::error {properties}::CodeQL alert introduced by this PR: {first_line(result['message'])}")


def write_summary(results, new_results, mode, skipped, note=""):
    """Write a Markdown table of the blocking findings to the step summary."""
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    lines = ["## CodeQL results", "", f"Mode: {mode}", ""]
    if note:
        lines += [note, ""]
    if new_results:
        lines += ["| Rule | Location | Message |", "| --- | --- | --- |"]
        for result in new_results:
            location = f"{result['path']}:{result['line']}"
            message = md_cell(first_line(result["message"]))
            lines.append(f"| `{result['rule']}` | `{location}` | {message} |")
        lines.append("")
    lines.append(f"New findings: {len(new_results)}; total findings: {len(results)}; pre-existing on base: {skipped}.")
    with open(summary_path, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main():
    positional = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    sarif_dir = positional[0]
    block_all = "--all" in sys.argv[1:]

    results = collect_sarif_results(sarif_dir)

    if block_all:
        # Temporary switch: bypass the base-ref diff so every finding in the
        # full analysis blocks, including alerts already open on the base.
        mode = "full scan (--all; base-ref diff disabled)"
        new_results = results
        skipped = 0
        write_summary(results, new_results, mode, skipped)
        if not results:
            print("No CodeQL findings in this analysis.")
            return 0
    else:
        mode = f"base-ref diff against {os.environ['BASE_REF']}"
        if not results:
            write_summary(results, [], mode, 0)
            print("No CodeQL findings in this analysis.")
            return 0
        repo = os.environ["GITHUB_REPOSITORY"]
        base_ref = os.environ["BASE_REF"]
        token = os.environ["GH_TOKEN"]

        keys = fetch_open_alert_keys(repo, f"refs/heads/{base_ref}", token)
        if keys is None:
            # Fail open on transient API errors; the next gate run re-checks.
            note = (
                f"Could not diff against `{base_ref}`; the gate passed without blocking on {len(results)} finding(s)."
            )
            write_summary(results, [], mode, 0, note=note)
            log_findings(results, [], diffed=False)
            print(f"::warning::could not diff against {base_ref}; not blocking on {len(results)} finding(s).")
            return 0

        new_results = [result for result in results if (result["rule"], result["path"]) not in keys]
        skipped = len(results) - len(new_results)
        write_summary(results, new_results, mode, skipped)
        if not new_results:
            log_findings(results, new_results)
            print(f"All {len(results)} CodeQL finding(s) already exist on {base_ref}; none introduced by this PR.")
            return 0

    log_findings(results, new_results)
    print(
        f"::error::{len(new_results)} new CodeQL alert(s) introduced by this PR; "
        f"fix the flagged code or suppress with justification."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
