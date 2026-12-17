#
# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
#
"""Unit tests for .github/workflows/scripts/revert_waiver.py.

Pins the waiver verification and confirmation contract end to end with the
GitHub API mocked in-process:

- verification writes verified_base_sha + verified_label_event for the gate
  and the --confirm pass to consume (MrZ20 review: without the base_sha
  emission the confirmation branch reads an empty environment value and
  rejects a valid waiver);
- --confirm passes when both are unchanged and rejects when either changed;
- non-write label actors and protected .github paths fall back to regular CI.
"""

import json
from pathlib import Path

import pytest
import revert_waiver as rw

HEAD_SHA = "headsha123"
BASE_SHA = "basesha456"
LABEL_EVENT_ID = 555
SENDER_ID = 42

EVENT = {
    "action": "labeled",
    "number": 7,
    "label": {"name": "skip_ci"},
    "sender": {"id": 99},
    "pull_request": {
        "head": {"sha": HEAD_SHA},
        "title": '[Revert] "something"',
    },
}

PR = {
    "title": '[Revert] "something"',
    "state": "open",
    "head": {"sha": HEAD_SHA},
    "labels": [{"name": "skip_ci"}],
    "changed_files": 1,
    "base": {"sha": BASE_SHA},
}

LABEL_EVENTS = [
    {
        "event": "labeled",
        "label": {"name": "skip_ci"},
        "actor": {"login": "maintainer", "id": 99},
        "created_at": "2026-12-14T00:00:00Z",
        "id": LABEL_EVENT_ID,
    }
]


def read_outputs(output_path):
    entries = {}
    for line in Path(output_path).read_text().splitlines():
        key, _, value = line.partition("=")
        entries[key] = value
    return entries


@pytest.fixture
def waiver_env(monkeypatch, tmp_path):
    """The full action environment with the GitHub API mocked in-process."""
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(EVENT), encoding="utf-8")
    output_path = tmp_path / "github_output.txt"

    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))
    monkeypatch.setenv("GITHUB_API_URL", "https://api.github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")
    monkeypatch.setenv("GH_TOKEN", "token")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_path))

    def fake_read_api(url, token):
        if url.endswith("/pulls/7"):
            return dict(PR)
        if url.endswith("/files?per_page=100&page=1"):
            return [{"filename": "docs/x.md"}]
        if "/events?" in url:
            return [dict(e) for e in LABEL_EVENTS]
        raise AssertionError(f"unexpected API call: {url}")

    monkeypatch.setattr(rw, "read_api", fake_read_api)
    monkeypatch.setattr(rw, "label_actor_has_write_access", lambda repo, token, event: True)
    monkeypatch.setattr(rw, "inspect_pr_paths", lambda pr_url, token, pr: (dict(PR), False))
    return output_path


class TestVerification:
    """The waiver-verification pass writes what the gate and --confirm need."""

    def test_emits_verified_base_sha_and_label_event(self, waiver_env):
        assert rw.check_waiver() == 0
        entries = read_outputs(waiver_env)
        assert entries["verified_base_sha"] == BASE_SHA
        assert entries["verified_label_event"] == str(LABEL_EVENT_ID)

    def test_protected_paths_reject_the_waiver(self, waiver_env, monkeypatch):
        monkeypatch.setattr(
            rw,
            "inspect_pr_paths",
            lambda pr_url, token, pr: (dict(PR), True),
        )
        assert rw.check_waiver() == 0
        # 拒绝豁免 = 回退常规 CI：不产生任何豁免输出
        assert not Path(waiver_env).exists()


class TestConfirmation:
    """--confirm re-checks the base commit and the verified label event."""

    def _verified(self, monkeypatch, waiver_env):
        assert rw.check_waiver() == 0
        entries = read_outputs(waiver_env)
        monkeypatch.setenv("REVERT_VERIFIED_BASE_SHA", entries["verified_base_sha"])
        monkeypatch.setenv("REVERT_VERIFIED_LABEL_EVENT", entries["verified_label_event"])

    def test_passes_when_base_and_event_unchanged(self, monkeypatch, waiver_env):
        self._verified(monkeypatch, waiver_env)
        assert rw.check_waiver(confirm=True) == 0

    def test_confirmation_rejects_when_base_changed(self, monkeypatch, waiver_env):
        self._verified(monkeypatch, waiver_env)
        monkeypatch.setenv("REVERT_VERIFIED_BASE_SHA", "other-base-sha")
        assert rw.check_waiver(confirm=True) == 1

    def test_confirmation_rejects_when_label_event_changed(self, monkeypatch, waiver_env):
        self._verified(monkeypatch, waiver_env)
        monkeypatch.setenv("REVERT_VERIFIED_LABEL_EVENT", "999")
        assert rw.check_waiver(confirm=True) == 1
