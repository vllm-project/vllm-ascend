# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
"""Check priority authorization and the Nightly/Weekly dispatch boundary."""

from unittest.mock import patch

import pytest
from runner_labels import authorize_priority, build_runner_labels, dispatch_priority, parse_priority


@pytest.mark.parametrize(
    ("permission", "limit"),
    [
        ({}, 5),
        ({"role_name": "read"}, 5),
        ({"role_name": "triage", "permission": "read"}, 7),
        ({"role_name": "write"}, 8),
        ({"role_name": "maintain", "permission": "write"}, 9),
        ({"role_name": "admin"}, 10),
        ({"role_name": "custom-writer", "permission": "write"}, 8),
    ],
)
def test_role_limits(permission, limit):
    for level in range(1, 11):
        priority = parse_priority(str(level))
        if level <= limit:
            authorize_priority(priority, permission)
        else:
            with pytest.raises(ValueError, match=f"maximum of {limit}"):
                authorize_priority(priority, permission)


@pytest.fixture
def manual_dispatch(monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GITHUB_ACTOR", "alice")
    monkeypatch.setenv("RUNNER_PRIORITY", "9")


def test_manual_priority_uses_actual_actor(manual_dispatch):
    with (
        patch("subprocess.check_output", return_value=b'{"role_name":"write"}') as lookup,
        pytest.raises(ValueError, match="maximum of 8"),
    ):
        dispatch_priority()
    lookup.assert_called_once_with(["gh", "api", "repos/owner/repo/collaborators/alice/permission"])

    with patch("subprocess.check_output", return_value=b'{"role_name":"maintain"}'):
        assert dispatch_priority() == 9


@pytest.mark.parametrize("value", ["0", "11", "5.5", "-1", "high", "5\npriority=10"])
def test_invalid_manual_priority(monkeypatch, value):
    monkeypatch.setenv("RUNNER_PRIORITY", value)
    with pytest.raises(ValueError, match="integer from 1 to 10"):
        dispatch_priority()


@pytest.mark.parametrize(
    ("actor", "value", "expected"),
    [("scheduler", "5", 5), ("alice", "", 5), ("alice", "1", 1), ("github-actions[bot]", "10", 10)],
)
def test_default_lowered_and_router_priorities_need_no_lookup(monkeypatch, actor, value, expected):
    monkeypatch.setenv("GITHUB_ACTOR", actor)
    monkeypatch.setenv("RUNNER_PRIORITY", value)
    with patch("subprocess.check_output") as lookup:
        assert dispatch_priority() == expected
    lookup.assert_not_called()


@pytest.mark.parametrize(
    "pool", ["linux-aarch64-310p-8", "linux-aarch64-a2b3-4", "linux-aarch64-a3-800t-4", "linux-a5-1"]
)
def test_npu_pools_inherit_request_priority(pool):
    assert build_runner_labels(pool) == [pool, "prior=5"]
    assert build_runner_labels(pool, 6) == [pool, "prior=6"]


@pytest.mark.parametrize(
    "pool", ["linux-aarch64-a2b3-0", "linux-aarch64-a3-800t-0", "linux-a5-0", "linux-a5-wlcb-0", "linux-cpu-8"]
)
def test_controllers_and_cpu_never_request_priority(pool):
    assert build_runner_labels(pool) == [pool]
    assert build_runner_labels(pool, 10) == [pool]
