# SPDX-License-Identifier: Apache-2.0
"""Regression tests for multi-owner key tracking in LayerwiseSessionTracker."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_tracker_cls():
    spec = importlib.util.spec_from_file_location(
        "session_tracker_under_test",
        _REPO_ROOT
        / "vllm_ascend"
        / "distributed"
        / "kv_transfer"
        / "kv_pool"
        / "ascend_store"
        / "backend"
        / "session_tracker.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.LayerwiseSessionTracker


def test_failed_get_preserves_other_active_owners():
    tracker = _load_tracker_cls()()
    tracker.record_get_result("shared_prefix", ["req_a"], succeeded=True)
    # req_b fails on the same shared prefix key while req_a still owns an active session.
    tracker.record_get_result("shared_prefix", ["req_b"], succeeded=False)

    # req_a must still own shared_prefix so terminal release closes the backend session.
    assert tracker.release_terminal({"req_b"}) == []
    assert tracker.release_terminal({"req_a"}) == ["shared_prefix"]


def test_failed_get_removes_sole_owner_and_cleans_key():
    tracker = _load_tracker_cls()()
    tracker.record_get_result("solo_key", ["req_a"], succeeded=True)
    tracker.record_get_result("solo_key", ["req_a"], succeeded=False)

    assert tracker.release_terminal({"req_a"}) == []
