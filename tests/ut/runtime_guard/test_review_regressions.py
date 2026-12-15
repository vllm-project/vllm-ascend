#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

# mypy: ignore-errors
"""Regression UTs from the 2026-09-01 white-box review (task_spec/review_findings_20260901.md).

IDs map to review findings:
  V2  P0-5  dumps_report_json tolerates non-JSON scalars (report never lost)
  V3  P0-1  soft-fail: hook exceptions must never propagate into the engine
  V4  P0-2  defaults bootstrap loads + validates
  V5  P0-3  bootstrap invalid content falls back to defaults (no crash)
  V8  P1-B2 wave stamps discarded when requests are reaped (no leak)
  V9  P1-B3 ActionQueue: heavy job dropped (never inline on hot path); stop works with full queue
  V10 P1-C5 unknown detector sub-key rejected on reload (typo protection)
  V12 P1-A1 logits_finite: unattributable row warns only (never misattributes / no null-req incident)
  V13 P0-2  JSONC comments + trailing commas parse
"""


from __future__ import annotations

import threading

import time

from pathlib import Path

from types import SimpleNamespace

from vllm_ascend.observability.runtime_config.config import RuntimeConfig

from vllm_ascend.observability.runtime_guard.state import WaveTracker


def test_v4_defaults_bootstrap_loads_and_validates(tmp_path: Path):
    """Shipped defaults (no example jsonc) bootstrap and validate cleanly."""
    from copy import deepcopy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    merged = deepcopy(_DEFAULTS)
    validate_runtime_config(merged)

    cfg_path = tmp_path / "runtime_config.json"
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=False,
    )
    assert cfg.detectors_enabled_in(cfg._data) is False
    assert cfg.dump_enabled() is False
    assert cfg.report_max_prompt_token_ids() == 100000
    assert cfg.report_max_output_token_ids() == 100000


def test_v8a_wave_tracker_discard():
    wt = WaveTracker()
    wt.advance(has_scheduled_tokens=True)
    wt.record_sample_waves(["r1"])
    assert wt.take_sample_wave("r1") == 1
    wt.record_sample_waves(["r1"])
    wt.discard("r1")
    wt.discard("never-seen")  # no raise
    assert wt._sample_waves == {}


def test_v8a3_wave_tracker_fifo_under_async_lag():
    """W1-3: later record must not erase an untaken earlier stamp."""
    wt = WaveTracker()
    wt.advance(has_scheduled_tokens=True)
    wt.record_sample_waves(["r1"])  # wave 1
    wt.advance(has_scheduled_tokens=True)
    wt.record_sample_waves(["r1"])  # wave 2 (must queue, not overwrite)
    assert wt.take_sample_wave("r1") == 1
    assert wt.take_sample_wave("r1") == 2
    assert wt.take_sample_wave("r1") is None
    assert wt.pending("r1") is False


def test_v8a2_wave_tracker_lock_record_take_concurrent():
    wt = WaveTracker()
    wt.advance(has_scheduled_tokens=True)
    errs: list[BaseException] = []

    def _record() -> None:
        try:
            for i in range(200):
                wt.record_sample_waves([f"r{i % 8}"])
        except BaseException as exc:  # noqa: BLE001 — surface to main thread
            errs.append(exc)

    def _take() -> None:
        try:
            for i in range(200):
                wt.take_sample_wave(f"r{i % 8}")
                wt.pending(f"r{i % 8}")
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    threads = [threading.Thread(target=_record), threading.Thread(target=_take)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2.0)
    assert errs == []


def _quota_rc(max_times: int, cooldown: float) -> SimpleNamespace:
    return SimpleNamespace(
        auto_dump_max_times=lambda: max_times,
        auto_dump_cooldown_seconds=lambda: cooldown,
    )


def test_v14_quota_try_consume_atomic_and_refund():
    from vllm_ascend.observability.runtime_guard.state import DumpQuota

    q = DumpQuota(_quota_rc(max_times=2, cooldown=0.0))
    assert q.try_consume() is True
    assert q.try_consume() is True
    assert q.try_consume() is False  # cap reached, atomically
    q.refund()
    assert q.try_consume() is True  # refund restored one unit


def test_v14b_quota_cooldown_block_must_not_burn():
    from vllm_ascend.observability.runtime_guard.state import DumpQuota

    q = DumpQuota(_quota_rc(max_times=5, cooldown=3600.0))
    assert q.try_consume() is True
    assert q.try_consume() is False  # inside cooldown
    assert q.total_count == 1  # blocked consume must not count
    q.refund()  # captured-nothing scenario
    assert q.total_count == 0
    # Refund must clear cooldown so the next arm is not stuck for 3600s.
    assert q.try_consume() is True
    assert q.total_count == 1


def test_v14c_refund_clears_cooldown_without_prior_count():
    """Defensive: refund with total_count==0 still drops a stale last_ts."""
    from vllm_ascend.observability.runtime_guard.state import DumpQuota

    q = DumpQuota(_quota_rc(max_times=5, cooldown=3600.0))
    assert q.try_consume() is True
    q._total_count = 0  # simulate torn state; cooldown stamp remains
    q.refund()
    assert q.try_consume() is True


def test_v15c_stop_detect_after_reap_does_not_resurrect():
    """Report commit can race finish→reap; late stop must not allocate orphans."""
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    store = RequestGuardStore.get()
    store.get_or_create("r1")
    store.mark_finished(["r1"], wave=1)
    assert store.clear("r1") is not None
    assert store.get_state("r1") is None

    store.mark_detection_stopped("r1")
    assert store.get_state("r1") is None
    # Fresh id reuse must start with detection enabled.
    assert store.get_or_create("r1").detection_stopped is False
    RequestGuardStore.reset_for_tests()


def test_v18h_apply_config_payload_bumps_follower_reload_ts(tmp_path: Path):
    """Followers must advance _last_reload_ts even when data is None."""
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

    path = tmp_path / "runtime_config.json"
    path.write_text("{}", encoding="utf-8")
    cfg = RuntimeConfig(
        config_path=path,
        hot_reload=True,
        ensure_file=False,
    )
    cfg._initial_broadcast_done = True
    cfg._last_reload_ts = time.time() - 100.0
    before = cfg._last_reload_ts
    changed = cfg.apply_config_sync_payload(
        {"version": float(cfg._version), "data": None},
        is_leader=False,
        leader_changed=False,
    )
    assert changed is False
    assert cfg._last_reload_ts >= before
    assert cfg.config_due_local() is False


def test_v23_dump_root_default_json_and_startup_seed(tmp_path: Path, monkeypatch):
    import json

    import vllm_ascend.observability.runtime_config.config as cfg

    monkeypatch.chdir(tmp_path)
    cfg_file = tmp_path / "runtime" / "config" / "runtime_config.json"
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text("{}", encoding="utf-8")

    # Default: derived <report_dir>/kv_cache.
    rc = cfg.RuntimeConfig(config_path=str(cfg_file))
    assert rc.dump_root() == rc.report_dir / "kv_cache"

    # JSON key wins and is hot-reload visible.
    data = json.loads(cfg_file.read_text(encoding="utf-8"))
    data["dump"] = {"dump_dir": str(tmp_path / "custom_dumps")}
    cfg_file.write_text(json.dumps(data), encoding="utf-8")
    assert rc.reload()
    assert rc.dump_root() == (tmp_path / "custom_dumps").resolve()

    # Startup dump_dir always seeds (preexisting file ignored at bootstrap).
    cfg_file.write_text("{}", encoding="utf-8")
    seeded = cfg.RuntimeConfig(
        config_path=str(cfg_file),
        dump_dir=str(tmp_path / "from_startup"),
        ensure_file=True,
        hot_reload=True,
    )
    assert seeded.dump_root() == (tmp_path / "from_startup").resolve()
    on_disk = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert on_disk["dump"]["dump_dir"] == str(tmp_path / "from_startup")
    # Clear via hot-reload after start.
    data = json.loads(cfg_file.read_text(encoding="utf-8"))
    data["dump"]["dump_dir"] = None
    cfg_file.write_text(json.dumps(data), encoding="utf-8")
    assert seeded.reload(force=True)
    assert seeded.dump_root() == seeded.report_dir / "kv_cache"


def test_v25b_dump_rank_tag_uses_global_dp_rank(monkeypatch):
    """External multi-DP: get_dp_group().rank_in_group is 0; use runner.dp_rank."""
    import vllm_ascend.observability.runtime_guard.rank_gate as rank_gate

    monkeypatch.setattr(
        rank_gate,
        "get_tp_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=1),
    )
    monkeypatch.setattr(
        rank_gate,
        "get_pp_group",
        lambda: SimpleNamespace(rank_in_group=0, is_last_rank=True),
    )
    # Even if get_dp_group would return 0, runner.dp_rank=1 must win.
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=1),
        raising=False,
    )
    runner = SimpleNamespace(dp_rank=1, tp_rank=0, dcp_rank=0, dcp_size=1, pcp_rank=0)
    assert rank_gate.runner_dp_rank(runner) == 1
    assert rank_gate.dump_rank_tag(runner).startswith("dp1_tp")

    monkeypatch.setattr(rank_gate, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=2))
    runner0 = SimpleNamespace(use_async_scheduling=True, tp_rank=0, tp_size=2)
    assert rank_gate.anomaly_check_rank_skip_reason(runner0) is None

    monkeypatch.setattr(rank_gate, "get_pp_group", lambda: SimpleNamespace(is_last_rank=False))
    assert rank_gate.anomaly_check_rank_skip_reason(runner0) == "not last PP rank"


def test_v27c_zombie_with_stuck_cpu_jobs_force_reaps():
    """Post-reap late append: finished + mark=None + cpu_jobs must not stick forever."""
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    try:
        store = RequestGuardStore.get()
        store.max_deferred_waves = 2
        store.get_or_create("z1")
        store.clear("z1")  # populate reaped ring
        store.append_output_ids("z1", [7, 8])
        state = store.get_state("z1")
        assert state is not None
        assert state.finished is True
        assert state.finish_mark_wave is None
        store.add_cpu_jobs(["z1"])
        assert store.list_reapable(current_wave=10) == []  # stamps mark=10
        assert state.finish_mark_wave == 10
        assert store.list_reapable(current_wave=11) == []  # still within defer
        assert store.list_reapable(current_wave=12) == ["z1"]  # force-reap
    finally:
        RequestGuardStore.reset_for_tests()


def test_v29a_reap_scans_finished_index_only():
    """Live reqs must not be visited by the reap sweep (O(finished) index)."""
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    try:
        store = RequestGuardStore.get()
        store.get_or_create("live-1")
        store.get_or_create("live-2")
        store.append_output_ids("live-1", [1])
        store.mark_finished(["fin-1"], wave=1)

        assert store.list_reapable(current_wave=1) == ["fin-1"]

        store.clear("fin-1")
        # Reap empties the index; live reqs never surface there.
        assert store.list_reapable(current_wave=2) == []
    finally:
        RequestGuardStore.reset_for_tests()


def test_v29b_finished_index_survives_reuse_cycle():
    """mark → reap → id reuse → mark again must keep the index consistent."""
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    try:
        store = RequestGuardStore.get()
        store.get_or_create("r1")
        store.mark_finished(["r1"], wave=1)
        assert store.list_reapable(current_wave=1) == ["r1"]
        store.clear("r1")

        # Same id reused by a new live request, then finishing again.
        # (get_or_create, not append: appending right after clear stamps a
        # post-reap zombie as finished — covered by the v27a zombie test.)
        store.get_or_create("r1")
        assert store.list_reapable(current_wave=5) == []
        store.mark_finished(["r1"], wave=5)
        assert store.list_reapable(current_wave=5) == ["r1"]
        store.clear("r1")
        assert store.list_reapable(current_wave=9) == []
    finally:
        RequestGuardStore.reset_for_tests()
