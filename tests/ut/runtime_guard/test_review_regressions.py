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

import json

import os

import threading

import time

from pathlib import Path

from types import SimpleNamespace

from unittest.mock import MagicMock, patch

import numpy as np

import pytest

import torch

from vllm_ascend.observability.runtime_config.config import RuntimeConfig

from vllm_ascend.observability.runtime_guard.action.queue import ActionQueue

from vllm_ascend.observability.runtime_guard.detector.logits_finite import LogitsFiniteDetector

from vllm_ascend.observability.runtime_guard.detector.manager import DetectorManager

from vllm_ascend.observability.runtime_guard.report import dumps_report_json

from vllm_ascend.observability.runtime_guard.state import WaveTracker


def test_v2_report_json_tolerates_non_json_scalars():
    out = dumps_report_json(
        {
            "incident_type": "token_repeat",
            "detail": {
                "np_int": np.int64(5),
                "torch_scalar": torch.tensor(7),
                "nan_float": float("nan"),
            },
        }
    )
    parsed = json.loads(out)
    assert parsed["incident_type"] == "token_repeat"
    assert "np_int" in parsed["detail"]
    assert "torch_scalar" in parsed["detail"]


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


def test_v13_jsonc_comments_and_trailing_commas(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=True,
    )
    cfg_path.write_text(
        """{
  // enable repeat detection
  "detector": {
    "token_repeat": { "enabled": true, "window": 8, }, /* trailing comma above */
  },
}""",
        encoding="utf-8",
    )
    os.utime(cfg_path, (time.time() + 10, time.time() + 10))
    assert cfg.reload(force=True) is True
    assert cfg.detector_get("token_repeat", "enabled") is True
    assert cfg.detector_get("token_repeat", "window") == 8


def test_v5_bootstrap_invalid_content_falls_back_to_defaults(tmp_path: Path):
    """Preexisting invalid JSON is ignored at bootstrap; defaults are written over it."""
    cfg_path = tmp_path / "runtime_config.json"
    cfg_path.write_text(
        json.dumps({"detector": {"fatal_error": {"enabled": True}}}),
        encoding="utf-8",
    )
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=False,
    )
    assert cfg.detectors_enabled_in(cfg._data) is False
    on_disk = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert "fatal_error" not in on_disk.get("detector", {})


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


def test_v9a_full_queue_drops_heavy_job():
    q = ActionQueue(maxsize=1, name="ut-heavy-drop")
    q.start()
    gate = threading.Event()
    try:
        q.submit(lambda: gate.wait(2.0))
        time.sleep(0.05)
        ran: list[int] = []
        q.submit(lambda: ran.append(1), heavy=True)
        assert ran == []
    finally:
        gate.set()
        q.stop()


def test_v9b_stop_with_full_queue_still_stops_worker():
    q = ActionQueue(maxsize=2, name="ut-stop-full")
    q.start()
    gate = threading.Event()
    q.submit(lambda: gate.wait(3.0))
    q.submit(lambda: None)
    q.submit(lambda: None)  # pending queue now full
    t = q._thread
    assert t is not None
    q.stop()  # queue full: sentinel must still be delivered
    gate.set()  # let the in-flight job finish
    t.join(timeout=3.0)
    assert not t.is_alive()


def test_v9c_submit_during_stop_is_dropped():
    q = ActionQueue(maxsize=4, name="ut-stop-submit")
    q.start()
    gate = threading.Event()
    entered = threading.Event()

    def _block() -> None:
        entered.set()
        gate.wait(timeout=2.0)

    q.submit(_block)
    assert entered.wait(timeout=1.0)
    stopper = threading.Thread(target=lambda: q.stop(timeout=2.0))
    stopper.start()
    time.sleep(0.05)
    assert q.submit(lambda: None, heavy=True) is False
    gate.set()
    stopper.join(timeout=2.0)
    assert not q.started


def test_v10_unknown_detector_key_rejected_on_reload(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    cfg_path.write_text(json.dumps({"detector": {"token_repeat": {"enabled": False}}}), encoding="utf-8")
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=False,
    )
    # typo key "windw" must fail the reload loudly instead of silently defaulting
    cfg_path.write_text(
        json.dumps({"detector": {"token_repeat": {"enabled": True, "windw": 8}}}),
        encoding="utf-8",
    )
    os.utime(cfg_path, (time.time() + 10, time.time() + 10))
    assert cfg.reload(force=True) is False
    assert cfg.detector_get("token_repeat", "enabled") is False


def test_req_index_for_flat_token_short_qsl():
    import numpy as np

    from vllm_ascend.observability.runtime_guard.detector.logits_finite import req_index_for_flat_token

    qsl = np.asarray([0, 3], dtype=np.int64)  # only one interval, but num_reqs=3
    assert req_index_for_flat_token(1, qsl, num_reqs=3) == 0
    assert req_index_for_flat_token(5, qsl, num_reqs=3) is None


def test_v12b_logits_finite_decode_rows_still_attributed():
    section = {"enabled": True}
    rc = SimpleNamespace(
        detector_section=lambda name: section,
        detector_get=lambda sec, key, default=None: section.get(key, default),
    )
    input_batch = SimpleNamespace(req_ids=["a", "b"])
    runner = SimpleNamespace(input_batch=input_batch)
    det = LogitsFiniteDetector(runtime_config=rc, runner=runner)

    logits = torch.randn(2, 8)
    logits[1, :] = float("nan")
    det.check_all(logits=logits, logits_indices=None, input_batch=input_batch)
    alerts = det.check_deferred()
    assert len(alerts) == 1
    assert alerts[0].req_id == "b"


def test_v12c_logits_finite_alerts_same_step_no_window():
    """Dirty logits alert on the same step's check_deferred (no multi-step OR)."""
    section = {"enabled": True}
    rc = SimpleNamespace(
        detector_section=lambda name: section,
        detector_get=lambda sec, key, default=None: section.get(key, default),
    )
    input_batch = SimpleNamespace(req_ids=["a"])
    runner = SimpleNamespace(input_batch=input_batch)
    det = LogitsFiniteDetector(runtime_config=rc, runner=runner)

    dirty = torch.randn(1, 8)
    dirty[0, 0] = float("nan")
    det.check_all(logits=dirty, logits_indices=None, input_batch=input_batch)
    alerts = det.check_deferred()
    assert len(alerts) == 1
    assert alerts[0].req_id == "a"
    assert alerts[0].detail.get("finite_kind") == "nan"
    assert "window_tokens" not in alerts[0].detail


def test_v12c2_logits_finite_hit_resolved_before_enqueue():
    """item_sync=true: indices/kind resolved at pre-sample (logits rewrite harmless)."""
    section = {"enabled": True, "item_sync": True}
    rc = SimpleNamespace(
        detector_section=lambda name: section,
        detector_get=lambda sec, key, default=None: section.get(key, default),
    )
    input_batch = SimpleNamespace(req_ids=["a"])
    qsl = __import__("numpy").asarray([0, 10], dtype="int64")
    input_batch.query_start_loc_np = qsl
    runner = SimpleNamespace(input_batch=input_batch)
    det = LogitsFiniteDetector(runtime_config=rc, runner=runner)

    logits = torch.randn(2, 4)
    logits[1, :] = float("nan")
    idx = torch.tensor([0, 1], dtype=torch.long)
    det.check_all(logits=logits, logits_indices=idx, input_batch=input_batch)
    idx.fill_(-1)
    logits.fill_(0.0)
    alerts = det.check_deferred()
    assert len(alerts) == 1
    assert alerts[0].req_id == "a"
    assert alerts[0].detail.get("flat_token_index") == 1
    assert alerts[0].detail.get("finite_kind") == "nan"


def test_v12c3_logits_finite_async_item_gate_survives_logits_rewrite():
    """Default async: gate uses precomputed row_finite after logits rewrite.

    finite_kind may no longer be nan (documented); attribution must still fire.
    """
    section = {"enabled": True}  # item_sync defaults false
    rc = SimpleNamespace(
        detector_section=lambda name: section,
        detector_get=lambda sec, key, default=None: section.get(key, default),
    )
    input_batch = SimpleNamespace(req_ids=["a"])
    runner = SimpleNamespace(input_batch=input_batch)
    det = LogitsFiniteDetector(runtime_config=rc, runner=runner)
    assert det._item_sync is False

    logits = torch.randn(1, 8)
    logits[0, 0] = float("nan")
    det.check_all(logits=logits, logits_indices=None, input_batch=input_batch)
    # Simulate grammar bitmask / buffer reuse after pre-sample hook returns.
    logits.fill_(0.0)
    alerts = det.check_deferred()
    assert len(alerts) == 1
    assert alerts[0].req_id == "a"
    assert alerts[0].detail.get("violation") == "non_finite_logits"


def test_v12c4_logits_finite_item_sync_bool_validated():
    import copy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    data = copy.deepcopy(_DEFAULTS)
    assert data["detector"]["logits_finite"]["item_sync"] is False
    data["detector"]["logits_finite"]["item_sync"] = True
    validate_runtime_config(data)
    assert data["detector"]["logits_finite"]["item_sync"] is True
    data["detector"]["logits_finite"]["item_sync"] = "yes"
    with pytest.raises(ValueError, match="item_sync"):
        validate_runtime_config(data)


def test_v12c5_logits_finite_async_gate_merges_late_skip():
    """Stop-detect landing between launch and resolve must still skip the req.

    Launch-time skip (``b``) and late skip at ``check_deferred`` (``a``) merge
    at resolve time; un-skipped hits (``c``) still alert.
    """
    section = {"enabled": True}  # item_sync defaults false
    rc = SimpleNamespace(
        detector_section=lambda name: section,
        detector_get=lambda sec, key, default=None: section.get(key, default),
    )
    input_batch = SimpleNamespace(req_ids=["a", "b", "c"])
    runner = SimpleNamespace(input_batch=input_batch)
    det = LogitsFiniteDetector(runtime_config=rc, runner=runner)

    logits = torch.randn(3, 8)
    logits[0, 0] = float("nan")
    logits[1, 0] = float("inf")
    logits[2, 0] = float("nan")
    det.check_all(logits=logits, logits_indices=None, input_batch=input_batch, skip_req_ids={"b"})
    # "a" enters stop-detect only after the gate was launched.
    alerts = det.check_deferred(skip_req_ids={"a"})
    assert [a.req_id for a in alerts] == ["c"]
    assert not det._pending_gates


def test_v12d_logits_finite_check_every_tokens_rejected():
    import copy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    data = copy.deepcopy(_DEFAULTS)
    data["detector"]["logits_finite"] = {
        "enabled": True,
        "check_every_tokens": 100,
    }
    with pytest.raises(ValueError, match="unknown key"):
        validate_runtime_config(data)


def test_v12e_logits_finite_skip_stopped_on_hot_path():
    """detection_stopped reqs must not enqueue; all-stopped skips .item() work."""
    section = {"enabled": True}
    rc = SimpleNamespace(
        detector_section=lambda name: section,
        detector_get=lambda sec, key, default=None: section.get(key, default),
    )
    input_batch = SimpleNamespace(req_ids=["a", "b"])
    runner = SimpleNamespace(input_batch=input_batch)
    det = LogitsFiniteDetector(runtime_config=rc, runner=runner)

    dirty = torch.randn(2, 8)
    dirty[:, 0] = float("nan")
    det.check_all(
        logits=dirty,
        logits_indices=None,
        input_batch=input_batch,
        skip_req_ids={"a"},
    )
    alerts = det.check_deferred()
    assert len(alerts) == 1
    assert alerts[0].req_id == "b"

    det.check_all(
        logits=dirty,
        logits_indices=None,
        input_batch=input_batch,
        skip_req_ids={"a", "b"},
    )
    assert det.check_deferred() == []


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


def test_v15_report_writer_dedupes_same_pair(tmp_path: Path):
    from vllm_ascend.observability.runtime_guard.report import ReportWriter
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    store = RequestGuardStore.get()
    store.get_or_create("r1")
    store.get_or_create("r2")
    w = ReportWriter(tmp_path / "report", max_per_req=1)
    kw = dict(incident_type="token_repeat", req_id="r1", detail={"x": 1}, dump_arm_wave=10)
    assert w.write(**kw) is not None
    assert store.get_state("r1").detection_stopped is True
    assert w.write(**kw) is None  # max_per_req=1
    assert w.write(incident_type="token_repeat", req_id="r2", detail={"x": 1}, dump_arm_wave=10) is not None


def test_v15b_report_writer_wave_backoff(tmp_path: Path):
    from vllm_ascend.observability.runtime_guard.report import SAME_PAIR_BACKOFF_BASE_WAVES, ReportWriter
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    store = RequestGuardStore.get()
    store.get_or_create("r1")
    w = ReportWriter(tmp_path / "report", max_per_req=3)
    kw = dict(incident_type="token_repeat", req_id="r1", detail={"x": 1})
    assert w.write(**kw, dump_arm_wave=100) is not None
    assert store.get_state("r1").detection_stopped is False
    assert w.write(**kw, dump_arm_wave=100 + SAME_PAIR_BACKOFF_BASE_WAVES - 1) is None
    assert w.write(**kw, dump_arm_wave=100 + SAME_PAIR_BACKOFF_BASE_WAVES) is not None
    # Next gap doubles: 128 waves from the 2nd write's wave.
    second_wave = 100 + SAME_PAIR_BACKOFF_BASE_WAVES
    assert w.write(**kw, dump_arm_wave=second_wave + 2 * SAME_PAIR_BACKOFF_BASE_WAVES - 1) is None
    assert w.write(**kw, dump_arm_wave=second_wave + 2 * SAME_PAIR_BACKOFF_BASE_WAVES) is not None
    assert store.get_state("r1").detection_stopped is True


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


def test_v16b_spec_acceptance_clear_finished_history():
    from vllm_ascend.observability.runtime_guard.detector.spec_acceptance import SpecAcceptanceDetector

    section = {"enabled": True, "window": 2}
    rc = SimpleNamespace(
        detector_section=lambda name: section,
        detector_get=lambda sec, key, default=None: section.get(key, default),
    )
    det = SpecAcceptanceDetector(runtime_config=rc, runner=None)
    det._history["r1"].append((1, 2, [1, 2], [1]))
    det.clear_finished("r1")
    assert "r1" not in det._history


def test_v17_spec_acceptance_short_batch_no_index_error():
    from vllm_ascend.observability.runtime_guard.detector.spec_acceptance import SpecAcceptanceDetector

    section = {
        "enabled": True,
        "window": 2,
        "low_threshold": 0.3,
        "len_low_threshold": 1.4,
        "high_threshold": 0.96,
        "len_high_threshold": 2.8,
    }
    rc = SimpleNamespace(
        detector_section=lambda name: section,
        detector_get=lambda sec, key, default=None: section.get(key, default),
    )
    runner = SimpleNamespace(
        tp_rank=1,
        speculative_config=SimpleNamespace(),
        input_batch=SimpleNamespace(req_ids=["a", "b"], num_draft_tokens_per_req=None),
        requests=None,
    )
    det = SpecAcceptanceDetector(runtime_config=rc, runner=runner)
    sampled = torch.tensor([[7, 8, 9, 10], [7, 8, 9, 10]])
    with patch(
        "vllm_ascend.observability.runtime_guard.detector.spec_acceptance.get_pp_group",
        return_value=SimpleNamespace(is_last_rank=True),
    ):
        alerts = det.check_all(sampled, [1])  # accepted shorter than req_ids
    assert isinstance(alerts, list)


def test_v17_spec_acceptance_none_accepted_token_nums_returns_empty():
    from vllm_ascend.observability.runtime_guard.detector.spec_acceptance import SpecAcceptanceDetector

    section = {
        "enabled": True,
        "window": 2,
        "low_threshold": 0.3,
        "len_low_threshold": 1.4,
        "high_threshold": 0.96,
        "len_high_threshold": 2.8,
    }
    rc = SimpleNamespace(
        detector_section=lambda name: section,
        detector_get=lambda sec, key, default=None: section.get(key, default),
    )
    runner = SimpleNamespace(
        tp_rank=1,
        speculative_config=SimpleNamespace(),
        input_batch=SimpleNamespace(req_ids=["a"], num_draft_tokens_per_req=None),
        requests=None,
    )
    det = SpecAcceptanceDetector(runtime_config=rc, runner=runner)
    sampled = torch.tensor([[7, 8, 9, 10]])
    with patch(
        "vllm_ascend.observability.runtime_guard.detector.spec_acceptance.get_pp_group",
        return_value=SimpleNamespace(is_last_rank=True),
    ):
        assert det.check_all(sampled, None) == []


def test_v17d_spec_acceptance_high_rate_below_len_high_no_alert():
    """Normal high accept: rate can be 1.0 but accept_len below len_high → no alert."""
    from vllm_ascend.observability.runtime_guard.detector.spec_acceptance import SpecAcceptanceDetector

    section = {
        "enabled": True,
        "window": 2,
        "low_threshold": 0.3,
        "len_low_threshold": 1.4,
        "high_threshold": 0.96,
        "len_high_threshold": 2.8,
    }
    rc = SimpleNamespace(
        detector_section=lambda name: section,
        detector_get=lambda sec, key, default=None: section.get(key, default),
    )
    # draft_len=2 → full accept gives accept_len=2.0 < 2.8 even at rate=1.0
    runner = SimpleNamespace(
        tp_rank=0,
        speculative_config=SimpleNamespace(),
        input_batch=SimpleNamespace(req_ids=["r1"], num_draft_tokens_per_req=[2]),
        requests=None,
    )
    det = SpecAcceptanceDetector(runtime_config=rc, runner=runner)
    sampled = torch.tensor([[7, 8, 9]])  # draft+bonus
    with (
        patch(
            "vllm_ascend.observability.runtime_guard.detector.spec_acceptance.get_pp_group",
            return_value=SimpleNamespace(is_last_rank=True),
        ),
        patch(
            "vllm_ascend.observability.runtime_guard.detector.spec_acceptance.runner_tp_rank",
            return_value=0,
        ),
    ):
        for _ in range(2):
            alerts = det.check_all(sampled, [3], req_ids=["r1"])  # accepted_token_num=3
        assert alerts == []
        assert len(det._history["r1"]) == 2


def test_v17e_spec_acceptance_low_rate_triggers_incident():
    """Low accept rate + low accept_len over a filled window → alert."""
    from vllm_ascend.observability.runtime_guard.detector.spec_acceptance import SpecAcceptanceDetector

    section = {
        "enabled": True,
        "window": 2,
        "low_threshold": 0.3,
        "len_low_threshold": 1.4,
        "high_threshold": 0.96,
        "len_high_threshold": 2.8,
    }
    rc = SimpleNamespace(
        detector_section=lambda name: section,
        detector_get=lambda sec, key, default=None: section.get(key, default),
    )
    # draft_len=10, accepted_token_num=1 → accepted_draft=0 → rate=0, accept_len=0
    runner = SimpleNamespace(
        tp_rank=0,
        speculative_config=SimpleNamespace(),
        input_batch=SimpleNamespace(req_ids=["r1"], num_draft_tokens_per_req=[10]),
        requests=None,
    )
    det = SpecAcceptanceDetector(runtime_config=rc, runner=runner)
    sampled = torch.tensor([[7] + list(range(10))])
    with (
        patch(
            "vllm_ascend.observability.runtime_guard.detector.spec_acceptance.get_pp_group",
            return_value=SimpleNamespace(is_last_rank=True),
        ),
        patch(
            "vllm_ascend.observability.runtime_guard.detector.spec_acceptance.runner_tp_rank",
            return_value=0,
        ),
    ):
        assert det.check_all(sampled, [1], req_ids=["r1"]) == []  # window not full
        alerts = det.check_all(sampled, [1], req_ids=["r1"])
    assert len(alerts) == 1
    assert alerts[0].incident_type == "spec_acceptance"
    assert alerts[0].req_id == "r1"
    assert alerts[0].detail["acceptance_rate"] < 0.3


def test_v17b_spec_acceptance_v2_threads_req_ids_without_input_batch():
    """v2: runner.input_batch is None; req_ids must come from SamplePhaseResult."""
    from vllm_ascend.observability.runtime_guard.detector.spec_acceptance import SpecAcceptanceDetector

    section = {
        "enabled": True,
        "window": 1,
        "low_threshold": 0.3,
        "len_low_threshold": 1.4,
        "high_threshold": 0.96,
        "len_high_threshold": 2.8,
    }
    rc = SimpleNamespace(
        detector_section=lambda name: section,
        detector_get=lambda sec, key, default=None: section.get(key, default),
    )
    runner = SimpleNamespace(
        tp_rank=0,
        speculative_config=SimpleNamespace(),
        input_batch=None,
        requests=None,
    )
    det = SpecAcceptanceDetector(runtime_config=rc, runner=runner)
    sampled = torch.tensor([[7, 8, 9, 10], [7, 8, 9, 10]])
    with patch(
        "vllm_ascend.observability.runtime_guard.detector.spec_acceptance.get_pp_group",
        return_value=SimpleNamespace(is_last_rank=True),
    ):
        assert det.check_all(sampled, [0, 0]) == []
        alerts = det.check_all(sampled, [0, 0], req_ids=["r1", "r2"])
    assert "r1" in det._history and "r2" in det._history
    assert isinstance(alerts, list)


def test_v17c_check_after_spec_forwards_req_ids():
    """Processor/DetectorManager must pass SamplePhaseResult.req_ids_output_copy."""
    from vllm_ascend.observability.runtime_guard.detector.manager import DetectorManager

    seen: dict[str, object] = {}

    class _FakeSpec:
        def check_all(self, sampled, accepted, skip_req_ids=None, req_ids=None):
            seen["req_ids"] = req_ids
            seen["skip"] = skip_req_ids
            return []

    runner = SimpleNamespace(tp_rank=0, input_batch=None)
    rc = SimpleNamespace(
        detector_section=lambda _name: {"enabled": True},
        detector_get=lambda _sec, _key, default=None: default,
    )
    mgr = DetectorManager(runtime_config=rc, runner=runner, detection_gate=lambda: True)
    mgr._spec_det = _FakeSpec()  # type: ignore[method-assign]
    mgr._gated = lambda _phase: False  # type: ignore[method-assign]
    mgr.check_after_spec(sampled_tokens=[[1]], accepted_token_nums=[0], req_ids=["cmpl-a"])
    assert seen["req_ids"] == ["cmpl-a"]


def test_v18_dump_payload_carries_tp_rank_and_heads(tmp_path: Path):
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader

    cache = torch.randn(4, 8, 2, 16)  # [blocks, block_size, kv_heads, head_dim]
    runner = SimpleNamespace(kv_caches={"L0": cache}, tp_rank=3, dp_rank=0, dcp_rank=0, dcp_size=1)
    reader = KvCacheReader(runner)
    snaps = reader.snapshot_request_blocks(
        req_id="r1",
        block_ids=[0, 2],
        out_dir=tmp_path / "kv",
    )
    assert snaps[0].payload["tp_rank"] == 3
    assert snaps[0].payload["num_kv_heads"] == 2
    assert "tp3" in str(snaps[0].payload["rank_tag"])
    assert snaps[0].path.parent == tmp_path / "kv"


def test_v18c_list_kv_caches_use_global_layer_names(tmp_path: Path):
    """PP last stage: list caches must not be named layer_0.. locally."""
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader

    cache0 = torch.randn(2, 4, 1, 8)
    cache1 = torch.randn(2, 4, 1, 8)
    groups = [SimpleNamespace(layer_names=["model.layers.14.self_attn", "model.layers.15.self_attn"])]
    runner = SimpleNamespace(
        kv_caches=[cache0, cache1],
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
        model=SimpleNamespace(start_layer=14),
        tp_rank=0,
        dp_rank=0,
        dcp_rank=0,
        dcp_size=1,
    )
    reader = KvCacheReader(runner)
    snaps = reader.snapshot_request_blocks(
        req_id="r1",
        block_ids=[0],
        out_dir=tmp_path / "kv",
    )
    layers = [s.payload["layer"] for s in snaps]
    assert layers == ["model.layers.14.self_attn", "model.layers.15.self_attn"]
    assert all("layer_0" not in str(s.path) for s in snaps)


def test_v18d_list_kv_caches_fallback_start_layer(tmp_path: Path):
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader

    cache = torch.randn(2, 4, 1, 8)
    runner = SimpleNamespace(
        kv_caches=[cache],
        model=SimpleNamespace(start_layer=14),
        tp_rank=0,
        dp_rank=0,
        dcp_rank=0,
        dcp_size=1,
    )
    snaps = KvCacheReader(runner).snapshot_request_blocks(
        req_id="r1",
        block_ids=[0],
        out_dir=tmp_path / "kv",
    )
    assert snaps[0].payload["layer"] == "layer_14"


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


class _ConsumeRecorder:
    """runtime_config stand-in recording consume_manual_dump calls."""

    def __init__(self, remaining: int = 2) -> None:
        self.remaining = remaining
        self.done = 0
        self.target = remaining
        self.consume_calls = 0

    def consume_manual_dump(self) -> bool:
        self.consume_calls += 1
        if self.remaining > 0:
            self.remaining -= 1
            self.done += 1
            return True
        return False

    def manual_dump_remaining(self) -> int:
        return self.remaining

    def manual_dumps_done(self) -> int:
        return self.done

    def manual_dump_target(self) -> int:
        return self.target

    def manual_dump_continuous(self) -> bool:
        return False

    def dump_root(self):
        return "/tmp/ut-rg-report/kv_cache"

    def report_save_sensitive_info(self) -> bool:
        return False

    def report_decode_token_ids(self) -> bool:
        return self.report_save_sensitive_info()

    def report_max_prompt_token_ids(self) -> int:
        return 1000

    def report_max_output_token_ids(self) -> int:
        return 1000

    @property
    def report_dir(self):
        return "/tmp/ut-rg-report"


def _dump_ctx(incident, runtime_config, kv_reader, quota, *, req_ids=None) -> SimpleNamespace:
    # estimate_dump_bytes used for free-space gate; MagicMock must return int.
    if isinstance(kv_reader, MagicMock):
        kv_reader.estimate_dump_bytes.return_value = 0
    guard = MagicMock()
    # prepare only queues; without a truthy return, _queue_kv_dumps refunds and
    # skips arm (same contract as test_v19d).
    guard.queue_kv_dump.return_value = True
    runner_kw: dict = {
        "tp_rank": 0,
        "dp_rank": 0,
        "dcp_rank": 0,
        "dcp_size": 1,
        "runtime_guard": guard,
    }
    if req_ids is not None:
        runner_kw["input_batch"] = SimpleNamespace(req_ids=list(req_ids))
    return SimpleNamespace(
        incident=incident,
        runner=SimpleNamespace(**runner_kw),
        runtime_config=runtime_config,
        report_writer=MagicMock(),
        kv_reader=kv_reader,
        quota=quota,
        rank_tag="TP0",
        tokenizer=None,
        detail={},
        action_overrides={},
        submit_async=lambda job: None,
    )


def _quota_stub(ok: bool = True):
    q = MagicMock()
    q.try_consume.return_value = ok
    return q


def test_v19a4_manual_dump_arms_with_empty_block_ids(monkeypatch):
    """First prefill wave: req ids known, block table empty — still queue."""
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction
    from vllm_ascend.observability.runtime_guard.state import MANUAL_TRIGGER_TYPE, Incident

    rc = _ConsumeRecorder(remaining=1)
    kv_reader = MagicMock()
    ctx = _dump_ctx(
        Incident(
            incident_type=MANUAL_TRIGGER_TYPE,
            req_id="__manual_trigger__",
            consume_quota=False,
            block_ids=[],
        ),
        rc,
        kv_reader,
        _quota_stub(),
        req_ids=["r1"],
    )
    ctx.action_overrides = {"dump_kv": {"scope": "all_requests"}}
    monkeypatch.setattr(
        "vllm_ascend.observability.runtime_guard.dump.block_ids_for_request",
        lambda *_a, **_k: [],
    )
    DumpKvAction().run(ctx)
    assert ctx.runner.runtime_guard.queue_kv_dump.call_count == 1
    assert ctx.runner.runtime_guard.queue_kv_dump.call_args.args[0]["req_id"] == "r1"


def test_v19a_manual_dump_forces_all_requests_no_consume_in_prepare(monkeypatch):
    """Manual dump ignores scope=request; consume happens in processor handle."""
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction
    from vllm_ascend.observability.runtime_guard.state import MANUAL_TRIGGER_TYPE, Incident

    rc = _ConsumeRecorder(remaining=2)
    kv_reader = MagicMock()
    ctx = _dump_ctx(
        Incident(
            incident_type=MANUAL_TRIGGER_TYPE,
            req_id="__manual_trigger__",
            consume_quota=False,
            block_ids=[0],
        ),
        rc,
        kv_reader,
        _quota_stub(),
        req_ids=["r1", "r2"],
    )
    ctx.action_overrides = {"dump_kv": {"scope": "request"}}
    monkeypatch.setattr(
        "vllm_ascend.observability.runtime_guard.dump.block_ids_for_request",
        lambda _runner, req_id, req_idx=None, **kw: [0] if req_id == "r1" else [1],
    )
    DumpKvAction().run(ctx)  # arm only; D2H is end_of_wave at sample end
    assert rc.consume_calls == 0  # consume moved to _handle_manual_trigger
    assert ctx.runner.runtime_guard.queue_kv_dump.call_count == 2
    queued = [c.args[0]["req_id"] for c in ctx.runner.runtime_guard.queue_kv_dump.call_args_list]
    assert queued == ["r1", "r2"]


def test_v19b_non_manual_incident_does_not_consume():
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction
    from vllm_ascend.observability.runtime_guard.state import Incident

    rc = _ConsumeRecorder(remaining=2)
    kv_reader = MagicMock()
    ctx = _dump_ctx(
        Incident(
            incident_type="token_repeat",
            req_id="r1",
            consume_quota=True,
            block_ids=[0],
        ),
        rc,
        kv_reader,
        _quota_stub(),
    )
    DumpKvAction().run(ctx)
    assert rc.consume_calls == 0


def test_v19c_empty_block_ids_manual_still_queues(monkeypatch):
    """Manual arm with empty block_ids still queues (resolve at flush)."""
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction
    from vllm_ascend.observability.runtime_guard.state import MANUAL_TRIGGER_TYPE, Incident

    rc = _ConsumeRecorder(remaining=2)
    kv_reader = MagicMock()
    quota = _quota_stub()
    ctx = _dump_ctx(
        Incident(incident_type=MANUAL_TRIGGER_TYPE, req_id="__manual_trigger__", consume_quota=False),
        rc,
        kv_reader,
        quota,
        req_ids=["r1"],
    )
    monkeypatch.setattr(
        "vllm_ascend.observability.runtime_guard.dump.block_ids_for_request",
        lambda *_a, **_k: [],
    )
    DumpKvAction().run(ctx)
    assert rc.consume_calls == 0  # manual count consumed in processor, not here
    quota.try_consume.assert_called_once_with(consume_quota=False)
    assert ctx.runner.runtime_guard.queue_kv_dump.call_count == 1


def test_v19d_dump_kv_queues_jobs_on_leader():
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction
    from vllm_ascend.observability.runtime_guard.state import Incident

    guard = MagicMock()
    rc = _ConsumeRecorder(remaining=2)
    kv_reader = MagicMock()
    ctx = _dump_ctx(
        Incident(
            incident_type="token_repeat",
            req_id="r1",
            consume_quota=True,
            block_ids=[0],
        ),
        rc,
        kv_reader,
        _quota_stub(),
    )
    ctx.runner.runtime_guard = guard
    with patch(
        "vllm_ascend.observability.runtime_guard.action.actions.runner_tp_rank",
        return_value=0,
    ):
        DumpKvAction().run(ctx)
    guard.queue_kv_dump.assert_called_once()
    job = guard.queue_kv_dump.call_args[0][0]
    assert job["req_id"] == "r1"
    assert job["incident_type"] == "token_repeat"
    # Arm freezes block_ids so end-of-wave D2H still works after finish/reap.
    assert job["block_ids"] == [0]


def test_v19e_queue_fail_refunds_quota():
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction
    from vllm_ascend.observability.runtime_guard.state import Incident

    rc = _ConsumeRecorder(remaining=2)
    kv_reader = MagicMock()
    quota = _quota_stub()
    ctx = _dump_ctx(
        Incident(
            incident_type="token_repeat",
            req_id="r1",
            consume_quota=True,
            block_ids=[0],
        ),
        rc,
        kv_reader,
        quota,
    )
    # queue_kv_dump returns False after try_consume → refund.
    ctx.runner.runtime_guard = SimpleNamespace(queue_kv_dump=lambda *_a, **_k: False)
    with patch(
        "vllm_ascend.observability.runtime_guard.action.actions.runner_tp_rank",
        return_value=0,
    ):
        DumpKvAction().run(ctx)
    quota.try_consume.assert_called_once_with(consume_quota=True)
    quota.refund.assert_called_once_with(consume_quota=True)


def test_v21_bootstrap_overwrites_existing_file_with_defaults(tmp_path: Path, monkeypatch):
    import vllm_ascend.observability.runtime_config.config as cfg

    cfg_file = tmp_path / "runtime" / "config" / "runtime_config.json"
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text('{"detector": {"token_repeat": {"enabled": true}}}', encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    rc = cfg.RuntimeConfig(config_path=None)
    assert rc.detector_get("token_repeat", "enabled", True) is False
    assert rc.persist_bootstrap_config() is True
    on_disk = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert on_disk["detector"]["token_repeat"]["enabled"] is False
    assert rc.detector_get("token_repeat", "window", 0) == int(cfg._DEFAULTS["detector"]["token_repeat"]["window"])
    assert "output_substring" not in on_disk.get("detector", {})


def test_v21b_default_path_missing_file_pure_defaults(tmp_path: Path, monkeypatch):
    import vllm_ascend.observability.runtime_config.config as cfg

    monkeypatch.chdir(tmp_path)
    rc = cfg.RuntimeConfig(config_path=None)
    assert rc.detector_get("token_repeat", "enabled", True) is False
    assert "output_substring" not in (rc._data.get("detector") or {})


def test_v21c_pre_bootstrap_file_ignored_on_reload(tmp_path: Path):
    """A JSON written before this process's bootstrap must not leak in via the
    first hot-reload (the race where the background reloader reads the stale
    file before ``persist_bootstrap_config`` overwrites it)."""
    import vllm_ascend.observability.runtime_config.config as cfg

    cfg_file = tmp_path / "runtime_config.json"
    # Hand-edit written well before bootstrap: token_repeat enabled.
    cfg_file.write_text('{"detector": {"token_repeat": {"enabled": true}}}', encoding="utf-8")
    past = time.time() - 100
    os.utime(cfg_file, (past, past))

    rc = cfg.RuntimeConfig(
        config_path=str(cfg_file),
        report_dir=tmp_path / "report",
        ensure_file=False,  # production: persist deferred to persist_bootstrap_config
        hot_reload=True,
    )
    # Bootstrap ignores the stale file: detector stays at its default (off).
    assert rc.detector_get("token_repeat", "enabled", True) is False
    # A non-forced reload must NOT apply the pre-bootstrap file either.
    assert rc.reload(force=False) is False
    assert rc.detector_get("token_repeat", "enabled", True) is False

    # Writer persists the effective startup config (defaults), overwriting stale.
    assert rc.persist_bootstrap_config() is True
    on_disk = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert on_disk["detector"]["token_repeat"]["enabled"] is False

    # A genuine post-bootstrap hot-reload edit IS picked up.
    data = json.loads(cfg_file.read_text(encoding="utf-8"))
    data["detector"]["token_repeat"]["enabled"] = True
    cfg_file.write_text(json.dumps(data), encoding="utf-8")
    future = time.time() + 10
    os.utime(cfg_file, (future, future))
    assert rc.reload(force=False) is True
    assert rc.detector_get("token_repeat", "enabled", False) is True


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


def test_v23b_report_writer_dump_dir_follows_provider(tmp_path: Path):
    from vllm_ascend.observability.runtime_guard.report import ReportWriter

    root = tmp_path / "kv_root"

    def provider() -> str:
        return str(root)

    w = ReportWriter(tmp_path / "reports", dump_root_provider=provider)
    path = w.write(incident_type="token_repeat", req_id="r-1", detail={"x": 1})
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["dump_dir"] == str(root / "token_repeat" / "r-1")
    w2 = ReportWriter(tmp_path / "reports")
    path2 = w2.write(incident_type="token_repeat", req_id="r-1", detail={"x": 1}, dump_arm_wave=12)
    rec2 = json.loads(path2.read_text(encoding="utf-8"))
    assert rec2["dump_dir"] == str(tmp_path / "reports" / "kv_cache" / "token_repeat" / "r-1")
    assert rec2["dump_arm_wave"] == 12


def test_v23c_manual_trigger_report_dump_dir_uses_real_req_ids(tmp_path: Path):
    """Per-req manual reports: top-level req_id/dump_dir align (W3-2 / K-13)."""
    from vllm_ascend.observability.runtime_guard.report import ReportWriter
    from vllm_ascend.observability.runtime_guard.state import (
        MANUAL_TRIGGER_REQ_ID,
        MANUAL_TRIGGER_TYPE,
    )

    root = tmp_path / "kv"
    w = ReportWriter(tmp_path / "reports", dump_root_provider=lambda: str(root))
    # One write per real req (as ``_handle_manual_trigger`` does now).
    path_a = w.write(
        incident_type=MANUAL_TRIGGER_TYPE,
        req_id="cmpl-a",
        dump_arm_wave=1,
        dump_attempted=True,
        detail={
            "trigger_req_id": MANUAL_TRIGGER_REQ_ID,
            "num_requests_in_batch": 2,
            "req_id": "cmpl-a",
            "prompt_token_count": 1,
            "block_ids": [1, 2],
        },
    )
    path_b = w.write(
        incident_type=MANUAL_TRIGGER_TYPE,
        req_id="cmpl-b",
        dump_arm_wave=1,
        dump_attempted=True,
        detail={
            "trigger_req_id": MANUAL_TRIGGER_REQ_ID,
            "num_requests_in_batch": 2,
            "req_id": "cmpl-b",
            "prompt_token_count": 2,
            "block_ids": [3],
        },
    )
    assert path_a is not None and path_b is not None
    rec_a = json.loads(path_a.read_text(encoding="utf-8"))
    rec_b = json.loads(path_b.read_text(encoding="utf-8"))
    assert rec_a["req_id"] == "cmpl-a"
    assert rec_a["dump_dir"] == str(root / MANUAL_TRIGGER_TYPE / "cmpl-a")
    assert rec_a["block_ids"] == [1, 2]
    assert "dump_dirs" not in rec_a
    assert rec_a["detail"]["trigger_req_id"] == MANUAL_TRIGGER_REQ_ID
    assert rec_b["req_id"] == "cmpl-b"
    assert rec_b["dump_dir"] == str(root / MANUAL_TRIGGER_TYPE / "cmpl-b")
    assert rec_b["block_ids"] == [3]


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


def test_v25b_manager_skips_when_gated(tmp_path, monkeypatch):
    import vllm_ascend.observability.runtime_config.config as cfg

    monkeypatch.chdir(tmp_path)
    rc = cfg.RuntimeConfig(config_path=None)
    rc._data["detector"]["logits_finite"]["enabled"] = True
    runner = SimpleNamespace(tp_rank=0, tp_size=1, input_batch=SimpleNamespace(req_ids=[]))

    gated = DetectorManager(runtime_config=rc, runner=runner, detection_gate=lambda: False)
    calls = {"n": 0}

    def _boom(*_a, **_k):
        calls["n"] += 1
        return []

    gated._logits_finite_det.check_all = _boom
    assert gated.check_before_sample(logits=None, input_batch=None) == []
    assert calls["n"] == 0

    open_mgr = DetectorManager(runtime_config=rc, runner=runner, detection_gate=lambda: True)
    open_mgr._logits_finite_det.check_all = _boom
    assert open_mgr.check_before_sample(logits=None, input_batch=None) == []
    assert calls["n"] == 1


def test_v26b_cpu_detect_dropped_not_inline():
    q = ActionQueue(maxsize=1, name="ut-cpu-drop")
    q.start()
    gate = threading.Event()
    started = threading.Event()
    try:

        def _block() -> None:
            started.set()
            gate.wait(timeout=2.0)

        q.submit(_block)
        assert started.wait(timeout=1.0)
        q.submit(lambda: None)  # occupies the only queue slot
        ran: list[int] = []
        assert q.submit(lambda: ran.append(1), heavy=True) is False
        assert ran == []
    finally:
        gate.set()
        q.stop()


def test_v27b_dump_prepare_exception_refunds_quota():
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction
    from vllm_ascend.observability.runtime_guard.state import Incident

    rc = _ConsumeRecorder(remaining=2)
    kv_reader = MagicMock()
    quota = _quota_stub()
    ctx = _dump_ctx(
        Incident(
            incident_type="token_repeat",
            req_id="r1",
            consume_quota=True,
            block_ids=[0],
        ),
        rc,
        kv_reader,
        quota,
    )
    ctx.runner.runtime_guard.queue_kv_dump.side_effect = RuntimeError("boom")
    with (
        patch(
            "vllm_ascend.observability.runtime_guard.action.actions.runner_tp_rank",
            return_value=0,
        ),
        pytest.raises(RuntimeError, match="boom"),
    ):
        DumpKvAction().prepare(ctx)
    quota.try_consume.assert_called_once_with(consume_quota=True)
    quota.refund.assert_called_once_with(consume_quota=True)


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


def test_v30c_partial_disable_clears_detector_private_state_not_store():
    """Turning off one detector calls on_disabled; shared Store IO stays."""
    from vllm_ascend.observability.runtime_guard.detector.token_repeat import (
        TokenRepeatDetector,
        TokenRepeatState,
    )
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    try:
        store = RequestGuardStore.get()
        store.get_or_create("r1")
        store.set_prompt_token_ids("r1", [1, 2])
        store.append_output_ids("r1", [3, 4])

        cfg = MagicMock()
        cfg.config_version = 1.0
        cfg.detector_section.return_value = {
            "enabled": False,
            "window": 8,
            "repeat_sum_threshold": 4,
            "min_tokens": 0,
            "consecutive_hits": 1,
            "ignore_token_ids": [],
        }
        det = TokenRepeatDetector(runtime_config=cfg, runner=None)
        det._enabled = True
        det._states["r1"] = TokenRepeatState()
        det._consumed_len["r1"] = 2
        det._alerted.add("r1")

        # Simulate a control/hot-reload bump so refresh re-applies the section.
        cfg.config_version = 2.0
        det.refresh_from_config()

        assert det.enabled is False
        assert det._states == {}
        assert det._consumed_len == {}
        assert det._alerted == set()
        st = store.get_state("r1")
        assert st is not None
        assert st.prompt_token_ids == [1, 2]
        assert st.output_token_ids == [3, 4]
    finally:
        RequestGuardStore.reset_for_tests()


def test_v30d_refresh_skips_unchanged_config_version():
    """Per-step refresh is a no-op until RuntimeConfig.config_version moves."""
    from vllm_ascend.observability.runtime_guard.detector.token_repeat import (
        TokenRepeatDetector,
    )

    cfg = MagicMock()
    cfg.config_version = 1.0
    cfg.detector_section.return_value = {
        "enabled": True,
        "window": 8,
        "repeat_sum_threshold": 4,
        "min_tokens": 0,
        "consecutive_hits": 1,
        "ignore_token_ids": [],
    }
    det = TokenRepeatDetector(runtime_config=cfg, runner=None)
    assert det._applied_config_version == 1.0
    assert det.enabled is True

    with patch.object(det, "_apply_detector_section") as apply:
        det.refresh_from_config()
        apply.assert_not_called()

    cfg.config_version = 2.0
    cfg.detector_section.return_value = {
        "enabled": False,
        "window": 8,
        "repeat_sum_threshold": 4,
        "min_tokens": 0,
        "consecutive_hits": 1,
        "ignore_token_ids": [],
    }
    det.refresh_from_config()
    assert det.enabled is False
    assert det._applied_config_version == 2.0
