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
import logging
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
from vllm_ascend.observability.runtime_guard.hooks import AscendAsyncOutput
from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor
from vllm_ascend.observability.runtime_guard.report import dumps_report_json
from vllm_ascend.observability.runtime_guard.state import WaveTracker

from ._helpers import bare_processor as _bare_processor
from ._helpers import fail_saves_after_partial_write

# ---------------------------------------------------------------- V2 (P0-5)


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


# ---------------------------------------------------------------- V3 (P0-1)


def test_v3a_check_after_sample_soft_fail():
    p = _bare_processor(boom_detectors=True)
    p.check_after_sample(sampled_token_ids=[1], req_ids=["r1"])


def test_v3b_check_before_sample_soft_fail():
    p = _bare_processor(boom_detectors=True)
    p.check_before_sample(logits=torch.randn(2, 8))


def test_v3c_async_output_boundary_soft_fail():
    out = SimpleNamespace(sampled_token_ids=[1], logprobs=None, req_ids=["r1"])
    inner = MagicMock()
    inner.get_output.return_value = out
    guard = MagicMock()
    guard.check_after_sample.side_effect = RuntimeError("boom")
    runner = SimpleNamespace(runtime_guard=guard)
    assert AscendAsyncOutput(inner, runner).get_output() is out


def test_v3d_run_sample_phase_hook_failure_does_not_block_sampling():
    p = _bare_processor()

    sampled: list[int] = []

    def sample_fn():
        sampled.append(1)
        return SimpleNamespace(
            scheduler_output=None,
            input_batch=None,
            finished_req_ids=None,
            req_ids_output_copy=["r1"],
            valid_sampled_token_ids=[1],
            sampler_output=SimpleNamespace(sampled_token_ids=[1]),
        )

    def boom(*args, **kwargs):
        raise RuntimeError("hook boom")

    p.mark_finished = boom
    p.record_sample_waves = boom
    p.check_after_spec = boom
    p.check_after_sample = boom
    p.should_check_after_spec = lambda: False

    result = p.run_sample_phase(
        sample_fn=sample_fn,
        speculative_config=None,
        use_async=False,
    )
    assert sampled == [1]
    assert result.req_ids_output_copy == ["r1"]


# ---------------------------------------------------------------- V4 (defaults bootstrap)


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


# ---------------------------------------------------------------- V5 (P0-3)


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


# ---------------------------------------------------------------- V8 (P1-B2)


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


def test_v8b_reap_discards_wave_stamps():
    p = _bare_processor()
    wt = WaveTracker()
    wt.advance(has_scheduled_tokens=True)
    wt.record_sample_waves(["r1", "r2"])
    p.wave_tracker = wt
    p.runtime_config = MagicMock()
    store = MagicMock()
    store.list_reapable.return_value = ["r1", "r2"]
    with patch("vllm_ascend.observability.runtime_guard.processor.RequestGuardStore") as store_cls:
        store_cls.get.return_value = store
        # Call the real method (the bare processor mocks the instance attr).
        RuntimeGuardProcessor._reap_finished_requests(p)
    assert wt._sample_waves == {}
    assert store.clear_many.called


def test_v8c_async_skips_sample_wave_stamp_on_non_tp0():
    """Async non-TP0 must not record stamps (no AscendAsync take on that rank)."""
    from vllm_ascend.observability.runtime_guard.processor import SamplePhaseResult

    p = _bare_processor()
    wt = WaveTracker()
    wt.advance(has_scheduled_tokens=True)
    p.wave_tracker = wt
    p.runner = SimpleNamespace(tp_rank=1)
    p.needs_sample_phase_hooks = lambda: True  # type: ignore[method-assign]
    p.should_check_after_spec = lambda: False  # type: ignore[method-assign]
    p.mark_finished = lambda *a, **k: None  # type: ignore[method-assign]

    def sample_fn():
        return SamplePhaseResult(
            scheduler_output=None,
            input_batch=None,
            model_runner_output=None,
            sampler_output=SimpleNamespace(sampled_token_ids=[1]),
            valid_sampled_token_ids=[1],
            req_ids_output_copy=["r1"],
            finished_req_ids=None,
        )

    with patch(
        "vllm_ascend.observability.runtime_guard.processor.runner_tp_rank",
        return_value=1,
    ):
        p.run_sample_phase(
            sample_fn=sample_fn,
            speculative_config=None,
            use_async=True,
        )
    assert wt._sample_waves == {}
    assert wt.pending("r1") is False

    with patch(
        "vllm_ascend.observability.runtime_guard.processor.runner_tp_rank",
        return_value=0,
    ):
        p.run_sample_phase(
            sample_fn=sample_fn,
            speculative_config=None,
            use_async=True,
        )
    assert wt.take_sample_wave("r1") == 1


# ---------------------------------------------------------------- V9 (P1-B3)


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


def test_v9d_dedupe_key_skips_second_submit_same_key():
    from ._helpers import capture_logger_text

    q = ActionQueue(maxsize=8, name="ut-dedupe")
    q.start()
    gate = threading.Event()
    ran: list[int] = []
    try:
        with capture_logger_text("vllm_ascend.observability.runtime_guard.action.queue") as buf:
            assert q.submit(lambda: gate.wait(2.0), dedupe_key=("report", 1, "r1")) is True
            time.sleep(0.05)
            assert q.submit(lambda: ran.append(1), dedupe_key=("report", 1, "r1")) is False
        assert "duplicate key" in buf.getvalue()
        assert q.submit(lambda: ran.append(2), dedupe_key=("report", 2, "r1")) is True
        assert ran == []
        gate.set()
        deadline = time.time() + 2.0
        while time.time() < deadline and ran != [2]:
            time.sleep(0.01)
        assert ran == [2]
    finally:
        gate.set()
        q.stop()


# ---------------------------------------------------------------- V10 (P1-C5)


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


def test_v10b_unknown_top_level_key_rejected_on_reload(tmp_path: Path):
    """W2-1 / F-07: typo top-level keys (e.g. windw) must not be silently persisted."""
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    from ._helpers import capture_logger_text

    with pytest.raises(ValueError, match="unknown top-level key"):
        validate_runtime_config(
            {
                "windw": 10,
                "dump": {},
                "report": {},
                "ascend_log": {},
                "detector": {},
                "actions": {},
            }
        )

    cfg_path = tmp_path / "runtime_config.json"
    cfg_path.write_text(json.dumps({"detector": {"token_repeat": {"enabled": False}}}), encoding="utf-8")
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=False,
    )
    assert cfg.detector_get("token_repeat", "enabled") is False
    cfg_path.write_text(json.dumps({"windw": 10, "detector": {"token_repeat": {"enabled": True}}}), encoding="utf-8")
    os.utime(cfg_path, (time.time() + 10, time.time() + 10))
    with capture_logger_text("vllm_ascend.observability.runtime_config.config", level=logging.ERROR) as buf:
        assert cfg.reload(force=True) is False
    assert "unknown top-level key" in buf.getvalue()
    assert cfg.detector_get("token_repeat", "enabled") is False
    assert "windw" not in cfg._data


# ---------------------------------------------------------------- V12 (P1-A1)


def test_req_index_for_flat_token_short_qsl():
    import numpy as np

    from vllm_ascend.observability.runtime_guard.detector.logits_finite import req_index_for_flat_token

    qsl = np.asarray([0, 3], dtype=np.int64)  # only one interval, but num_reqs=3
    assert req_index_for_flat_token(1, qsl, num_reqs=3) == 0
    assert req_index_for_flat_token(5, qsl, num_reqs=3) is None


def test_v12_logits_finite_unattributable_row_warns_not_misattributes():
    from ._helpers import capture_logger_text

    section = {"enabled": True}
    rc = SimpleNamespace(
        detector_section=lambda name: section,
        detector_get=lambda sec, key, default=None: section.get(key, default),
    )
    input_batch = SimpleNamespace(req_ids=["a", "b"])
    runner = SimpleNamespace(input_batch=input_batch)  # no query_start_loc
    det = LogitsFiniteDetector(runtime_config=rc, runner=runner)

    logits = torch.randn(16, 8)
    logits[5, :] = float("nan")  # chunked-prefill row; indices without qsl → unresolved
    idx = torch.arange(16)

    with capture_logger_text(
        "vllm_ascend.observability.runtime_guard.detector.logits_finite",
        level=logging.WARNING,
    ) as buf:
        det.check_all(logits=logits, logits_indices=idx, input_batch=input_batch)
        assert det.check_deferred() == []  # no guessed req_id, no null-req incident
    assert "cannot attribute" in buf.getvalue()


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


def test_v12b2_logits_finite_misaligned_without_indices_does_not_guess_req():
    """nrows != num_reqs and no logits_indices → warn, never req_ids[row].

    Spec-style layout [A, A, B] with NaN on the second A row used to hard-map
    row=1 → req_ids[1]=B when indices were missing.
    """
    from ._helpers import capture_logger_text

    section = {"enabled": True}
    rc = SimpleNamespace(
        detector_section=lambda name: section,
        detector_get=lambda sec, key, default=None: section.get(key, default),
    )
    input_batch = SimpleNamespace(req_ids=["A", "B"])
    runner = SimpleNamespace(input_batch=input_batch)
    det = LogitsFiniteDetector(runtime_config=rc, runner=runner)

    logits = torch.randn(3, 8)
    logits[1, :] = float("nan")
    with capture_logger_text(
        "vllm_ascend.observability.runtime_guard.detector.logits_finite",
        level=logging.WARNING,
    ) as buf:
        det.check_all(logits=logits, logits_indices=None, input_batch=input_batch)
        assert det.check_deferred() == []
    assert "cannot attribute" in buf.getvalue()


def test_v12b3_logits_finite_misaligned_with_indices_maps_correct_req():
    """Same [A, A, B] layout: indices + qsl attribute the NaN row to A."""
    section = {"enabled": True}
    rc = SimpleNamespace(
        detector_section=lambda name: section,
        detector_get=lambda sec, key, default=None: section.get(key, default),
    )
    qsl = np.array([0, 2, 3], dtype=np.int64)
    input_batch = SimpleNamespace(req_ids=["A", "B"], query_start_loc_np=qsl)
    runner = SimpleNamespace(input_batch=input_batch)
    det = LogitsFiniteDetector(runtime_config=rc, runner=runner)

    logits = torch.randn(3, 8)
    logits[1, :] = float("nan")
    idx = torch.tensor([0, 1, 2], dtype=torch.int64)
    det.check_all(logits=logits, logits_indices=idx, input_batch=input_batch)
    alerts = det.check_deferred()
    assert len(alerts) == 1
    assert alerts[0].req_id == "A"
    assert alerts[0].detail.get("logits_row") == 1


@pytest.mark.parametrize("item_sync", [False, True])
def test_logits_finite_uses_admitted_query_boundaries(item_sync):
    section = {"enabled": True, "item_sync": item_sync}
    config = SimpleNamespace(
        detector_section=lambda name: section,
        detector_get=lambda sec, key, default=None: section.get(key, default),
    )
    # The host splits two draft slots evenly. The device admitted both for A.
    batch = SimpleNamespace(
        req_ids=["A", "B"],
        query_start_loc_np=np.array([0, 2, 4]),
        query_start_loc=torch.tensor([0, 3, 4]),
    )
    runner = SimpleNamespace(input_batch=batch, adaptive_verification=object(), use_fia=False)
    detector = LogitsFiniteDetector(runtime_config=config, runner=runner)
    logits = torch.zeros(4, 2)
    logits[2, 0] = float("nan")
    detector.check_all(logits=logits, logits_indices=torch.arange(4), input_batch=batch)
    # The next wave may reuse the device buffer before the deferred check.
    batch.query_start_loc.copy_(torch.tensor([0, 1, 4]))
    assert [alert.req_id for alert in detector.check_deferred()] == ["A"]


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


# ---------------------------------------------------------------- V14 (P1-B'4)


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
    assert q.reject_reason() == "quota_exceeded"
    q.refund()
    assert q.try_consume() is True  # refund restored one unit


def test_v14_quota_auto_max_times_allows_exactly_n():
    """P1 validation: auto_max_times=3 must allow 3 successful consumes (not N-1)."""
    from vllm_ascend.observability.runtime_guard.state import DumpQuota

    q = DumpQuota(_quota_rc(max_times=3, cooldown=0.0))
    assert q.try_consume() is True
    assert q.try_consume() is True
    assert q.try_consume() is True
    assert q.total_count == 3
    assert q.try_consume() is False
    assert q.reject_reason() == "quota_exceeded"


def test_v14b_quota_cooldown_block_must_not_burn():
    from vllm_ascend.observability.runtime_guard.state import DumpQuota

    q = DumpQuota(_quota_rc(max_times=5, cooldown=3600.0))
    assert q.try_consume() is True
    assert q.try_consume() is False  # inside cooldown
    assert q.reject_reason() == "cooldown_active"
    assert q.total_count == 1  # blocked consume must not count
    q.refund()  # captured-nothing scenario
    assert q.total_count == 0
    # Refund must clear cooldown so the next arm is not stuck for 3600s.
    assert q.try_consume() is True
    assert q.total_count == 1


def test_v14d_quota_try_consume_reason_is_atomic():
    """Consume + reject cause must come from one lock window."""
    from vllm_ascend.observability.runtime_guard.state import DumpQuota

    q = DumpQuota(_quota_rc(max_times=1, cooldown=0.0))
    assert q.try_consume_reason() == (True, None)
    assert q.try_consume_reason() == (False, "quota_exceeded")

    q2 = DumpQuota(_quota_rc(max_times=5, cooldown=3600.0))
    assert q2.try_consume_reason() == (True, None)
    assert q2.try_consume_reason() == (False, "cooldown_active")
    # try_consume keeps its plain-bool contract for existing callers.
    assert q2.try_consume() is False


def test_v14c_refund_clears_cooldown_without_prior_count():
    """Defensive: refund with total_count==0 still drops a stale last_ts."""
    from vllm_ascend.observability.runtime_guard.state import DumpQuota

    q = DumpQuota(_quota_rc(max_times=5, cooldown=3600.0))
    assert q.try_consume() is True
    q._total_count = 0  # simulate torn state; cooldown stamp remains
    q.refund()
    assert q.try_consume() is True


def test_v14e_quota_cooldown_uses_monotonic(monkeypatch):
    """CooldownQuota cooldown must follow monotonic time, not wall clock."""
    from vllm_ascend.observability.runtime_guard.state import DumpQuota

    clock = {"t": 1000.0}
    monkeypatch.setattr(
        "vllm_ascend.observability.runtime_guard.state.time.monotonic",
        lambda: clock["t"],
    )
    q = DumpQuota(_quota_rc(max_times=5, cooldown=10.0))
    assert q.try_consume() is True
    clock["t"] = 1005.0  # still inside cooldown
    assert q.try_consume() is False
    assert q.reject_reason() == "cooldown_active"
    clock["t"] = 1011.0  # past cooldown
    assert q.try_consume() is True


def test_v14f_quota_cooldown_ignores_wall_clock_jump(monkeypatch):
    """A forward wall-clock jump must not shorten the cooldown (monotonic clock).

    With the old ``time.time()`` stamp, moving the clock forward by an hour
    made the cooldown look expired; ``time.monotonic`` is immune to that, in
    both directions (it can no longer be shortened *or* stretched by NTP).
    """
    from vllm_ascend.observability.runtime_guard.state import DumpQuota

    wall = {"t": 1_700_000_000.0}
    mono = {"t": 1000.0}
    monkeypatch.setattr("vllm_ascend.observability.runtime_guard.state.time.time", lambda: wall["t"])
    monkeypatch.setattr(
        "vllm_ascend.observability.runtime_guard.state.time.monotonic",
        lambda: mono["t"],
    )
    q = DumpQuota(_quota_rc(max_times=5, cooldown=10.0))
    assert q.try_consume() is True
    wall["t"] += 3600.0  # NTP / manual clock jump forward
    assert q.try_consume() is False
    assert q.reject_reason() == "cooldown_active"
    mono["t"] += 10.0  # only real elapsed time ends the cooldown
    assert q.try_consume() is True


# ---------------------------------------------------------------- V15 (P1-B'2)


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


# ------------------------------------------------- V16 (detector clear_finished)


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


# ------------------------------------------------- V17 (spec short batch)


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


@pytest.fixture
def spec_acceptance_detector(monkeypatch):
    from vllm_ascend.observability.runtime_guard.detector import spec_acceptance

    monkeypatch.setattr(spec_acceptance, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True))
    monkeypatch.setattr(spec_acceptance, "runner_tp_rank", lambda runner: 0)
    rc = SimpleNamespace(detector_section=lambda name: {"enabled": True, "window": 1})
    runner = SimpleNamespace(speculative_config=object(), input_batch=None, requests={})
    return spec_acceptance.SpecAcceptanceDetector(runtime_config=rc, runner=runner)


def test_v17f_spec_acceptance_padded_row_uses_num_draft_tokens(spec_acceptance_detector):
    det = spec_acceptance_detector
    sampled = torch.tensor([[10, 11, 12, -1, -1]])
    wave = SimpleNamespace(req_ids=["r1"], num_draft_tokens_per_req=np.array([4]))

    assert det.check_all(sampled, [3], req_ids=wave.req_ids, input_batch=wave) == []
    assert det._history["r1"][0][:2] == (2, 4)


def test_v17g_spec_acceptance_skips_without_draft_metadata(spec_acceptance_detector):
    det = spec_acceptance_detector
    sampled = torch.tensor([[10, 11, 12, -1, -1]])

    assert det.check_all(sampled, [3], req_ids=["r1"]) == []
    assert "r1" not in det._history
    det._runner.requests["r1"] = SimpleNamespace(prev_num_draft_len=3)
    assert det.check_all(sampled, [3], req_ids=["r1"]) == []
    assert det._history["r1"][0][:2] == (2, 3)


def test_v17b_spec_acceptance_v2_threads_req_ids_without_input_batch(spec_acceptance_detector):
    det = spec_acceptance_detector
    sampled = torch.tensor([[7, 8, -1], [7, 8, 9]])
    wave = SimpleNamespace(num_draft_tokens_per_req=np.array([1, 2]))

    assert det.check_all(sampled, [2, 3], input_batch=wave) == []
    assert not det._history
    det.check_all(sampled, [2, 3], req_ids=["r1", "r2"], input_batch=wave)
    assert det._history["r1"][0][:2] == (1, 1)
    assert det._history["r2"][0][:2] == (2, 2)


@pytest.mark.parametrize("host_counts", [True, False], ids=["host-copy", "device-offsets"])
def test_spec_acceptance_uses_admitted_drafts(spec_acceptance_detector, host_counts):
    from vllm_ascend.observability.runtime_guard.detector import spec_acceptance

    det = spec_acceptance_detector
    det._runner.adaptive_verification = SimpleNamespace(num_bonus_tokens=1)
    det._runner.requests["no-draft"] = SimpleNamespace(prev_num_draft_len=4)
    wave = SimpleNamespace(
        req_ids=["trimmed", "no-draft"],
        num_draft_tokens_per_req=np.array([4, 4]),
        num_draft_tokens=1,
        num_admitted_draft_tokens=SimpleNamespace(wait=lambda: np.array([1, 0])) if host_counts else None,
    )
    if not host_counts:
        wave.cu_num_logits = torch.tensor([0, 2, 3], dtype=torch.int32)
    sampled = torch.tensor([[10, 11, -1, -1, -1], [20, -1, -1, -1, -1]])

    with patch.object(spec_acceptance.logger, "warning_once") as warning:
        assert det.check_all(sampled, [2, 1], req_ids=wave.req_ids, input_batch=wave) == []
        warning.assert_not_called()
    assert det._history["trimmed"][0][:2] == (1, 1)
    assert "no-draft" not in det._history


def test_spec_acceptance_skips_zero_budget(spec_acceptance_detector):
    from vllm_ascend.observability.runtime_guard.detector import spec_acceptance

    det = spec_acceptance_detector
    wave = SimpleNamespace(req_ids=["r1"], num_draft_tokens_per_req=np.array([4]), num_draft_tokens=0)
    with patch.object(spec_acceptance.logger, "warning_once") as warning:
        assert det.check_all(torch.tensor([[42]]), [1], req_ids=wave.req_ids, input_batch=wave) == []
        warning.assert_not_called()
    assert not det._history


def test_v17c_check_after_spec_forwards_req_ids():
    """Processor/DetectorManager must pass SamplePhaseResult.req_ids_output_copy."""
    from vllm_ascend.observability.runtime_guard.detector.manager import DetectorManager

    seen: dict[str, object] = {}

    class _FakeSpec:
        def check_all(self, sampled, accepted, skip_req_ids=None, req_ids=None, input_batch=None):
            seen["req_ids"] = req_ids
            seen["skip"] = skip_req_ids
            seen["input_batch"] = input_batch
            return []

    runner = SimpleNamespace(tp_rank=0, input_batch=None)
    rc = SimpleNamespace(
        detector_section=lambda _name: {"enabled": True},
        detector_get=lambda _sec, _key, default=None: default,
    )
    mgr = DetectorManager(runtime_config=rc, runner=runner, detection_gate=lambda: True)
    mgr._spec_det = _FakeSpec()  # type: ignore[method-assign]
    mgr._gated = lambda _phase: False  # type: ignore[method-assign]
    wave = SimpleNamespace(num_draft_tokens_per_req=[2])
    mgr.check_after_spec(
        sampled_tokens=[[1]],
        accepted_token_nums=[0],
        req_ids=["cmpl-a"],
        input_batch=wave,
    )
    assert seen["req_ids"] == ["cmpl-a"]
    assert seen["input_batch"] is wave


# ---------------------------------------------------------------- payload (B'6)


def test_v18_dump_payload_carries_tp_rank_and_heads(tmp_path: Path):
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader

    cache = torch.randn(4, 8, 2, 16)  # [blocks, block_size, kv_heads, head_dim]
    runner = SimpleNamespace(
        kv_caches={"L0": cache},
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=["L0"])],
        ),
        requests={"r1": SimpleNamespace(block_ids=([0, 2],))},
        block_tables=SimpleNamespace(blocks_per_kv_block=[1]),
        compilation_config=None,
        input_batch=None,
        execute_model_state=None,
        req_states=None,
        tp_rank=3,
        dp_rank=0,
        dcp_rank=0,
        dcp_size=1,
    )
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
        requests={"r1": SimpleNamespace(block_ids=([0],))},
        block_tables=SimpleNamespace(blocks_per_kv_block=[1]),
        compilation_config=None,
        input_batch=None,
        execute_model_state=None,
        req_states=None,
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
    # Fallback list name is layer_{start}; it must still be registered in
    # kv_cache_groups so dump does not silent-fallback to group 0.
    runner = SimpleNamespace(
        kv_caches=[cache],
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=["layer_14"])],
        ),
        requests={"r1": SimpleNamespace(block_ids=([0],))},
        block_tables=SimpleNamespace(blocks_per_kv_block=[1]),
        compilation_config=None,
        input_batch=None,
        execute_model_state=None,
        req_states=None,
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


def test_v18d2_missing_kv_cache_groups_skips_dump(tmp_path: Path):
    """No layer→group map: refuse silent group-0 dump (alex #1)."""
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
    assert snaps == []


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize(
    "job_fields",
    [
        {"incident_type": "token_repeat", "manager_block_ids_by_group": [[0]]},
        {"incident_type": "manual_trigger"},
        {"incident_type": "manual_trigger", "manager_block_ids_by_group": [[]]},
    ],
)
def test_v18b_kv_drain_dumps_on_tp_ranks(tmp_path: Path, tp_rank: int, job_fields):
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader
    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor
    from vllm_ascend.observability.runtime_guard.rank_gate import dump_rank_tag

    cache = torch.randn(2, 4, 1, 8)
    runner = SimpleNamespace(
        kv_caches={"L0": cache},
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=["L0"])],
        ),
        requests={"r1": SimpleNamespace(block_ids=([0],))},
        block_tables=SimpleNamespace(blocks_per_kv_block=[1]),
        compilation_config=None,
        input_batch=None,
        execute_model_state=None,
        req_states=None,
        tp_rank=tp_rank,
        dp_rank=0,
        dcp_rank=0,
        dcp_size=1,
    )
    proc = SimpleNamespace(
        runner=runner,
        runtime_config=SimpleNamespace(
            dump_root=lambda: str(tmp_path / "kv_cache"),
            report_save_sensitive_info=lambda: False,
            report_decode_token_ids=lambda: True,
            report_max_prompt_token_ids=lambda: 100000,
            report_max_output_token_ids=lambda: 100000,
        ),
        action_executor=SimpleNamespace(
            _kv_reader=KvCacheReader(runner),
            submit_heavy=None,
        ),
        quota=MagicMock(),
        wave_tracker=SimpleNamespace(current_wave=lambda: 2),
    )
    jobs = [
        {
            "req_id": "r1",
            "dump_block_table_wave": 1,
            **job_fields,
        }
    ]
    RuntimeGuardProcessor._run_kv_dumps(proc, jobs)
    shard = tmp_path / "kv_cache" / job_fields["incident_type"] / "r1" / "wave_unknown" / dump_rank_tag(runner)
    assert shard.is_dir()
    payload = torch.load(next(shard.glob("*.pt")), weights_only=True)
    assert payload["dump_block_table_wave"] == (2 if job_fields["incident_type"] == "manual_trigger" else 1)
    assert payload["dump_copy_wave"] == 2


def _drainable_runner(*, layers: tuple[str, ...] = ("L0",), requests: dict | None = None) -> SimpleNamespace:
    """Runner stand-in whose CPU ``kv_caches`` ``KvCacheReader`` can really snapshot."""
    cache = torch.randn(2, 4, 1, 8)
    return SimpleNamespace(
        kv_caches={layer: cache for layer in layers},
        kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=list(layers))]),
        requests=requests if requests is not None else {"r1": SimpleNamespace(block_ids=([0],))},
        block_tables=SimpleNamespace(blocks_per_kv_block=[1]),
        compilation_config=None,
        input_batch=None,
        execute_model_state=None,
        req_states=None,
        tp_rank=0,
        dp_rank=0,
        dcp_rank=0,
        dcp_size=1,
    )


def _drain_rc(**extra) -> SimpleNamespace:
    """RuntimeConfig stand-in with the report settings ``_run_kv_dumps`` reads."""
    base = dict(
        report_save_sensitive_info=lambda: False,
        report_decode_token_ids=lambda: True,
        report_max_prompt_token_ids=lambda: 100000,
        report_max_output_token_ids=lambda: 100000,
    )
    base.update(extra)
    return SimpleNamespace(**base)


def _drain_proc(
    runner: SimpleNamespace, runtime_config: SimpleNamespace, *, submit_heavy: object = None
) -> SimpleNamespace:
    """Processor stand-in for a real drain (``RuntimeGuardProcessor._run_kv_dumps``)."""
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader

    return SimpleNamespace(
        runner=runner,
        runtime_config=runtime_config,
        action_executor=SimpleNamespace(_kv_reader=KvCacheReader(runner), submit_heavy=submit_heavy),
        quota=MagicMock(),
        wave_tracker=SimpleNamespace(current_wave=lambda: 2),
        _settled_dump_arms=set(),
        _settled_dump_arm_order=[],
    )


def test_v23e_drain_uses_arm_time_dump_root(tmp_path: Path):
    """Drain (shards *and* skip markers) lands under the job's arm-time ``dump_root``.

    ``dump.dump_dir`` may be hot-reloaded between arm and drain; the drain must
    keep the root frozen on the job so one arm stays under a single tree, and
    the live config must not receive anything.
    """
    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor
    from vllm_ascend.observability.runtime_guard.rank_gate import dump_rank_tag

    arm_root = tmp_path / "arm_dumps"
    live_root = tmp_path / "live_dumps"
    runner = _drainable_runner()
    # Path, like production (``RuntimeConfig.dump_root() -> Path``).
    proc = _drain_proc(runner, _drain_rc(dump_root=lambda: live_root))
    rank_tag = dump_rank_tag(runner)
    jobs = [
        {
            "req_id": "r1",
            "incident_type": "token_repeat",
            "manager_block_ids_by_group": [[0]],
            "dump_block_table_wave": 1,
            # str, like production (frozen by ``_queue_kv_dumps``).
            "dump_root": str(arm_root),
            "wave": 5,
        },
        {
            # Same arm, no blocks -> drain-time skip marker; must stay in the same tree.
            "req_id": "r2",
            "incident_type": "token_repeat",
            "manager_block_ids_by_group": [[]],
            "dump_root": str(arm_root),
            "wave": 5,
        },
    ]
    RuntimeGuardProcessor._run_kv_dumps(proc, jobs)
    shard_dir = arm_root / "token_repeat" / "r1" / "wave_5" / rank_tag
    assert shard_dir.is_dir()
    assert list(shard_dir.glob("*.pt"))
    marker = arm_root / "token_repeat" / "r2" / "wave_5" / rank_tag / "dump_skipped.json"
    assert marker.is_file()
    assert json.loads(marker.read_text(encoding="utf-8"))["reason"] == "empty_block_ids"
    assert not live_root.exists() or not any(live_root.rglob("*.pt"))
    assert not live_root.exists() or not any(live_root.rglob("dump_skipped.json"))


def test_v23f_arm_chain_reads_dump_root_once(tmp_path: Path):
    """One arm chain, one ``dump_root()`` read: job, ``request_info.json``, shards, skip marker and report agree.

    ``dump.dump_dir`` is hot-reloadable; ``dump_kv`` prepares before ``report``,
    and the commits and the drain run later on other threads. Reading the live
    config again on that chain returned the reloaded root, so the job and the
    shards went to the old tree while ``request_info.json`` or the report's
    ``dump_dir`` named the new one.
    """
    from vllm_ascend.observability.runtime_guard.action.actions import ActionExecutor
    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor
    from vllm_ascend.observability.runtime_guard.rank_gate import dump_rank_tag
    from vllm_ascend.observability.runtime_guard.report import ReportWriter
    from vllm_ascend.observability.runtime_guard.state import Incident, RequestGuardStore

    arm_root, reloaded_root = tmp_path / "arm_root", tmp_path / "reloaded_root"
    reads: list[Path] = []

    def _dump_root() -> Path:
        # The arm-time root; any later read would already see the reloaded one.
        reads.append(arm_root if not reads else reloaded_root)
        return reads[-1]

    jobs: list[dict] = []
    runner = _drainable_runner(
        layers=("L0", "L1"),
        requests={"r1": SimpleNamespace(block_ids=([0],)), "r2": SimpleNamespace(block_ids=([],))},
    )
    runner.runtime_guard = SimpleNamespace(queue_kv_dump=lambda job: jobs.append(job) or True)
    rc = _drain_rc(
        dump_root=_dump_root,
        actions_default_on_trigger=lambda: ["dump_kv", "report"],
        # ``all_requests``: one arm covers a request with blocks (-> shards)
        # and one without (-> drain-time skip marker).
        detector_section=lambda _type: {"on_trigger": ["dump_kv", "report"], "dump_kv": {"scope": "all_requests"}},
        action_queue_max_size=lambda: 8,
    )
    commits: list = []
    executor = ActionExecutor(
        runner,
        runtime_config=rc,
        report_writer=ReportWriter(tmp_path / "reports"),
        quota=SimpleNamespace(
            snapshot=lambda: (1, 5),
            try_consume_reason=lambda consume_quota: (True, None),
            refund=lambda consume_quota: None,
        ),
        # Commits stay queued until the test runs them, as the worker thread does later.
        action_queue=SimpleNamespace(submit=lambda job, **_kwargs: commits.append(job) or True),
    )
    executor.is_action_leader = lambda: True
    RequestGuardStore.reset_for_tests()
    try:
        executor.handle(
            Incident(incident_type="token_repeat", req_id="r1", block_ids=[0], wave=5, consume_quota=True),
            detail={"block_ids": [0]},
        )
        assert reads == [arm_root]
        assert [job["dump_root"] for job in jobs] == [str(arm_root), str(arm_root)]
        for commit in commits:
            commit()
        RuntimeGuardProcessor._run_kv_dumps(_drain_proc(runner, rc), jobs)
    finally:
        RequestGuardStore.reset_for_tests()

    # Neither the commits nor the drain read the live config again.
    assert reads == [arm_root]
    (report,) = (tmp_path / "reports").rglob("report_*.json")
    record = json.loads(report.read_text(encoding="utf-8"))
    assert record["dump_dir"] == str(arm_root / "token_repeat" / "r1")
    wave_dir = arm_root / "token_repeat" / "r1" / "wave_5"
    assert (wave_dir / "request_info.json").is_file()
    assert sorted(path.name for path in (wave_dir / dump_rank_tag(runner)).glob("*.pt")) == [
        "r1_L0_req.pt",
        "r1_L1_req.pt",
    ]
    marker = arm_root / "token_repeat" / "r2" / "wave_5" / dump_rank_tag(runner) / "dump_skipped.json"
    assert marker.is_file()
    assert json.loads(marker.read_text(encoding="utf-8"))["reason"] == "empty_block_ids"
    assert not reloaded_root.exists()


def test_v23g_queue_full_split_flush_keeps_every_failed_shard_in_one_marker(tmp_path: Path, monkeypatch):
    """A queue-full drain splits one dump into several flushes; the marker covers them all.

    ``_enqueue`` retries a rejected whole-batch submit as single-shard chunks,
    so one dump reaches ``write_snapshots`` once per chunk. The marker used to
    be rewritten per flush, which left only the last chunk's result on disk.
    """
    from vllm_ascend.observability.runtime_guard import processor_dump
    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor
    from vllm_ascend.observability.runtime_guard.rank_gate import dump_rank_tag

    monkeypatch.setattr(processor_dump, "_DUMP_SAVE_CHUNK_SHARDS", 1)
    refused: set[str] = set()
    fail_saves_after_partial_write(monkeypatch, refused)
    submits: list = []

    def _whole_batch_rejected(job) -> bool:
        submits.append(job)
        return len(submits) > 1  # no room for the batch, room for every single-shard chunk

    runner = _drainable_runner(layers=("L0", "L1"))
    proc = _drain_proc(runner, _drain_rc(dump_root=lambda: tmp_path / "live"), submit_heavy=_whole_batch_rejected)
    # The first chunk leaves its partial file behind, the second one is cleaned up.
    refused.add("L0")
    RuntimeGuardProcessor._run_kv_dumps(
        proc,
        [{"req_id": "r1", "incident_type": "token_repeat", "manager_block_ids_by_group": [[0]], "wave": 5}],
    )
    assert len(submits) == 3  # the whole batch, then one flush per shard
    for flush in submits[1:]:
        flush()

    shard_dir = tmp_path / "live" / "token_repeat" / "r1" / "wave_5" / dump_rank_tag(runner)
    assert sorted(path.name for path in shard_dir.iterdir()) == ["dump_skipped.json", "r1_L0_req.pt.part"]
    detail = json.loads((shard_dir / "dump_skipped.json").read_text(encoding="utf-8"))["detail"]
    assert detail["failed_shards"] == 2
    assert detail["partial_removed"] is False
    assert detail["partial_paths"] == [str(shard_dir / "r1_L0_req.pt.part")]


def test_v18e_local_stash_drops_when_dump_inactive():
    """dump_enabled=False: local stash drops pending jobs (no TP collective)."""
    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor

    proc = _bare_processor()
    proc.runner = SimpleNamespace()
    proc.runtime_config = SimpleNamespace(dump_enabled=lambda: False)
    proc._kv_dump_jobs = [{"req_id": "stray", "consume_quota": False}]
    proc._deferred_kv_dump_jobs = []
    proc.quota = MagicMock()
    with patch(
        "vllm_ascend.observability.runtime_guard.processor_dump.should_dump_kv_on_rank",
        return_value=True,
    ):
        RuntimeGuardProcessor._stash_local_dump_jobs_to_deferred(proc)
    assert proc._kv_dump_jobs == []
    assert proc._deferred_kv_dump_jobs == []


def test_v18e2_local_stash_moves_jobs_when_dump_on():
    """dump_enabled=True: local stash moves jobs into deferred with no collective."""
    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor

    job = {"req_id": "r1", "consume_quota": False}
    proc = SimpleNamespace(
        runner=SimpleNamespace(),
        runtime_config=SimpleNamespace(dump_enabled=lambda: True),
        _kv_dump_jobs=[job],
        _deferred_kv_dump_jobs=[],
    )
    with (
        patch(
            "vllm_ascend.observability.runtime_guard.processor_dump.should_dump_kv_on_rank",
            return_value=True,
        ),
        patch("torch.distributed.all_reduce") as ar,
    ):
        RuntimeGuardProcessor._stash_local_dump_jobs_to_deferred(proc)
    ar.assert_not_called()
    assert proc._kv_dump_jobs == []
    assert proc._deferred_kv_dump_jobs == [job]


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


def test_v18e_wave_head_uses_merged_bus_when_hot_reload_off():
    """last-PP TP>1 uses merged due bus even with hot-reload off (config_due stays false)."""
    from vllm_ascend.observability.runtime_guard.processor_bus import RuntimeGuardBusMixin

    cfg = MagicMock()
    cfg.hot_reload_enabled = False
    group = MagicMock()
    group.world_size = 2
    proc = SimpleNamespace(
        runtime_config=cfg,
        _wave_head_merged_bus=MagicMock(return_value=False),
        _stash_local_dump_jobs_to_deferred=MagicMock(),
        _apply_config_cascade=MagicMock(),
        needs_sample_phase_hooks=lambda: False,
    )
    with patch(
        "vllm_ascend.observability.runtime_guard.processor_bus._runtime_config_sync_group_or_none",
        return_value=group,
    ):
        assert RuntimeGuardBusMixin._wave_head_task_bus(proc) is False
    proc._wave_head_merged_bus.assert_called_once_with(group)
    proc._stash_local_dump_jobs_to_deferred.assert_not_called()
    cfg.sync_runtime_config.assert_not_called()


def test_v18f_merged_bus_idle_one_bcast_zero_obj():
    """Wave-head submit + drain: neither lane due → one due broadcast, no broadcast_object."""
    import time

    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor

    from ._helpers import attach_bus_worker

    cfg = MagicMock()
    cfg.hot_reload_enabled = True
    cfg.config_due_local.return_value = False
    group = MagicMock()
    group.world_size = 2
    group.cpu_group = object()
    group.is_first_rank = True
    group.rank_in_group = 0
    group.broadcast_object = MagicMock()
    proc = SimpleNamespace(
        runner=SimpleNamespace(),
        runtime_config=cfg,
        _kv_dump_jobs=[],
        _deferred_kv_dump_jobs=[],
        _apply_config_cascade=MagicMock(),
        needs_sample_phase_hooks=lambda: False,
        _refund_dropped_dump_arms=MagicMock(),
        _drop_pending_dump_jobs=MagicMock(),
    )
    worker = attach_bus_worker(proc, name="ut-v18f")
    try:
        with (
            patch(
                "vllm_ascend.observability.runtime_guard.processor_bus.should_dump_kv_on_rank",
                return_value=True,
            ),
            patch("torch.distributed.all_reduce") as ar,
            patch("torch.distributed.broadcast") as bc,
            patch("torch.distributed.get_process_group_ranks", return_value=[7, 8]),
        ):
            assert RuntimeGuardProcessor._wave_head_merged_bus(proc, group) is False
            deadline = time.time() + 2.0
            while time.time() < deadline and not worker.poll_ready():
                time.sleep(0.01)
            assert RuntimeGuardProcessor._drain_merged_bus(proc) is False
        bc.assert_called_once()
        ar.assert_not_called()
        group.broadcast_object.assert_not_called()
        assert proc._deferred_kv_dump_jobs == []
    finally:
        worker.stop()


def test_v18g_merged_bus_both_lanes_two_bcasts():
    """When both due: one due bcast + config bcast + dump bcast (dump stashed on drain)."""
    import time

    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor

    from ._helpers import attach_bus_worker

    jobs = [{"req_id": "r1", "incident_type": "token_repeat"}]
    cfg = MagicMock()
    cfg.hot_reload_enabled = True
    cfg.config_due_local.return_value = True
    cfg.build_config_sync_payload.return_value = (
        {"version": 1.0, "data": {"x": 1}},
        True,
    )
    cfg.apply_config_sync_payload.return_value = True
    group = MagicMock()
    group.world_size = 2
    group.cpu_group = object()
    group.is_first_rank = True
    group.rank_in_group = 0
    group.broadcast_object = MagicMock(side_effect=lambda obj, src=0: obj)
    proc = SimpleNamespace(
        runner=SimpleNamespace(),
        runtime_config=cfg,
        _kv_dump_jobs=list(jobs),
        _deferred_kv_dump_jobs=[],
        _apply_config_cascade=MagicMock(),
        needs_sample_phase_hooks=lambda: False,
        _refund_dropped_dump_arms=MagicMock(),
        _drop_pending_dump_jobs=MagicMock(),
    )
    worker = attach_bus_worker(proc, name="ut-v18g")
    try:
        with (
            patch(
                "vllm_ascend.observability.runtime_guard.processor_bus.should_dump_kv_on_rank",
                return_value=True,
            ),
            patch("torch.distributed.all_reduce"),
            patch("torch.distributed.broadcast"),
            patch("torch.distributed.get_process_group_ranks", return_value=[7, 8]),
        ):
            assert RuntimeGuardProcessor._wave_head_merged_bus(proc, group) is False
            deadline = time.time() + 2.0
            while time.time() < deadline and not worker.poll_ready():
                time.sleep(0.01)
            assert RuntimeGuardProcessor._drain_merged_bus(proc) is True
        assert group.broadcast_object.call_count == 2
        assert proc._deferred_kv_dump_jobs == jobs
        proc._apply_config_cascade.assert_called_once()
    finally:
        worker.stop()


# ------------------------------------------------- manual_dump drain (#5 / V19)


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
        wave_tracker=None,
        dump_root=None,
    )


def _quota_stub(ok: bool = True):
    q = MagicMock()
    q.try_consume.return_value = ok
    q.try_consume_reason.return_value = (ok, None if ok else "quota_exceeded")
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


def test_v19a2_manual_trigger_handle_consumes_one_count():
    from vllm_ascend.observability.runtime_guard.state import (
        MANUAL_TRIGGER_REQ_ID,
        MANUAL_TRIGGER_TYPE,
        TriggerEvent,
    )

    p = _bare_processor()
    rc = _ConsumeRecorder(remaining=2)
    p.runtime_config = rc
    p._kv_dump_jobs = []

    def _handle_and_queue(*_a, **_k):
        p.queue_kv_dump(
            {
                "req_id": "r1",
                "incident_type": MANUAL_TRIGGER_TYPE,
                "consume_quota": False,
                "arm_id": "t",
                "wave": 3,
            }
        )

    p.action_executor = MagicMock()
    p.action_executor.handle.side_effect = _handle_and_queue
    p._get_report_tokenizer = MagicMock(return_value=None)
    p._batch_request_io_rows = MagicMock(return_value=[("r1", 0)])
    p.wave_tracker = MagicMock()
    p.wave_tracker.current_wave.return_value = 3
    with (
        patch(
            "vllm_ascend.observability.runtime_guard.processor_report.is_action_leader_rank",
            return_value=True,
        ),
        patch("vllm_ascend.observability.runtime_guard.processor_report.RequestIoSnapshotManager") as io_cls,
        patch(
            "vllm_ascend.observability.runtime_guard.processor_report.block_ids_for_request",
            return_value=[0],
        ),
    ):
        io = MagicMock()
        snap = MagicMock()
        snap.as_detail_fields.return_value = {}
        io.snapshot.return_value = snap
        io_cls.get.return_value = io
        p._handle_manual_trigger(TriggerEvent(trigger_type=MANUAL_TRIGGER_TYPE, req_id=MANUAL_TRIGGER_REQ_ID))
    assert p.action_executor.handle.called
    assert rc.consume_calls == 1
    assert rc.remaining == 1


def test_v19a3_manual_trigger_consumes_even_when_dump_not_armed():
    """Arm failure still burns manual_dump; DumpKvAction writes dump_skipped."""
    from vllm_ascend.observability.runtime_guard.state import (
        MANUAL_TRIGGER_REQ_ID,
        MANUAL_TRIGGER_TYPE,
        TriggerEvent,
    )

    p = _bare_processor()
    rc = _ConsumeRecorder(remaining=2)
    p.runtime_config = rc
    p._kv_dump_jobs = []
    p.action_executor = MagicMock()  # handle does not queue
    p._get_report_tokenizer = MagicMock(return_value=None)
    p._batch_request_io_rows = MagicMock(return_value=[("r1", 0)])
    p.wave_tracker = MagicMock()
    p.wave_tracker.current_wave.return_value = 1
    with (
        patch(
            "vllm_ascend.observability.runtime_guard.processor_report.is_action_leader_rank",
            return_value=True,
        ),
        patch("vllm_ascend.observability.runtime_guard.processor_report.RequestIoSnapshotManager") as io_cls,
        patch(
            "vllm_ascend.observability.runtime_guard.processor_report.block_ids_for_request",
            return_value=[],
        ),
    ):
        io = MagicMock()
        snap = MagicMock()
        snap.as_detail_fields.return_value = {}
        io.snapshot.return_value = snap
        io_cls.get.return_value = io
        p._handle_manual_trigger(TriggerEvent(trigger_type=MANUAL_TRIGGER_TYPE, req_id=MANUAL_TRIGGER_REQ_ID))
    assert p.action_executor.handle.called
    assert rc.consume_calls == 1
    assert rc.remaining == 1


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
    quota.try_consume_reason.assert_called_once_with(consume_quota=False)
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
    assert job["manager_block_ids_by_group"] == [[0]]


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
    quota.try_consume_reason.assert_called_once_with(consume_quota=True)
    quota.refund.assert_called_once_with(consume_quota=True)


@pytest.mark.parametrize("marker_writable", [True, False])
def test_v19f_multi_job_arm_refunds_when_no_kv_snapshots(tmp_path: Path, monkeypatch, marker_writable):
    """Same arm_id + empty block_ids: skip marker may exist, but quota is refunded.

    Empty outcomes (no .pt) must not burn ``auto_max_times``.
    """
    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    try:
        RequestGuardStore.get().mark_finished(["r1", "r2"], wave=0)
        quota = MagicMock()
        runner = SimpleNamespace(tp_rank=0, dp_rank=0, dcp_rank=0, dcp_size=1)
        proc = SimpleNamespace(
            runner=runner,
            runtime_config=SimpleNamespace(
                dump_root=lambda: str(tmp_path),
                report_save_sensitive_info=lambda: False,
                report_decode_token_ids=lambda: True,
                report_max_prompt_token_ids=lambda: 100000,
                report_max_output_token_ids=lambda: 100000,
            ),
            action_executor=SimpleNamespace(_kv_reader=MagicMock(), submit_heavy=None),
            quota=quota,
        )
        arm = "arm-shared"
        jobs = [
            {
                "req_id": "r1",
                "incident_type": "token_repeat",
                "consume_quota": True,
                "arm_id": arm,
            },
            {
                "req_id": "r2",
                "incident_type": "token_repeat",
                "consume_quota": True,
                "arm_id": arm,
            },
        ]
        if not marker_writable:
            monkeypatch.setattr(Path, "write_text", MagicMock(side_effect=OSError("disk full")))
        RuntimeGuardProcessor._run_kv_dumps(proc, jobs)
        quota.refund.assert_called_once_with(consume_quota=True)
        assert (tmp_path / "token_repeat" / "r1").is_dir()
        assert (tmp_path / "token_repeat" / "r2").is_dir()
        assert len(list(tmp_path.rglob("dump_skipped.json"))) == (2 if marker_writable else 0)
    finally:
        RequestGuardStore.reset_for_tests()


def test_v19g_split_drain_arm_refunds_only_once(tmp_path: Path):
    """Same arm_id split across two drains must refund exactly one unit.

    ``_run_kv_dumps`` bookkeeping is per-call; without cross-drain settlement
    a split batch (deferred / manual paths) would refund one consumed unit
    twice and inflate ``auto_max_times``.
    """
    from collections import deque

    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    try:
        RequestGuardStore.get().mark_finished(["r1", "r2"], wave=0)
        quota = MagicMock()
        runner = SimpleNamespace(tp_rank=0, dp_rank=0, dcp_rank=0, dcp_size=1)
        proc = SimpleNamespace(
            runner=runner,
            runtime_config=SimpleNamespace(
                dump_root=lambda: str(tmp_path),
                report_save_sensitive_info=lambda: False,
                report_decode_token_ids=lambda: True,
                report_max_prompt_token_ids=lambda: 100000,
                report_max_output_token_ids=lambda: 100000,
            ),
            action_executor=SimpleNamespace(_kv_reader=MagicMock(), submit_heavy=None),
            quota=quota,
            _settled_dump_arms=set(),
            _settled_dump_arms_order=deque(),
        )
        arm = "arm-split"
        jobs1 = [
            {"req_id": "r1", "incident_type": "token_repeat", "consume_quota": True, "arm_id": arm},
        ]
        RuntimeGuardProcessor._run_kv_dumps(proc, jobs1)
        quota.refund.assert_called_once_with(consume_quota=True)
        assert arm in proc._settled_dump_arms

        # Split second batch for the same arm: still no .pt, but the unit was
        # already refunded — a second refund would inflate auto_max_times.
        jobs2 = [
            {"req_id": "r2", "incident_type": "token_repeat", "consume_quota": True, "arm_id": arm},
        ]
        RuntimeGuardProcessor._run_kv_dumps(proc, jobs2)
        quota.refund.assert_called_once_with(consume_quota=True)  # still exactly once
    finally:
        RequestGuardStore.reset_for_tests()


def test_v19f2_multi_job_arm_refunds_once_when_no_dump_tree(tmp_path: Path):
    """Same arm_id: if skip markers cannot be written, refund once (not N)."""
    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    try:
        RequestGuardStore.get().mark_finished(["r1", "r2"], wave=0)
        quota = MagicMock()
        runner = SimpleNamespace(tp_rank=0, dp_rank=0, dcp_rank=0, dcp_size=1)
        proc = SimpleNamespace(
            runner=runner,
            runtime_config=SimpleNamespace(
                dump_root=lambda: str(tmp_path),
                report_save_sensitive_info=lambda: False,
                report_decode_token_ids=lambda: True,
                report_max_prompt_token_ids=lambda: 100000,
                report_max_output_token_ids=lambda: 100000,
            ),
            action_executor=SimpleNamespace(_kv_reader=MagicMock(), submit_heavy=None),
            quota=quota,
        )
        arm = "arm-shared"
        jobs = [
            {
                "req_id": "r1",
                "incident_type": "token_repeat",
                "consume_quota": True,
                "arm_id": arm,
            },
            {
                "req_id": "r2",
                "incident_type": "token_repeat",
                "consume_quota": True,
                "arm_id": arm,
            },
        ]
        with patch(
            "vllm_ascend.observability.runtime_guard.processor_dump.write_kv_dump_skipped",
            return_value=None,
        ):
            RuntimeGuardProcessor._run_kv_dumps(proc, jobs)
        quota.refund.assert_called_once_with(consume_quota=True)
    finally:
        RequestGuardStore.reset_for_tests()


# ------------------------------------------- default-path merge (V21)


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


# ------------------------------------------- configurable dump root (V23)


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


def test_v23b_report_writer_dump_dir_is_the_root_passed_by_the_caller(tmp_path: Path):
    """``dump_dir`` is the ``dump_root`` the caller passes, never a live config read.

    The writer runs on the action worker after the dump was armed. Resolving
    ``dump.dump_dir`` there followed a hot-reload that landed in between and
    pointed ``dump_dir`` at a tree that never received the dump.
    """
    from vllm_ascend.observability.runtime_guard.report import ReportWriter

    root = tmp_path / "kv_root"
    w = ReportWriter(tmp_path / "reports")
    path = w.write(incident_type="token_repeat", req_id="r-1", detail={"x": 1}, dump_root=root)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["dump_dir"] == str(root / "token_repeat" / "r-1")
    # Without a root (a caller outside an arm chain): the derived default,
    # the same one ``RuntimeConfig.dump_root()`` falls back to.
    path2 = w.write(incident_type="token_repeat", req_id="r-2", detail={"x": 1}, dump_arm_wave=12)
    rec2 = json.loads(path2.read_text(encoding="utf-8"))
    assert rec2["dump_dir"] == str(tmp_path / "reports" / "kv_cache" / "token_repeat" / "r-2")
    assert rec2["dump_arm_wave"] == 12


def test_v23c_manual_trigger_report_dump_dir_uses_real_req_ids(tmp_path: Path):
    """Per-req manual reports: top-level req_id/dump_dir align (W3-2 / K-13)."""
    from vllm_ascend.observability.runtime_guard.report import ReportWriter
    from vllm_ascend.observability.runtime_guard.state import (
        MANUAL_TRIGGER_REQ_ID,
        MANUAL_TRIGGER_TYPE,
    )

    root = tmp_path / "kv"
    w = ReportWriter(tmp_path / "reports")
    # One write per real req (as ``_handle_manual_trigger`` does now).
    path_a = w.write(
        incident_type=MANUAL_TRIGGER_TYPE,
        req_id="cmpl-a",
        dump_arm_wave=1,
        dump_attempted=True,
        dump_root=root,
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
        dump_root=root,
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


def test_v23d_manual_handle_writes_one_report_per_req(tmp_path: Path):
    """``_handle_manual_trigger`` one ActionExecutor.handle(report) per batch row."""
    from vllm_ascend.observability.runtime_guard.state import (
        MANUAL_TRIGGER_REQ_ID,
        MANUAL_TRIGGER_TYPE,
        TriggerEvent,
    )

    p = _bare_processor()
    rc = _ConsumeRecorder(remaining=1)
    p.runtime_config = rc
    p.action_executor = MagicMock()
    p._get_report_tokenizer = MagicMock(return_value=None)
    p._batch_request_io_rows = MagicMock(return_value=[("cmpl-a", 0), ("cmpl-b", 1)])
    p.wave_tracker = MagicMock()
    p.wave_tracker.current_wave.return_value = 5
    with (
        patch(
            "vllm_ascend.observability.runtime_guard.processor_report.is_action_leader_rank",
            return_value=True,
        ),
        patch("vllm_ascend.observability.runtime_guard.processor_report.RequestIoSnapshotManager") as io_cls,
        patch(
            "vllm_ascend.observability.runtime_guard.processor_report.block_ids_for_request",
            side_effect=lambda _r, rid, *_a, **_k: [10] if rid == "cmpl-a" else [20],
        ),
    ):
        io = MagicMock()
        snap = MagicMock()
        snap.as_detail_fields.return_value = {"prompt_token_count": 1}
        io.snapshot.return_value = snap
        io_cls.get.return_value = io
        p._handle_manual_trigger(
            TriggerEvent(trigger_type=MANUAL_TRIGGER_TYPE, req_id=MANUAL_TRIGGER_REQ_ID),
            inject_dump_kv=False,
            consume=False,
        )
    assert p.action_executor.handle.call_count == 2
    req_ids = [c.args[0].req_id for c in p.action_executor.handle.call_args_list]
    assert req_ids == ["cmpl-a", "cmpl-b"]
    for c in p.action_executor.handle.call_args_list:
        assert c.kwargs.get("action_override") == ["report"]
        assert c.kwargs.get("inject_manual_dump_kv") is False
        assert c.kwargs.get("write_report") is True


# ------------------------------------------- rank gate TP0-only (V25)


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


def test_v25c_dump_rank_tag_reads_pcp_manager_rank(monkeypatch):
    """PCP rank lives on pcp_manager; runner.pcp_rank is usually unset."""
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
    runner = SimpleNamespace(
        dp_rank=0,
        dcp_rank=1,
        dcp_size=2,
        pcp_manager=SimpleNamespace(pcp_rank=3),
    )
    assert rank_gate.runner_pcp_rank(runner) == 3
    assert rank_gate.runner_dcp_rank(runner) == 1
    assert rank_gate.dump_rank_tag(runner) == "dp0_tp0_pp0_pcp3_dcp1"

    monkeypatch.setattr(rank_gate, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=2))
    runner0 = SimpleNamespace(use_async_scheduling=True, tp_rank=0, tp_size=2)
    assert rank_gate.anomaly_check_rank_skip_reason(runner0) is None

    monkeypatch.setattr(rank_gate, "get_pp_group", lambda: SimpleNamespace(is_last_rank=False))
    assert rank_gate.anomaly_check_rank_skip_reason(runner0) == "not last PP rank"


def test_v25d_pcp_manager_without_rank_warns_once(monkeypatch):
    """Manager present but no pcp_rank must not silently collide without a log."""
    import vllm_ascend.observability.runtime_guard.rank_gate as rank_gate

    calls: list[tuple] = []
    monkeypatch.setattr(rank_gate.logger, "warning_once", lambda *a, **_k: calls.append(a))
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

    # Legitimate PCP rank 0 on the manager — no warning.
    assert rank_gate.runner_pcp_rank(SimpleNamespace(pcp_manager=SimpleNamespace(pcp_rank=0))) == 0
    assert calls == []

    # Manager bound but attribute missing → soft-fail 0 + warning_once.
    assert rank_gate.runner_pcp_rank(SimpleNamespace(pcp_manager=SimpleNamespace())) == 0
    assert calls and "pcp_manager present but pcp_rank unresolved" in calls[0][0]

    # PCP off (no manager) → 0 without warning.
    calls.clear()
    assert rank_gate.runner_pcp_rank(SimpleNamespace()) == 0
    assert calls == []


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


# ------------------------------------------------- V26 after-sample CPU queue


def test_v26a_after_sample_cpu_does_not_block_return():
    from vllm_ascend.observability.runtime_guard.detector.manager import AfterSampleCpuSnapshot
    from vllm_ascend.observability.runtime_guard.state import Incident, RequestGuardStore

    RequestGuardStore.reset_for_tests()
    p = _bare_processor()
    snap = AfterSampleCpuSnapshot(
        req_ids=["r1"],
        output_ends={"r1": 1},
        skip_req_ids=None,
    )
    logits = Incident(incident_type="logits_finite", req_id="r1")
    p.detectors.after_sample_hot_path.return_value = ([logits], snap)
    started = threading.Event()
    release = threading.Event()

    def _cpu(_snap):
        started.set()
        release.wait(timeout=2.0)
        return []

    p.detectors.run_after_sample_cpu.side_effect = _cpu
    q = ActionQueue(maxsize=8, name="ut-cpu-detect")
    p.action_executor = SimpleNamespace(action_queue=q)
    q.start()
    try:
        p.check_after_sample(sampled_token_ids=[[1]], req_ids=["r1"])
        handled = p._handle_alert.call_args[0][0]
        assert handled.incident_type == "logits_finite"
        assert started.wait(timeout=1.0)
        assert not release.is_set()
    finally:
        release.set()
        q.stop()
        RequestGuardStore.reset_for_tests()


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


# ------------------------------------------- V27 safety audit fixes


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
    quota.try_consume_reason.assert_called_once_with(consume_quota=True)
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


# ------------------------------------------- V28 dump-drop quota refunds
# Quota is consumed at arm time (DumpKvAction.prepare); any drop path that
# discards pending jobs without a D2H must give the unit back (once per arm).


def _stash_drop_processor(*, dump_enabled: bool, tp_rank: int, jobs: list) -> RuntimeGuardProcessor:
    p = _bare_processor()
    p.runner = SimpleNamespace()
    p.runtime_config = MagicMock()
    p.runtime_config.dump_enabled.return_value = dump_enabled
    p._kv_dump_jobs = jobs
    p._deferred_kv_dump_jobs = []
    p.quota = MagicMock()
    p._tp_rank = tp_rank
    return p


def test_v28a_dump_disabled_drop_refunds_once_per_arm(monkeypatch):
    from vllm_ascend.observability.runtime_guard import processor_dump

    monkeypatch.setattr(processor_dump, "should_dump_kv_on_rank", lambda: True)
    monkeypatch.setattr(processor_dump, "runner_tp_rank", lambda _r: 0)

    p = _stash_drop_processor(
        dump_enabled=False,
        tp_rank=0,
        jobs=[
            {"req_id": "r1", "consume_quota": True, "arm_id": "arm-1", "wave": 3},
            {"req_id": "r2", "consume_quota": True, "arm_id": "arm-1", "wave": 3},
            {"req_id": "r3", "consume_quota": False, "arm_id": "arm-2", "wave": 3},
        ],
    )
    RuntimeGuardProcessor._stash_local_dump_jobs_to_deferred(p)
    # One arm = one try_consume → exactly one refund (not per job, not for free jobs).
    p.quota.refund.assert_called_once_with(consume_quota=True)
    assert p._kv_dump_jobs == []
    assert p._deferred_kv_dump_jobs == []


def test_v28b_dump_disabled_non_tp0_drops_without_refund(monkeypatch):
    """Quota lives on the arming rank (TP0); peers must not double-refund."""
    from vllm_ascend.observability.runtime_guard import processor_dump

    monkeypatch.setattr(processor_dump, "should_dump_kv_on_rank", lambda: True)
    monkeypatch.setattr(processor_dump, "runner_tp_rank", lambda _r: 1)

    p = _stash_drop_processor(
        dump_enabled=False,
        tp_rank=1,
        jobs=[{"req_id": "r1", "consume_quota": True, "arm_id": "arm-1"}],
    )
    RuntimeGuardProcessor._stash_local_dump_jobs_to_deferred(p)
    p.quota.refund.assert_not_called()
    assert p._kv_dump_jobs == []


def test_v28c_local_stash_when_dump_on_keeps_jobs(monkeypatch):
    """tp<=1 fallback: dump on moves jobs to deferred (no TP collective to fail)."""
    from vllm_ascend.observability.runtime_guard import processor_dump

    monkeypatch.setattr(processor_dump, "should_dump_kv_on_rank", lambda: True)
    monkeypatch.setattr(processor_dump, "runner_tp_rank", lambda _r: 0)

    job = {"req_id": "r1", "consume_quota": True, "arm_id": "arm-1"}
    p = _stash_drop_processor(dump_enabled=True, tp_rank=0, jobs=[job])
    RuntimeGuardProcessor._stash_local_dump_jobs_to_deferred(p)
    p.quota.refund.assert_not_called()
    assert p._kv_dump_jobs == []
    assert p._deferred_kv_dump_jobs == [job]


def test_v28d_merged_bus_collective_failure_refunds_handed_off_jobs():
    import time

    from vllm_ascend.observability.runtime_guard.processor_bus import RuntimeGuardBusMixin

    from ._helpers import attach_bus_worker

    refunded: list[list] = []
    cfg = MagicMock()
    cfg.hot_reload_enabled = False
    proc = SimpleNamespace(
        runner=SimpleNamespace(),
        runtime_config=cfg,
        _kv_dump_jobs=[{"req_id": "r1", "consume_quota": True, "arm_id": "arm-1"}],
        _deferred_kv_dump_jobs=[],
        _apply_config_cascade=MagicMock(),
        _refund_dropped_dump_arms=lambda jobs: refunded.append(list(jobs)),
        _drop_pending_dump_jobs=MagicMock(),
        # Snapshot before submit (soft-purge True→False path).
        needs_sample_phase_hooks=lambda: False,
    )
    group = SimpleNamespace(world_size=2, cpu_group=object(), is_first_rank=True, rank_in_group=0)
    worker = attach_bus_worker(proc, name="ut-v28d")
    try:
        with (
            patch(
                "vllm_ascend.observability.runtime_guard.processor_bus.should_dump_kv_on_rank",
                return_value=True,
            ),
            patch(
                "vllm_ascend.observability.runtime_config.dist.broadcast_due_bits_from_src",
                side_effect=RuntimeError("bus down"),
            ),
        ):
            assert RuntimeGuardBusMixin._wave_head_merged_bus(proc, group) is False
            deadline = time.time() + 2.0
            while time.time() < deadline and not worker.poll_ready():
                time.sleep(0.01)
            with pytest.raises(RuntimeError, match="bus down"):
                RuntimeGuardBusMixin._drain_merged_bus(proc)
        # Jobs were cleared for the bus; the collective failed → refund their arms.
        assert refunded == [[{"req_id": "r1", "consume_quota": True, "arm_id": "arm-1"}]]
        assert proc._kv_dump_jobs == []
        assert proc._deferred_kv_dump_jobs == []
    finally:
        worker.stop()


def test_v28e_dump_inactive_skip_wave_head_drops_pending(monkeypatch):
    """skip_wave_head_bus (dump off) refunds unclaimed arms."""
    from vllm_ascend.observability.runtime_guard import processor_dump

    monkeypatch.setattr(processor_dump, "runner_tp_rank", lambda _r: 0)

    p = _bare_processor()
    p.runner = SimpleNamespace()
    p.wave_tracker = MagicMock()
    p.runtime_config = MagicMock()
    # Sync enters skip_wave_head_bus (no detectors, no manual, no dump, hot-reload off).
    p.runtime_config.manual_trigger.return_value = False
    p.runtime_config.needs_sample_phase_hooks.return_value = False
    p.runtime_config.hot_reload_enabled = False
    p.runtime_config.dump_enabled.return_value = False
    p.quota = MagicMock()
    p._kv_dump_jobs = [{"req_id": "r1", "consume_quota": True, "arm_id": "arm-1"}]
    p._deferred_kv_dump_jobs = []
    p._end_of_wave_if_no_sample = MagicMock()

    RuntimeGuardProcessor.begin_wave(p, has_scheduled_tokens=True)
    p.wave_tracker.advance.assert_called_once_with(has_scheduled_tokens=True)
    p.quota.refund.assert_called_once_with(consume_quota=True)
    assert p._kv_dump_jobs == []


def test_v28f_non_last_pp_skips_wave_sync_and_end_of_wave(monkeypatch):
    """Early PP: begin_wave / end_of_wave return at the entrance gate."""
    from vllm_ascend.observability.runtime_guard import processor as processor_mod
    from vllm_ascend.observability.runtime_guard import processor_dump

    monkeypatch.setattr(processor_mod, "should_run_wave_sync_on_rank", lambda: False)
    monkeypatch.setattr(processor_dump, "should_run_wave_sync_on_rank", lambda: False)

    p = _bare_processor()
    p.wave_tracker = MagicMock()
    p.runtime_config = MagicMock()
    p.wave_head_sync = MagicMock()  # type: ignore[method-assign]
    p._drain_merged_bus = MagicMock()  # type: ignore[method-assign]
    p._maybe_fire_manual_local = MagicMock()  # type: ignore[method-assign]
    # Restore real end_of_wave (bare_processor stubs it).
    p.end_of_wave = RuntimeGuardProcessor.end_of_wave.__get__(p)  # type: ignore[method-assign]

    RuntimeGuardProcessor.begin_wave(p, has_scheduled_tokens=True)
    p.wave_tracker.advance.assert_not_called()
    p.wave_head_sync.assert_not_called()

    RuntimeGuardProcessor.end_of_wave(p, has_scheduled_tokens=True)
    p._drain_merged_bus.assert_not_called()
    p._maybe_fire_manual_local.assert_not_called()


# ------------------------------------------------- V29 (reap finished index)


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


# ------------------------------------------------- V30 (purge on all detectors off)


def test_v30_cascade_soft_purges_outputs_keeps_prompts_when_all_detectors_disabled():
    """All-detectors-off clears outputs/waves; keeps Store rows + prompts + deferred dumps."""
    from vllm_ascend.observability.runtime_guard.processor_bus import RuntimeGuardBusMixin
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore, WaveTracker

    RequestGuardStore.reset_for_tests()
    try:
        store = RequestGuardStore.get()
        store.get_or_create("r1")
        store.set_prompt_token_ids("r1", [10, 20, 30])
        store.append_output_ids("r1", [1, 2])
        store.mark_finished(["r2"], wave=1)
        store.set_prompt_token_ids("r2", [7, 8])

        wt = WaveTracker()
        wt.advance(has_scheduled_tokens=True)
        wt.record_sample_waves(["r1", "r2"])

        p = _bare_processor()
        p.wave_tracker = wt
        p.detectors = MagicMock()
        p.action_executor = MagicMock()
        p.report_writer = MagicMock()
        p.runtime_config = MagicMock()
        p.runtime_config.needs_sample_phase_hooks.return_value = False
        p.runtime_config.report_save_sensitive_info.return_value = False
        p.runtime_config.report_max_prompt_token_ids.return_value = 0
        p.runtime_config.report_max_output_token_ids.return_value = 0
        p.runtime_config.report_decode_token_ids.return_value = False
        p.runtime_config.report_max_per_req.return_value = 0
        p.quota = MagicMock()
        p._kv_dump_jobs = [{"req_id": "r1", "consume_quota": True, "arm_id": "a1"}]
        p._deferred_kv_dump_jobs = [{"req_id": "kept", "arm_id": "a0"}]
        p.needs_sample_phase_hooks = p.runtime_config.needs_sample_phase_hooks  # type: ignore[method-assign]

        with patch(
            "vllm_ascend.observability.runtime_guard.processor_dump.runner_tp_rank",
            return_value=0,
        ):
            RuntimeGuardBusMixin._apply_config_cascade(p, prev_needs_sample_hooks=True)

        assert sorted(store.list_req_ids()) == ["r1", "r2"]
        st1 = store.get_state("r1")
        assert st1 is not None
        assert st1.prompt_token_ids == [10, 20, 30]
        assert st1.output_token_ids == []
        st2 = store.get_state("r2")
        assert st2 is not None
        assert st2.prompt_token_ids == [7, 8]
        assert wt._sample_waves == {}
        assert p._kv_dump_jobs == []
        assert p._deferred_kv_dump_jobs == [{"req_id": "kept", "arm_id": "a0"}]
        p.quota.refund.assert_called_once_with(consume_quota=True)
        p.detectors.disable_all.assert_called_once()
    finally:
        RequestGuardStore.reset_for_tests()


def test_v30b_cascade_skips_purge_when_hooks_stay_on():
    from vllm_ascend.observability.runtime_guard.processor_bus import RuntimeGuardBusMixin
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    try:
        store = RequestGuardStore.get()
        store.get_or_create("r1")
        store.append_output_ids("r1", [9])

        p = _bare_processor()
        p.wave_tracker = MagicMock()
        p.detectors = MagicMock()
        p.action_executor = MagicMock()
        p.report_writer = MagicMock()
        p.runtime_config = MagicMock()
        p.runtime_config.needs_sample_phase_hooks.return_value = True
        p.runtime_config.report_save_sensitive_info.return_value = False
        p.runtime_config.report_max_prompt_token_ids.return_value = 0
        p.runtime_config.report_max_output_token_ids.return_value = 0
        p.runtime_config.report_decode_token_ids.return_value = False
        p.runtime_config.report_max_per_req.return_value = 0
        p._kv_dump_jobs = [{"req_id": "r1"}]
        p.needs_sample_phase_hooks = p.runtime_config.needs_sample_phase_hooks  # type: ignore[method-assign]

        RuntimeGuardBusMixin._apply_config_cascade(p, prev_needs_sample_hooks=True)

        assert store.list_req_ids() == ["r1"]
        assert store.get_state("r1").output_token_ids == [9]  # type: ignore[union-attr]
        assert p._kv_dump_jobs == [{"req_id": "r1"}]
        p.wave_tracker.discard_many.assert_not_called()
        p.detectors.disable_all.assert_not_called()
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


# ------------------------------------------- V31a (AI review F002)


def test_v31a_derive_blocks_per_kv_block_resolves_attn_alias_layers():
    """.attn-wrapped layer names must hit the per-layer KV spec.

    A heterogeneous group keys ``kv_cache_specs`` by config layer names; the
    forward-context name (``...self_attn.attn``) missed the lookup and fell
    back to the group spec, which cannot answer ``num_states`` — the dump
    then degraded to R=1 with ``expansion_unknown`` and kept
    manager-granularity pages for compressed/C8 layouts.
    """
    from vllm_ascend.observability.runtime_guard.dump import _derive_blocks_per_kv_block

    layer_spec = SimpleNamespace(num_states=256, block_size=128)
    runner = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    layer_names=["model.layers.0.self_attn"],
                    kv_cache_spec=SimpleNamespace(kv_cache_specs={"model.layers.0.self_attn": layer_spec}),
                )
            ]
        ),
        kernel_block_sizes=[128],
    )
    assert _derive_blocks_per_kv_block(runner, 0, "model.layers.0.self_attn") == (2, False)
    assert _derive_blocks_per_kv_block(runner, 0, "model.layers.0.self_attn.attn") == (2, False)


# ------------------------------------------- V31b (AI review F001)


def test_v31b_drain_request_info_block_ids_match_shard_kernel_pages(tmp_path: Path):
    """Drain-written request_info.block_ids must be kernel pages like the .pt.

    The local manual fire path froze the manager (scheduler) row into
    ``block_ids``; with ``blocks_per_kv_block > 1`` the shards record
    physical pages while request_info recorded scheduler ids, so offline
    alignment selected the wrong page range.
    """
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader

    cache = torch.randn(2, 4, 1, 8)
    runner = SimpleNamespace(
        kv_caches={"L0": cache},
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=["L0"])],
        ),
        requests={"r1": SimpleNamespace(block_ids=([0],))},
        # Manager row [0] expands to kernel pages [0, 1].
        block_tables=SimpleNamespace(blocks_per_kv_block=[2]),
        compilation_config=None,
        input_batch=None,
        execute_model_state=None,
        req_states=None,
        tp_rank=0,
        dp_rank=0,
        dcp_rank=0,
        dcp_size=1,
    )
    proc = SimpleNamespace(
        runner=runner,
        runtime_config=SimpleNamespace(
            dump_root=lambda: str(tmp_path / "kv_cache"),
            report_save_sensitive_info=lambda: False,
            report_decode_token_ids=lambda: True,
            report_max_prompt_token_ids=lambda: 100000,
            report_max_output_token_ids=lambda: 100000,
        ),
        action_executor=SimpleNamespace(_kv_reader=KvCacheReader(runner), submit_heavy=None),
        quota=MagicMock(),
        wave_tracker=SimpleNamespace(current_wave=lambda: 2),
    )
    # Local manual fire: no arm-time commit, rows resolved from live state.
    RuntimeGuardProcessor._run_kv_dumps(proc, [{"req_id": "r1", "incident_type": "manual_trigger"}])
    wave_dir = tmp_path / "kv_cache" / "manual_trigger" / "r1" / "wave_unknown"
    shard = torch.load(next(wave_dir.rglob("*.pt")), weights_only=True)
    info = json.loads((wave_dir / "request_info.json").read_text(encoding="utf-8"))
    assert shard["block_ids"] == [0, 1]
    assert info["block_ids"] == shard["block_ids"]
    assert info["detail"]["block_ids"] == shard["block_ids"]
    assert info["manager_block_ids_by_group"] == [[0]]
