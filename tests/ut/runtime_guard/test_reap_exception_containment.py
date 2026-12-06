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
"""Reap-chain exception containment (review finding S1).

Guard exceptions raised anywhere under reap / alert handling must stay inside
the guard: ``begin_wave`` wraps reap in ``_soft_fail`` and ``_handle_alert``
is a log-and-drop sink shared by the engine thread, FeedQueue and ActionQueue.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import vllm_ascend.observability.runtime_guard.processor as processor_mod
from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor


def _light_processor() -> RuntimeGuardProcessor:
    """Processor shell with just what ``begin_wave`` touches before reap."""
    p = object.__new__(RuntimeGuardProcessor)
    p.runner = SimpleNamespace()
    p.wave_tracker = MagicMock()
    p.runtime_config = SimpleNamespace(
        hot_reload_enabled=False,
        manual_dump_armed=lambda: False,
        dump_enabled=lambda: False,
        needs_cumulative_io=lambda: False,
    )
    p._kv_dump_jobs = []
    p._scheduler_output_for_step = None
    p._cache_prompt_token_ids_from_scheduler_output = MagicMock()
    p._end_of_wave_if_no_sample = MagicMock()
    p._reap_finished_requests = MagicMock()
    return p


def test_begin_wave_reap_exception_does_not_escape(monkeypatch):
    """A reap failure must never escape begin_wave into the engine loop."""
    monkeypatch.setattr(processor_mod, "should_run_wave_sync_on_rank", lambda: True)
    p = _light_processor()
    p._reap_finished_requests = MagicMock(side_effect=RuntimeError("reap boom"))

    p.begin_wave(has_scheduled_tokens=True, scheduler_output=None)

    # begin_wave completed its remaining wave bookkeeping despite the failure.
    p._end_of_wave_if_no_sample.assert_called_once()


def test_handle_alert_is_exception_safe():
    """_handle_alert is a cross-thread sink: failures log-and-drop."""
    p = object.__new__(RuntimeGuardProcessor)
    p._handle_alert_impl = MagicMock(side_effect=RuntimeError("alert boom"))
    alert = SimpleNamespace(incident_type="rare_chars", req_id="r1")

    p._handle_alert(alert)  # must not raise

    p._handle_alert_impl.assert_called_once()


def test_cpu_job_reap_failure_stays_soft():
    """The CPU-job finally reap uses the same soft-fail contract."""
    p = _light_processor()
    p._reap_finished_requests = MagicMock(side_effect=RuntimeError("cpu reap boom"))

    assert p._soft_fail("reap_finished_requests_cpu", p._reap_finished_requests) is None
