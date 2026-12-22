# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The preemption outcomes, exercised on the real scheduler paths.

The counter is declared in the packaged yaml: the three outcomes are three
entries of one series and the reason is the label of the entry. What the
configuration cannot show is that the hooked methods are the ones the
production code really calls, and that the label that lands on the series is
the reason of that outcome.

These tests therefore drive the real scheduler decisions - the recompute
decision, the fine-grained TP abort and the DyntraLB pause - with the hook
installed the way the metric framework installs it: the class attribute is
replaced by a wrapper that calls the handler with the original method and the
instance. The handler is a stand-in for the framework's own
``phase_all_handler``: it records the label the yaml entry declares, which is
what the framework evaluates for that entry.

The scheduler modules import vllm, so these tests need the CI image. They do
not need NPU hardware: the three paths are scheduler-side decisions, and the
metric is recorded on the host.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

pytest.importorskip("vllm")

_REPOSITORY_ROOT = Path(__file__).parents[3]
_CONFIG_PATH = _REPOSITORY_ROOT / "vllm_ascend" / "observability" / "ms_metrics" / "config" / "scheduler_metrics.yaml"


def _entry_for(attribute_path: str) -> dict:
    """The configured entry that hooks ``attribute_path``."""
    config = yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8"))
    for item in config:
        if item["symbol"].split(":", 1)[1] == attribute_path:
            return item
    raise AssertionError(f"no configured entry hooks {attribute_path}")


def _reason_of(entry: dict) -> str:
    """The reason the entry declares, as the framework evaluates it."""
    labels = entry["metrics"][0]["labels"]
    assert len(labels) == 1
    assert labels[0]["name"] == "reason"
    return ast.literal_eval(labels[0]["expr"])


def _handler_for(entry: dict, recorded: list[str]):
    """A stand-in for the framework's ``phase_all_handler``.

    The framework evaluates the label expressions of the entry against the
    return value of the hooked function and records one sample per call. The
    reason of this entry is a constant, so the stand-in reads it from the
    entry and appends it to ``recorded``.
    """
    reason = _reason_of(entry)

    def handler(original_func, obj, *args, **kwargs):
        result = original_func(obj, *args, **kwargs)
        recorded.append(reason)
        return result

    return handler


def _install_hook(monkeypatch, owner: type, method_name: str, handler) -> None:
    """Replace the class attribute the way the metric framework replaces it.

    The framework replaces the attribute with a wrapper that calls the handler
    with the original method and the instance, so the handler sees
    ``(original_func, obj, *args)``.
    """
    original = getattr(owner, method_name)

    def wrapper(obj, *args, **kwargs):
        return handler(original, obj, *args, **kwargs)

    monkeypatch.setattr(owner, method_name, wrapper)


def _make_preempt_scheduler(monkeypatch, *, oproj_tp: int, connector=None):
    """A recompute scheduler with only the state the preempt decision reads."""
    from vllm_ascend.ascend_config import FinegrainedTPConfig
    from vllm_ascend.core.recompute_scheduler import RecomputeScheduler

    fine = FinegrainedTPConfig()
    fine.oproj_tensor_parallel_size = oproj_tp
    monkeypatch.setattr(
        "vllm_ascend.core.recompute_scheduler.get_ascend_config",
        lambda: SimpleNamespace(finegrained_tp_config=fine),
    )
    scheduler = RecomputeScheduler.__new__(RecomputeScheduler)
    scheduler.connector = connector
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=None))
    scheduler.kv_cache_manager = MagicMock()
    scheduler.kv_cache_manager.get_block_ids.return_value = ([3, 4],)
    scheduler._recomputed_reqs = []
    return scheduler


def _request():
    return SimpleNamespace(
        request_id="req-1",
        client_index=2,
        num_computed_tokens=17,
    )


def test_the_recompute_decision_records_the_recompute_reason(monkeypatch):
    """A request that goes back to P lands on the series with reason=recompute."""
    from vllm_ascend.core.recompute_scheduler import RecomputeScheduler

    recorded: list[str] = []
    entry = _entry_for("RecomputeScheduler._finish_recomputed_request")
    _install_hook(monkeypatch, RecomputeScheduler, "_finish_recomputed_request", _handler_for(entry, recorded))

    connector = MagicMock()
    # The offload hook reports that the KV could not be offloaded.
    connector.update_state_before_preempt.return_value = False
    scheduler = _make_preempt_scheduler(monkeypatch, oproj_tp=1, connector=connector)
    request = _request()
    scheduler.finish_requests = MagicMock(return_value=[request])

    assert scheduler._preempt_or_recompute(request, 1.5) is False

    assert recorded == ["recompute"]
    # The request really went back to P.
    assert [info.request_id for info in scheduler._recomputed_reqs] == ["req-1"]


def test_the_fine_grained_tp_abort_records_the_aborted_reason(monkeypatch):
    """A request that cannot go back to P lands with reason=aborted."""
    from vllm_ascend.core.recompute_scheduler import RecomputeScheduler

    recorded: list[str] = []
    entry = _entry_for("RecomputeScheduler._abort_request_for_fine_grained_tp")
    _install_hook(monkeypatch, RecomputeScheduler, "_abort_request_for_fine_grained_tp", _handler_for(entry, recorded))

    connector = MagicMock()
    connector.update_state_before_preempt.return_value = False
    scheduler = _make_preempt_scheduler(monkeypatch, oproj_tp=2, connector=connector)
    request = _request()
    scheduler.finish_requests = MagicMock(return_value=[request])

    assert scheduler._preempt_or_recompute(request, 1.5) is False

    assert recorded == ["aborted"]
    # The request was aborted, not sent back to P.
    assert scheduler._recomputed_reqs == []


def test_the_lb_pause_records_the_lb_pause_reason(monkeypatch):
    """A request the load balancer parks lands with reason=lb_pause."""
    from vllm.v1.request import RequestStatus

    from vllm_ascend.core.dyntra_lb_scheduler import DyntraLBPolicyMixin

    recorded: list[str] = []
    entry = _entry_for("DyntraLBPolicyMixin._lb_pause_request")
    _install_hook(monkeypatch, DyntraLBPolicyMixin, "_lb_pause_request", _handler_for(entry, recorded))

    request = SimpleNamespace(
        status=RequestStatus.RUNNING,
        request_id="req-1",
        record_event=lambda *args, **kwargs: None,
    )
    scheduler = SimpleNamespace(
        _lb_paused_req_ids=set(),
        _pending_lb_paused_req_ids=set(),
        _enable_diagnostics=False,
        # The stats flag is read as "log_stats" or "collect_stats" depending on
        # the vLLM version, so the stand-in carries both.
        collect_stats=True,
        log_stats=True,
        kv_holding_waiting=SimpleNamespace(prepend_request=lambda request: None),
    )

    DyntraLBPolicyMixin._lb_pause_request(scheduler, request, 1.0)

    assert recorded == ["lb_pause"]
    assert scheduler._lb_paused_req_ids == {"req-1"}
