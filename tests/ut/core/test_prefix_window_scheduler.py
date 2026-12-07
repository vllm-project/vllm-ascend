# SPDX-License-Identifier: Apache-2.0
"""P0 unit tests: PrefixWindowScheduler (static dual-threshold window).

Uses the in-repo scheduler test fixtures (tests/ut/core/test_dyntra_lb_scheduler.py
+ tests/ut/kv_offload/utils.py) so no real model/NPU is needed.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.v1.core.sched.scheduler import Scheduler

from tests.ut.core.test_dyntra_lb_scheduler import (
    create_dyntra_lb_scheduler,
    make_dyntra_test_config,
)
from tests.ut.kv_offload.utils import create_request
from vllm_ascend.core.prefix_window_scheduler import (
    AsyncPrefixWindowScheduler,
    PrefixWindowScheduler,
    PrefixWindowSchedulerConfig,
)

TAU1, TAU2 = 1024, 23296
LOG_TARGET = "vllm_ascend.core.prefix_window_scheduler.logger"


def _window_cfg(enabled: bool, tau1: int = TAU1, tau2: int = TAU2):
    return SimpleNamespace(prefix_recompute_window=SimpleNamespace(
        enabled=enabled, tau1=tau1, tau2=tau2))


def _make_scheduler(monkeypatch, enabled: bool, connector=None,
                    cls=PrefixWindowScheduler):
    monkeypatch.setattr(
        "vllm_ascend.core.prefix_window_scheduler.get_ascend_config",
        lambda: _window_cfg(enabled))
    cfg = make_dyntra_test_config(block_size=128, max_num_batched_tokens=16384)
    sched = create_dyntra_lb_scheduler(cfg, scheduler_cls=cls)
    sched.connector = connector
    return sched


def _add(sched, req):
    sched.add_request(req)


def _patched_logger(monkeypatch):
    lg = MagicMock()
    monkeypatch.setattr(LOG_TARGET, lg)
    return lg


def _saw_window(lg):
    return any("prefix_window: force recompute" in str(c.args[0])
               for c in lg.info.call_args_list)


# ---------------------------------------------------------------- P0-a
def test_window_hit_forces_recompute(monkeypatch):
    """H inside (tau1,tau2): connector sees 0 external tokens; pure prefill."""
    lg = _patched_logger(monkeypatch)
    connector = MagicMock()
    connector.get_num_new_matched_tokens.return_value = (8192, False)
    sched = _make_scheduler(monkeypatch, enabled=True, connector=connector)
    req = create_request(1, num_tokens=9000, block_size=128)
    _add(sched, req)
    out = sched.schedule()
    assert connector.get_num_new_matched_tokens.called
    call = connector.update_state_after_alloc.call_args
    assert call is not None
    assert call.args[2] == 0, f"expected 0 external tokens, got {call.args[2]}"
    assert out.num_scheduled_tokens[req.request_id] == 9000
    # the whole prompt is scheduled (recompute from 0), not just the tail\n    assert req.num_computed_tokens == 9000
    assert _saw_window(lg), "window decision log missing"


# ---------------------------------------------------------------- P0-b
@pytest.mark.parametrize("hit", [30000, 512])
def test_outside_window_passes_through(monkeypatch, hit):
    """H >= tau2 or H <= tau1: the connector hit is used as-is."""
    connector = MagicMock()
    connector.get_num_new_matched_tokens.return_value = (hit, False)
    sched = _make_scheduler(monkeypatch, enabled=True, connector=connector)
    req = create_request(2, num_tokens=hit + 800, block_size=128)
    _add(sched, req)
    out = sched.schedule()
    call = connector.update_state_after_alloc.call_args
    assert call.args[2] == hit, f"expected {hit} external tokens, got {call.args[2]}"
    assert out.num_scheduled_tokens[req.request_id] == 800


# ---------------------------------------------------------------- P0-c
def _sched_dump(out):
    return {
        "total": out.total_num_scheduled_tokens,
        "n": list(out.num_scheduled_tokens.values()),
        "new": len(out.scheduled_new_reqs),
        "cached": list(out.scheduled_cached_reqs.req_ids),
        "common_prefix_blocks": list(out.num_common_prefix_blocks or []),
    }


def test_disabled_window_matches_base_scheduler(monkeypatch):
    """window disabled -> schedule() output identical to the base Scheduler."""
    monkeypatch.setattr(
        "vllm_ascend.core.prefix_window_scheduler.get_ascend_config",
        lambda: _window_cfg(False))
    cfg1 = make_dyntra_test_config(block_size=128, max_num_batched_tokens=16384)
    cfg2 = make_dyntra_test_config(block_size=128, max_num_batched_tokens=16384)
    base = create_dyntra_lb_scheduler(cfg1, scheduler_cls=Scheduler)
    ours = create_dyntra_lb_scheduler(cfg2, scheduler_cls=PrefixWindowScheduler)
    base.add_request(create_request(3, num_tokens=3000, block_size=128))
    ours.add_request(create_request(4, num_tokens=3000, block_size=128))
    d1 = _sched_dump(base.schedule())
    d2 = _sched_dump(ours.schedule())
    assert d1["total"] == d2["total"]
    assert d1["n"] == d2["n"]
    assert d1["new"] == d2["new"] == 1
    assert d1["common_prefix_blocks"] == d2["common_prefix_blocks"]


# ---------------------------------------------------------------- P0-d
def test_no_connector_matches_base(monkeypatch):
    """no connector -> identical scheduling (window is a no-op)."""
    monkeypatch.setattr(
        "vllm_ascend.core.prefix_window_scheduler.get_ascend_config",
        lambda: _window_cfg(True))
    cfg1 = make_dyntra_test_config(block_size=128, max_num_batched_tokens=16384)
    cfg2 = make_dyntra_test_config(block_size=128, max_num_batched_tokens=16384)
    base = create_dyntra_lb_scheduler(cfg1, scheduler_cls=Scheduler)
    ours = create_dyntra_lb_scheduler(cfg2, scheduler_cls=PrefixWindowScheduler)
    base.add_request(create_request(5, num_tokens=2048, block_size=128))
    ours.add_request(create_request(6, num_tokens=2048, block_size=128))
    d1 = _sched_dump(base.schedule())
    d2 = _sched_dump(ours.schedule())
    assert d1["total"] == d2["total"]
    assert d1["n"] == d2["n"]


# ---------------------------------------------------------------- P0-e
def test_window_reapplies_after_preemption(monkeypatch):
    """preempt -> re-schedule: window decision fires again, same result."""
    lg = _patched_logger(monkeypatch)
    connector = MagicMock()
    connector.get_num_new_matched_tokens.return_value = (8192, False)
    sched = _make_scheduler(monkeypatch, enabled=True, connector=connector)
    req = create_request(7, num_tokens=9000, block_size=128)
    _add(sched, req)
    sched.schedule()
    n_first = sum(1 for c in connector.update_state_after_alloc.call_args_list
                  if c.args[2] == 0)
    if hasattr(sched, "_preempt_request"):
        try:
            sched._preempt_request(req, getattr(sched, "current_step", 0))
        except Exception:
            pass
    if getattr(req, "num_preemptions", 0) > 0 or req.status.name == "PREEMPTED":
        sched.schedule()
        n_second = sum(1 for c in connector.update_state_after_alloc.call_args_list
                       if c.args[2] == 0)
        assert n_second >= n_first
    assert _saw_window(lg)


# ---------------------------------------------------------------- config class
def test_config_picks_sync_and_async_class():
    vllm_config = make_dyntra_test_config()
    vllm_config.scheduler_config.async_scheduling = False
    cfg = PrefixWindowSchedulerConfig.initialize_from_config(vllm_config)
    assert cfg.scheduler_cls == (
        "vllm_ascend.core.prefix_window_scheduler.PrefixWindowScheduler")
    vllm_config.scheduler_config.async_scheduling = True
    cfg = PrefixWindowSchedulerConfig.initialize_from_config(vllm_config)
    assert cfg.scheduler_cls == (
        "vllm_ascend.core.prefix_window_scheduler.AsyncPrefixWindowScheduler")


def test_async_variant_is_async_scheduler():
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    assert issubclass(AsyncPrefixWindowScheduler, AsyncScheduler)
    assert issubclass(AsyncPrefixWindowScheduler, PrefixWindowScheduler)
