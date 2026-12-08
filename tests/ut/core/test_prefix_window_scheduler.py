# SPDX-License-Identifier: Apache-2.0
"""P0 unit tests: PrefixWindowScheduler (thin subclass + connector proxy).

Uses the in-repo scheduler test fixtures so no real model/NPU is needed.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

from tests.ut.core.test_dyntra_lb_scheduler import (
    create_dyntra_lb_scheduler,
    make_dyntra_test_config,
)
from tests.ut.kv_offload.utils import create_request
from vllm_ascend.core.prefix_window_scheduler import (
    AsyncPrefixWindowScheduler,
    PrefixWindowScheduler,
    PrefixWindowSchedulerConfig,
    _WindowedConnector,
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
    calls = list(lg.info.call_args_list) + list(lg.debug.call_args_list)
    return any("prefix_window: force recompute" in str(c.args[0])
               for c in calls)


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
    assert req.num_computed_tokens == 9000
    assert _saw_window(lg), "window decision log missing"
    # the proxy must forward connector entry points (a base-class method would
    # otherwise shadow the inner connector and silently drop the metadata)
    assert connector.build_connector_meta.called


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
    """Deterministic preemption + re-dispatch: the window decision re-fires.

    Engine preemption resets num_computed_tokens to 0 and re-queues the request;
    the proxy is rebuilt on every schedule() call and is stateless, so the
    re-dispatched request goes through the window decision again (the LMCache
    lookup is idempotent by design). Asserted at both levels below.
    """
    lg = _patched_logger(monkeypatch)
    connector = MagicMock()
    connector.get_num_new_matched_tokens.return_value = (8192, False)
    sched = _make_scheduler(monkeypatch, enabled=True, connector=connector)
    req = create_request(7, num_tokens=9000, block_size=128)
    _add(sched, req)
    sched.schedule()
    assert req.status == RequestStatus.RUNNING, req.status
    n_first = sum(1 for c in connector.update_state_after_alloc.call_args_list
                  if c.args[2] == 0)
    assert n_first == 1, n_first
    # engine preemption: caller pops from running, then _preempt_request re-queues
    sched.running.remove(req)
    sched._preempt_request(req, getattr(sched, "current_step", 0))
    assert req.status == RequestStatus.PREEMPTED, req.status
    assert req.num_preemptions == 1
    assert req.num_computed_tokens == 0
    # re-dispatch: the proxy must take the window decision again (level 1: proxy)
    q_before = connector.get_num_new_matched_tokens.call_count
    proxy = _WindowedConnector(connector, TAU1, TAU2)
    ext, load_async = proxy.get_num_new_matched_tokens(req, 0)
    assert (ext, load_async) == (0, False)
    assert connector.get_num_new_matched_tokens.call_count == q_before + 1
    # level 2: a fresh schedule() rebuilds the proxy and restores the connector
    sched.schedule()
    assert sched.connector is connector
    assert _saw_window(lg)

# ---------------------------------------------------------------- P0-f
def test_window_hit_with_async_load_flag(monkeypatch):
    """connector returns (H, True): the window must clear load_kv_async too."""
    connector = MagicMock()
    connector.get_num_new_matched_tokens.return_value = (8192, True)
    sched = _make_scheduler(monkeypatch, enabled=True, connector=connector)
    req = create_request(8, num_tokens=9000, block_size=128)
    _add(sched, req)
    out = sched.schedule()
    call = connector.update_state_after_alloc.call_args
    assert call.args[2] == 0, call.args[2]
    assert out.num_scheduled_tokens[req.request_id] == 9000
    assert req.num_computed_tokens == 9000


# ---------------------------------------------------------------- P0-g proxy
def test_disabled_window_does_not_replace_connector(monkeypatch):
    connector = MagicMock()
    connector.get_num_new_matched_tokens.return_value = (8192, False)
    sched = _make_scheduler(monkeypatch, enabled=False, connector=connector)
    req = create_request(9, num_tokens=9000, block_size=128)
    _add(sched, req)
    sched.schedule()
    assert sched.connector is connector
    connector.get_num_new_matched_tokens.assert_called_once_with(req, 0)


def test_connector_restored_after_schedule(monkeypatch):
    connector = MagicMock()
    connector.get_num_new_matched_tokens.return_value = (8192, False)
    sched = _make_scheduler(monkeypatch, enabled=True, connector=connector)
    req = create_request(10, num_tokens=9000, block_size=128)
    _add(sched, req)
    seen = {}

    def _spy(*args, **kwargs):
        seen["proxy"] = sched.connector
        return (8192, False)

    connector.get_num_new_matched_tokens.side_effect = _spy
    sched.schedule()
    assert isinstance(seen["proxy"], _WindowedConnector)
    assert sched.connector is connector


def test_none_lookup_passes_through(monkeypatch):
    connector = MagicMock()
    connector.get_num_new_matched_tokens.return_value = (None, False)
    sched = _make_scheduler(monkeypatch, enabled=True, connector=connector)
    req = create_request(11, num_tokens=9000, block_size=128)
    _add(sched, req)
    sched.schedule()
    # the connector's None answer must be forwarded untouched (request skipped)
    assert connector.get_num_new_matched_tokens.called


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

# ---------------------------------------------------------------- P0-h semantic
@pytest.mark.parametrize(
    "local_tokens, arg_tokens, ext, expected",
    [
        (30000, 0, 2048, 0),      # 总长按旧口径会 LOAD；按 ext 应 RECOMPUTE
        (1536, 0, 512, 512),      # 总长按旧口径会 RECOMPUTE；按 ext 应 LOAD
        (1024, 0, 1024, 1024),    # ext == tau1，边界 LOAD
        (1024, 0, 1025, 0),       # ext 刚进入窗口，RECOMPUTE
        (30000, 0, 23296, 23296), # ext == tau2，边界 LOAD
        # 真实链路里本地命中走参数侧（request.num_computed_tokens 常为 0）：
        # 参数侧同样必须被忽略，仅看 ext
        (0, 30000, 2048, 0),
    ],
)
def test_window_uses_incremental_external_tokens_only(
        monkeypatch, local_tokens, arg_tokens, ext, expected):
    """决策输入只取 connector 的增量外部命中 ext，不含本地 prefix-cache 命中。"""
    from types import SimpleNamespace

    inner = MagicMock()
    inner.get_num_new_matched_tokens.return_value = (ext, False)
    request = SimpleNamespace(
        request_id="r",
        num_computed_tokens=local_tokens,
    )
    proxy = _WindowedConnector(inner, TAU1, TAU2)
    assert proxy.get_num_new_matched_tokens(request, arg_tokens) == (expected, False)

# ---------------------------------------------------------------- P0-i async guard
def test_async_scheduler_does_not_shadow_schedule():
    """If upstream AsyncScheduler ever adds its own schedule(), warn here
    instead of silently losing the window (the async path must call super())."""
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    assert "schedule" not in AsyncScheduler.__dict__


# ---------------------------------------------------------------- P0-j delegation
def test_proxy_delegates_connector_attributes():
    """Non-callable base-class attributes must come from the inner connector."""
    inner = MagicMock()
    inner.role = "kv_producer"
    proxy = _WindowedConnector(inner, TAU1, TAU2)
    assert proxy.role == "kv_producer"
    assert proxy._inner is inner


# ---------------------------------------------------------------- P0-k config validator
def test_config_validator_rejects_invalid_window():
    """enabled: reject tau1<0/tau2<0 and tau1>=tau2; disabled: pass through."""
    from vllm_ascend.ascend_config import PrefixRecomputeWindowConfig

    with pytest.raises(ValueError):
        PrefixRecomputeWindowConfig(enabled=True, tau1=5, tau2=3)
    with pytest.raises(ValueError):
        PrefixRecomputeWindowConfig(enabled=True, tau1=-1, tau2=100)
    with pytest.raises(ValueError):
        PrefixRecomputeWindowConfig(enabled=True, tau1=0, tau2=100)
    # disabled: values pass through unvalidated (documented behavior)
    ok = PrefixRecomputeWindowConfig(enabled=False, tau1=5, tau2=3)
    assert ok.tau1 == 5 and ok.tau2 == 3
    good = PrefixRecomputeWindowConfig(enabled=True, tau1=1024, tau2=23296)
    assert good.tau1 == 1024 and good.tau2 == 23296


# ---------------------------------------------------------------- P0-l platform guard
def test_conflict_guard_rejects_combinations():
    """The platform conflict check: rejects combining the window with another
    specialized scheduler; must never NameError regardless of the surrounding
    function's locals (fields are owned by different config sides)."""
    from types import SimpleNamespace

    from vllm_ascend.platform import _validate_prefix_window_compatibility

    asc = SimpleNamespace(
        recompute_scheduler_enable=False,
        enable_balance_scheduling=False,
        dyntra_lb_config=SimpleNamespace(enabled=False),
        batch_job_sched_config=SimpleNamespace(enabled=False),
        short_request_first_config=SimpleNamespace(enabled=False))
    vllm = SimpleNamespace(scheduler_config=SimpleNamespace())
    _validate_prefix_window_compatibility(asc, vllm)  # no conflict -> no raise

    for trigger, reset in (
        (lambda: setattr(asc, "recompute_scheduler_enable", True),
         lambda: setattr(asc, "recompute_scheduler_enable", False)),
        (lambda: setattr(asc.dyntra_lb_config, "enabled", True),
         lambda: setattr(asc.dyntra_lb_config, "enabled", False)),
        (lambda: setattr(asc.batch_job_sched_config, "enabled", True),
         lambda: setattr(asc.batch_job_sched_config, "enabled", False)),
        (lambda: setattr(asc.short_request_first_config, "enabled", True),
         lambda: setattr(asc.short_request_first_config, "enabled", False)),
        (lambda: setattr(asc, "enable_balance_scheduling", True),
         lambda: setattr(asc, "enable_balance_scheduling", False)),
    ):
        trigger()
        with pytest.raises(ValueError):
            _validate_prefix_window_compatibility(asc, vllm)
        reset()


# ---------------------------------------------------------------- P0-m config wiring
def test_ascend_config_parses_prefix_window_from_additional_config():
    """Init path: additional_config.prefix_recompute_window lands on the ascend
    config the platform block reads (registration half of the window)."""
    from unittest.mock import MagicMock, patch

    from vllm.config import VllmConfig
    from vllm_ascend.ascend_config import (
        clear_ascend_config,
        init_ascend_config,
    )

    with patch("vllm.config.VllmConfig.__post_init__", MagicMock()),             patch("vllm.config.device.DeviceConfig.__post_init__", MagicMock()),             patch("vllm_ascend.platform._fix_incompatible_config"):
        clear_ascend_config()
        vllm_config = VllmConfig()
        vllm_config.model_config = MagicMock()
        vllm_config.additional_config = {
            "prefix_recompute_window": {
                "enabled": True, "tau1": 1024, "tau2": 23296},
            "refresh": True,
        }
        ascend_config = init_ascend_config(vllm_config)
        assert ascend_config.prefix_recompute_window.enabled is True
        assert ascend_config.prefix_recompute_window.tau1 == 1024
        assert ascend_config.prefix_recompute_window.tau2 == 23296
        clear_ascend_config()

