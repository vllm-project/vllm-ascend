# SPDX-License-Identifier: Apache-2.0
"""Upstream-drift guards for the consolidated engine-core platform patch.

``patch_engine_core.py`` is the single entry-point patch for
``EngineCoreProc.run_engine_core``: it replaces the per-feature wrappers that
used to live in ``patch_balance_schedule`` and ``patch_dyntra_lb_core`` (each
re-wrapping ``run_engine_core`` in import order). What is guarded here
(everything reachable from CPU UT):

* the consolidated patch is applied eagerly at import: the live
  ``EngineCoreProc.run_engine_core`` is ``_run_engine_core_patch_func``;
* ``_OriginalRunEngineCore`` stashes the pristine upstream ``run_engine_core``
  -- the genuine original the wrapper must delegate to, regardless of import
  ordering;
* ``_patch_dp_engine_core_proc`` selects ``DyntraLBDPEngineCoreProc`` when
  dyntra-lb is enabled (and does not consult balance), else
  ``BalanceDPEngineCoreProc`` when balance is enabled, else leaves the
  module-global ``DPEngineCoreProc`` untouched (the deferred-swap invariant
  the balance patch depends on);
* ``_run_engine_core_patch_func`` initializes the ascend config and
  delegates to the upstream entry point with ``dp_rank`` / ``local_dp_rank``
  passed through;
* ``_apply_patch`` is idempotent; child process re-applies the profiling
  patch exactly through this import chain when unpickling the
  ``run_engine_core`` wrapper).
"""

import inspect
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import vllm.v1.engine.core as _engine_core_mod
from vllm.config.kv_transfer import KVTransferConfig
from vllm.config.parallel import ParallelConfig
from vllm.v1.engine.core import DPEngineCoreProc as _UpstreamDPEngineCoreProc
from vllm.v1.engine.core import EngineCoreProc as _UpstreamEngineCoreProc

import vllm_ascend.patch.platform.patch_engine_core as _engine_core_patch
from vllm_ascend.patch.platform.patch_balance_schedule import BalanceDPEngineCoreProc
from vllm_ascend.patch.platform.patch_dyntra_lb_core import DyntraLBDPEngineCoreProc
from vllm_ascend.utils import check_kv_extra_config


def _ascend_config():
    return SimpleNamespace(scheduler_config=SimpleNamespace())


def _dyntra_config(enabled: bool, enable_diagnostics: bool = True):
    return SimpleNamespace(enabled=enabled, enable_diagnostics=enable_diagnostics)


# ---------------------------------------------------------------------------
# 1. the consolidated patch took effect at import
# ---------------------------------------------------------------------------


def test_engine_core_patch_applied_at_import():
    assert _engine_core_patch._PATCHED is True
    assert _UpstreamEngineCoreProc.run_engine_core is _engine_core_patch._run_engine_core_patch_func


def test_original_run_engine_core_stashes_pristine_upstream():
    """The wrapper must delegate to the genuine upstream ``run_engine_core``.

    ``_OriginalRunEngineCore`` is bound to ``EngineCoreProc.run_engine_core``
    at the patch module's first import -- before the staticmethod rebind line
    runs -- so it is the pristine upstream original regardless of import
    ordering. The live class attribute is already the patch wrapper by test
    time and cannot be used for this check."""
    assert _engine_core_patch._OriginalRunEngineCore is not _engine_core_patch._run_engine_core_patch_func
    src = inspect.getsource(_engine_core_patch._OriginalRunEngineCore)
    assert "DPEngineCoreProc(" in src, (
        "upstream run_engine_core no longer instantiates DPEngineCoreProc by "
        "module-global name; the _engine_core_mod.DPEngineCoreProc swap in "
        "patch_engine_core.py would silently break."
    )


def test_apply_patch_is_idempotent():
    _engine_core_patch._apply_patch()

    assert _UpstreamEngineCoreProc.run_engine_core is _engine_core_patch._run_engine_core_patch_func


def test_dp_proc_swap_prefers_dyntra_over_balance(monkeypatch):
    monkeypatch.setattr(_engine_core_patch, "_get_dyntra_lb_config", lambda _c: _dyntra_config(True))
    monkeypatch.setattr(
        _engine_core_patch,
        "_balance_scheduling_enabled",
        MagicMock(side_effect=AssertionError("balance must not be consulted when dyntra is enabled")),
    )
    print_mock = MagicMock()
    monkeypatch.setattr(_engine_core_patch, "dyntra_print_rank_0", print_mock)
    # Register restore of the module-global swap the code under test performs.
    monkeypatch.setattr(_engine_core_mod, "DPEngineCoreProc", _engine_core_mod.DPEngineCoreProc)

    _engine_core_patch._patch_dp_engine_core_proc(vllm_config=object(), dp_rank=2)

    assert _engine_core_mod.DPEngineCoreProc is DyntraLBDPEngineCoreProc
    print_mock.assert_called_once_with("Enable DyntraLB DP load balancing.", 2, True)


def test_dp_proc_swap_uses_balance_when_dyntra_disabled(monkeypatch):
    monkeypatch.setattr(_engine_core_patch, "_get_dyntra_lb_config", lambda _c: _dyntra_config(False))
    monkeypatch.setattr(_engine_core_patch, "_balance_scheduling_enabled", lambda _c: True)
    monkeypatch.setattr(_engine_core_mod, "DPEngineCoreProc", _engine_core_mod.DPEngineCoreProc)

    _engine_core_patch._patch_dp_engine_core_proc(vllm_config=object(), dp_rank=0)

    assert _engine_core_mod.DPEngineCoreProc is BalanceDPEngineCoreProc


def test_dp_proc_swap_leaves_pristine_when_both_disabled(monkeypatch):
    """Balance off must mean no involvement: the module-global class stays
    untouched so PD-disaggregated recompute etc. keeps the upstream proc."""
    monkeypatch.setattr(_engine_core_patch, "_get_dyntra_lb_config", lambda _c: _dyntra_config(False))
    monkeypatch.setattr(_engine_core_patch, "_balance_scheduling_enabled", lambda _c: False)
    monkeypatch.setattr(_engine_core_mod, "DPEngineCoreProc", _engine_core_mod.DPEngineCoreProc)

    _engine_core_patch._patch_dp_engine_core_proc(vllm_config=object(), dp_rank=0)

    assert _engine_core_mod.DPEngineCoreProc is _UpstreamDPEngineCoreProc


# ---------------------------------------------------------------------------
# 3. the run_engine_core wrapper
# ---------------------------------------------------------------------------


def test_run_engine_core_patch_delegates_and_passes_rank_args(monkeypatch):
    expected = object()
    calls = []

    def original(*args, dp_rank=0, local_dp_rank=0, **kwargs):
        calls.append((args, dp_rank, local_dp_rank, kwargs))
        return expected

    monkeypatch.setattr(_engine_core_patch, "_OriginalRunEngineCore", original)
    init_ascend = MagicMock(return_value=_ascend_config())
    monkeypatch.setattr(_engine_core_patch, "init_ascend_config", init_ascend)
    dp_proc_patch = MagicMock()
    monkeypatch.setattr(_engine_core_patch, "_patch_dp_engine_core_proc", dp_proc_patch)

    vllm_config = object()
    result = _engine_core_patch._run_engine_core_patch_func(
        "engine-arg",
        vllm_config=vllm_config,
        dp_rank=1,
        local_dp_rank=2,
    )

    assert result is expected
    assert calls == [
        (
            ("engine-arg",),
            1,
            2,
            {"vllm_config": vllm_config},
        )
    ]
    init_ascend.assert_called_once_with(vllm_config)
    dp_proc_patch.assert_called_once_with(vllm_config, 1)


@pytest.mark.parametrize("connector", ["MooncakeConnectorV1", "MooncakeConnectorV2", "MooncakeHybridConnector"])
@pytest.mark.parametrize("role,side", [("kv_consumer", "decode"), ("kv_producer", "prefill")])
@pytest.mark.parametrize("size,rank", [(2, 0), (2, 1), (4, 3)])
def test_dense_dp_kv_revalidation(monkeypatch, connector, role, side, size, rank):
    topology = {
        "prefill": {"tp_size": 2, "dp_size": 1},
        "decode": {"tp_size": 1, "dp_size": 1},
    }
    topology[side]["dp_size"] = size
    tp_size = topology[side]["tp_size"]
    kv = KVTransferConfig(
        kv_connector=connector,
        kv_role=role,
        kv_buffer_device="cpu",
        kv_connector_extra_config=deepcopy(topology),
    )
    # Exercise the real independent-rank transition without starting a distributed runtime.
    parallel = object.__new__(ParallelConfig)
    parallel.nnodes = 1
    parallel.node_rank = 0
    parallel.tensor_parallel_size = tp_size
    parallel.data_parallel_size = size
    parallel.data_parallel_size_local = size
    config = SimpleNamespace(
        kv_transfer_config=kv, parallel_config=parallel, model_config=SimpleNamespace(is_moe=False)
    )
    check_kv_extra_config(config)

    def run_replica(*, vllm_config, dp_rank, local_dp_rank):
        parallel.data_parallel_index = dp_rank
        parallel.data_parallel_rank_local = local_dp_rank
        parallel.reconfigure_for_independent_dp_rank()
        check_kv_extra_config(deepcopy(vllm_config))
        check_kv_extra_config(vllm_config)

    monkeypatch.setattr(_engine_core_patch, "init_ascend_config", MagicMock())
    monkeypatch.setattr(_engine_core_patch, "_patch_dp_engine_core_proc", MagicMock())
    monkeypatch.setattr(_engine_core_patch, "_OriginalRunEngineCore", run_replica)
    _engine_core_patch._run_engine_core_patch_func(vllm_config=config, dp_rank=rank, local_dp_rank=rank)
    assert parallel.data_parallel_size == 1
    assert config.kv_transfer_config.kv_connector_extra_config == topology
    assert kv.kv_connector_extra_config == topology

    # A separate DP=1 instance reusing the input must reject the larger topology.
    single = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1, tensor_parallel_size=tp_size), kv_transfer_config=kv
    )
    with pytest.raises(ValueError, match=f"Expected 1, but got {size}"):
        check_kv_extra_config(single)

    invalid_dp = deepcopy(config)
    invalid_dp.kv_transfer_config.kv_connector_extra_config[side]["dp_size"] = 1
    with pytest.raises(ValueError, match=f"Expected {size}, but got 1"):
        check_kv_extra_config(invalid_dp)

    invalid_tp = deepcopy(config)
    invalid_tp.kv_transfer_config.kv_connector_extra_config[side]["tp_size"] = 1 if tp_size == 2 else 2
    with pytest.raises(ValueError, match="conflicting tensor parallel size"):
        check_kv_extra_config(invalid_tp)


@pytest.mark.parametrize(
    "size,is_moe,extra",
    [
        (1, False, {"decode": {"dp_size": 1}}),
        (2, True, {"decode": {"dp_size": 2}}),
        (2, False, {"decode": {"tp_size": 1}}),
        (2, False, {"prefill": {"dp_size": 4}}),
    ],
)
def test_skip_replica_kv_copy_when_not_needed(monkeypatch, size, is_moe, extra):
    kv = KVTransferConfig(kv_connector="ExampleConnector", kv_role="kv_consumer", kv_connector_extra_config=extra)
    config = SimpleNamespace(
        kv_transfer_config=kv,
        parallel_config=SimpleNamespace(data_parallel_size=size, tensor_parallel_size=1),
        model_config=SimpleNamespace(is_moe=is_moe),
    )
    monkeypatch.setattr(_engine_core_patch, "init_ascend_config", MagicMock())
    monkeypatch.setattr(_engine_core_patch, "_patch_dp_engine_core_proc", MagicMock())
    monkeypatch.setattr(_engine_core_patch, "_OriginalRunEngineCore", MagicMock())
    _engine_core_patch._run_engine_core_patch_func(vllm_config=config)
    assert config.kv_transfer_config is kv
    check_kv_extra_config(config)
