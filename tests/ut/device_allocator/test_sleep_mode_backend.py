# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for the Ascend sleep-mode backend."""

from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
from vllm.device_allocator.sleep_mode_backend import SleepModeBackendFactory

from vllm_ascend.device_allocator.sleep_mode_backend import CaMemBackend

SLEEP_TAGS = ("weights", "runtime", "cudagraph")


@pytest.fixture
def allocator(monkeypatch):
    import vllm_ascend.device_allocator.sleep_mode_backend as backend_module

    mock_allocator = MagicMock()
    monkeypatch.setattr(backend_module.CaMemAllocator, "get_instance", lambda: mock_allocator)
    return mock_allocator


def test_backend_suspend_forwards_discardable(allocator):
    backend = CaMemBackend()

    backend.suspend({0x1000, 0x2000})

    allocator.sleep.assert_called_once_with(SLEEP_TAGS, {0x1000, 0x2000}, keep_graphs_resident=False)
    assert backend.state() == "SUSPENDED"


def test_backend_suspend_defaults_to_no_discardable(allocator):
    backend = CaMemBackend()

    backend.suspend()

    allocator.sleep.assert_called_once_with(SLEEP_TAGS, (), keep_graphs_resident=False)


def test_backend_resume_and_discard(allocator):
    backend = CaMemBackend()

    backend.resume(["weights"])
    allocator.wake_up.assert_called_once_with(["weights"])
    assert backend.state() == "RUNNING"

    backend.discard(("kv_cache",))
    allocator.discard.assert_called_once_with(("kv_cache",))
    assert backend.state() == "SUSPENDED"


def test_backend_accepts_allocator_factory(allocator):
    backend = CaMemBackend(lambda: allocator)

    backend.suspend({0x1000})

    allocator.sleep.assert_called_once_with(SLEEP_TAGS, {0x1000}, keep_graphs_resident=False)


def test_backend_registered_with_upstream_factory():
    assert SleepModeBackendFactory.get_backend_class("camem") is CaMemBackend


def test_worker_import_registers_backend():
    import vllm_ascend.worker.worker  # noqa: F401

    assert SleepModeBackendFactory.get_backend_class("camem") is CaMemBackend


def test_factory_creates_camem_backend():
    model_config = SimpleNamespace(sleep_mode_backend="camem")

    backend = SleepModeBackendFactory.create_backend(model_config)

    assert isinstance(backend, CaMemBackend)


def test_staged_resume_uses_standard_tags_and_defers_running(allocator):
    backend = CaMemBackend()
    with backend.staged_resume(final=False):
        backend.resume(["weights"])
    assert backend.state() == "RESUMING"
    with backend.staged_resume(final=True):
        backend.resume(["kv_cache"])
        assert backend.state() == "RESUMING"
    assert backend.state() == "RUNNING"
    assert allocator.wake_up.call_args_list == [call(["weights"]), call(["kv_cache"])]


def test_incomplete_final_resume_stays_unavailable(allocator):
    backend = CaMemBackend()
    allocator.pointer_to_data = {1: SimpleNamespace(is_asleep=True)}
    with pytest.raises(RuntimeError, match="asleep allocations"), backend.staged_resume(final=True):
        backend.resume(None)
    assert backend.state() == "RESUMING"
