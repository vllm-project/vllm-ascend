# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


@pytest.fixture
def worker(monkeypatch):
    from vllm_ascend.worker import worker as worker_module

    worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
    worker.model_config = SimpleNamespace(
        sleep_preserve_parameter_names=["weight"],
        sleep_mode_backend="camem",
        enable_nccl_comm_suspend=False,
    )
    worker.vllm_config = SimpleNamespace(model_config=worker.model_config)
    worker.model_runner = SimpleNamespace(
        model=torch.nn.Linear(2, 2),
        get_draft_model=lambda: None,
    )
    from vllm_ascend.device_allocator.sleep_mode_backend import CaMemBackend

    worker._extra_cleanup_pending = False
    worker._sleep_mode_backend = MagicMock(spec=CaMemBackend)
    worker.sleep_wakeup_manager = MagicMock()
    worker.sleep_wakeup_manager.validate_sleep.return_value = True
    monkeypatch.setattr(worker, "synchronize_device", MagicMock())
    monkeypatch.setattr(torch.accelerator, "synchronize", MagicMock())
    monkeypatch.setattr(
        torch.accelerator,
        "get_memory_info",
        MagicMock(side_effect=[(100, 200), (150, 200), (100, 200), (150, 200)]),
        raising=False,
    )
    monkeypatch.setattr(
        worker_module,
        "get_ascend_config",
        lambda: SimpleNamespace(
            weight_nz_mode=0,
            rl_config=SimpleNamespace(enabled=False, sleep_mode_extra_cleanup=False),
        ),
    )
    return worker


def test_unmatched_pattern_fails_after_cleanup_before_suspend(worker, monkeypatch):
    monkeypatch.setattr(
        "vllm_ascend.worker.worker.get_ascend_config",
        lambda: SimpleNamespace(rl_config=SimpleNamespace(enabled=True, sleep_mode_extra_cleanup=True)),
    )
    worker.model_config.sleep_preserve_parameter_names = ["missing.*"]

    with pytest.raises(ValueError, match="No parameter matches sleep retention: missing"):
        worker.sleep(level=2)

    worker.sleep_wakeup_manager.sleep.assert_called_once_with()
    assert worker._extra_cleanup_pending
    worker.sleep_mode_backend.suspend.assert_not_called()
    assert not worker._kv_cache_suspended


@pytest.mark.parametrize("level", [1, 2])
def test_sleep_discards_only_unpreserved_parameters_and_keeps_buffers(worker, level):
    model = worker.model_runner.model
    hadamard = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    buffer = hadamard.clone()
    model.register_buffer("_dsa_hadamard", buffer)
    expected = {model.bias.untyped_storage().data_ptr()} if level == 2 else set()

    worker.sleep(level=level)

    worker.sleep_mode_backend.suspend.assert_called_once_with(expected)
    assert not hasattr(worker, "_sleep_saved_buffers")
    assert model.get_buffer("_dsa_hadamard") is buffer
    assert torch.equal(buffer, hadamard)


def test_upstream_sleep_flag_runs_ascend_cleanup_once(worker):
    worker.model_config.enable_nccl_comm_suspend = True
    worker.sleep()

    worker.sleep_wakeup_manager.sleep.assert_called_once_with()
    worker.sleep_mode_backend.suspend.assert_called_once()
    assert worker.model_config.enable_nccl_comm_suspend is True


def test_sleep_lifecycle_error_prevents_memory_suspend(worker):
    worker.model_config.enable_nccl_comm_suspend = True
    worker.sleep_wakeup_manager.sleep.side_effect = RuntimeError("teardown failed")

    with pytest.raises(RuntimeError, match="teardown failed"):
        worker.sleep()

    worker.sleep_mode_backend.suspend.assert_not_called()


def test_repeated_sleep_skips_memory_suspend_when_already_asleep(worker):
    worker.model_config.enable_nccl_comm_suspend = True
    worker.sleep_wakeup_manager.validate_sleep.return_value = False

    worker.sleep(level=2)

    worker.sleep_mode_backend.suspend.assert_not_called()
    worker.sleep_wakeup_manager.sleep.assert_not_called()
