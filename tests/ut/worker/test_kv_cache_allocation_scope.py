# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.device_allocator.sleep_mode_backend import CaMemBackend
from vllm_ascend.worker.worker import NPUWorker


def test_kv_wake_does_not_run_model_runner_recovery() -> None:
    model = torch.nn.Module()
    model.register_buffer("_k_scale", torch.tensor(0.5))
    model.register_buffer("_v_scale", torch.tensor(0.25))

    class Runner:
        def __init__(self) -> None:
            self.model = model
            self.recovery_calls = 0

        def post_kv_cache_wake_up(self) -> None:
            self.recovery_calls += 1
            self.model.get_buffer("_k_scale").fill_(1.0)
            self.model.get_buffer("_v_scale").fill_(1.0)

    runner = Runner()
    worker = object.__new__(NPUWorker)
    worker.model_runner = runner
    worker.vllm_config = SimpleNamespace(model_config=SimpleNamespace(enable_nccl_comm_suspend=False))
    worker._extra_cleanup_pending = False
    worker._sleep_mode_backend = CaMemBackend(MagicMock())

    with patch.object(worker, "synchronize_device"):
        worker.wake_up(tags=["kv_cache"])

    assert runner.recovery_calls == 0
    assert model.get_buffer("_k_scale").item() == 0.5
    assert model.get_buffer("_v_scale").item() == 0.25


@pytest.mark.parametrize("level", [1, 2])
def test_sleep_keeps_hadamard_buffer_in_place(monkeypatch, level) -> None:
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda: (100, 200))
    config = SimpleNamespace(rl_config=SimpleNamespace(enabled=False, sleep_mode_extra_cleanup=False))
    monkeypatch.setattr("vllm_ascend.worker.worker.get_ascend_config", lambda: config)

    hadamard = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    model = torch.nn.Module()
    buffer = hadamard.clone()
    model.register_buffer("_dsa_hadamard", buffer)
    worker = object.__new__(NPUWorker)
    worker.model_config = SimpleNamespace(
        sleep_preserve_parameter_names=[],
        sleep_mode_backend="camem",
        enable_nccl_comm_suspend=False,
    )

    worker.vllm_config = SimpleNamespace(model_config=worker.model_config)
    worker.model_runner = SimpleNamespace(
        model=model,
        get_draft_model=lambda: None,
    )
    worker._extra_cleanup_pending = False
    worker._sleep_mode_backend = MagicMock(spec=CaMemBackend)

    worker.sleep(level=level)

    assert not hasattr(worker, "_sleep_saved_buffers")
    assert model.get_buffer("_dsa_hadamard") is buffer
    assert torch.equal(buffer, hadamard)
    worker.sleep_mode_backend.suspend.assert_called_once_with(set())
