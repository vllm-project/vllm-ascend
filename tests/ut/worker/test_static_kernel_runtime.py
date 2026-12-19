# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.distributed.distributed_c10d import _world
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed.utils import init_gloo_process_group
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

from vllm_ascend.worker import worker as worker_module


@pytest.fixture
def stateless_group():
    group = init_gloo_process_group(
        torch.distributed.PrefixStore("static_kernel_test", torch.distributed.HashStore()),
        0,
        1,
        timedelta(seconds=5),
    )
    try:
        yield group
    finally:
        group.shutdown()


@pytest.mark.parametrize("needs_capture", [False, True])
@pytest.mark.parametrize("capture_fails", [False, True])
def test_capture_uses_manager_method_and_restores_group(monkeypatch, stateless_group, needs_capture, capture_fails):
    # Use the upstream manager's actual method, not a mock that accepts both APIs.
    manager = object.__new__(CudaGraphManager)
    manager._capture_descs = {CUDAGraphMode.FULL: [object()]} if needs_capture else {}
    manager.static_kernel_compile_group = None
    assert manager.needs_capture() is needs_capture

    def capture():
        assert manager.static_kernel_compile_group is (stateless_group if needs_capture else None)
        if capture_fails:
            raise RuntimeError("capture failed")
        return 123

    runner = SimpleNamespace(cudagraph_manager=manager, capture_model=Mock(side_effect=capture))
    worker = SimpleNamespace(
        _static_kernel_runtime_initialized=True,
        _static_kernel_compile_group=None,
        model_runner=runner,
        vllm_config=SimpleNamespace(compilation_config=SimpleNamespace(mode=CompilationMode.NONE)),
    )
    monkeypatch.setattr(worker_module, "get_ascend_config", lambda: SimpleNamespace(ascend_compilation_config=object()))
    monkeypatch.setattr(worker_module, "create_static_kernel_batch_group", lambda *args: stateless_group)
    if capture_fails:
        with pytest.raises(RuntimeError, match="capture failed"):
            worker_module.NPUWorker._capture_model(worker)
    else:
        assert worker_module.NPUWorker._capture_model(worker) == 123
    runner.capture_model.assert_called_once_with()
    assert manager.static_kernel_compile_group is None
    assert worker._static_kernel_compile_group is stateless_group


def test_release_shuts_down_unregistered_group(monkeypatch, stateless_group):
    assert stateless_group not in _world.pg_map
    initialized = torch.distributed.is_initialized()
    release = Mock()
    monkeypatch.setattr(worker_module, "release_static_kernels", release)
    monkeypatch.setattr(worker_module, "get_world_group", Mock(side_effect=AssertionError("must use dedicated group")))
    worker = SimpleNamespace(_static_kernel_runtime_initialized=True, _static_kernel_compile_group=stateless_group)
    worker_module.NPUWorker._release_static_kernel_runtime(worker)
    release.assert_called_once_with()
    assert not worker._static_kernel_runtime_initialized
    assert worker._static_kernel_compile_group is None
    assert torch.distributed.is_initialized() == initialized


def test_release_preserves_installation_when_peer_graph_release_times_out(monkeypatch):
    group = Mock(spec=torch.distributed.ProcessGroup)
    group.rank.return_value = 0
    group.barrier.return_value.wait.side_effect = RuntimeError("peer timed out")
    release = Mock()
    monkeypatch.setattr(worker_module, "release_static_kernels", release)
    worker = SimpleNamespace(_static_kernel_runtime_initialized=True, _static_kernel_compile_group=group)
    worker_module.NPUWorker._release_static_kernel_runtime(worker)
    release.assert_not_called()
    group.shutdown.assert_called_once_with()
    assert worker._static_kernel_runtime_initialized
    assert worker._static_kernel_compile_group is None
