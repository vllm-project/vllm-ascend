# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
from unittest.mock import MagicMock

import pytest
import torch

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.tilelang import glm5_hc_boundary as hc


@pytest.mark.parametrize(("dense_quant", "num_keys"), [(False, 12), (True, 17)])
def test_hc_warmup_survives_pruning_and_covers_graph_capture(monkeypatch, dense_quant, num_keys):
    kernel_warmup = importlib.import_module("vllm_ascend.model_executor.warmup.kernel_warmup")
    monkeypatch.setattr(kernel_warmup, "HAS_TILELANG", True)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    kernel = hc._BoundaryKernel()
    monkeypatch.setattr(hc, "_device_kernel", lambda device: kernel)
    jit = MagicMock()
    jit._kernel_cache = {}
    jit.func.parse_args.side_effect = lambda *args: (args, {})
    jit.compile.side_effect = lambda *args: object()
    jit.side_effect = lambda *args: jit._kernel_cache[args]
    monkeypatch.setattr(kernel, "kernel", lambda key: jit)

    registry = make_registry()
    with registry.activate():
        for _ in range(2):
            hc.register_boundary_warmup(20, 1e-5, 1e-6, 1e-4, dense_quant)
    assert kernel_warmup._prune_unlaunchable_registrations(registry) == 0
    registry.warmup()
    assert jit.compile.call_count == num_keys
    jit.assert_not_called()

    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    for tiling in hc._TILINGS:
        for apply_norm in (True, False) if dense_quant else (True,):
            project = kernel.dispatch("project", tiling, 20, 1e-5, 1e-6, 1e-4)
            finish = kernel.dispatch("finish", tiling, 20, 1e-5, 1e-6, 1e-4, apply_norm)
            assert finish.args[3:] == (20, 1e-5, 1e-6, 1e-4, tiling.group, apply_norm)
            for key in (project, finish):
                handle = kernel(key)
                assert handle is jit._kernel_cache[key.args]
                assert kernel(key) is handle
    monkeypatch.setattr(torch.npu, "current_device", lambda: 1)
    with pytest.raises(RuntimeError, match="each NPU worker device"):
        kernel(key)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    with pytest.raises(RuntimeError, match="not warmed"):
        kernel(kernel.CompileKey(stage="project", args=(4096, 256, 32, 64)))
    assert jit.compile.call_count == num_keys

    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    kernel.compile(key)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    assert kernel(key) is jit._kernel_cache[key.args]
    assert kernel(key) is not handle
    assert jit.compile.call_count == num_keys + 1
