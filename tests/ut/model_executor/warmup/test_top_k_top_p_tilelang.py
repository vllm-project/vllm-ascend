# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_ascend.ops.tilelang import top_k_top_p_sampler as sampler

_DEVICE = torch.device("cpu", 0)


@pytest.fixture
def runtime(monkeypatch):
    npu = MagicMock()
    npu.current_device.return_value = 0
    npu.is_current_stream_capturing.return_value = False
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(sampler, "_sampling_enabled", lambda: True)
    monkeypatch.setattr(sampler.TopKTopPKernel, "_by_device", {})

    # Model the lazy JITImpl protocol. Resolving an executor must not launch it.
    jit = MagicMock()
    jit._kernel_cache = {}
    jit.func.parse_args.side_effect = lambda *args: (args, {})
    jit.compile.side_effect = lambda *args: Mock()

    def resolve(*args):
        if args not in jit._kernel_cache:
            jit._kernel_cache[args] = jit.compile(*args)
        return jit._kernel_cache[args]

    jit.side_effect = resolve
    factory = Mock(return_value=jit)
    module = SimpleNamespace(make_top_k_top_p_jit=factory, supports_vocab_size=lambda size: size % 64 == 0)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang.top_k_top_p", module)
    return npu, factory, jit


@pytest.mark.parametrize("has_sampler,enabled", [(False, True), (True, False), (True, True)])
def test_worker_configures_filter_automatically(runtime, monkeypatch, has_sampler, enabled):
    import importlib

    from tests.ut.model_executor.warmup.helpers import make_mock_worker

    _, factory, jit = runtime
    worker = make_mock_worker(enable_jit_warmup=enabled)
    runner = worker.model_runner
    runner.sampler = object() if has_sampler else None
    runner.device, runner.vocab_size = _DEVICE, 64
    kw = importlib.import_module("vllm_ascend.model_executor.warmup.kernel_warmup")
    monkeypatch.setattr(kw, "HAS_TILELANG", True)
    monkeypatch.setattr(kw, "HAS_TRITON", True)
    kw.kernel_warmup(worker)
    kw.kernel_warmup(worker)
    assert len(runner.jit_warmup_registry) == int(has_sampler and enabled)
    kernel = sampler.TopKTopPKernel._by_device.get(_DEVICE)
    assert (kernel is not None) is has_sampler
    if has_sampler and enabled:
        factory.assert_called_once_with()
        assert jit.compile.call_count == 3
    else:
        factory.assert_not_called()
        if kernel is not None:
            kernel.run(torch.zeros(1, 64), torch.tensor([4], dtype=torch.int32), None)
            assert jit.compile.call_count == 1


def test_registry_links_without_launching(runtime, monkeypatch):
    npu, factory, jit = runtime
    registry = JitWarmupRegistry(None)
    with monkeypatch.context() as guard:
        guard.setattr(torch, "empty", Mock(side_effect=AssertionError("warmup allocated a tensor")))
        kernel = sampler.configure_top_k_top_p(_DEVICE, 64, registry)
        assert sampler.configure_top_k_top_p(_DEVICE, 64, registry) is kernel
        assert len(registry) == 1
        factory.assert_not_called()
        registry.warmup()
        registry.warmup()
    assert jit.compile.call_count == 3
    assert len(kernel._compiled_cache) == 3
    assert kernel._disabled is None
    for mode, executor in kernel._compiled_cache.items():
        assert executor is jit._kernel_cache[(64, *mode)]
        executor.adapter.get_exportable_executable.return_value.jit.assert_called_once_with()
        executor.assert_not_called()
    npu.current_stream.assert_not_called()
    for rows in (1, 6, 384):
        kernel.run(torch.zeros(rows, 64), None, torch.full((rows,), 0.95))
    assert kernel._compiled_cache[(True, False)].call_count == 3
    assert jit.compile.call_count == 3


def test_profile_registration_and_vocabulary_change(runtime):
    _, _, jit = runtime
    kernel = sampler.configure_top_k_top_p(_DEVICE, 64)
    kernel.run(torch.zeros(1, 64), torch.tensor([4], dtype=torch.int32), torch.tensor([0.9]))
    registry = JitWarmupRegistry(None)
    assert sampler.configure_top_k_top_p(_DEVICE, 64, registry) is kernel
    assert len(kernel.get_warmup_keys()) == 2
    registry.warmup()
    assert jit.compile.call_count == 3
    kernel._compiled_cache[(True, True)].adapter.get_exportable_executable.assert_not_called()
    other = sampler.configure_top_k_top_p(_DEVICE, 128, registry)
    assert other is not kernel and not kernel.get_warmup_keys()
    assert len(other.get_warmup_keys()) == 3
    sampler.configure_top_k_top_p(_DEVICE, 65, registry)
    registry.warmup()
    assert jit.compile.call_count == 3


def test_host_link_failure_can_retry_with_loaded_module(runtime):
    _, _, jit = runtime
    registry = JitWarmupRegistry(None)
    kernel = sampler.configure_top_k_top_p(_DEVICE, 64, registry)
    executor = Mock()
    jit.compile.side_effect = lambda *args: executor
    executor.adapter.get_exportable_executable.return_value.jit.side_effect = RuntimeError("host link failed")
    with pytest.raises(RuntimeError, match="host link failed"):
        registry.warmup()
    assert not kernel._compiled_cache
    executor.adapter.get_exportable_executable.return_value = object()
    registry.warmup()
    assert len(kernel._compiled_cache) == 3
    executor.assert_not_called()


def test_wrong_device_and_first_launch_failure(runtime):
    npu, _, jit = runtime
    kernel = sampler.configure_top_k_top_p(_DEVICE, 64)
    args = torch.zeros(1, 64), None, torch.full((1,), 0.95)
    npu.current_device.return_value = 1
    with pytest.raises(RuntimeError, match="separate TileLang"):
        kernel.run(*args)
    jit.compile.assert_not_called()
    npu.current_device.return_value = 0
    executor = Mock(side_effect=[RuntimeError("launch failed"), None])
    jit.compile.side_effect = lambda *args: executor
    with pytest.raises(RuntimeError, match="launch failed"):
        kernel.run(*args)
    assert not kernel._compiled_cache
    kernel.run(*args)
    assert kernel._compiled_cache[(True, False)] is executor


def test_cold_trace_does_not_initialize_the_factory(runtime):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    _, factory, jit = runtime
    kernel = sampler.configure_top_k_top_p(_DEVICE, 64)
    # CPU tensors drop the explicit index. Use the same owner for both keys.
    kernel._by_device[torch.device("cpu")] = kernel
    with FakeTensorMode():
        fake = sampler.try_apply_top_k_top_p(torch.zeros(8, 64), torch.ones(8, dtype=torch.int32), None)
        assert isinstance(fake, FakeTensor)
    factory.assert_not_called()
    assert kernel._disabled is None
    compiled = torch.compile(sampler.try_apply_top_k_top_p, backend="eager", fullgraph=True)
    out = compiled(torch.zeros(1, 64), torch.tensor([4], dtype=torch.int32), None)
    assert out.shape == (1, 64)
    assert jit.compile.call_count == 1


@pytest.mark.parametrize("missing", [None, "triton", "tilelang", "tile_kernels", "dispatcher", "hardware"])
def test_registration_guards(monkeypatch, missing):
    from vllm_ascend import triton_kernel_overrides

    profile = SimpleNamespace(supports=lambda _: missing != "hardware")
    monkeypatch.setattr(sampler, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(sampler, "HAS_TRITON", missing != "triton")
    monkeypatch.setattr(sampler, "HAS_TILELANG", missing != "tilelang")
    monkeypatch.setattr(sampler, "find_spec", lambda name: None if name == missing else object())
    monkeypatch.setattr(triton_kernel_overrides, "kernels_registered", lambda: missing != "dispatcher")
    assert sampler._sampling_enabled() is (missing is None)
