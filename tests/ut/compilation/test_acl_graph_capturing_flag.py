# SPDX-License-Identifier: Apache-2.0
"""Regression tests for restoring forward_context.capturing after ACLGraph capture."""

from __future__ import annotations

import contextlib
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_modules_with_stubs(forward_context):
    saved = {}

    def install(name: str, mod: types.ModuleType):
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod

    class _FakeMode:
        NONE = "NONE"
        FULL = "FULL"
        PIECEWISE = "PIECEWISE"

    class _FakeTensor:
        pass

    class _FakeStream:
        pass

    class _FakeCUDAGraphOptions:
        def __init__(self, debug_log_enable=False, gc_disable=False, weak_ref_output=False):
            self.debug_log_enable = debug_log_enable
            self.gc_disable = gc_disable
            self.weak_ref_output = weak_ref_output

    class _FakeUpdatableGraph:
        def __init__(self):
            self.tasks = []

        def super_kernel_optimize(self):
            pass

    @contextlib.contextmanager
    def _fake_npu_graph(*_args, **_kwargs):
        yield

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = _FakeTensor
    torch_mod.npu = SimpleNamespace(
        graph=_fake_npu_graph,
        current_stream=lambda: SimpleNamespace(synchronize=lambda: None),
        NPUGraph=object,
        Stream=_FakeStream,
    )
    install("torch", torch_mod)

    tqdm_mod = types.ModuleType("tqdm")
    tqdm_mod.tqdm = lambda it, **_kw: it
    install("tqdm", tqdm_mod)

    class _FakeOffloader:
        def sync_prev_onload(self):
            pass

        def join_after_forward(self):
            pass

    class _FakeBreakableBase:
        def __init__(self, runnable, vllm_config, key_fn=None):
            self.runnable = runnable
            self.vllm_config = vllm_config
            self.key_fn = key_fn

        def _capture(self, entry, args, kwargs):
            return self.runnable(*args, **kwargs)

        def _replay(self, entry, args, kwargs):
            return entry.output

    vllm_stubs = {
        "vllm": {},
        "vllm.envs": {"VLLM_LOGGING_LEVEL": "INFO"},
        "vllm.compilation": {},
        "vllm.compilation.counter": {"compilation_counter": SimpleNamespace(num_cudagraph_captured=0)},
        "vllm.compilation.cuda_graph": {"CUDAGraphOptions": _FakeCUDAGraphOptions},
        "vllm.compilation.breakable_cudagraph": {"BreakableCUDAGraphWrapper": _FakeBreakableBase},
        "vllm.config": {"CUDAGraphMode": _FakeMode, "VllmConfig": object},
        "vllm.distributed": {},
        "vllm.distributed.parallel_state": {"is_global_first_rank": lambda: True},
        "vllm.forward_context": {
            "BatchDescriptor": object,
            "get_forward_context": lambda: forward_context,
            "is_forward_context_available": lambda: True,
        },
        "vllm.logger": {"logger": SimpleNamespace(debug=lambda *a, **k: None, info_once=lambda *a, **k: None)},
        "vllm.platforms": {"current_platform": SimpleNamespace(get_global_graph_pool=lambda: None)},
        "vllm.model_executor": {},
        "vllm.model_executor.offloader": {},
        "vllm.model_executor.offloader.base": {"get_offloader": lambda: _FakeOffloader()},
    }
    for name, attrs in vllm_stubs.items():
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        install(name, m)

    ascend_cfg = SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_super_kernel=False))
    pkg_va = types.ModuleType("vllm_ascend")
    pkg_va.__path__ = [str(_REPO_ROOT / "vllm_ascend")]
    install("vllm_ascend", pkg_va)
    pkg_comp = types.ModuleType("vllm_ascend.compilation")
    pkg_comp.__path__ = [str(_REPO_ROOT / "vllm_ascend" / "compilation")]
    install("vllm_ascend.compilation", pkg_comp)

    cfg_mod = types.ModuleType("vllm_ascend.ascend_config")
    cfg_mod.get_ascend_config = lambda: ascend_cfg
    install("vllm_ascend.ascend_config", cfg_mod)

    fctx_mod = types.ModuleType("vllm_ascend.ascend_forward_context")
    fctx_mod._EXTRA_CTX = SimpleNamespace(is_draft_model=False)
    install("vllm_ascend.ascend_forward_context", fctx_mod)

    utils_mod = types.ModuleType("vllm_ascend.utils")
    utils_mod.super_kernel_scope = lambda *_a, **_k: contextlib.nullcontext()
    utils_mod.weak_ref_tensors = lambda x: x
    install("vllm_ascend.utils", utils_mod)

    ug_mod = types.ModuleType("vllm_ascend.compilation.updatable_graph")
    ug_mod.ContextSource = object
    ug_mod.SharedSource = object
    ug_mod.UpdatableGraph = _FakeUpdatableGraph
    install("vllm_ascend.compilation.updatable_graph", ug_mod)

    acl_spec = importlib.util.spec_from_file_location(
        "vllm_ascend.compilation.acl_graph",
        _REPO_ROOT / "vllm_ascend" / "compilation" / "acl_graph.py",
    )
    acl_mod = importlib.util.module_from_spec(acl_spec)
    install("vllm_ascend.compilation.acl_graph", acl_mod)
    acl_spec.loader.exec_module(acl_mod)

    brk_spec = importlib.util.spec_from_file_location(
        "vllm_ascend.compilation.breakable_aclgraph",
        _REPO_ROOT / "vllm_ascend" / "compilation" / "breakable_aclgraph.py",
    )
    brk_mod = importlib.util.module_from_spec(brk_spec)
    install("vllm_ascend.compilation.breakable_aclgraph", brk_mod)
    brk_spec.loader.exec_module(brk_mod)

    def cleanup():
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig

    return acl_mod, brk_mod, _FakeMode, cleanup


def test_acl_graph_wrapper_restores_capturing_on_success_and_error():
    fctx = SimpleNamespace(cudagraph_runtime_mode="PIECEWISE", batch_descriptor="b1", capturing=False)
    acl_mod, _, mode_cls, cleanup = _load_modules_with_stubs(fctx)
    try:
        seen_during_capture = []

        def runnable():
            seen_during_capture.append(fctx.capturing)
            return "ok"

        vllm_cfg = SimpleNamespace(
            compilation_config=SimpleNamespace(cudagraph_copy_inputs=False),
            speculative_config=None,
        )
        wrapper = acl_mod.ACLGraphWrapper(runnable, vllm_cfg, runtime_mode=mode_cls.PIECEWISE)
        assert wrapper() == "ok"
        assert seen_during_capture == [True]
        assert fctx.capturing is False

        def failing_runnable():
            assert fctx.capturing is True
            raise RuntimeError("boom during capture")

        fctx.batch_descriptor = "b2"
        wrapper_fail = acl_mod.ACLGraphWrapper(failing_runnable, vllm_cfg, runtime_mode=mode_cls.PIECEWISE)
        with pytest.raises(RuntimeError, match="boom during capture"):
            wrapper_fail()
        assert fctx.capturing is False
    finally:
        cleanup()


def test_breakable_aclgraph_restores_capturing_on_success_and_error():
    fctx = SimpleNamespace(cudagraph_runtime_mode="FULL", batch_descriptor="b1", capturing=False)
    _, brk_mod, _, cleanup = _load_modules_with_stubs(fctx)
    try:
        seen_during_capture = []

        def runnable():
            seen_during_capture.append(fctx.capturing)
            return "captured"

        wrapper = brk_mod.BreakableACLGraphWrapper(runnable, vllm_config=SimpleNamespace())
        assert wrapper._capture(SimpleNamespace(capture=None), (), {}) == "captured"
        assert seen_during_capture == [True]
        assert fctx.capturing is False

        def failing_runnable():
            assert fctx.capturing is True
            raise RuntimeError("capture failure")

        wrapper_fail = brk_mod.BreakableACLGraphWrapper(failing_runnable, vllm_config=SimpleNamespace())
        with pytest.raises(RuntimeError, match="capture failure"):
            wrapper_fail._capture(SimpleNamespace(capture=None), (), {})
        assert fctx.capturing is False
    finally:
        cleanup()
