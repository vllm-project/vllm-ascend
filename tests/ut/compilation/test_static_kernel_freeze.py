# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.config.compilation import CUDAGraphMode

_installed_stub_names: tuple[str, ...] = ()
try:
    from npugraph_ex._acl_concrete_graph.static_kernel import _set_static_kernel_blacklist  # noqa: F401
except ImportError:

    class _StaticKernelStub(ModuleType):
        _set_static_kernel_blacklist = MagicMock()

    _installed_stub_names = (
        "npugraph_ex",
        "npugraph_ex._acl_concrete_graph",
        "npugraph_ex._acl_concrete_graph.static_kernel",
    )
    sys.modules.setdefault("npugraph_ex", ModuleType("npugraph_ex"))
    sys.modules.setdefault("npugraph_ex._acl_concrete_graph", ModuleType("npugraph_ex._acl_concrete_graph"))
    sys.modules["npugraph_ex._acl_concrete_graph.static_kernel"] = _StaticKernelStub(
        "npugraph_ex._acl_concrete_graph.static_kernel"
    )

from vllm_ascend.compilation import static_kernel as sk  # noqa: E402
from vllm_ascend.compilation.compiler_interface import _configure_backend  # noqa: E402

for _name in _installed_stub_names:
    sys.modules.pop(_name, None)


@pytest.fixture(autouse=True)
def _reset_freeze_state():
    sk.reset_static_kernel_compilation_state()
    yield
    sk.reset_static_kernel_compilation_state()


def _make_codegen_kernel(sym_range: list[int]):
    """Mirror npugraph_ex codegen: module globals hold compile_configs & acl_graph."""
    compiled_shapes: list[int] = []
    compile_configs = {
        "force_eager": True,
        "static_kernel_compile": True,
        "_vllm_aclnn_static_kernel_sym_range": list(sym_range),
    }

    class _FakeAclGraph:
        def __init__(self, config: dict):
            self._config = config
            self.compiled_shape: set[int] = set()

        @property
        def config(self) -> dict:
            return self._config

        def __call__(self, num_tokens: int) -> int:
            if self.config.get("force_eager", False):
                if self.config.get("static_kernel_compile", False):
                    if num_tokens not in self.compiled_shape and num_tokens in self.config[
                        "_vllm_aclnn_static_kernel_sym_range"
                    ]:
                        self.compiled_shape.add(num_tokens)
                        compiled_shapes.append(num_tokens)
            return num_tokens

    acl_graph = _FakeAclGraph(compile_configs)
    ns = {"compile_configs": compile_configs, "acl_graph": acl_graph}
    exec("def kernel(num_tokens):\n    return acl_graph(num_tokens)\n", ns)
    return ns["kernel"], compile_configs, acl_graph, compiled_shapes


class _FakeCompiledFxGraph:
    def __init__(self, runner=None, config=None, run_kernel=None):
        self.runner = runner
        self.config = config
        self.run_kernel = run_kernel

    def __call__(self, num_tokens: int) -> int:
        target = self.run_kernel or self.runner
        return target(num_tokens)


def test_freeze_disarms_codegen_and_prevents_runtime_recompile():
    kernel, compile_configs, acl_graph, compiled_shapes = _make_codegen_kernel([3, 4, 6, 8])
    graph = _FakeCompiledFxGraph(run_kernel=kernel)
    sk.register_static_kernel_compiled_graph(graph)

    # During startup capture: target captures multiples of 3 -> compiles 3 and 6.
    assert graph(3) == 3
    assert graph(6) == 6
    assert compiled_shapes == [3, 6]

    # Freeze after capture_model() finishes.
    disarmed = sk.freeze_static_kernel_compilation()
    assert disarmed == 1
    assert sk.is_static_kernel_compilation_frozen() is True
    assert compile_configs["static_kernel_compile"] is False
    assert acl_graph.config["static_kernel_compile"] is False

    # Live serving mixed-batch eager step hits leaked draft size 4 / 8 -> must NOT recompile.
    assert graph(4) == 4
    assert graph(8) == 8
    assert compiled_shapes == [3, 6]


def test_freeze_disarms_cached_load_artifacts_and_non_codegen_and_lazy_graphs():
    # 1) Cached load_artifacts(): _CompiledFxGraph(kernel) puts kernel in .runner, .run_kernel=None.
    cached_kernel, cached_cfg, _, cached_compiled = _make_codegen_kernel([4, 8])
    cached_graph = _FakeCompiledFxGraph(runner=cached_kernel, config=None, run_kernel=None)

    # 2) Non-codegen AclConcreteGraph fallback: runner._aclgraph_manager._config
    acl_mgr = SimpleNamespace(_config={"force_eager": True, "static_kernel_compile": True})
    non_codegen = _FakeCompiledFxGraph(runner=SimpleNamespace(_aclgraph_manager=acl_mgr))

    # 3) Lazy graph not yet invoked before capture_model() ends: CompilerConfig.static_kernel_compile
    lazy_cfg = SimpleNamespace(static_kernel_compile=True)
    lazy_graph = _FakeCompiledFxGraph(runner=SimpleNamespace(config=lazy_cfg), config=lazy_cfg, run_kernel=None)

    for g in (cached_graph, non_codegen, lazy_graph):
        sk.register_static_kernel_compiled_graph(g)

    assert sk.freeze_static_kernel_compilation() == 3
    assert cached_cfg["static_kernel_compile"] is False
    assert cached_graph(4) == 4
    assert cached_compiled == []
    assert acl_mgr._config["static_kernel_compile"] is False
    assert lazy_cfg.static_kernel_compile is False


def test_late_compile_and_late_registration_stay_disarmed_until_reset():
    sk.freeze_static_kernel_compilation()

    # Late _configure_backend() must not arm static_kernel_compile.
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.PIECEWISE,
            cudagraph_capture_sizes=[16, 32],
        ),
    )
    ascend_cc = SimpleNamespace(enable_static_kernel=True, enable_super_kernel=True)
    options: dict = {}
    _configure_backend(SimpleNamespace(), ascend_cc, vllm_config, lambda _c, p: options.update(p["options"]))
    assert "static_kernel_compile" not in options

    # Late register_static_kernel_compiled_graph() disarms immediately.
    late_kernel, late_cfg, _, late_compiled = _make_codegen_kernel([4])
    late_graph = _FakeCompiledFxGraph(run_kernel=late_kernel)
    sk.register_static_kernel_compiled_graph(late_graph)
    assert late_cfg["static_kernel_compile"] is False
    assert late_graph(4) == 4
    assert late_compiled == []

    # Reset re-arms cleanly for a subsequent lifecycle.
    sk.reset_static_kernel_compilation_state()
    assert sk.is_static_kernel_compilation_frozen() is False


def test_freeze_tracks_non_weakrefable_slotted_graph_and_clears_registry():
    class _SlottedGraph:
        __slots__ = ("run_kernel",)

        def __init__(self, run_kernel):
            self.run_kernel = run_kernel

    kernel, cfg, _, compiled = _make_codegen_kernel([4, 8])
    slotted = _SlottedGraph(kernel)
    sk.register_static_kernel_compiled_graph(slotted)

    assert sk.freeze_static_kernel_compilation() == 1
    assert cfg["static_kernel_compile"] is False
    assert sk._tracked_compiled_graphs == {}
    assert kernel(4) == 4
    assert compiled == []


def test_initialize_static_kernel_runtime_preserves_multi_compiler_graphs(monkeypatch):
    """Speculative decoding invokes AscendCompiler.initialize_cache() separately
    for the target backbone and the draft/MTP head. Re-entering
    initialize_static_kernel_runtime() must preserve previously registered graphs
    so freeze_static_kernel_compilation() disarms all of them."""
    stub_pkg = ModuleType("npugraph_ex")
    stub_sub = ModuleType("npugraph_ex._acl_concrete_graph")
    stub_sk = ModuleType("npugraph_ex._acl_concrete_graph.static_kernel")
    stub_sk._set_static_kernel_blacklist = MagicMock()
    monkeypatch.setitem(sys.modules, "npugraph_ex", stub_pkg)
    monkeypatch.setitem(sys.modules, "npugraph_ex._acl_concrete_graph", stub_sub)
    monkeypatch.setitem(sys.modules, "npugraph_ex._acl_concrete_graph.static_kernel", stub_sk)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")

    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            local_world_size=1,
            data_parallel_size_local=1,
            data_parallel_external_lb=False,
        )
    )

    backbone_kernel, backbone_cfg, _, backbone_compiled = _make_codegen_kernel([3, 6, 10])
    draft_kernel, draft_cfg, _, draft_compiled = _make_codegen_kernel([1, 2, 10])
    backbone_graph = _FakeCompiledFxGraph(run_kernel=backbone_kernel)
    draft_graph = _FakeCompiledFxGraph(run_kernel=draft_kernel)

    # 1) Target backbone initializes runtime & compiles/registers its graph.
    sk.initialize_static_kernel_runtime(vllm_config)
    sk.register_static_kernel_compiled_graph(backbone_graph)
    assert backbone_graph(3) == 3
    assert backbone_graph(6) == 6

    # 2) Draft/MTP head initializes runtime & compiles/registers its graph.
    sk.initialize_static_kernel_runtime(vllm_config)
    sk.register_static_kernel_compiled_graph(draft_graph)
    assert draft_graph(1) == 1
    assert draft_graph(2) == 2

    # 3) Freeze after capture_model() must disarm BOTH backbone and draft graphs.
    assert sk.freeze_static_kernel_compilation() == 2
    assert backbone_cfg["static_kernel_compile"] is False
    assert draft_cfg["static_kernel_compile"] is False
    assert sk._tracked_compiled_graphs == {}

    # 4) Live mixed-batch eager step at draft-only token count (10) must not compile.
    assert backbone_graph(10) == 10
    assert draft_graph(10) == 10
    assert backbone_compiled == [3, 6]
    assert draft_compiled == [1, 2]

    # 5) A subsequent worker initialization unfreezes cleanly for a new lifecycle.
    sk.initialize_static_kernel_runtime(vllm_config)
    assert sk.is_static_kernel_compilation_frozen() is False



