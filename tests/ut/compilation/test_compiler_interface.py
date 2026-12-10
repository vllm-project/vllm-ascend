"""Tests for npugraph_ex compilation and static kernel sym_range selection."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.config.compilation import CUDAGraphMode
from vllm.config.utils import Range

_installed_stub_names: tuple[str, ...] = ()
try:
    from npugraph_ex._acl_concrete_graph.static_kernel import _set_static_kernel_blacklist  # noqa: F401
except ImportError:
    # CPU CI has no npugraph_ex (vendored in torch_npu). Temporarily stub
    # the single symbol compiler_interface imports at module level so the
    # sym_range logic stays testable on CPU runners.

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

from vllm_ascend.compilation import compiler_interface  # noqa: E402
from vllm_ascend.compilation.compiler_interface import _configure_backend  # noqa: E402

for _name in _installed_stub_names:
    # Drop the temporary stubs again so importlib.util.find_spec() keeps
    # reporting npugraph_ex as absent for later collectors (a spec-less
    # sys.modules entry makes find_spec raise ValueError).
    sys.modules.pop(_name, None)


def _run_configure_backend(mode, capture_sizes, enable_super_kernel=False):
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=mode,
            cudagraph_capture_sizes=capture_sizes,
        ),
    )
    ascend_compilation_config = SimpleNamespace(
        enable_static_kernel=True,
        enable_super_kernel=enable_super_kernel,
    )
    options = {}

    def process_kwargs_options(config, payload):
        options.update(payload["options"])

    _configure_backend(
        SimpleNamespace(),
        ascend_compilation_config,
        vllm_config,
        process_kwargs_options,
    )
    return options


@pytest.mark.parametrize(
    "mode",
    [
        CUDAGraphMode.PIECEWISE,
        CUDAGraphMode.FULL_AND_PIECEWISE,
    ],
)
def test_sym_range_uses_cudagraph_capture_sizes_under_piecewise(mode):
    """PIECEWISE pieces are captured and replayed exactly at the cudagraph
    capture sizes, so those sizes must form the static kernel sym_range."""
    capture_sizes = [16, 1024, 2048, 4096, 6400, 8192]
    options = _run_configure_backend(mode, capture_sizes)

    assert options["static_kernel_compile"] is True
    assert options["_vllm_aclnn_static_kernel_sym_range"] == capture_sizes


@pytest.mark.parametrize(
    "mode",
    [
        CUDAGraphMode.FULL,
        CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.NONE,
    ],
)
def test_sym_range_uses_decode_batch_sizes_otherwise(mode):
    """Non-piecewise routes keep the original decode batch-size sym_range."""
    with patch(
        "vllm_ascend.compilation.compiler_interface._compute_decode_cudagraph_batch_sizes",
        return_value=[1, 2, 4],
    ) as mock_compute:
        options = _run_configure_backend(mode, [16, 1024])

    assert options["_vllm_aclnn_static_kernel_sym_range"] == [1, 2, 4]
    mock_compute.assert_called_once()


def test_sym_range_covers_split_prefill_and_decode_grids():
    """Newer vllm resolves prefill token sizes and decode request sizes
    separately; under PIECEWISE both grids must enter the sym_range."""
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.PIECEWISE,
            cudagraph_capture_sizes=[4096],
            prefill_cudagraph_capture_token_sizes=[1024, 2048],
            decode_cudagraph_capture_request_sizes=[16, 2048],
        ),
    )
    ascend_compilation_config = SimpleNamespace(enable_static_kernel=True, enable_super_kernel=False)
    captured = {}

    def process_kwargs_options(config, payload):
        captured.update(payload["options"])

    _configure_backend(SimpleNamespace(), ascend_compilation_config, vllm_config, process_kwargs_options)
    assert captured["_vllm_aclnn_static_kernel_sym_range"] == [1024, 2048, 16]


def test_super_kernel_options_enabled():
    options = _run_configure_backend(CUDAGraphMode.PIECEWISE, [16], enable_super_kernel=True)

    assert options["super_kernel_optimize"] is True
    assert options["super_kernel_optimize_options"] == {"dcci_after_kernel_end": [".*"]}


@pytest.mark.parametrize("fail_during_setup", [True, False], ids=["backend-setup", "graph-compile"])
def test_npugraph_ex_compile_keeps_graph_caches_separate_after_failure(monkeypatch, tmp_path, fail_during_setup):
    class FakeNpuFxCompiler:
        def _get_compiled_gm(self, graph, example_inputs):
            return graph

    def backend(graph, example_inputs):
        return FakeNpuFxCompiler()._get_compiled_gm(graph, example_inputs)

    original_get_compiled_gm = FakeNpuFxCompiler._get_compiled_gm
    error = RuntimeError("injected compilation failure")
    first_backend = error if fail_during_setup else MagicMock(side_effect=error)
    nge = ModuleType("npugraph_ex")
    nge.CompilerConfig = SimpleNamespace
    nge.get_npu_backend = MagicMock(side_effect=[first_backend, backend])
    nfx = ModuleType("npugraph_ex.npu_fx_compiler")
    nfx._NpuFxCompiler = FakeNpuFxCompiler
    nge.npu_fx_compiler = nfx
    config_module = ModuleType("npugraph_ex.configs.compiler_config")
    config_module._process_kwargs_options = MagicMock()
    for module in (nge, nfx, config_module):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(compiler_interface.torch, "npu", SimpleNamespace(set_compile_mode=MagicMock()), raising=False)
    monkeypatch.setattr(compiler_interface, "graph_returns_tuple", MagicMock(return_value=True))

    compile_args = {
        "example_inputs": [],
        "compiler_config": {},
        "vllm_config": SimpleNamespace(),
        "ascend_compilation_config": SimpleNamespace(enable_static_kernel=False),
        "compile_range": Range(1, 1),
        "cache_dir": str(tmp_path),
    }
    backbone_key = "backbone/graph.py"
    backbone_cache = tmp_path / backbone_key
    backbone_cache.parent.mkdir()
    backbone_code = "def backbone(): pass\n"
    backbone_cache.write_text(backbone_code, encoding="utf-8")

    with pytest.raises(RuntimeError, match="injected compilation failure"):
        compiler_interface.npugraph_ex_compile(MagicMock(), key=backbone_key, **compile_args)
    method_after_failure = FakeNpuFxCompiler._get_compiled_gm

    draft_key = "dspark_head/graph.py"
    draft_graph = MagicMock()
    draft_code = "def dspark_head(): pass\n"
    draft_graph.get_code.return_value = draft_code
    compiler_interface.npugraph_ex_compile(draft_graph, key=draft_key, **compile_args)

    assert (tmp_path / draft_key).read_text(encoding="utf-8") == draft_code
    assert backbone_cache.read_text(encoding="utf-8") == backbone_code
    assert method_after_failure is original_get_compiled_gm
    assert FakeNpuFxCompiler._get_compiled_gm is original_get_compiled_gm
