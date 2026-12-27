"""Tests for Ascend compiler configuration and graph caching."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.config.utils import Range

from vllm_ascend.ascend_config import AscendCompilationConfig, clear_ascend_config, get_ascend_config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile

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

from vllm_ascend.compilation.compiler_interface import (  # noqa: E402
    AscendCompiler,
    _configure_backend,
    npugraph_ex_compile,
)

for _name in _installed_stub_names:
    # Drop the temporary stubs again so importlib.util.find_spec() keeps
    # reporting npugraph_ex as absent for later collectors (a spec-less
    # sys.modules entry makes find_spec raise ValueError).
    sys.modules.pop(_name, None)


@patch("vllm_ascend.compilation.compiler_interface.torch_npu.__version__", "test", create=True)
def test_compile_without_worker(tmp_path):
    with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
        config = VllmConfig()
        other_config = VllmConfig()
    clear_ascend_config()
    config.additional_config = {"ascend_compilation_config": {"enable_npugraph_ex": "false"}}
    backend = config.parallel_config.all2all_backend
    compiler = AscendCompiler()
    factors = compiler.compile_factors(config)
    assert factors["enable_npugraph_ex"] is False
    assert config.parallel_config.all2all_backend == backend

    # A different ambient config must not override the options already hashed.
    with set_current_vllm_config(other_config):
        compiler.initialize_cache(str(tmp_path))
    assert compiler.vllm_config is config
    with patch("vllm_ascend.compilation.compiler_interface.fusion_pass_compile") as compile_graph:
        compiler.compile(MagicMock(), [], {}, MagicMock())
        compile_graph.assert_called_once()
    with pytest.raises(RuntimeError, match="Ascend config is not initialized"):
        get_ascend_config()


@patch("vllm_ascend.compilation.compiler_interface.torch_npu.__version__", "test", create=True)
@patch(
    "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
    return_value=get_hardware_profile(AscendDeviceType.A3),
)
def test_standalone_breakable_graph_preserves_input_config(_mock_profile):
    with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
        config = VllmConfig()
    config.compilation_config.use_breakable_cudagraph = True
    options = AscendCompilationConfig(enable_npugraph_ex=True)
    config.additional_config = {"ascend_compilation_config": options}
    factors = AscendCompiler().compile_factors(config)
    assert factors["enable_npugraph_ex"] is False
    assert options.enable_npugraph_ex is True


def test_restore_cache_without_compile_factors(tmp_path):
    compiler = AscendCompiler()
    compiler.initialize_cache(str(tmp_path), disable_cache=True)
    assert compiler.cache_dir == str(tmp_path)
    assert compiler.disable_cache


@patch(
    "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
    return_value=get_hardware_profile(AscendDeviceType.A3),
)
def test_restore_cache_binds_active_config_for_recompilation(_mock_profile, tmp_path):
    with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
        config = VllmConfig()
    config.compilation_config.use_breakable_cudagraph = False
    config.additional_config = {"ascend_compilation_config": {"enable_static_kernel": True}}
    compiler = AscendCompiler()
    with (
        set_current_vllm_config(config),
        patch("vllm_ascend.compilation.compiler_interface.initialize_static_kernel_runtime") as init_runtime,
    ):
        compiler.initialize_cache(str(tmp_path))
    init_runtime.assert_called_once_with(config)

    # The context can end before a missing artifact forces recompilation.
    handle = ("key", str(tmp_path / "missing.py"))
    compiled = MagicMock()
    with patch("vllm_ascend.compilation.compiler_interface.npugraph_ex_compile") as build:
        build.return_value = compiled, None
        assert compiler.load(handle, MagicMock(), [], 0, Range(1, 8)) is compiled
    _, _, _, bound_config, options, *_ = build.call_args.args
    assert bound_config is config
    assert options.enable_static_kernel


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


@pytest.mark.parametrize("cache_dir", ["cache", None])
def test_patch_restored_after_compile_failure(monkeypatch, cache_dir):
    class Compiler:
        _get_compiled_gm = MagicMock()

    original = Compiler._get_compiled_gm

    def fail_compile(graph, example_inputs):
        assert Compiler._get_compiled_gm is not original
        raise RuntimeError("compile failed")

    nge = MagicMock()
    nge.npu_fx_compiler = SimpleNamespace(_NpuFxCompiler=Compiler)
    nge.get_npu_backend.return_value = fail_compile
    monkeypatch.setitem(sys.modules, "npugraph_ex", nge)
    monkeypatch.setitem(sys.modules, "npugraph_ex.npu_fx_compiler", nge.npu_fx_compiler)
    monkeypatch.setitem(sys.modules, "npugraph_ex.configs.compiler_config", MagicMock())
    monkeypatch.setattr("torch.npu", MagicMock(), raising=False)
    monkeypatch.setattr("vllm_ascend.compilation.compiler_interface.graph_returns_tuple", lambda graph: True)

    with pytest.raises(RuntimeError, match="compile failed"):
        npugraph_ex_compile(
            graph=MagicMock(),
            example_inputs=[],
            compiler_config={},
            vllm_config=MagicMock(),
            ascend_compilation_config=SimpleNamespace(enable_static_kernel=False),
            compile_range=MagicMock(),
            key="backbone",
            cache_dir=cache_dir,
        )

    assert Compiler._get_compiled_gm is original
