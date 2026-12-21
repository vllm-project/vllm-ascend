"""Tests for Ascend compiler configuration and graph caching."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.config.compilation import CUDAGraphMode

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

from vllm_ascend.compilation.compiler_interface import _configure_backend, npugraph_ex_compile  # noqa: E402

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
        static_kernel_compile_jobs=None,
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
    ascend_compilation_config = SimpleNamespace(
        enable_static_kernel=True,
        enable_super_kernel=False,
        static_kernel_compile_jobs=None,
    )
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


def test_disable_static_kernel_compile_cache_forwarded_when_supported():
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[1, 2],
        ),
    )
    ascend_compilation_config = SimpleNamespace(
        enable_static_kernel=True,
        enable_super_kernel=False,
        static_kernel_compile_jobs=None,
    )
    captured: dict = {}

    def process_kwargs_options(config, payload):
        captured.clear()
        captured.update(payload["options"])

    with (
        patch("vllm_ascend.compilation.compiler_interface._compute_decode_cudagraph_batch_sizes", return_value=[1, 2]),
        patch("vllm_ascend.compilation.compiler_interface.envs.VLLM_DISABLE_COMPILE_CACHE", False),
    ):
        _configure_backend(
            SimpleNamespace(disable_static_kernel_compile_cache=False),
            ascend_compilation_config,
            vllm_config,
            process_kwargs_options,
        )
        assert captured["disable_static_kernel_compile_cache"] is False

    with (
        patch("vllm_ascend.compilation.compiler_interface._compute_decode_cudagraph_batch_sizes", return_value=[1, 2]),
        patch("vllm_ascend.compilation.compiler_interface.envs.VLLM_DISABLE_COMPILE_CACHE", True),
    ):
        _configure_backend(
            SimpleNamespace(disable_static_kernel_compile_cache=False),
            ascend_compilation_config,
            vllm_config,
            process_kwargs_options,
        )
        assert captured["disable_static_kernel_compile_cache"] is True

        # Older npugraph_ex CompilerConfig without this attribute must stay compatible.
        _configure_backend(
            SimpleNamespace(),
            ascend_compilation_config,
            vllm_config,
            process_kwargs_options,
        )
        assert "disable_static_kernel_compile_cache" not in captured


def test_static_kernel_compile_jobs_forwarded_and_compat_guarded():
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[1, 2],
        ),
    )
    ascend_compilation_config = SimpleNamespace(
        enable_static_kernel=True,
        enable_super_kernel=False,
        static_kernel_compile_jobs=16,
    )
    captured: dict = {}

    def process_kwargs_options(config, payload):
        captured.clear()
        captured.update(payload["options"])

    with (
        patch("vllm_ascend.compilation.compiler_interface._compute_decode_cudagraph_batch_sizes", return_value=[1, 2]),
        patch("vllm_ascend.compilation.compiler_interface.logger.warning_once") as mock_warn,
    ):
        _configure_backend(
            SimpleNamespace(static_kernel_compile_jobs=None),
            ascend_compilation_config,
            vllm_config,
            process_kwargs_options,
        )
        assert captured["static_kernel_compile_jobs"] == 16
        mock_warn.assert_not_called()

        # Older npugraph_ex CompilerConfig without this attribute must warn instead of raising.
        _configure_backend(
            SimpleNamespace(),
            ascend_compilation_config,
            vllm_config,
            process_kwargs_options,
        )
        assert "static_kernel_compile_jobs" not in captured
        mock_warn.assert_called_once()


def test_prepare_static_kernels_forwards_compile_jobs():
    from vllm_ascend.compilation.static_kernel import prepare_static_kernels

    captured_configs: list[dict] = []

    def fake_compile_static_kernel(collect_fn, config=None):
        captured_configs.append(dict(config or {}))
        collect_fn()

    fake_nge = ModuleType("npugraph_ex")
    fake_nge.CompilerConfig = lambda: SimpleNamespace(static_kernel_compile_jobs=None)  # type: ignore[attr-defined]
    fake_mod = ModuleType("npugraph_ex._acl_concrete_graph.static_kernel")
    fake_mod.compile_static_kernel = fake_compile_static_kernel  # type: ignore[attr-defined]
    fake_modules = {
        "npugraph_ex": fake_nge,
        "npugraph_ex._acl_concrete_graph": ModuleType("npugraph_ex._acl_concrete_graph"),
        "npugraph_ex._acl_concrete_graph.static_kernel": fake_mod,
    }

    with (
        patch.dict(sys.modules, fake_modules),
        patch("vllm_ascend.compilation.static_kernel.torch.npu.synchronize"),
        patch("vllm_ascend.compilation.static_kernel.envs.VLLM_DISABLE_COMPILE_CACHE", True),
        patch("vllm_ascend.compilation.static_kernel.logger.warning_once") as mock_warn,
    ):
        prepare_static_kernels(
            lambda _mode: None,
            SimpleNamespace(enable_super_kernel=True, static_kernel_compile_jobs=8),  # type: ignore[arg-type]
        )
        prepare_static_kernels(
            lambda _mode: None,
            SimpleNamespace(enable_super_kernel=False, static_kernel_compile_jobs=None),  # type: ignore[arg-type]
        )
        mock_warn.assert_not_called()

        # Older npugraph_ex wheels without static_kernel_compile_jobs must warn instead of passing the option.
        fake_nge.CompilerConfig = lambda: SimpleNamespace()  # type: ignore[attr-defined]
        prepare_static_kernels(
            lambda _mode: None,
            SimpleNamespace(enable_super_kernel=True, static_kernel_compile_jobs=8),  # type: ignore[arg-type]
        )
        mock_warn.assert_called_once()

    assert captured_configs[0]["static_kernel_compile_jobs"] == 8
    assert captured_configs[0]["disable_static_kernel_compile_cache"] is True
    assert "static_kernel_compile_jobs" not in captured_configs[1]
    assert "static_kernel_compile_jobs" not in captured_configs[2]


def test_ascend_compilation_config_static_kernel_compile_jobs_validation():
    from pydantic import ValidationError

    from vllm_ascend.ascend_config import AscendCompilationConfig

    mock_profile = MagicMock()
    mock_profile.supports.return_value = True
    with patch("vllm_ascend.device.hardware_profile.get_current_hardware_profile", return_value=mock_profile):
        default_cfg = AscendCompilationConfig()
        assert default_cfg.static_kernel_compile_jobs is None

        cfg = AscendCompilationConfig(enable_static_kernel=True, static_kernel_compile_jobs=16)
        assert cfg.static_kernel_compile_jobs == 16

        for bad_val in (0, -4, True, "16"):
            with pytest.raises(ValidationError):
                AscendCompilationConfig(enable_static_kernel=True, static_kernel_compile_jobs=bad_val)  # type: ignore[arg-type]
