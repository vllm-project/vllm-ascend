"""Tests for AscendCompiler backend configuration and npugraph_ex cache handling."""

import os
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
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


def _install_fake_npugraph_ex(monkeypatch, py_code: str) -> Any:
    """Install minimal npugraph_ex stubs in sys.modules for CPU unit tests."""

    class _FakeCompiledGM:
        def __init__(self, code: str):
            self._code = code

        def get_code(self):
            return self._code

    class _FakeNpuFxCompiler:
        def _get_compiled_gm(self, graph, example_inputs):
            return _FakeCompiledGM(getattr(graph, "code", py_code))

    class _FakeCompiledFxArtifacts:
        py_code: str = ""

    class _FakeCompiledFxGraph:
        @staticmethod
        def load_artifacts(artifacts):
            return lambda *args, **kwargs: (artifacts.py_code,)

    def _get_npu_backend(compiler_config):
        def _backend(graph, example_inputs):
            _FakeNpuFxCompiler()._get_compiled_gm(graph, example_inputs)
            return lambda *args, **kwargs: ("ok",)

        return _backend

    nge_mod: Any = ModuleType("npugraph_ex")
    nge_mod.CompilerConfig = lambda: SimpleNamespace()
    nge_mod.get_npu_backend = _get_npu_backend

    configs_mod = ModuleType("npugraph_ex.configs")
    compiler_cfg_mod: Any = ModuleType("npugraph_ex.configs.compiler_config")
    compiler_cfg_mod._process_kwargs_options = lambda cfg, payload: None

    nfx_mod: Any = ModuleType("npugraph_ex.npu_fx_compiler")
    nfx_mod._NpuFxCompiler = _FakeNpuFxCompiler
    nfx_mod._CompiledFxArtifacts = _FakeCompiledFxArtifacts
    nfx_mod._CompiledFxGraph = _FakeCompiledFxGraph

    monkeypatch.setitem(sys.modules, "npugraph_ex", nge_mod)
    monkeypatch.setitem(sys.modules, "npugraph_ex.configs", configs_mod)
    monkeypatch.setitem(sys.modules, "npugraph_ex.configs.compiler_config", compiler_cfg_mod)
    monkeypatch.setitem(sys.modules, "npugraph_ex.npu_fx_compiler", nfx_mod)
    return nfx_mod


def _fake_vllm_and_ascend_configs() -> tuple[Any, Any]:
    vllm_config: Any = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE,
            cudagraph_capture_sizes=[],
        ),
    )
    ascend_cfg: Any = SimpleNamespace(enable_static_kernel=False, enable_super_kernel=False)
    return vllm_config, ascend_cfg


def test_npugraph_ex_compile_writes_cache_atomically(monkeypatch, tmp_path):
    _install_fake_npugraph_ex(monkeypatch, "def compiled_fn(): return 1\n")
    vllm_config, ascend_cfg = _fake_vllm_and_ascend_configs()
    cache_dir = tmp_path / "cache"
    replace_calls = []
    real_replace = os.replace

    def _spy_replace(src, dst):
        replace_calls.append((src, dst))
        return real_replace(src, dst)

    fake_npu = SimpleNamespace(set_compile_mode=MagicMock())
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(os, "replace", _spy_replace)
    with patch("vllm_ascend.compilation.compiler_interface.graph_returns_tuple", return_value=True):
        compiled_fn, handle = npugraph_ex_compile(
            SimpleNamespace(),
            [],
            {},
            vllm_config,
            ascend_cfg,
            SimpleNamespace(),
            key="graph_key",
            cache_dir=str(cache_dir),
        )

    expected_path = str(cache_dir / "graph_key")
    assert compiled_fn is not None
    assert handle == ("graph_key", expected_path)
    assert len(replace_calls) == 1
    assert os.path.dirname(replace_calls[0][0]) == str(cache_dir)
    assert os.path.basename(replace_calls[0][0]).startswith(".graph_key.")
    assert replace_calls[0][0].endswith(".tmp")
    assert replace_calls[0][1] == expected_path
    assert (cache_dir / "graph_key").read_text(encoding="utf-8") == "def compiled_fn(): return 1\n"
    assert [p.name for p in cache_dir.iterdir()] == ["graph_key"]


def test_npugraph_ex_compile_returns_none_handle_when_cache_disabled(monkeypatch):
    _install_fake_npugraph_ex(monkeypatch, "def compiled_fn(): return 1\n")
    vllm_config, ascend_cfg = _fake_vllm_and_ascend_configs()
    fake_npu = SimpleNamespace(set_compile_mode=MagicMock())
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    with patch("vllm_ascend.compilation.compiler_interface.graph_returns_tuple", return_value=True):
        compiled_fn, handle = npugraph_ex_compile(
            SimpleNamespace(),
            [],
            {},
            vllm_config,
            ascend_cfg,
            SimpleNamespace(),
            key="graph_key",
            cache_dir=None,
        )

    assert compiled_fn is not None
    assert handle is None


def test_npugraph_ex_compile_skips_triton_and_returns_none_handle(monkeypatch, tmp_path):
    _install_fake_npugraph_ex(monkeypatch, "triton_kernel_wrapper_functional(...)\n")
    vllm_config, ascend_cfg = _fake_vllm_and_ascend_configs()
    cache_dir = tmp_path / "cache"
    fake_npu = SimpleNamespace(set_compile_mode=MagicMock())
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    with patch("vllm_ascend.compilation.compiler_interface.graph_returns_tuple", return_value=True):
        compiled_fn, handle = npugraph_ex_compile(
            SimpleNamespace(),
            [],
            {},
            vllm_config,
            ascend_cfg,
            SimpleNamespace(),
            key="triton_key",
            cache_dir=str(cache_dir),
        )

    assert compiled_fn is not None
    assert handle is None
    assert not (cache_dir / "triton_key").exists()


def test_npugraph_ex_compile_cleans_temp_file_on_replace_error(monkeypatch, tmp_path):
    nfx_mod = _install_fake_npugraph_ex(monkeypatch, "def fn(): pass\n")
    original_get_compiled_gm = nfx_mod._NpuFxCompiler._get_compiled_gm
    vllm_config, ascend_cfg = _fake_vllm_and_ascend_configs()
    cache_dir = tmp_path / "cache"
    fake_npu = SimpleNamespace(set_compile_mode=MagicMock())
    real_replace = os.replace
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(os, "replace", MagicMock(side_effect=OSError("disk full")))
    with (
        patch("vllm_ascend.compilation.compiler_interface.graph_returns_tuple", return_value=True),
        pytest.raises(OSError, match="disk full"),
    ):
        npugraph_ex_compile(
            SimpleNamespace(code="def fn_a(): return 'a'\n"),
            [],
            {},
            vllm_config,
            ascend_cfg,
            SimpleNamespace(),
            key="fail_key",
            cache_dir=str(cache_dir),
        )

    assert list(cache_dir.iterdir()) == []
    assert nfx_mod._NpuFxCompiler._get_compiled_gm is original_get_compiled_gm

    # A subsequent compile for a different key in the same process must not
    # invoke a stale wrapper or write into the previously failed key's path.
    monkeypatch.setattr(os, "replace", real_replace)
    with patch("vllm_ascend.compilation.compiler_interface.graph_returns_tuple", return_value=True):
        compiled_fn, handle = npugraph_ex_compile(
            SimpleNamespace(code="def fn_b(): return 'b'\n"),
            [],
            {},
            vllm_config,
            ascend_cfg,
            SimpleNamespace(),
            key="next_key",
            cache_dir=str(cache_dir),
        )

    assert compiled_fn is not None
    assert handle == ("next_key", str(cache_dir / "next_key"))
    assert [p.name for p in cache_dir.iterdir()] == ["next_key"]
    assert (cache_dir / "next_key").read_text(encoding="utf-8") == "def fn_b(): return 'b'\n"
    assert not (cache_dir / "fail_key").exists()
    assert nfx_mod._NpuFxCompiler._get_compiled_gm is original_get_compiled_gm


def test_npugraph_ex_compile_restores_hook_on_backend_setup_error(monkeypatch, tmp_path):
    nfx_mod = _install_fake_npugraph_ex(monkeypatch, "def fn(): pass\n")
    original_get_compiled_gm = nfx_mod._NpuFxCompiler._get_compiled_gm
    vllm_config, ascend_cfg = _fake_vllm_and_ascend_configs()
    fake_npu = SimpleNamespace(set_compile_mode=MagicMock())
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(
        sys.modules["npugraph_ex"],
        "get_npu_backend",
        MagicMock(side_effect=RuntimeError("backend init failed")),
    )
    with pytest.raises(RuntimeError, match="backend init failed"):
        npugraph_ex_compile(
            SimpleNamespace(),
            [],
            {},
            vllm_config,
            ascend_cfg,
            SimpleNamespace(),
            key="setup_fail_key",
            cache_dir=str(tmp_path / "cache"),
        )

    assert nfx_mod._NpuFxCompiler._get_compiled_gm is original_get_compiled_gm


@pytest.mark.parametrize(
    ("file_bytes", "load_error"),
    [
        (b"   \n", None),
        (b"\xff\xfe\x00", None),
        (b"corrupt python (((", SyntaxError("invalid syntax")),
    ],
)
def test_ascend_compiler_load_recompiles_on_empty_or_corrupt_cache(monkeypatch, tmp_path, file_bytes, load_error):
    nfx_mod = _install_fake_npugraph_ex(monkeypatch, "unused")
    if load_error is not None:
        monkeypatch.setattr(nfx_mod._CompiledFxGraph, "load_artifacts", MagicMock(side_effect=load_error))

    cache_file = tmp_path / "bad_key"
    cache_file.write_bytes(file_bytes)

    compiler = AscendCompiler()
    compiler.vllm_config = SimpleNamespace()
    compiler.cache_dir = str(tmp_path)
    recompiled_fn = MagicMock()
    ascend_cfg = SimpleNamespace(ascend_compilation_config=SimpleNamespace())

    with (
        patch("vllm_ascend.compilation.compiler_interface.get_ascend_config", return_value=ascend_cfg),
        patch(
            "vllm_ascend.compilation.compiler_interface.npugraph_ex_compile",
            return_value=(recompiled_fn, None),
        ) as mock_compile,
    ):
        result = compiler.load(
            ("bad_key", str(cache_file)),
            SimpleNamespace(),
            [],
            0,
            SimpleNamespace(),
        )

    assert result is recompiled_fn
    mock_compile.assert_called_once()


def test_ascend_compiler_load_uses_valid_cache(monkeypatch, tmp_path):
    _install_fake_npugraph_ex(monkeypatch, "unused")
    cache_file = tmp_path / "good_key"
    cache_file.write_text("def compiled(): return 42\n", encoding="utf-8")

    compiler = AscendCompiler()
    compiler.vllm_config = SimpleNamespace()
    compiler.cache_dir = str(tmp_path)

    with (
        patch("vllm_ascend.compilation.compiler_interface.graph_returns_tuple", return_value=True),
        patch("vllm_ascend.compilation.compiler_interface.npugraph_ex_compile") as mock_compile,
    ):
        fn = compiler.load(("good_key", str(cache_file)), SimpleNamespace(), [], 0, SimpleNamespace())

    mock_compile.assert_not_called()
    assert fn() == ("def compiled(): return 42\n",)
