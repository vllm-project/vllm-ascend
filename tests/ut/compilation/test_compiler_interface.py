"""Tests for AscendCompiler backend configuration and npugraph_ex cache handling."""

import os
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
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
    _write_cache_atomically,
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


@pytest.mark.parametrize("cache_dir", ["cache", None])
def test_patch_restored_after_compile_failure(monkeypatch, cache_dir):
    class Compiler:
        _get_compiled_gm = MagicMock()

    original = Compiler._get_compiled_gm

    def fail_compile(graph, example_inputs):
        if cache_dir is not None:
            assert Compiler._get_compiled_gm is not original
        else:
            assert Compiler._get_compiled_gm is original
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


@pytest.mark.parametrize(
    ("dir_mode", "expected_file_mode"),
    [
        (0o755, 0o644),
        (0o750, 0o640),
        (0o700, 0o600),
    ],
)
def test_npugraph_ex_compile_writes_cache_atomically(monkeypatch, tmp_path, dir_mode, expected_file_mode):
    expected_code = "def compiled_fn(): return 1\n"
    expected_bytes = len(expected_code.encode("utf-8"))
    _install_fake_npugraph_ex(monkeypatch, expected_code)
    vllm_config, ascend_cfg = _fake_vllm_and_ascend_configs()
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    replace_calls = []
    fsync_sizes = []
    chmod_calls = []
    real_replace = os.replace
    real_fsync = os.fsync
    real_chmod = os.chmod
    real_stat = os.stat

    if os.name == "posix":
        real_chmod(cache_dir, dir_mode)
    else:

        def _spy_stat(path, *args, **kwargs):
            st = real_stat(path, *args, **kwargs)
            if os.path.abspath(str(path)) == os.path.abspath(str(cache_dir)):
                return SimpleNamespace(st_mode=stat.S_IFDIR | dir_mode)
            return st

        monkeypatch.setattr(os, "stat", _spy_stat)

    def _spy_fsync(fd):
        fsync_sizes.append(os.fstat(fd).st_size)
        return real_fsync(fd)

    def _spy_chmod(path, mode):
        chmod_calls.append((path, mode))
        return real_chmod(path, mode)

    def _spy_replace(src, dst):
        with open(src, encoding="utf-8") as fh:
            assert fh.read() == expected_code
        replace_calls.append((src, dst))
        return real_replace(src, dst)

    fake_npu = SimpleNamespace(set_compile_mode=MagicMock())
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(os, "fsync", _spy_fsync)
    monkeypatch.setattr(os, "chmod", _spy_chmod)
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
    assert fsync_sizes == [expected_bytes]
    assert len(replace_calls) == 1
    tmp_src = replace_calls[0][0]
    assert os.path.dirname(tmp_src) == str(cache_dir)
    assert os.path.basename(tmp_src).startswith(".graph_key.")
    assert tmp_src.endswith(".tmp")
    assert replace_calls[0][1] == expected_path
    assert chmod_calls == [(tmp_src, expected_file_mode)]
    if os.name == "posix":
        assert stat.S_IMODE(real_stat(expected_path).st_mode) == expected_file_mode
    assert (cache_dir / "graph_key").read_text(encoding="utf-8") == expected_code
    assert [p.name for p in cache_dir.iterdir()] == ["graph_key"]


@pytest.mark.parametrize("empty_code", ["", "   \n\t "])
def test_npugraph_ex_compile_returns_none_handle_on_empty_code(monkeypatch, tmp_path, empty_code):
    _install_fake_npugraph_ex(monkeypatch, empty_code)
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
            key="empty_key",
            cache_dir=str(cache_dir),
        )

    assert compiled_fn is not None
    assert handle is None
    assert not (cache_dir / "empty_key").exists()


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


def test_npugraph_ex_compile_handles_oserror_and_cleans_temp_file(monkeypatch, tmp_path):
    nfx_mod = _install_fake_npugraph_ex(monkeypatch, "def fn(): pass\n")
    original_get_compiled_gm = nfx_mod._NpuFxCompiler._get_compiled_gm
    vllm_config, ascend_cfg = _fake_vllm_and_ascend_configs()
    cache_dir = tmp_path / "cache"
    fake_npu = SimpleNamespace(set_compile_mode=MagicMock())
    real_replace = os.replace
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(os, "replace", MagicMock(side_effect=OSError("disk full")))
    with patch("vllm_ascend.compilation.compiler_interface.graph_returns_tuple", return_value=True):
        compiled_fn, handle = npugraph_ex_compile(
            SimpleNamespace(code="def fn_a(): return 'a'\n"),
            [],
            {},
            vllm_config,
            ascend_cfg,
            SimpleNamespace(),
            key="fail_key",
            cache_dir=str(cache_dir),
        )

    assert compiled_fn is not None
    assert handle is None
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


def test_npugraph_ex_compile_cleans_temp_file_and_reraises_base_exception(monkeypatch, tmp_path):
    nfx_mod = _install_fake_npugraph_ex(monkeypatch, "def fn(): pass\n")
    original_get_compiled_gm = nfx_mod._NpuFxCompiler._get_compiled_gm
    vllm_config, ascend_cfg = _fake_vllm_and_ascend_configs()
    cache_dir = tmp_path / "cache"
    fake_npu = SimpleNamespace(set_compile_mode=MagicMock())
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(os, "replace", MagicMock(side_effect=KeyboardInterrupt("interrupted")))
    with (
        patch("vllm_ascend.compilation.compiler_interface.graph_returns_tuple", return_value=True),
        pytest.raises(KeyboardInterrupt, match="interrupted"),
    ):
        npugraph_ex_compile(
            SimpleNamespace(),
            [],
            {},
            vllm_config,
            ascend_cfg,
            SimpleNamespace(),
            key="interrupt_key",
            cache_dir=str(cache_dir),
        )

    assert list(cache_dir.iterdir()) == []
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
        (b"", None),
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
    call_args = mock_compile.call_args[0]
    assert call_args[6] == "bad_key"
    assert call_args[7] == str(tmp_path)


def test_ascend_compiler_load_handles_missing_and_oserror_and_respects_disable_cache(monkeypatch, tmp_path):
    _install_fake_npugraph_ex(monkeypatch, "unused")
    compiler = AscendCompiler()
    compiler.vllm_config = SimpleNamespace()
    compiler.cache_dir = str(tmp_path)
    compiler.disable_cache = True
    recompiled_fn = MagicMock()
    ascend_cfg = SimpleNamespace(ascend_compilation_config=SimpleNamespace())

    dir_as_cache = tmp_path / "dir_key"
    dir_as_cache.mkdir()
    missing_cache = tmp_path / "absent_key"

    for key, target_path in (("absent_key", str(missing_cache)), ("dir_key", str(dir_as_cache))):
        with (
            patch("vllm_ascend.compilation.compiler_interface.get_ascend_config", return_value=ascend_cfg),
            patch(
                "vllm_ascend.compilation.compiler_interface.npugraph_ex_compile",
                return_value=(recompiled_fn, None),
            ) as mock_compile,
        ):
            result = compiler.load((key, target_path), SimpleNamespace(), [], 0, SimpleNamespace())
        assert result is recompiled_fn
        mock_compile.assert_called_once()
        # disable_cache=True must forward cache_dir=None on fallback recompilation.
        assert mock_compile.call_args[0][7] is None


def test_ascend_compiler_concurrent_atomic_cache_writes_and_reads(monkeypatch, tmp_path):
    writer_payloads = [f"def compiled_concurrent_{i}():\n    # {'x' * 4096}\n    return {i}\n" for i in range(12)]
    valid_payloads = set(writer_payloads)
    _install_fake_npugraph_ex(monkeypatch, writer_payloads[0])
    vllm_config, ascend_cfg = _fake_vllm_and_ascend_configs()
    cache_dir = tmp_path / "shared_cache"
    cache_path = cache_dir / "shared_key"
    fake_npu = SimpleNamespace(set_compile_mode=MagicMock())
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)

    # Seed once via npugraph_ex_compile so concurrent writers and readers collide on the same path.
    with patch("vllm_ascend.compilation.compiler_interface.graph_returns_tuple", return_value=True):
        _, handle = npugraph_ex_compile(
            SimpleNamespace(),
            [],
            {},
            vllm_config,
            ascend_cfg,
            SimpleNamespace(),
            key="shared_key",
            cache_dir=str(cache_dir),
        )
    assert handle == ("shared_key", str(cache_path))

    def _worker(idx: int) -> None:
        if idx % 2 == 0:
            payload = writer_payloads[idx // 2]
            assert _write_cache_atomically(str(cache_path), payload) is True
        else:
            compiler = AscendCompiler()
            compiler.vllm_config = vllm_config
            compiler.cache_dir = str(cache_dir)
            fn = compiler.load(("shared_key", str(cache_path)), SimpleNamespace(), [], 0, SimpleNamespace())
            result = fn()
            assert isinstance(result, tuple) and len(result) == 1
            assert result[0] in valid_payloads

    with (
        patch("vllm_ascend.compilation.compiler_interface.graph_returns_tuple", return_value=True),
        patch("vllm_ascend.compilation.compiler_interface.npugraph_ex_compile") as mock_compile,
        ThreadPoolExecutor(max_workers=8) as pool,
    ):
        list(pool.map(_worker, range(24)))

    mock_compile.assert_not_called()
    assert [p.name for p in cache_dir.iterdir()] == ["shared_key"]
    assert cache_path.read_text(encoding="utf-8") in valid_payloads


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


def test_ascend_compiler_load_unwraps_non_tuple_without_double_unwrap(monkeypatch, tmp_path):
    _install_fake_npugraph_ex(monkeypatch, "unused")
    cache_file = tmp_path / "single_out_key"
    cache_file.write_text("def compiled(): return 42\n", encoding="utf-8")

    compiler = AscendCompiler()
    compiler.vllm_config = SimpleNamespace()
    compiler.cache_dir = str(tmp_path)

    # Valid cache hit unwraps the 1-element tuple when graph_returns_tuple(graph) is False.
    with (
        patch("vllm_ascend.compilation.compiler_interface.graph_returns_tuple", return_value=False),
        patch("vllm_ascend.compilation.compiler_interface.npugraph_ex_compile") as mock_compile,
    ):
        fn = compiler.load(("single_out_key", str(cache_file)), SimpleNamespace(), [], 0, SimpleNamespace())

    mock_compile.assert_not_called()
    assert fn() == "def compiled(): return 42\n"

    # Cache miss returns _recompile_on_miss directly without applying a second unwrap wrapper.
    ascend_cfg = SimpleNamespace(ascend_compilation_config=SimpleNamespace())

    def recompiled_fn(*args, **kwargs):
        return ("already_unwrapped_result",)

    with (
        patch("vllm_ascend.compilation.compiler_interface.get_ascend_config", return_value=ascend_cfg),
        patch("vllm_ascend.compilation.compiler_interface.graph_returns_tuple", return_value=False),
        patch(
            "vllm_ascend.compilation.compiler_interface.npugraph_ex_compile",
            return_value=(recompiled_fn, None),
        ) as mock_compile,
    ):
        fn_miss = compiler.load(
            ("missing_key", str(tmp_path / "missing_key")), SimpleNamespace(), [], 0, SimpleNamespace()
        )

    mock_compile.assert_called_once()
    assert fn_miss is recompiled_fn
    assert fn_miss() == ("already_unwrapped_result",)
