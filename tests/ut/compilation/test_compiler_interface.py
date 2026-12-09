"""Tests for static kernel sym_range selection in _configure_backend."""

import contextlib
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

from vllm_ascend.compilation import compiler_interface as ci  # noqa: E402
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


# ---------------------------------------------------------------------------
# npugraph_ex compile-cache replay validation (AscendCompiler.load)
# ---------------------------------------------------------------------------


def _write_kernel_code(path, arity):
    args = ", ".join(f"arg{i}_1" for i in range(arity))
    path.write_text(f"def kernel(*args):\n    {args} = args\n")


@contextlib.contextmanager
def _stub_npu_fx(load_result):
    """Stub npugraph_ex.npu_fx_compiler so load() can replay on CPU."""

    class _CompiledFxArtifacts:
        version = 1

        def __init__(self):
            self.py_code = ""

    class _CompiledFxGraph:
        @staticmethod
        def load_artifacts(artifacts):
            return load_result

    mod = ModuleType("npugraph_ex.npu_fx_compiler")
    mod._CompiledFxArtifacts = _CompiledFxArtifacts  # type: ignore[attr-defined]
    mod._CompiledFxGraph = _CompiledFxGraph  # type: ignore[attr-defined]
    prev_npugraph = sys.modules.get("npugraph_ex")
    prev_npu_fx = sys.modules.get("npugraph_ex.npu_fx_compiler")
    if prev_npugraph is None:
        sys.modules["npugraph_ex"] = ModuleType("npugraph_ex")
    sys.modules["npugraph_ex.npu_fx_compiler"] = mod
    try:
        yield mod
    finally:
        if prev_npu_fx is None:
            sys.modules.pop("npugraph_ex.npu_fx_compiler", None)
        else:
            sys.modules["npugraph_ex.npu_fx_compiler"] = prev_npu_fx
        if prev_npugraph is None:
            sys.modules.pop("npugraph_ex", None)


def _make_compiler():
    """Build a compiler with only the attributes the validation path reads.

    ``__new__`` skips ``__init__`` on purpose: these tests target the replay
    guard, and the remaining ``load()`` dependencies are isolated by minimal
    stubs (see ``_stub_npu_fx``).
    """
    compiler = ci.AscendCompiler.__new__(ci.AscendCompiler)
    compiler.vllm_config = SimpleNamespace()
    compiler.cache_dir = None
    compiler.disable_cache = False
    return compiler


def test_load_ignores_stale_entry_on_signature_mismatch(tmp_path, monkeypatch):
    """Mismatched cached kernel arity must be ignored and recompiled."""
    path = tmp_path / "artifact_compile_range_1_4096_subgraph_1"
    _write_kernel_code(path, 8)

    recompiles = []

    def _compile(*args, **kwargs):
        recompiles.append(args)
        return "fresh_fn", None

    monkeypatch.setattr(ci, "npugraph_ex_compile", _compile)
    monkeypatch.setattr(
        ci,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_compilation_config=SimpleNamespace()),
    )
    logger_mock = MagicMock()
    monkeypatch.setattr(ci, "logger", logger_mock)

    fn = _make_compiler().load(
        ("artifact_compile_range_1_4096_subgraph_1", str(path)),
        graph=None,
        example_inputs=[object()] * 11,
        graph_index=0,
        compile_range=None,
    )

    assert fn == "fresh_fn"
    assert len(recompiles) == 1
    assert path.exists()
    assert any("mismatched kernel signature" in str(c.args[0]) for c in logger_mock.warning.call_args_list)


def test_load_replays_cached_entry_when_signature_matches(tmp_path, monkeypatch):
    """Healthy cached entry must be replayed without recompiling."""
    path = tmp_path / "artifact_ok"
    _write_kernel_code(path, 9)
    sentinel = lambda *a, **k: None  # noqa: E731

    def _no_recompile(*args, **kwargs):
        raise AssertionError("healthy cache entry must not recompile")

    monkeypatch.setattr(ci, "npugraph_ex_compile", _no_recompile)
    # Stubbed only to reach the replay branch; the real helper exists on main.
    monkeypatch.setattr(ci, "graph_returns_tuple", lambda gm: True)
    monkeypatch.setattr(ci, "logger", MagicMock())

    cache_open = MagicMock(wraps=open)
    monkeypatch.setattr(ci, "open", cache_open, raising=False)

    with _stub_npu_fx(sentinel):
        fn = _make_compiler().load(
            ("artifact_ok", str(path)),
            graph=None,
            example_inputs=[object()] * 9,
            graph_index=0,
            compile_range=None,
        )

    cache_open.assert_called_once_with(str(path), encoding="utf-8")
    assert fn is sentinel
    assert path.exists()


@pytest.mark.parametrize(
    "signature",
    [
        "arg0_1, = args",
        "arg0_1,\t=  args",
    ],
)
def test_load_replays_cached_entry_when_signature_matches_single_arg(tmp_path, monkeypatch, signature):
    """A one-argument cached kernel must pass the signature check and replay."""
    path = tmp_path / "artifact_ok_single"
    path.write_text(f"def kernel(*args):\n    {signature}\n")
    sentinel = lambda *a, **k: None  # noqa: E731

    def _no_recompile(*args, **kwargs):
        raise AssertionError("healthy cache entry must not recompile")

    monkeypatch.setattr(ci, "npugraph_ex_compile", _no_recompile)
    monkeypatch.setattr(ci, "graph_returns_tuple", lambda gm: True)
    logger_mock = MagicMock()
    monkeypatch.setattr(ci, "logger", logger_mock)

    with _stub_npu_fx(sentinel):
        fn = _make_compiler().load(
            ("artifact_ok_single", str(path)),
            graph=None,
            example_inputs=[object()] * 1,
            graph_index=0,
            compile_range=None,
        )

    assert fn is sentinel
    assert path.exists()
    # The single-argument form must be *parsed*, not skipped as a fail-open miss.
    assert not logger_mock.debug.called


def test_load_skips_validation_when_signature_pattern_absent(tmp_path, monkeypatch):
    """Unparsable cache entries keep the old replay behaviour (fail-open)."""
    path = tmp_path / "artifact_nopattern"
    path.write_text("def kernel(*args):\n    pass\n")
    sentinel = lambda *a, **k: None  # noqa: E731

    def _no_recompile(*args, **kwargs):
        raise AssertionError("unparsable entry must not recompile")

    monkeypatch.setattr(ci, "npugraph_ex_compile", _no_recompile)
    # Stubbed only to reach the replay branch; the real helper exists on main.
    monkeypatch.setattr(ci, "graph_returns_tuple", lambda gm: True)
    logger_mock = MagicMock()
    monkeypatch.setattr(ci, "logger", logger_mock)

    with _stub_npu_fx(sentinel):
        fn = _make_compiler().load(
            ("artifact_nopattern", str(path)),
            graph=None,
            example_inputs=[object()] * 7,
            graph_index=0,
            compile_range=None,
        )

    assert fn is sentinel
    assert logger_mock.debug.called


def test_load_falls_back_when_validation_errors(tmp_path, monkeypatch):
    """Any validation exception must fall back to a fresh compile, not crash."""
    path = tmp_path / "artifact_dir"
    path.mkdir()  # exists but open() raises IsADirectoryError

    monkeypatch.setattr(ci, "npugraph_ex_compile", lambda *a, **k: ("fresh_fn", None))
    monkeypatch.setattr(
        ci,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_compilation_config=SimpleNamespace()),
    )
    logger_mock = MagicMock()
    monkeypatch.setattr(ci, "logger", logger_mock)

    fn = _make_compiler().load(
        ("artifact_dir", str(path)),
        graph=None,
        example_inputs=[object()] * 5,
        graph_index=0,
        compile_range=None,
    )

    assert fn == "fresh_fn"
    assert logger_mock.warning.called


@pytest.mark.parametrize(
    ("body", "arity"),
    [
        ("# arg0_1 = args\n    x, sym, y = args", 3),
        ("x, y = args_other", None),
        ("x = args", None),
        ("x, *rest = args", None),
        ("args = other\n    x, y = args", None),
    ],
)
def test_cached_kernel_arity_uses_entry_unpack(body, arity):
    source = "def helper(*args):\n    x, = args\n" + f"def kernel(*args):\n    {body}\n"
    assert ci._cached_kernel_arity(source) == arity
