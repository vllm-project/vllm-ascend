"""Tests for compiler configuration and npugraph_ex caching."""

import sys
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace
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
    _artifact_signature,
    _capture_npugraph_ex_artifact,
    _configure_backend,
    _save_npugraph_ex_artifact,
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


def test_artifact_signature_is_stable_for_same_input_contract():
    first = [
        SimpleNamespace(dtype="torch.float16", shape=(1, 8)),
        SimpleNamespace(dtype="torch.int32", shape=(2,)),
    ]
    second = [
        SimpleNamespace(dtype="torch.float16", shape=(4, 32)),
        SimpleNamespace(dtype="torch.int32", shape=(16,)),
    ]

    assert _artifact_signature(first) == _artifact_signature(second)


def test_artifact_signature_changes_when_arity_changes():
    one_input = [SimpleNamespace(dtype="torch.float16")]
    two_inputs = [SimpleNamespace(dtype="torch.float16"), SimpleNamespace(dtype="torch.float16")]

    assert _artifact_signature(one_input) != _artifact_signature(two_inputs)


def test_artifact_signature_changes_when_dtype_changes():
    fp16_input = [SimpleNamespace(dtype="torch.float16")]
    bf16_input = [SimpleNamespace(dtype="torch.bfloat16")]

    assert _artifact_signature(fp16_input) != _artifact_signature(bf16_input)


def test_legacy_handle_resolves_the_current_artifact(tmp_path, monkeypatch):
    inputs = [torch.zeros(1, dtype=torch.float16)]
    legacy_path = tmp_path / "subgraph_0"
    legacy_path.write_text("arg0_1, arg1_1 = args", encoding="utf-8")
    signed_path = tmp_path / f"subgraph_0_aot_v1_{_artifact_signature(inputs)}"
    signed_code = "arg0_1, = args\n# signed snapshot"
    signed_path.write_text(signed_code, encoding="utf-8")
    backend = ModuleType("npugraph_ex.npu_fx_compiler")
    backend.__dict__["_CompiledFxArtifacts"] = SimpleNamespace
    backend.__dict__["_CompiledFxGraph"] = SimpleNamespace(load_artifacts=lambda artifacts: lambda: artifacts.py_code)
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    graph = torch.fx.symbolic_trace(lambda x: (x,))

    compiled = AscendCompiler.load(None, (legacy_path.name, str(legacy_path)), graph, inputs, 0, None)

    assert compiled() == signed_code


def test_none_path_handle_recovers_artifact_from_cache_dir(tmp_path, monkeypatch):
    inputs = [torch.zeros(1, dtype=torch.float16)]
    key = "subgraph_0"
    signed_code = "arg0_1, = args\n# recovered snapshot"
    (tmp_path / f"{key}_aot_v1_{_artifact_signature(inputs)}").write_text(signed_code, encoding="utf-8")
    backend = ModuleType("npugraph_ex.npu_fx_compiler")
    backend.__dict__["_CompiledFxArtifacts"] = SimpleNamespace
    backend.__dict__["_CompiledFxGraph"] = SimpleNamespace(load_artifacts=lambda artifacts: lambda: artifacts.py_code)
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    graph = torch.fx.symbolic_trace(lambda x: (x,))

    compiler = object.__new__(AscendCompiler)
    compiler.cache_dir = str(tmp_path)

    first = AscendCompiler.load(compiler, (key, None), graph, inputs, 0, None)
    second = AscendCompiler.load(compiler, (key, None), graph, inputs, 0, None)

    assert first() == signed_code
    assert second() == signed_code


@pytest.fixture
def aot_module():
    module = ModuleType("test_npugraph_ex_compiler")

    def aot_module_simplified(graph, inputs, fw_compiler=None, *, inference_compiler=None):
        compiler = inference_compiler or fw_compiler
        return compiler(graph, inputs)

    module.__dict__["aot_module_simplified"] = aot_module_simplified
    return module


def test_cache_saves_outer_result_when_auxiliary_inputs_match(aot_module, tmp_path):
    inputs = [torch.zeros(1, dtype=torch.float16), 1]
    outer = SimpleNamespace(get_code=lambda: "outer code")
    auxiliary = SimpleNamespace(get_code=lambda: "auxiliary code")

    def compile_outer(graph, inputs):
        compiled = aot_module.aot_module_simplified(object(), inputs, inference_compiler=lambda *args: auxiliary)
        assert compiled is auxiliary
        return outer

    with _capture_npugraph_ex_artifact(aot_module, cache_enabled=True) as captured:
        compiled = aot_module.aot_module_simplified(object(), inputs, inference_compiler=compile_outer)

    assert compiled is outer
    assert captured == [outer]
    cache_path = tmp_path / "outer"
    assert _save_npugraph_ex_artifact(str(cache_path), captured[0])
    assert cache_path.read_text(encoding="utf-8") == "outer code"


def test_failed_compilation_restores_aot_before_next_cache_write(aot_module, tmp_path):
    original_aot = aot_module.aot_module_simplified

    with (
        pytest.raises(RuntimeError, match="backend failed"),
        _capture_npugraph_ex_artifact(aot_module, cache_enabled=True),
    ):
        aot_module.aot_module_simplified(object(), [], inference_compiler=lambda *args: object())
        raise RuntimeError("backend failed")

    assert aot_module.aot_module_simplified is original_aot
    with _capture_npugraph_ex_artifact(aot_module, cache_enabled=True) as captured:
        aot_module.aot_module_simplified(
            object(), [], inference_compiler=lambda *args: SimpleNamespace(get_code=lambda: "next graph")
        )
    assert _save_npugraph_ex_artifact(str(tmp_path / "next"), captured[0])
    assert (tmp_path / "next").read_text(encoding="utf-8") == "next graph"


def test_concurrent_compile_cannot_supply_another_contexts_artifact(aot_module):
    outer = object()
    other = object()
    original_aot = aot_module.aot_module_simplified

    def compile_other():
        with _capture_npugraph_ex_artifact(aot_module, cache_enabled=True) as captured:
            compiled = aot_module.aot_module_simplified(object(), [], inference_compiler=lambda *args: other)
        return compiled, captured

    with (
        ThreadPoolExecutor(max_workers=1) as executor,
        _capture_npugraph_ex_artifact(aot_module, cache_enabled=True) as captured,
    ):
        assert executor.submit(compile_other).result(timeout=5) == (other, [])
        aot_module.aot_module_simplified(object(), [], inference_compiler=lambda *args: outer)
    assert captured == [outer]
    assert aot_module.aot_module_simplified is original_aot


def test_cache_capture_rejects_multiple_top_level_aot_calls(aot_module):
    with _capture_npugraph_ex_artifact(aot_module, cache_enabled=True) as captured:
        for _ in range(2):
            aot_module.aot_module_simplified(object(), [], inference_compiler=lambda *args: object())

    assert not captured


def test_cache_capture_without_artifact_api_skips_save():
    with _capture_npugraph_ex_artifact(None, cache_enabled=True) as captured:
        pass

    assert not captured


def _prepare_load_fallback(tmp_path, monkeypatch, py_code, load_artifacts):
    inputs = [torch.zeros(1, dtype=torch.float16)]
    key = "subgraph_0"
    (tmp_path / f"{key}_aot_v1_{_artifact_signature(inputs)}").write_text(py_code, encoding="utf-8")
    backend = ModuleType("npugraph_ex.npu_fx_compiler")
    backend.__dict__["_CompiledFxArtifacts"] = SimpleNamespace
    backend.__dict__["_CompiledFxGraph"] = SimpleNamespace(load_artifacts=load_artifacts)
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    sentinel = object()
    calls = []

    def fake_compile(*args, **kwargs):
        calls.append(args)
        return sentinel, (key, None)

    monkeypatch.setattr("vllm_ascend.compilation.compiler_interface.npugraph_ex_compile", fake_compile)
    monkeypatch.setattr(
        "vllm_ascend.compilation.compiler_interface.get_ascend_config",
        lambda: SimpleNamespace(ascend_compilation_config=object()),
    )
    compiler = object.__new__(AscendCompiler)
    compiler.cache_dir = str(tmp_path)
    compiler.vllm_config = object()
    graph = torch.fx.symbolic_trace(lambda x: (x,))
    return compiler, key, inputs, graph, sentinel, calls


def test_triton_artifact_is_recompiled_on_load(tmp_path, monkeypatch):
    backend = SimpleNamespace(load_artifacts=lambda artifacts: lambda: artifacts.py_code)
    compiler, key, inputs, graph, sentinel, calls = _prepare_load_fallback(
        tmp_path, monkeypatch, "arg0_1, = args\n# triton_kernel_wrapper", backend.load_artifacts
    )

    assert AscendCompiler.load(compiler, (key, None), graph, inputs, 0, None) is sentinel
    assert calls


def test_replay_failure_is_recompiled_on_load(tmp_path, monkeypatch):
    def fail(_artifacts):
        raise RuntimeError("corrupted artifact")

    compiler, key, inputs, graph, sentinel, calls = _prepare_load_fallback(
        tmp_path, monkeypatch, "arg0_1, = args\n# stale", fail
    )

    assert AscendCompiler.load(compiler, (key, None), graph, inputs, 0, None) is sentinel
    assert calls
