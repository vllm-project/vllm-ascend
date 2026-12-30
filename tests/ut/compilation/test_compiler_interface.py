"""Tests for Ascend compiler configuration and graph caching."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.standalone_ar.config import StandaloneARSpeculatorConfig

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
    _compute_static_kernel_sizes,
    _configure_backend,
    npugraph_ex_compile,
)

for _name in _installed_stub_names:
    # Drop the temporary stubs again so importlib.util.find_spec() keeps
    # reporting npugraph_ex as absent for later collectors (a spec-less
    # sys.modules entry makes find_spec raise ValueError).
    sys.modules.pop(_name, None)


def _run_configure_backend(mode, capture_sizes, enable_super_kernel=False, **split_sizes):
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=mode,
            cudagraph_capture_sizes=capture_sizes,
            **split_sizes,
        ),
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=8),
    )
    ascend_compilation_config = SimpleNamespace(
        enable_npugraph_ex=True,
        enable_static_kernel=True,
        enable_super_kernel=enable_super_kernel,
    )
    compiler = AscendCompiler()
    with patch("vllm_ascend.compilation.compiler_interface.get_ascend_config") as get_config:
        get_config.return_value.ascend_compilation_config = ascend_compilation_config
        compiler.compile_factors(vllm_config)
    with patch("vllm_ascend.compilation.compiler_interface.initialize_static_kernel_runtime"):
        compiler.initialize_cache("", prefix="backbone")
    options = {}

    def process_kwargs_options(config, payload):
        options.update(payload["options"])

    _configure_backend(SimpleNamespace(), ascend_compilation_config, compiler._token_sizes, process_kwargs_options)
    torchair = MagicMock()
    _configure_backend(torchair, ascend_compilation_config, compiler._token_sizes)
    return options, torchair.experimental_config.aclgraph._aclnn_static_shape_kernel_sym_value_range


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
    options, torchair_sizes = _run_configure_backend(mode, capture_sizes)

    assert options["static_kernel_compile"] is True
    assert options["_vllm_aclnn_static_kernel_sym_range"] == capture_sizes
    assert torchair_sizes == []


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
    options, torchair_sizes = _run_configure_backend(mode, [1, 2, 4, 16, 1024])
    assert options["_vllm_aclnn_static_kernel_sym_range"] == torchair_sizes == [1, 2, 4]


@pytest.mark.parametrize(
    "prefix, query_lens, budget, expected",
    [
        ("backbone", {4: 8}, 32, [4, 8, 16, 32]),
        ("eagle_head", {4: 8}, 32, [1, 2, 3, 4, 5, 6, 8, 16, 32]),
        ("eagle_head", {4: 10}, 32, [1, 2, 3, 4, 5, 6, 8, 10, 16, 32]),
        ("eagle_head", {4: 12}, 32, [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 32]),
        ("eagle_head", {4: 8}, 7, [1, 2, 3, 4, 5, 6, 7]),
        ("dflash_head", {4: 8}, 32, [4, 8, 16, 32]),
        ("dspark_head", {4: 8}, 10, [3, 6, 9]),
        ("dspark_head", {4: 8}, 2, []),
        ("draft_model", {4: 8}, 32, [1, 2, 3, 4, 5, 6, 8, 10, 20, 30]),
        ("other", {4: 8}, 32, [4, 5, 6, 8, 16, 32]),
        ("backbone", {4: 12}, 32, [4, 8, 16, 32]),
        ("backbone", {4: 8}, 13, [4, 8, 12]),
        ("backbone", {4: 2, 2: 3}, 32, [2, 4, 6, 8]),
    ],
)
def test_split_decode_static_kernel_grid(monkeypatch, prefix, query_lens, budget, expected):
    """Compile and cache-miss recompilation must use the same model's warmup sizes."""
    from vllm_ascend.compilation import compiler_interface as ci

    max_num_seqs = max(query_lens.values())
    draft_sizes = [n for n in (1, 2, 3, 4, 5, 6, 8, 10, 12) if n <= max_num_seqs]
    spec = SimpleNamespace(
        num_speculative_tokens=3,
        enable_adaptive_verification=False,
        enforce_eager=False,
        prefill_context_kv_only=False,
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace()),
    )
    spec.speculator_config = {
        "dflash_head": DFlashSpeculatorConfig,
        "dspark_head": DSparkSpeculatorConfig,
        "draft_model": StandaloneARSpeculatorConfig,
    }.get(prefix, MTPSpeculatorConfig)(spec)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=sorted(set(draft_sizes) | {4, 8, 16, 32}),
            decode_cudagraph_capture_request_sizes=[1, 2, 4, 8],
            max_cudagraph_capture_size=32,
            max_decode_cudagraph_capture_tokens=budget,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        speculative_config=spec,
        uniform_decode_query_len=4,
        get_decode_cudagraph_query_lens=lambda q: query_lens if q == 4 else {q: max_num_seqs},
        get_draft_decode_cudagraph_request_sizes=lambda: draft_sizes,
    )
    ascend = SimpleNamespace(enable_npugraph_ex=True, enable_static_kernel=True, enable_super_kernel=False)
    monkeypatch.setattr(ci, "get_ascend_config", lambda: SimpleNamespace(ascend_compilation_config=ascend))
    monkeypatch.setattr(ci, "initialize_static_kernel_runtime", MagicMock())
    compute = MagicMock(wraps=_compute_static_kernel_sizes)
    monkeypatch.setattr(ci, "_compute_static_kernel_sizes", compute)
    compiler = AscendCompiler()
    sizes = compiler.compile_factors(config)["static_kernel_sizes"]
    compiler.initialize_cache("", disable_cache=True, prefix=prefix)

    assert sizes.get(prefix, sizes["default"]) == expected

    options = {}

    def compile_graph(graph, inputs, compiler_config, token_sizes, *args):
        _configure_backend(
            SimpleNamespace(), ascend, token_sizes, lambda _, payload: options.update(payload["options"])
        )
        assert token_sizes.torchair == expected
        return None, None

    monkeypatch.setattr(ci, "npugraph_ex_compile", compile_graph)
    compiler.compile(MagicMock(), [], {}, MagicMock())
    assert options["_vllm_aclnn_static_kernel_sym_range"] == expected

    options.clear()
    compiler.load(("key", None), MagicMock(), [], 0, MagicMock())
    assert options["_vllm_aclnn_static_kernel_sym_range"] == expected
    compute.assert_called_once_with(config)


def test_initialize_cache_before_compile_factors():
    compiler = AscendCompiler()
    with patch("vllm_ascend.compilation.compiler_interface.initialize_static_kernel_runtime") as init_runtime:
        compiler.initialize_cache("cache", disable_cache=True, prefix="dspark_head")
        init_runtime.assert_not_called()
    assert compiler.cache_dir == "cache"
    assert compiler.disable_cache
    assert compiler._token_sizes is None


def test_mtp5_uses_resolved_token_sizes():
    """vLLM already resolved the legacy 56-token slot to 60. Keep it without rounding 16 to 18."""
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[1, 6, 8, 10, 12, 14, 16, 48, 56, 60, 64],
            max_cudagraph_capture_size=64,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
        uniform_decode_query_len=6,
    )
    assert _compute_static_kernel_sizes(config) == {"default": [6, 8, 10, 12, 14, 16, 48, 56, 60, 64]}


def test_adaptive_target_with_eager_draft():
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[1, 3, 4, 6, 8],
            max_cudagraph_capture_size=8,
            max_decode_cudagraph_capture_tokens=8,
        ),
        speculative_config=SimpleNamespace(enable_adaptive_verification=True, enforce_eager=True),
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        uniform_decode_query_len=4,
        get_decode_cudagraph_query_lens=lambda q: {q: 2},
        get_varlen_decode_cudagraph_token_sizes=MagicMock(return_value=[1, 3, 6, 8]),
    )
    # A legacy unified grid has no separate target override.
    assert _compute_static_kernel_sizes(config) == {"default": [4, 6, 8]}
    config.compilation_config.decode_cudagraph_capture_request_sizes = [1, 2]
    assert _compute_static_kernel_sizes(config) == {"default": [4, 6, 8], "backbone": [1, 3, 6, 8]}
    config.get_varlen_decode_cudagraph_token_sizes.assert_called_once_with(4)


def test_sym_range_covers_split_prefill_and_decode_grids():
    """Newer vllm resolves prefill token sizes and decode request sizes
    separately; under PIECEWISE both grids must enter the sym_range."""
    options, torchair_sizes = _run_configure_backend(
        CUDAGraphMode.PIECEWISE,
        [1, 8, 4096],
        prefill_cudagraph_capture_token_sizes=[1024, 2048],
        decode_cudagraph_capture_request_sizes=[16, 2048],
    )
    assert options["_vllm_aclnn_static_kernel_sym_range"] == [1024, 2048, 16]
    assert torchair_sizes == [1, 8]


def test_super_kernel_options_enabled():
    options, _ = _run_configure_backend(CUDAGraphMode.PIECEWISE, [16], enable_super_kernel=True)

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
            token_sizes=None,
            ascend_compilation_config=SimpleNamespace(enable_static_kernel=False),
            compile_range=MagicMock(),
            key="backbone",
            cache_dir=cache_dir,
        )

    assert Compiler._get_compiled_gm is original
