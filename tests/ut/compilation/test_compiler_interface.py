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


def _run_configure_backend(mode, capture_sizes, enable_super_kernel=False, world_size=1):
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(world_size_across_dp=world_size, pipeline_parallel_size=1, use_ubatching=False),
        is_mm_encoder_only=False,
        speculative_config=None,
        compilation_config=SimpleNamespace(
            cudagraph_mode=mode,
            cudagraph_capture_sizes=capture_sizes,
        ),
    )
    ascend_compilation_config = SimpleNamespace(
        enable_npugraph_ex=True,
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
        parallel_config=SimpleNamespace(world_size_across_dp=1),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.PIECEWISE,
            cudagraph_capture_sizes=[4096],
            prefill_cudagraph_capture_token_sizes=[1024, 2048],
            decode_cudagraph_capture_request_sizes=[16, 2048],
        ),
    )
    ascend_compilation_config = SimpleNamespace(
        enable_static_kernel=True, enable_super_kernel=False, enable_npugraph_ex=True
    )
    captured = {}

    def process_kwargs_options(config, payload):
        captured.update(payload["options"])

    _configure_backend(SimpleNamespace(), ascend_compilation_config, vllm_config, process_kwargs_options)
    assert captured["_vllm_aclnn_static_kernel_sym_range"] == [1024, 2048, 16]


def test_super_kernel_options_enabled():
    options = _run_configure_backend(CUDAGraphMode.PIECEWISE, [16], enable_super_kernel=True)

    assert options["super_kernel_optimize"] is True


def test_distributed_fx_graph_cannot_lazily_compile_a_new_symbol():
    # A shape that occurs on just one TP pair must not start a world collective.
    options = _run_configure_backend(CUDAGraphMode.PIECEWISE, [4, 5, 6, 8], world_size=8)
    assert options["force_eager"] is True
    assert not options.get("static_kernel_compile", False)


def test_distributed_legacy_backend_cannot_lazily_compile_either():
    graph_options = SimpleNamespace(_aclnn_static_shape_kernel=False)
    backend = SimpleNamespace(
        debug=SimpleNamespace(aclgraph=SimpleNamespace()),
        experimental_config=SimpleNamespace(aclgraph=graph_options),
    )
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(world_size_across_dp=8, pipeline_parallel_size=1, use_ubatching=False),
        is_mm_encoder_only=False,
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE, cudagraph_capture_sizes=[4, 5, 6, 8]),
    )
    _configure_backend(backend, SimpleNamespace(enable_static_kernel=True, enable_npugraph_ex=True), cfg)
    assert not graph_options._aclnn_static_shape_kernel


def test_distributed_artifacts_do_not_reuse_the_old_lazy_compile_key():
    config = SimpleNamespace(enable_static_kernel=True, enable_super_kernel=False, enable_npugraph_ex=True)
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(world_size_across_dp=8, pipeline_parallel_size=1, use_ubatching=False),
        speculative_config=None,
        is_mm_encoder_only=False,
    )
    with patch(
        "vllm_ascend.compilation.compiler_interface.get_ascend_config",
        return_value=SimpleNamespace(ascend_compilation_config=config),
    ):
        compiler = AscendCompiler()
        assert compiler.compile_factors(cfg)["static_kernel_mode"] == "WARMUP"
        cfg.parallel_config.world_size_across_dp = 1
        assert compiler.compile_factors(cfg)["static_kernel_mode"] == "FX"
        # A rank-local config must never re-enable lazy compilation in a larger default group.
        with (
            patch("vllm_ascend.compilation.static_kernel.torch.distributed.is_initialized", return_value=True),
            patch("vllm_ascend.compilation.static_kernel.torch.distributed.get_world_size", return_value=8),
        ):
            assert compiler.compile_factors(cfg)["static_kernel_mode"] == "DISABLED"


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
