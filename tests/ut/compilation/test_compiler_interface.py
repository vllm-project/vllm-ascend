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


def test_sym_range_full_decode_only_av_keeps_small_varlen_buckets():
    """Adaptive verification captures varlen decode token sizes including sizes
    below K+1 (e.g. 1, 2, 4 at K=5) without rounding up to K+1."""
    varlen_sizes = [1, 2, 4, 6, 8, 12, 16, 24]
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=5,
            enable_adaptive_verification=True,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=512),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=varlen_sizes,
            max_cudagraph_capture_size=24,
            max_decode_cudagraph_capture_requests=64,
            decode_cudagraph_capture_request_sizes=[1, 2, 4],
        ),
        get_varlen_decode_cudagraph_token_sizes=lambda q: varlen_sizes if q == 6 else [],
    )
    ascend_compilation_config = SimpleNamespace(enable_static_kernel=True, enable_super_kernel=False)
    captured = {}
    _configure_backend(
        SimpleNamespace(),
        ascend_compilation_config,
        vllm_config,
        lambda _cfg, payload: captured.update(payload["options"]),
    )

    assert captured["_vllm_aclnn_static_kernel_sym_range"] == varlen_sizes


def test_sym_range_full_and_piecewise_scales_decode_request_sizes_to_tokens():
    """In FULL_AND_PIECEWISE with speculative decoding, decode request sizes
    must be converted to token counts (num_reqs * query_len) rather than merged
    as raw request counts."""
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=5,
            enable_adaptive_verification=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=32, max_num_batched_tokens=1024),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[6, 12, 24, 48, 128, 256],
            max_cudagraph_capture_size=256,
            prefill_cudagraph_capture_token_sizes=[128, 256],
            decode_cudagraph_capture_request_sizes=[1, 2, 4, 8],
            max_decode_cudagraph_capture_tokens=256,
        ),
        get_decode_cudagraph_query_lens=lambda q: {q: 32},
    )
    ascend_compilation_config = SimpleNamespace(enable_static_kernel=True, enable_super_kernel=False)
    captured = {}
    _configure_backend(
        SimpleNamespace(),
        ascend_compilation_config,
        vllm_config,
        lambda _cfg, payload: captured.update(payload["options"]),
    )

    assert captured["_vllm_aclnn_static_kernel_sym_range"] == [128, 256, 6, 12, 24, 48]


def test_sym_range_full_and_piecewise_av_includes_varlen_decode_sizes():
    """FULL_AND_PIECEWISE with adaptive verification must include both prefill
    token sizes and varlen decode token sizes."""
    varlen_sizes = [1, 2, 4, 6, 8, 12, 16, 24, 48]
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=5,
            enable_adaptive_verification=True,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=32, max_num_batched_tokens=1024),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=varlen_sizes + [256, 512],
            max_cudagraph_capture_size=512,
            prefill_cudagraph_capture_token_sizes=[256, 512],
            decode_cudagraph_capture_request_sizes=[1, 2, 4, 8],
            max_decode_cudagraph_capture_requests=32,
        ),
        get_varlen_decode_cudagraph_token_sizes=lambda q: varlen_sizes if q == 6 else [],
    )
    ascend_compilation_config = SimpleNamespace(enable_static_kernel=True, enable_super_kernel=False)
    captured = {}
    _configure_backend(
        SimpleNamespace(),
        ascend_compilation_config,
        vllm_config,
        lambda _cfg, payload: captured.update(payload["options"]),
    )

    assert captured["_vllm_aclnn_static_kernel_sym_range"] == [256, 512, *varlen_sizes]


def test_sym_range_full_decode_only_split_grid_excludes_draft_token_pollution():
    """Under FULL_DECODE_ONLY without AV, split decode_request_sizes should
    produce exact target token sizes (n * (K+1)) without compiling draft-only
    1-token sizes or bogus rounded sizes from cudagraph_capture_sizes."""
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=5,
            enable_adaptive_verification=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=32, max_num_batched_tokens=512),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            # Main's union includes 1-token draft sizes (1, 2, 4, 8, 16) alongside target sizes.
            cudagraph_capture_sizes=[1, 2, 4, 6, 8, 12, 16, 24, 48],
            max_cudagraph_capture_size=48,
            decode_cudagraph_capture_request_sizes=[1, 2, 4, 8],
            max_decode_cudagraph_capture_tokens=512,
        ),
        get_decode_cudagraph_query_lens=lambda q: {q: 32},
    )
    ascend_compilation_config = SimpleNamespace(enable_static_kernel=True, enable_super_kernel=False)
    captured = {}
    _configure_backend(
        SimpleNamespace(),
        ascend_compilation_config,
        vllm_config,
        lambda _cfg, payload: captured.update(payload["options"]),
    )

    assert captured["_vllm_aclnn_static_kernel_sym_range"] == [6, 12, 24, 48]


def test_sym_range_torchair_fallback_matches_piecewise_and_decode_tokens():
    """The torchair fallback branch must compute the same sym_range as
    npugraph_ex under FULL_AND_PIECEWISE."""
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=5,
            enable_adaptive_verification=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=32, max_num_batched_tokens=1024),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[6, 12, 24, 48, 128, 256],
            max_cudagraph_capture_size=256,
            prefill_cudagraph_capture_token_sizes=[128, 256],
            decode_cudagraph_capture_request_sizes=[1, 2, 4, 8],
            max_decode_cudagraph_capture_tokens=256,
        ),
        get_decode_cudagraph_query_lens=lambda q: {q: 32},
    )
    ascend_compilation_config = SimpleNamespace(enable_static_kernel=True, enable_super_kernel=False)
    torchair_cfg = SimpleNamespace(
        mode=None,
        debug=SimpleNamespace(
            run_eagerly=False,
            aclgraph=SimpleNamespace(disable_reinplace_inplaceable_ops_pass=False),
        ),
        experimental_config=SimpleNamespace(
            aclgraph=SimpleNamespace(
                _aclnn_static_shape_kernel=False,
                _aclnn_static_shape_kernel_sym_value_range=None,
            )
        ),
    )

    _configure_backend(torchair_cfg, ascend_compilation_config, vllm_config, process_kwargs_options=None)

    assert torchair_cfg.experimental_config.aclgraph._aclnn_static_shape_kernel is True
    assert torchair_cfg.experimental_config.aclgraph._aclnn_static_shape_kernel_sym_value_range == [
        128,
        256,
        6,
        12,
        24,
        48,
    ]


def test_sym_range_full_mode_uses_prefill_token_sizes_under_split_grid():
    """CUDAGraphMode.FULL captures token-keyed graphs from prefill token sizes
    rather than scaling decode request sizes."""
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=5,
            enable_adaptive_verification=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=32, max_num_batched_tokens=512),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL,
            cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32],
            max_cudagraph_capture_size=32,
            prefill_cudagraph_capture_token_sizes=[1, 2, 4, 8, 16, 32],
            decode_cudagraph_capture_request_sizes=[1, 2, 4, 8],
        ),
    )
    ascend_compilation_config = SimpleNamespace(enable_static_kernel=True, enable_super_kernel=False)
    captured = {}
    _configure_backend(
        SimpleNamespace(),
        ascend_compilation_config,
        vllm_config,
        lambda _cfg, payload: captured.update(payload["options"]),
    )

    assert captured["_vllm_aclnn_static_kernel_sym_range"] == [1, 2, 4, 8, 16, 32]


def test_sym_range_full_decode_only_av_legacy_fallback_and_empty_split_grid():
    """AV without get_varlen_decode_cudagraph_token_sizes falls back to
    cudagraph_capture_sizes without K+1 truncation/rounding, and an empty split
    decode list produces an empty decode sym_range."""
    legacy_av_cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=5,
            enable_adaptive_verification=True,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=128),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[1, 2, 4, 8, 16],
            max_cudagraph_capture_size=16,
        ),
    )
    ascend_compilation_config = SimpleNamespace(enable_static_kernel=True, enable_super_kernel=False)
    captured = {}
    _configure_backend(
        SimpleNamespace(),
        ascend_compilation_config,
        legacy_av_cfg,
        lambda _cfg, payload: captured.update(payload["options"]),
    )
    assert captured["_vllm_aclnn_static_kernel_sym_range"] == [1, 2, 4, 8, 16]

    empty_split_cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=5,
            enable_adaptive_verification=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=128),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[64, 128],
            prefill_cudagraph_capture_token_sizes=[64, 128],
            decode_cudagraph_capture_request_sizes=[],
            max_decode_cudagraph_capture_tokens=128,
        ),
    )
    captured_empty = {}
    _configure_backend(
        SimpleNamespace(),
        ascend_compilation_config,
        empty_split_cfg,
        lambda _cfg, payload: captured_empty.update(payload["options"]),
    )
    assert captured_empty["_vllm_aclnn_static_kernel_sym_range"] == [64, 128]
