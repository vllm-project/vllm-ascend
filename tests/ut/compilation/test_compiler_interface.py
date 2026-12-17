"""Tests for static kernel sym_range selection in _configure_backend."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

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

from vllm_ascend.compilation.compiler_interface import _configure_backend  # noqa: E402
from vllm_ascend.compilation.static_kernel import (  # noqa: E402
    get_parallel_draft_capture_token_sizes,
    get_static_kernel_capture_token_sizes,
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
        speculative_config=None,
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


def _configure_options(vllm_config, enable_super_kernel=False):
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


def _make_decode_config(
    *,
    mode=CUDAGraphMode.FULL_DECODE_ONLY,
    capture_sizes=(),
    decode_request_sizes=(1, 2, 4),
    max_capture_size=8,
    max_decode_tokens=8,
    num_speculative_tokens=3,
    max_num_seqs=4,
    max_num_batched_tokens=16,
    speculator_config=None,
):
    compilation_config = SimpleNamespace(
        cudagraph_mode=mode,
        cudagraph_capture_sizes=list(capture_sizes),
        max_cudagraph_capture_size=max_capture_size,
        decode_cudagraph_capture_request_sizes=list(decode_request_sizes),
        max_decode_cudagraph_capture_tokens=max_decode_tokens,
    )
    speculative_config = SimpleNamespace(
        num_speculative_tokens=num_speculative_tokens,
        enforce_eager=False,
        speculator_config=speculator_config,
        enable_adaptive_verification=False,
    )
    return SimpleNamespace(
        compilation_config=compilation_config,
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
        speculative_config=speculative_config,
        uniform_decode_query_len=num_speculative_tokens + 1,
    )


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
def test_sym_range_uses_capture_token_sizes_otherwise(mode):
    """Every mode uses the resolved capture token sizes."""
    options = _run_configure_backend(mode, [16, 1024])

    assert options["_vllm_aclnn_static_kernel_sym_range"] == [16, 1024]


def test_sym_range_uses_resolved_capture_token_sizes():
    """The resolved cudagraph_capture_sizes already holds every captured
    graph's token count; raw prefill/decode grids are not merged again."""
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[1024, 2048, 4096],
            prefill_cudagraph_capture_token_sizes=[1024, 2048],
            decode_cudagraph_capture_request_sizes=[16, 2048],
        ),
        speculative_config=None,
    )
    ascend_compilation_config = SimpleNamespace(enable_static_kernel=True, enable_super_kernel=False)
    captured = {}

    def process_kwargs_options(config, payload):
        captured.update(payload["options"])

    _configure_backend(SimpleNamespace(), ascend_compilation_config, vllm_config, process_kwargs_options)
    assert captured["_vllm_aclnn_static_kernel_sym_range"] == [1024, 2048, 4096]


def test_parallel_draft_shapes_cover_their_own_query_width():
    """The resolved capture sizes hold the target's shapes; the parallel
    drafter's uniform-query shapes must be added separately."""
    vllm_config = _make_decode_config(
        capture_sizes=[4, 8],
        speculator_config=SimpleNamespace(
            parallel_drafting=True,
            base_method="dspark",
            num_query_tokens=3,
        ),
    )
    assert get_parallel_draft_capture_token_sizes(vllm_config) == (3, 6)
    assert get_static_kernel_capture_token_sizes(vllm_config) == [3, 4, 6, 8]

    options = _configure_options(vllm_config)
    assert options["_vllm_aclnn_static_kernel_sym_range"] == [3, 4, 6, 8]


@pytest.mark.parametrize(
    ("base_method", "sample_from_anchor", "expected"),
    [
        ("dspark", True, (3, 6)),
        ("dspark", False, (4, 8)),
        ("dflash", None, (4, 8)),
    ],
)
def test_parallel_draft_width_from_checkpoint_layout(base_method, sample_from_anchor, expected):
    """vLLM 0.34 DFlash/DSpark configs do not expose num_query_tokens."""
    vllm_config = _make_decode_config(
        capture_sizes=[4, 8],
        speculator_config=SimpleNamespace(parallel_drafting=True, base_method=base_method),
    )
    vllm_config.speculative_config.draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(sample_from_anchor=sample_from_anchor)
    )
    assert get_parallel_draft_capture_token_sizes(vllm_config) == expected


def test_resolved_capture_sizes_keep_draft_shapes_below_target_query_len():
    """vLLM records one-token draft decode (EAGLE/MTP) token counts in
    cudagraph_capture_sizes. They can be below the target query length and must
    not be filtered out."""
    vllm_config = _make_decode_config(
        capture_sizes=[1, 2, 4, 5, 8, 9, 10],
        decode_request_sizes=[1, 2],
        max_capture_size=10,
        max_decode_tokens=10,
        num_speculative_tokens=4,
        max_num_seqs=2,
        max_num_batched_tokens=10,
        speculator_config=SimpleNamespace(parallel_drafting=False),
    )
    assert get_static_kernel_capture_token_sizes(vllm_config) == [1, 2, 4, 5, 8, 9, 10]
    options = _configure_options(vllm_config)
    assert options["_vllm_aclnn_static_kernel_sym_range"] == [1, 2, 4, 5, 8, 9, 10]


def test_parallel_draft_respects_the_ascend_dfly_capacity():
    """AscendFlashDFlySpeculator caps its request grid by its query width and
    filters decode_cudagraph_capture_request_sizes to that capacity."""
    vllm_config = _make_decode_config(
        capture_sizes=[],
        decode_request_sizes=[1, 2, 4, 8],
        max_capture_size=24,
        max_decode_tokens=24,
        num_speculative_tokens=2,
        max_num_seqs=8,
        max_num_batched_tokens=12,
        speculator_config=SimpleNamespace(parallel_drafting=True, base_method="dfly"),
    )
    assert get_parallel_draft_capture_token_sizes(vllm_config) == (3, 6, 12)


def test_parallel_draft_shapes_require_full_decode_graphs():
    vllm_config = _make_decode_config(
        mode=CUDAGraphMode.PIECEWISE,
        speculator_config=SimpleNamespace(parallel_drafting=True, num_query_tokens=3),
    )
    assert get_parallel_draft_capture_token_sizes(vllm_config) == ()


def test_non_parallel_speculator_adds_no_draft_shapes():
    vllm_config = _make_decode_config(
        capture_sizes=[5, 10],
        speculator_config=SimpleNamespace(parallel_drafting=False),
    )
    assert get_parallel_draft_capture_token_sizes(vllm_config) == ()
    assert get_static_kernel_capture_token_sizes(vllm_config) == [5, 10]


def test_super_kernel_options_enabled():
    options = _run_configure_backend(CUDAGraphMode.PIECEWISE, [16], enable_super_kernel=True)

    assert options["super_kernel_optimize"] is True
