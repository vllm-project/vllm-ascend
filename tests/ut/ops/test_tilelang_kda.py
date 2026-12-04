# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for WholeKDA scheduling, workspace binding and replay checks."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch


@pytest.fixture(scope="module")
def kda():
    # Load the real binding and its relative imports without initializing vLLM's
    # accelerator plugins or requiring an Ascend TileLang compiler in CPU CI.
    directory = Path(__file__).resolve().parents[3] / "vllm_ascend" / "ops" / "tilelang" / "megaKda"
    package = ModuleType("_test_mega_kda")
    package.__path__ = [str(directory)]
    placeholders = {
        name: Mock()
        for name in (
            "tilelang",
            "tilelang.ascend",
            "tilelang.ascend.language",
            "tilelang.language",
            "tilelang.language.builtin",
            "tvm",
        )
    }
    with patch.dict(sys.modules, {package.__name__: package, **placeholders}):
        spec = importlib.util.spec_from_file_location(f"{package.__name__}.kda", directory / "kda.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def operator(kda):
    op = kda.WholeKDA.__new__(kda.WholeKDA)
    op.config = (1e-6, -5, (10, 2, 3, 4, 5, 16, 16))
    op.tokens_capacity = 16
    op.atlas_850e = True
    op._vendor_gemm = False
    op._records_by_request = False
    for field in ("win", "wo", "wf", "wg", "cw", "conv", "state", "a", "dt", "nw", "corr", "kg"):
        setattr(op, field, object())
    return op


@pytest.mark.parametrize(
    ("batch", "tokens", "atlas_850e", "tile_rows", "simd", "paired", "diagonal", "strided", "output_k_group"),
    [
        (1, 1, True, 16, False, False, False, False, 4),
        (1, 1, False, 16, False, False, False, False, 0),
        (2, 1, True, 16, False, False, True, False, 4),
        (1, 2, True, 16, False, False, False, False, 0),
        (1, 3, True, 16, False, False, False, False, 0),
        (1, 4, True, 16, False, False, False, False, 0),
        (1, 5, True, 16, False, False, False, False, 0),
        (1, 2, False, 16, False, False, False, False, 0),
        (2, 1, False, 16, False, False, True, False, 0),
        (10, 1, True, 16, True, False, True, False, 4),
        (11, 1, True, 16, True, False, False, False, 0),
        (1, 6, True, 16, False, False, False, False, 4),
        (2, 6, True, 16, False, False, False, True, 4),
        (2, 8, True, 16, False, False, False, False, 0),
        (3, 6, True, 32, False, False, False, True, 4),
        (2, 2, True, 16, False, False, False, False, 0),
        (3, 2, True, 16, False, False, False, False, 0),
        (3, 2, False, 16, False, False, False, False, 0),
        (4, 2, True, 16, False, False, False, False, 0),
        (5, 2, True, 16, False, False, False, False, 0),
        (6, 2, True, 16, False, False, False, False, 0),
        (4, 4, True, 16, False, False, False, False, 0),
        (2, 5, True, 16, False, False, False, False, 0),
        (3, 5, True, 16, False, False, False, False, 0),
        (4, 5, True, 32, False, False, False, False, 0),
        (5, 5, True, 32, False, False, False, False, 0),
        (6, 5, True, 32, False, False, False, False, 0),
        (6, 6, True, 48, False, False, False, True, 4),
        (7, 4, True, 32, False, False, False, False, 0),
        (7, 6, True, 64, True, True, True, False, 1),
        (9, 6, True, 64, True, True, True, False, 1),
        (9, 8, True, 80, False, False, False, False, 0),
        (10, 6, True, 64, True, True, True, False, 1),
        (10, 6, False, 64, True, False, True, True, 0),
        (11, 6, True, 80, True, False, False, False, 0),
        (50, 6, True, 304, True, False, False, False, 0),
        (51, 6, True, 320, True, False, False, False, 0),
        (2, 8, False, 16, False, False, False, False, 0),
        (2, 9, False, 32, True, False, True, False, 0),
        (9, 11, True, 112, True, False, True, False, 0),
        (9, 12, True, 112, False, False, False, False, 0),
        (31, 10, False, 320, True, False, False, False, 0),
        (32, 16, False, 512, True, False, False, False, 0),
        (57, 9, False, 288, True, False, False, False, 0),
        (60, 10, False, 320, True, False, False, False, 0),
        (1, 16, True, 16, False, False, False, False, 0),
        (50, 16, True, 416, True, False, False, False, 0),
    ],
)
@pytest.mark.parametrize("workspace_size", [None, 3, 5])
def test_whole_kda_dispatch(
    kda, operator, batch, tokens, atlas_850e, tile_rows, simd, paired, diagonal, strided, output_k_group, workspace_size
):
    # Meta tensors exercise shapes, dtype and view semantics without allocating the model.
    rows = batch * tokens
    x = torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    op = operator
    op.atlas_850e = atlas_850e
    workspace = None if workspace_size is None else op.allocate(x)[:workspace_size]
    with (
        patch.object(kda, "compile_hybrid") as compile_kernel,
        patch.object(kda, "compile_short_output") as compile_output,
    ):
        result = op(x, metadata, workspace)
    schedule = (*op.config, tile_rows, batch == 1, simd, paired, diagonal, strided, tokens, output_k_group)
    vector_checkpoint = atlas_850e and batch == 1 and tokens in (1, 2, 3, 4)
    first = "balanced_input" if paired and batch == 7 else "input"
    short_output = atlas_850e and rows <= 16 and batch <= 10 and tokens <= 8 and (batch, tokens) != (2, 6)
    parts = (first, "middle") if short_output else (first, "middle", "output")
    reuse_weights = atlas_850e and (batch, tokens) in {(3, 2), (4, 2), (5, 2), (2, 5), (3, 5), (4, 5)}
    middle_options = {"reuse_weights": reuse_weights, "records_by_request": False}
    assert compile_kernel.call_args_list == [
        call(*schedule, vector_checkpoint=vector_checkpoint, part=part, **(middle_options if part == "middle" else {}))
        for part in parts
    ]
    assert compile_kernel.return_value.call_count == len(parts)
    args = compile_kernel.return_value.call_args.args
    assert args[0] is x and args[10] is metadata
    buffers = (args[4], args[14], args[3], args[16], args[17])
    padded = (rows + 63) // 64 * 64
    gates = ((rows + 31) // 32 * 32, 64, 128)
    assert [tuple(buf.shape) for buf in buffers] == [(padded, 24896), (rows, 8192), (padded, 4096), gates, gates]
    assert (rows + tile_rows - 1) // tile_rows * tile_rows <= padded
    if workspace is not None:
        assert all(actual is expected for actual, expected in zip(buffers, workspace))
    assert result.shape == (rows, 4096)
    assert result._base is buffers[2]
    if short_output:
        compile_output.assert_called_once_with(tokens)
        compile_output.return_value.assert_called_once()
        normalized, weight, output, accepted = compile_output.return_value.call_args.args
        assert normalized is buffers[1] and weight is op.wo and output is buffers[2]
        assert accepted._base is metadata and accepted.storage_offset() == 2 * batch
    else:
        compile_output.assert_not_called()


@pytest.mark.parametrize("records_by_request", [False, True])
def test_vendor_projections_wrap_the_fused_middle(kda, operator, records_by_request):
    operator._vendor_gemm = True
    operator._records_by_request = records_by_request
    operator._record_capacity = 2
    operator._commit_caches = (object(), object())
    operator._input_weight_t = object()
    operator._output_weight_t = object()
    x = torch.empty(8, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, 2, dtype=torch.int32, device="meta")
    workspace = operator.allocate(x)
    launched = []

    def compile_part(*args, part, **kwargs):
        assert kwargs["records_by_request"] is records_by_request
        return lambda *buffers: launched.append((part, buffers))

    def gemm(a, b, *, out):
        launched.append(("gemm", (a, b, out)))

    with patch.object(kda, "compile_hybrid", side_effect=compile_part), patch.object(torch, "mm", side_effect=gemm):
        result = operator(x, metadata, workspace)

    assert [part for part, _ in launched] == ["gemm", "middle", "gemm"]
    a, b, out = launched[0][1]
    assert a is x and b is operator._input_weight_t and out._base is workspace[0]
    middle = launched[1][1]
    assert middle[4] is workspace[0] and middle[14] is workspace[1]
    assert middle[19:] == (operator._commit_caches if records_by_request else ())
    a, b, out = launched[2][1]
    assert a._base is workspace[1] and b is operator._output_weight_t and out._base is workspace[2]
    assert result._base is workspace[2]


@pytest.mark.parametrize("tokens", range(1, 17))
def test_each_window_length_dispatches_three_stages(kda, operator, tokens):
    batch = 10
    rows = batch * tokens
    x = torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    with (
        patch.object(kda, "compile_hybrid") as compile_kernel,
        patch.object(kda, "compile_short_output") as compile_output,
    ):
        assert operator(x, metadata).shape == x.shape
    schedule = (
        *operator.config,
        ((rows + 15) // 16) * 16,
        False,
        True,
        tokens == 6,
        tokens in (1, 6, 9, 10, 11),
        False,
        tokens,
        {1: 4, 6: 1, 10: 4}.get(tokens, 0),
    )
    parts = ("input", "middle") if tokens == 1 else ("input", "middle", "output")
    middle_options = {"reuse_weights": False, "records_by_request": False}
    assert compile_kernel.call_args_list == [
        call(*schedule, vector_checkpoint=False, part=part, **(middle_options if part == "middle" else {}))
        for part in parts
    ]
    assert compile_kernel.return_value.call_count + compile_output.return_value.call_count == 3


@pytest.mark.parametrize(
    ("batch", "tokens", "separate_gates", "reuse_weights"),
    [(1, 8, False, False), (1, 9, True, False), (1, 16, True, False), (2, 5, True, True)],
)
def test_middle_gate_schedule(kda, batch, tokens, separate_gates, reuse_weights):
    config = SimpleNamespace(
        batch=batch,
        tokens=tokens,
        tile_rows=16,
        simd=False,
        paired=False,
        diagonal=False,
        strided_history=False,
        output_k_group=0,
    )
    phase = SimpleNamespace(
        kernel_source='extern "C" __global__ void main_kernel(int32_t B) {\n}',
        device_mod=SimpleNamespace(functions={}),
    )
    with (
        patch.object(kda, "program"),
        patch.object(kda, "gate_projection_program"),
        patch.object(kda, "small_batch_program") as middle,
    ):
        source, _, _ = kda.compose(config, (), lambda _: phase, part="middle", reuse_weights=reuse_weights)
    assert middle.call_args.kwargs["batch_gates"] is separate_gates
    assert middle.call_args.kwargs["reuse_weights"] is reuse_weights
    assert ("piece_g(B);" in source) is separate_gates


@pytest.mark.parametrize(
    ("conv_row", "atlas_850e", "strided"), [(192, False, False), (197, False, True), (197, True, True)]
)
def test_long_window_with_padded_history(kda, operator, conv_row, atlas_850e, strided):
    batch, tokens = 8, 10
    layout = (12 * conv_row + 3, conv_row, 8192, 64 * 16, 64 * 16, 16, 16)
    operator.config = (1e-6, -5, layout)
    operator.atlas_850e = atlas_850e
    x = torch.empty(batch * tokens, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    with patch.object(kda, "compile_hybrid") as compile_kernel:
        operator(x, metadata)
    compile_kernel.assert_any_call(
        *operator.config,
        80,
        False,
        True,
        False,
        True,
        strided,
        tokens,
        4 if atlas_850e else 0,
        vector_checkpoint=False,
        part="middle",
        reuse_weights=False,
        records_by_request=False,
    )


def test_strided_history_keeps_flat_launch_abi(kda):
    config = SimpleNamespace(
        batch=2,
        tokens=6,
        tile_rows=32,
        simd=False,
        paired=False,
        diagonal=False,
        strided_history=True,
        output_k_group=0,
    )
    signatures = ("int32_t B", "int32_t B", "int32_t conv_blocks", "int32_t B")
    phases = iter(
        SimpleNamespace(
            kernel_source=f'extern "C" __global__ void main_kernel({sig}) {{\n}}',
            device_mod=SimpleNamespace(functions={}),
        )
        for sig in signatures
    )
    with (
        patch.object(kda, "program"),
        patch.object(kda, "gate_projection_program"),
        patch.object(kda, "small_batch_program"),
    ):
        source, _, fields = kda.compose(config, (6200, 193), lambda _: next(phases), part="middle")
    assert fields == ["B", "conv_rows"]
    assert "piece_mid((conv_rows / 193 + (conv_rows % 193 != 0)));" in source


def test_batch10_same_iteration_cube_drain(kda):
    # Retain the instruction boundaries the scheduler consumes from the Ascend lowering.
    # The final Cube-to-Vector copy occurs at it == B. WF and WG have different read windows.
    drain = """      if (1 <= it) {
        asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        asc_copy_l0c2ub(dst, cp);
        asc_sync_intra_arrive(PIPE_FIX, 0);
      }
    }"""
    gate_reads = """      if ((it_1 < (B + 16)) && (16 <= it_1)) {
        asc_copy_gm2ub_align(dst_f, (&(WF[it_1 - 16])));
      }
      if ((it_1 < (B + 17)) && (17 <= it_1)) {
        asc_copy_gm2ub_align(dst_g, (&(WG[it_1 - 17])));
      }"""
    entry = 'extern "C" __global__ void main_kernel(int32_t B, int32_t state_rows) {\n'
    middle = (
        entry
        + """  if ASC_IS_AIC {
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
    asc_disable_hf32();
    for (int32_t it = 0; it < (B + 1); ++it) {
      int32_t condval;
      if (1 <= it) {
        asc_sync_intra_wait(PIPE_MTE1, 17);
        gemm(((__cbuf__ float*)buf_dyn_l1 + (((it + 1) & 1) * 32768)));
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(((it + 1) & 1)));
      }
"""
        + drain
        + """
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(1));
  }
  if ASC_IS_AIV {
    for (int32_t it_1 = 0; it_1 < (B + 19); ++it_1) {
"""
        + gate_reads
        + "\n    }\n  }\n}"
    )

    def compose(part):
        phases = iter(
            SimpleNamespace(kernel_source=source, device_mod=SimpleNamespace(functions={}))
            for source in (entry + "}", entry + "}", middle, entry + "}")
        )
        return kda.compose(config, (0, 0, 8192), lambda _: next(phases), part=part)[0]

    package = ModuleType(kda.__package__)
    package.__path__ = [str(Path(kda.__file__).parent)]
    with (
        patch.dict(sys.modules, {package.__name__: package}),
        patch.object(kda, "program"),
        patch.object(kda, "gate_projection_program"),
        patch.object(kda, "simd_middle_program"),
    ):
        config = SimpleNamespace(
            batch=2,
            tokens=6,
            tile_rows=64,
            simd=True,
            paired=True,
            diagonal=True,
            strided_history=False,
            output_k_group=1,
        )
        middle_source = compose("middle")
        input_source = compose("input")
        balanced_source = compose("balanced_input")
        output_source = compose("output")

    assert "limited_q<832>(Wi,X,P,rows" in input_source
    assert "limited_q<784>(Wi,X,P,rows" in balanced_source
    assert "gate_blocks<1>(" in middle_source
    assert "limited_q" not in middle_source and "piece_o(" not in middle_source
    assert "queue_output" not in middle_source
    assert "gate_blocks" not in input_source and "piece_mid(" not in input_source
    assert "piece_o(B, state_rows);" in output_source and "piece_mid(" not in output_source
    assert drain in middle_source and gate_reads in middle_source
    vector = middle_source.split("inline int fused_tilelang_body_v(", 1)[1]
    assert vector.index("asc_sync_intra_wait(PIPE_MTE2,10)") < vector.index("asc_sync_inter_arrive(PIPE_MTE2,15)")
    assert vector.index("asc_sync_inter_wait(PIPE_MTE2,15)") < vector.index("piece_mid(B, state_rows)")


@pytest.mark.parametrize(("rows", "batch", "capacity"), [(0, 1, 16), (10, 0, 16), (11, 2, 16), (17, 1, 17), (6, 1, 5)])
def test_invalid_window_rejected_before_compilation(kda, operator, rows, batch, capacity):
    operator.tokens_capacity = capacity
    x = torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    with patch.object(kda, "compile_hybrid") as compile_kernel, pytest.raises(ValueError):
        operator(x, metadata)
    compile_kernel.assert_not_called()


@pytest.mark.parametrize(
    "invalid",
    ["hidden_width", "hidden_dtype", "hidden_stride", "metadata_rows", "metadata_dtype", "metadata_stride", "device"],
)
def test_invalid_input_rejected_before_compilation(kda, operator, invalid):
    width = 2048 if invalid == "hidden_width" else 4096
    hidden_dtype = torch.float32 if invalid == "hidden_dtype" else torch.bfloat16
    metadata_rows = 2 if invalid == "metadata_rows" else 3
    metadata_dtype = torch.int64 if invalid == "metadata_dtype" else torch.int32
    metadata_device = "cpu" if invalid == "device" else "meta"
    x = torch.empty((8, width), dtype=hidden_dtype, device="meta")
    metadata = torch.empty((metadata_rows, 2), dtype=metadata_dtype, device=metadata_device)
    if invalid == "hidden_stride":
        x = torch.empty((width, 8), dtype=hidden_dtype, device="meta").t()
    if invalid == "metadata_stride":
        metadata = torch.empty((2, metadata_rows), dtype=metadata_dtype, device=metadata_device).t()
    with (
        patch.object(kda, "compile_hybrid") as compile_kernel,
        patch.object(kda, "compile_short_output") as compile_output,
        pytest.raises(ValueError),
    ):
        operator(x, metadata)
    compile_kernel.assert_not_called()
    compile_output.assert_not_called()


def check_bf16_output(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.bfloat16
    expected_fp32 = expected.float()
    error = (actual.float() - expected_fp32).abs()
    tolerance = (1 + expected_fp32.abs()) * 2**-6
    assert 100 * (error <= tolerance).count_nonzero().item() >= 99 * error.numel(), "BF16 elementwise tolerance"
    assert error.max().item() <= 1, "BF16 maximum absolute error"


def check_errors(errors: dict[str, float]) -> None:
    for name, limit in (
        ("in_proj", 0.003),
        ("gated_norm", 0.012),
        ("o_proj", 0.012),
        ("conv", 0.003),
        ("correction", 0.003),
        ("kg", 0.003),
    ):
        if not errors[name] < limit:
            raise AssertionError(f"{name}: relative error {errors[name]} exceeds tolerance {limit}")


def test_bf16_accuracy_applies_both_error_limits():
    expected = torch.zeros(100, dtype=torch.bfloat16)
    actual = expected.clone()
    actual[0] = 0.125
    check_bf16_output(actual, expected)
    actual[1] = 0.125
    with pytest.raises(AssertionError, match="elementwise tolerance"):
        check_bf16_output(actual, expected)
    actual[1] = 0
    actual[0] = 1.5
    with pytest.raises(AssertionError, match="maximum absolute error"):
        check_bf16_output(actual, expected)


@pytest.mark.parametrize("invalid", [0.012, float("nan")])
def test_replay_rejects_bad_gated_norm_even_when_final_projection_matches(invalid):
    errors = dict.fromkeys(("in_proj", "gated_norm", "o_proj", "conv", "correction", "kg"), 0.0)
    check_errors(errors)
    errors["gated_norm"] = invalid
    with pytest.raises(AssertionError, match="gated_norm"):
        check_errors(errors)
