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
    ascend = ModuleType("vllm_ascend")
    ascend.__path__ = [str(directory.parents[2])]
    ascend._build_info = SimpleNamespace(__device_type__="A5")
    placeholders = {
        name: Mock()
        for name in (
            "tilelang",
            "tilelang.ascend",
            "tilelang.ascend.language",
        )
    }
    with patch.dict(
        sys.modules,
        {package.__name__: package, "vllm_ascend": sys.modules.get("vllm_ascend", ascend), **placeholders},
    ):
        spec = importlib.util.spec_from_file_location(f"{package.__name__}.kda", directory / "kda.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("device_type", "soc_version", "expected"),
    [
        ("npu", "Ascend950DT_9581", True),
        ("npu", "Ascend950DT_9582", True),
        ("npu", "Ascend950PR_9579", True),
        ("npu", "Ascend910B4", False),
        ("npu", "Ascend910_9382", False),
        ("cpu", "Ascend950DT_9582", False),
    ],
)
def test_whole_kda_supports_a5_npu(kda, device_type, soc_version, expected):
    device_config = kda.device_config
    family = device_config.device_type_from_soc_version(soc_version)
    with patch.object(device_config, "get_ascend_device_type", return_value=family):
        assert kda.WholeKDA.supports_tuned_device(SimpleNamespace(type=device_type)) is expected


@pytest.fixture
def operator(kda):
    op = kda.WholeKDA.__new__(kda.WholeKDA)
    op.config = (1e-6, -5, (10, 2, 3, 4, 5, 16, 16))
    op.tokens_capacity = 16
    op.atlas_850e = True
    op._records_by_request = False
    for field in ("win", "wo", "cw", "state", "a", "dt", "nw", "corr", "kg"):
        setattr(op, field, object())
    op.conv = torch.empty(21, 128, device="meta", dtype=torch.bfloat16)
    op.wf, op.wg = (torch.empty(32, 256, 128, device="meta", dtype=torch.bfloat16) for _ in range(2))
    return op


@pytest.mark.parametrize(
    ("batch", "tokens", "atlas_850e", "tile_rows", "simd", "output_k_group"),
    [
        (1, 1, True, 16, False, 4),
        (1, 1, False, 16, False, 0),
        (2, 1, True, 16, False, 4),
        (1, 2, True, 16, False, 0),
        (1, 3, True, 16, False, 0),
        (1, 4, True, 16, False, 0),
        (1, 5, True, 16, False, 0),
        (1, 2, False, 16, False, 0),
        (2, 1, False, 16, False, 0),
        (10, 1, True, 16, True, 4),
        (11, 1, True, 16, True, 0),
        (1, 6, True, 16, False, 4),
        (2, 6, True, 16, False, 4),
        (2, 8, True, 16, False, 0),
        (3, 6, True, 32, False, 4),
        (2, 2, True, 16, False, 0),
        (3, 2, True, 16, False, 0),
        (3, 2, False, 16, False, 0),
        (4, 2, True, 16, False, 0),
        (5, 2, True, 16, False, 0),
        (6, 2, True, 16, False, 0),
        (4, 4, True, 16, False, 0),
        (2, 5, True, 16, False, 0),
        (3, 5, True, 16, False, 0),
        (4, 5, True, 32, False, 0),
        (5, 5, True, 32, False, 0),
        (6, 5, True, 32, False, 0),
        (6, 6, True, 48, False, 4),
        (7, 4, True, 32, False, 0),
        (7, 6, True, 64, True, 1),
        (9, 6, True, 64, True, 1),
        (8, 8, True, 64, False, 0),
        (9, 8, True, 80, False, 4),
        (10, 8, True, 80, True, 4),
        (10, 8, False, 80, True, 0),
        (11, 8, True, 96, True, 0),
        (10, 6, True, 64, True, 1),
        (10, 6, False, 64, True, 0),
        (11, 6, True, 80, True, 0),
        (50, 6, True, 304, True, 0),
        (51, 6, True, 320, True, 0),
        (2, 8, False, 16, False, 0),
        (2, 9, False, 32, True, 0),
        (9, 11, True, 112, True, 0),
        (9, 12, True, 112, False, 0),
        (31, 10, False, 320, True, 0),
        (32, 16, False, 512, True, 0),
        (57, 9, False, 288, True, 0),
        (60, 10, False, 320, True, 0),
        (1, 16, True, 16, False, 0),
        (50, 16, True, 416, True, 0),
    ],
)
@pytest.mark.parametrize("workspace_size", [None, 3, 5])
def test_whole_kda_dispatch(kda, operator, batch, tokens, atlas_850e, tile_rows, simd, output_k_group, workspace_size):
    rows = batch * tokens
    x = torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    op = operator
    op.atlas_850e = atlas_850e
    workspace = None if workspace_size is None else op.allocate(x)[:workspace_size]
    with (
        patch.object(kda, "compile_projection") as projection,
        patch.object(kda, "compile_gates") as gates,
        patch.object(kda, "compile_middle") as middle,
    ):
        result = op(x, metadata, workspace)

    inline_gates = batch == 1 and tokens <= 8
    reuse_weights = atlas_850e and (batch, tokens) in {(3, 2), (4, 2), (5, 2), (2, 5), (3, 5), (4, 5)}
    middle.assert_called_once_with(
        *op.config,
        tokens,
        single_request=batch == 1,
        simd=simd,
        vector_checkpoint=atlas_850e and batch == 1 and tokens <= 4,
        reuse_weights=reuse_weights,
        records_by_request=False,
        strided_history=False,
    )
    assert projection.call_count == 2
    assert projection.call_args_list[0].args[:3] == (4096, 24896, tile_rows)
    short_output = atlas_850e and tile_rows == 16 and tokens <= 8 and (batch, tokens) != (2, 6)
    if short_output:
        assert projection.call_args_list[1] == call(8192, 4096, 16, 128, 512)
    else:
        assert projection.call_args_list[1] == call(
            8192, 4096, tile_rows, 128, 256 if tile_rows <= 304 else 128, k_group=output_k_group
        )
    (hidden, wi, p), (y, wo, out) = [invocation.args for invocation in projection.return_value.call_args_list]
    assert hidden is x and wi is op.win and wo is op.wo
    padded = (rows + 63) // 64 * 64
    assert p.shape == (padded, 24896) and y.shape == (rows, 8192) and out.shape == (padded, 4096)
    assert (rows + tile_rows - 1) // tile_rows * tile_rows <= padded
    if workspace is not None:
        assert all(actual is expected for actual, expected in zip((p, y, out), workspace))
    args = middle.return_value.call_args.args
    assert args[0]._base is p and args[0].shape == (rows, 24896)
    assert args[3:] == (op.cw, op.conv, op.state, metadata, op.a, op.dt, op.nw, y, op.corr, op.kg)

    if inline_gates:
        gates.assert_not_called()
        assert args[1] is op.wf and args[2] is op.wg
    else:
        gates.assert_called_once_with()
        projected, wf, wg, gf, gg = gates.return_value.call_args.args
        assert projected is args[0] and wf._base is op.wf and wg._base is op.wg
        padded_gates = (rows + 31) // 32 * 32
        assert gf.shape == gg.shape == (padded_gates, 8192)
        assert args[1].shape == args[2].shape == (rows, 8192)
        assert args[1]._base is gf._base and args[2]._base is gg._base
        if workspace_size == 5:
            assert gf._base is workspace[3] and gg._base is workspace[4]
    assert result.shape == (rows, 4096) and result._base is out


@pytest.mark.parametrize(
    ("batch", "atlas_850e", "conv_rows", "strided_history"),
    [(2, True, 20, True), (2, True, 21, False), (1, True, 20, False), (2, False, 20, False)],
)
def test_convolution_history_dispatch(kda, operator, batch, atlas_850e, conv_rows, strided_history):
    operator.atlas_850e = atlas_850e
    operator.conv = torch.empty(conv_rows, 128, device="meta", dtype=torch.bfloat16)
    x = torch.empty(batch * 2, 4096, device="meta", dtype=torch.bfloat16)
    metadata = torch.empty(3, batch, device="meta", dtype=torch.int32)
    with (
        patch.object(kda, "compile_projection"),
        patch.object(kda, "compile_gates"),
        patch.object(kda, "compile_middle") as middle,
    ):
        operator(x, metadata)

    conv_arg = middle.return_value.call_args.args[4]
    assert middle.call_args.kwargs["strided_history"] is strided_history
    if strided_history:
        assert conv_arg.shape == (conv_rows // 2, 2, 128) and conv_arg._base is operator.conv
    else:
        assert conv_arg is operator.conv


@pytest.mark.parametrize("records_by_request", [False, True])
@pytest.mark.parametrize(("batch", "tokens"), [(1, 2), (2, 4), (1, 9)])
def test_tilelang_launch_order_and_commit_caches(kda, operator, records_by_request, batch, tokens):
    operator._records_by_request = records_by_request
    operator._record_capacity = 2
    operator._commit_caches = (object(), object())
    x = torch.empty(batch * tokens, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    launched = Mock()
    with (
        patch.object(kda, "compile_projection", side_effect=[launched.input, launched.output]),
        patch.object(kda, "compile_gates", return_value=launched.gates),
        patch.object(kda, "compile_middle", return_value=launched.middle) as middle,
    ):
        operator(x, metadata)
    inline_gates = batch == 1 and tokens <= 8
    expected = ["input", "middle", "output"] if inline_gates else ["input", "gates", "middle", "output"]
    assert [name for name, _, _ in launched.mock_calls] == expected
    assert middle.call_args.kwargs["records_by_request"] is records_by_request
    assert launched.middle.call_args.args[13:] == (operator._commit_caches if records_by_request else ())


@pytest.mark.parametrize("tokens", range(1, 17))
def test_each_window_length_dispatches(kda, operator, tokens):
    batch = 10
    x = torch.empty(batch * tokens, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    with (
        patch.object(kda, "compile_projection") as projection,
        patch.object(kda, "compile_gates") as gates,
        patch.object(kda, "compile_middle") as middle,
    ):
        assert operator(x, metadata).shape == x.shape
    assert projection.return_value.call_count == 2
    gates.return_value.assert_called_once()
    middle.return_value.assert_called_once()
    assert middle.call_args.args[-1] == tokens


@pytest.mark.parametrize(
    ("single_request", "tokens", "simd"), [(True, 6, False), (True, 9, False), (False, 6, False), (False, 6, True)]
)
def test_middle_compiles_tilelang_program(kda, single_request, tokens, simd):
    layout = (12 * 197 + 3, 197, 8192, 64 * 16, 64 * 16, 16, 16)
    compile_tilelang = Mock()
    kda.compile_middle.cache_clear()
    with (
        patch.dict(sys.modules, {"tilelang": SimpleNamespace(compile=compile_tilelang)}),
        patch.object(kda, "small_batch_program") as scalar,
        patch.object(kda, "simd_middle_program") as vector,
    ):
        try:
            result = kda.compile_middle(
                1e-6,
                -5,
                layout,
                tokens,
                single_request=single_request,
                simd=simd,
                vector_checkpoint=False,
                reuse_weights=not single_request,
                records_by_request=True,
            )
        finally:
            kda.compile_middle.cache_clear()
    selected, unselected = (vector, scalar) if simd else (scalar, vector)
    config = selected.call_args.args[0]
    assert config.tokens == tokens and config.records_by_request
    assert config.batch == (1 if single_request else 2)
    assert selected.call_args.kwargs == dict(
        page_layout=layout,
        batch_gates=not (single_request and tokens <= 8),
        fast_math=True,
        reuse_weights=not single_request,
        strided_history=False,
    )
    unselected.assert_not_called()
    compile_tilelang.assert_called_once_with(selected.return_value, target="ascend", execution_backend="tvm_ffi")
    assert result is compile_tilelang.return_value


@pytest.mark.parametrize(("rows", "batch", "capacity"), [(0, 1, 16), (10, 0, 16), (11, 2, 16), (17, 1, 17), (6, 1, 5)])
def test_invalid_window_rejected_before_compilation(kda, operator, rows, batch, capacity):
    operator.tokens_capacity = capacity
    x = torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    with patch.object(kda, "compile_projection") as compile_kernel, pytest.raises(ValueError):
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
        patch.object(kda, "compile_projection") as compile_kernel,
        pytest.raises(ValueError),
    ):
        operator(x, metadata)
    compile_kernel.assert_not_called()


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
