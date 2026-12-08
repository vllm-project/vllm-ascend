# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for FusedKDAVerify scheduling, projected inputs and replay checks."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch


@pytest.fixture(scope="module")
def kda():
    # Exercise the binding in CPU CI without loading accelerator plugins or the optional TileLang compiler.
    root = Path(__file__).resolve().parents[3] / "vllm_ascend"
    ascend = ModuleType("vllm_ascend")
    ascend.__path__ = [str(root)]
    ascend._build_info = SimpleNamespace(__device_type__="A5")
    modules = {
        "vllm_ascend": sys.modules.get("vllm_ascend", ascend),
        "vllm.config": Mock(),
        "vllm.forward_context": Mock(),
        "vllm.logger": Mock(),
        "vllm.v1.attention.backends.gdn_attn": SimpleNamespace(GDNAttentionMetadata=SimpleNamespace),
        "vllm_ascend.attention.utils": Mock(),
        "vllm_ascend.ops.tilelang": SimpleNamespace(HAS_TILELANG=False),
        "tilelang": None,
    }
    with patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location("_test_fused_kda", root / "ops" / "tilelang" / "fused_kda.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("device_type", "supported", "expected"),
    [("npu", True, True), ("npu", False, False), ("cpu", True, False)],
)
def test_fused_kda_tuned_device_requires_npu_capability(kda, device_type, supported, expected):
    profile = Mock()
    profile.supports.return_value = supported
    with patch.object(kda, "get_current_hardware_profile", return_value=profile):
        assert kda.FusedKDAVerify.supports_tuned_device(SimpleNamespace(type=device_type)) is expected
    if device_type == "npu":
        profile.supports.assert_called_once_with(kda.HardwareCapability.TILELANG_KDA_VERIFY)


@pytest.fixture
def operator(kda):
    op = kda.FusedKDAVerify.__new__(kda.FusedKDAVerify)
    op.config = (1e-6, -5, (10, 2, 3, 4, 5, 16, 16))
    op.tokens_capacity = 16
    op.tuned_a5 = True
    op._records_by_request = False
    for field in ("cw", "state", "a", "dt", "nw", "corr", "kg"):
        setattr(op, field, object())
    op.conv = torch.empty(20, 128, device="meta", dtype=torch.bfloat16)
    return op


def inputs(rows, batch):
    def bf16(width):
        return torch.empty((rows, width), device="meta", dtype=torch.bfloat16)

    return bf16(24896), bf16(8192), bf16(8192), torch.empty(3, batch, device="meta", dtype=torch.int32), bf16(8192)


@pytest.mark.parametrize("tokens", range(1, 17))
@pytest.mark.parametrize("batch", [1, 2, 4, 7, 10, 11])
@pytest.mark.parametrize("records_by_request", [True, False])
def test_projected_inputs_and_cache_binding(kda, operator, batch, tokens, records_by_request):
    operator._records_by_request = records_by_request
    operator._record_capacity = batch
    caches = (object(), object()) if records_by_request else ()
    operator._commit_caches = caches
    projected, f_gate, g_gate, metadata, out = inputs(batch * tokens, batch)
    with patch.object(kda, "compile_verify") as compiler:
        assert operator(projected, f_gate, g_gate, metadata, out) is out
    strided_history = batch > 1 or tokens in (2, 3, 4, 6)
    compiler.assert_called_once_with(
        *operator.config,
        tokens,
        single_request=batch == 1,
        vector_checkpoint=(batch == 1 and tokens <= 4) or (batch <= 10 and tokens in (2, 3)),
        reuse_weights=(batch > 1 and tokens in (2, 5, 6, 8)) or batch > 10,
        records_by_request=records_by_request,
        strided_history=strided_history,
        direct_mtp_records=(tokens == 6 and batch <= 10)
        or (tokens == 5 and 1 < batch <= 10)
        or (tokens == 8 and batch > 1),
    )
    compiler.return_value.assert_called_once()
    args = compiler.return_value.call_args.args
    assert args[:4] == (projected, f_gate, g_gate, operator.cw)
    assert args[4]._base is operator.conv if strided_history else args[4] is operator.conv
    assert args[5:] == (
        operator.state,
        metadata,
        operator.a,
        operator.dt,
        operator.nw,
        out,
        operator.corr,
        operator.kg,
        *caches,
    )


@pytest.mark.parametrize(
    ("single_request", "tokens", "lower_bound", "direct_mtp_records", "graph_batch", "precompute_keys"),
    [
        (True, 6, -5, False, 0, True),
        (True, 8, -20, False, 0, False),
        (True, 9, -5, False, 0, False),
        (False, 6, -5, True, 0, False),
        (False, 8, -5, True, 0, True),
        (False, 6, -5, True, None, True),
        (True, 8, -5, True, 1, False),
    ],
)
def test_middle_compiles_tilelang_program(
    kda, single_request, tokens, lower_bound, direct_mtp_records, graph_batch, precompute_keys
):
    layout = (12 * 197 + 3, 197, 8192, 64 * 16, 64 * 16, 16, 16)
    compile_tilelang = Mock()
    kda.compile_verify.cache_clear()
    with (
        patch.dict(sys.modules, {"tilelang": SimpleNamespace(compile=compile_tilelang)}),
        patch.object(kda, "kda_verify_program") as selected,
    ):
        try:
            result = kda.compile_verify(
                1e-6,
                lower_bound,
                layout,
                tokens,
                single_request=single_request,
                vector_checkpoint=False,
                reuse_weights=not single_request,
                records_by_request=True,
                graph_batch=graph_batch,
                direct_mtp_records=direct_mtp_records,
            )
        finally:
            kda.compile_verify.cache_clear()
    config = selected.call_args.args[0]
    assert config.tokens == tokens and config.records_by_request
    assert config.batch == (1 if single_request else 2)
    assert selected.call_args.kwargs == dict(
        page_layout=layout,
        fast_math=True,
        precompute_keys=precompute_keys,
        reuse_weights=not single_request,
        strided_history=False,
    )
    compile_tilelang.assert_called_once_with(selected.return_value, target="ascend", execution_backend="tvm_ffi")
    assert result is compile_tilelang.return_value


@pytest.mark.parametrize(("rows", "batch", "capacity"), [(0, 1, 16), (10, 0, 16), (11, 2, 16), (17, 1, 17), (6, 1, 5)])
def test_invalid_window_rejected_before_compilation(kda, operator, rows, batch, capacity):
    operator.tokens_capacity = capacity
    with patch.object(kda, "compile_verify") as compiler, pytest.raises(ValueError):
        operator(*inputs(rows, batch))
    compiler.assert_not_called()


@pytest.mark.parametrize("index", range(5))
@pytest.mark.parametrize("invalid", ["width", "dtype", "stride", "device"])
def test_invalid_input_rejected_before_compilation(kda, operator, index, invalid):
    args = list(inputs(8, 2))
    value = args[index]
    if invalid == "width":
        args[index] = value[:1] if index == 3 else value[:, :1]
    elif invalid == "dtype":
        args[index] = value.float()
    elif invalid == "stride":
        args[index] = value.new_empty(value.shape[::-1]).t()
    else:
        args[index] = torch.empty_like(value, device="cpu")
    with patch.object(kda, "compile_verify") as compiler, pytest.raises(ValueError):
        operator(*args)
    compiler.assert_not_called()


def test_request_record_capacity(kda, operator):
    operator._records_by_request = True
    operator._record_capacity = 1
    with patch.object(kda, "compile_verify") as compiler, pytest.raises(ValueError, match="record capacity"):
        operator(*inputs(4, 2))
    compiler.assert_not_called()


@pytest.mark.parametrize(
    ("batch", "tokens", "capacity", "tuned", "prepared"),
    [
        (10, 6, 100, True, True),
        (1, 6, 100, True, True),
        (2, 8, 100, True, True),
        (2, 4, 100, True, True),
        (4, 2, 100, True, True),
        (4, 3, 100, True, True),
        (4, 5, 100, True, True),
        (4, 7, 100, True, True),
        (11, 6, 100, True, True),
        (100, 8, 100, True, True),
        (101, 8, 101, True, False),
        (11, 5, 100, True, False),
        (11, 6, 10, True, False),
        (11, 6, 100, False, False),
    ],
)
def test_uniform_graph_batch_limits(kda, operator, batch, tokens, capacity, tuned, prepared):
    operator._record_capacity = capacity
    operator._uniform_graphs = {}
    operator.tuned_a5 = tuned
    with patch.object(kda, "compile_verify") as compiler:
        operator.prepare_uniform_graph(batch, tokens)
        operator.prepare_uniform_graph(batch, tokens)
    assert ((batch, tokens) in operator._uniform_graphs) == prepared
    if prepared:
        compiler.assert_called_once()
        shared = tuned and batch > 1 and tokens in (5, 6, 7, 8)
        assert compiler.call_args.kwargs["graph_batch"] == (None if shared else batch)
        assert compiler.call_args.kwargs["reuse_weights"] is (shared or (tuned and batch > 1 and tokens == 2))
        assert compiler.call_args.kwargs["vector_checkpoint"] is (
            tuned and (batch == 1 and tokens <= 4 or batch <= 10 and tokens in (2, 3))
        )
        assert compiler.call_args.kwargs["direct_mtp_records"] is (
            tuned and batch <= 10 and (tokens in (6, 8) or (batch > 1 and tokens in (5, 7)))
        )
    else:
        compiler.assert_not_called()


def check_bf16_output(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.bfloat16
    expected_fp32 = expected.float()
    error = (actual.float() - expected_fp32).abs()
    tolerance = (1 + expected_fp32.abs()) * 2**-6
    assert 100 * (error <= tolerance).count_nonzero().item() >= 99 * error.numel(), "BF16 elementwise tolerance"
    assert error.max().item() <= 1, "BF16 maximum absolute error"


def check_errors(errors: dict[str, float]) -> None:
    for name, limit in (
        ("gated_norm", 0.012),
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
def test_replay_rejects_bad_gated_norm(invalid):
    errors = dict.fromkeys(("gated_norm", "conv", "correction", "kg"), 0.0)
    check_errors(errors)
    errors["gated_norm"] = invalid
    with pytest.raises(AssertionError, match="gated_norm"):
        check_errors(errors)


def test_sequence_metadata_reuses_table_for_interleaved_and_padded_batches(kda):
    def ids(*values):
        return torch.tensor(values, dtype=torch.int32)

    table = torch.full((5, 8), -99, dtype=torch.int32)
    metadata = SimpleNamespace(
        num_spec_decodes=2,
        num_spec_decode_tokens=5,
        num_decodes=2,
        num_decode_tokens=2,
        num_prefills=0,
        num_prefill_tokens=0,
        spec_query_start_loc=ids(0, 2, 5),
        spec_token_indx=ids(0, 1, 4, 5, 6),
        non_spec_token_indx=ids(2, 3),
        spec_state_indices_tensor=ids(7, 8).view(-1, 1),
        non_spec_state_indices_tensor=ids(9, 10),
        has_initial_state=ids(1, 1).bool(),
        spec_decode_metadata=SimpleNamespace(
            spec_causal_conv1d=SimpleNamespace(cache_indices=ids(3, 2), num_accepted_tokens=ids(1, 3))
        ),
        non_spec_decode_metadata=SimpleNamespace(
            causal_conv1d=SimpleNamespace(cache_indices=ids(4, 5), query_start_loc=None)
        ),
    )
    kda.stage_kda_sequences(table, metadata)
    assert metadata.fused_kda_sequences is table
    assert table[0, :2].tolist() == [4, 7]
    assert table[1:5, :7].tolist() == [
        [0, 2, 3, 7, 1, 1, 0],
        [4, 7, 2, 8, 3, 1, 1],
        [2, 3, 4, 9, 1, 1, -1],
        [3, 4, 5, 10, 1, 1, -1],
    ]
    metadata.num_spec_decodes = metadata.num_spec_decode_tokens = metadata.num_prefills = (
        metadata.num_prefill_tokens
    ) = 0
    metadata.num_decodes = metadata.num_decode_tokens = 1
    metadata.non_spec_decode_metadata = SimpleNamespace(
        causal_conv1d=SimpleNamespace(cache_indices=ids(2), query_start_loc=None)
    )
    metadata.has_initial_state = None
    kda.stage_kda_sequences(table, metadata)
    assert metadata.fused_kda_sequences is table
    assert table[0, :2].tolist() == [1, 1]
    assert table[1, :7].tolist() == [0, 1, 2, 9, 1, 1, -1]
    metadata.num_decodes = metadata.num_decode_tokens = 0
    kda.stage_kda_sequences(table, metadata)
    assert table[0, :2].tolist() == [0, 0]
    metadata.num_decodes = 5
    with pytest.raises(ValueError, match="capacity"):
        kda.stage_kda_sequences(table, metadata)
