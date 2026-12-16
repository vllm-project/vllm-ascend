# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm_ascend.models.glm5next.kda as model_kda

HEADS, DIM, WINDOW = 96, 128, 6
CHANNELS = HEADS * DIM


def strided_view(value, layout):
    shape = tuple(value.shape)
    strides = [0] * value.ndim
    strides[-1] = 1
    order = list(range(value.ndim - 2, -1, -1))
    if layout == "permuted":
        order[-2:] = reversed(order[-2:])
    span = shape[-1]
    for axis in order:
        strides[axis] = span + 3
        span += (shape[axis] - 1) * strides[axis]
    storage = torch.empty(span + 16, dtype=value.dtype)
    return torch.as_strided(storage, shape, strides, 7)


def set_layout(layer, layout):
    layer.kv_cache = tuple(strided_view(value, layout) for value in layer.kv_cache)
    for name in ("correction", "key_gate", "decay_cache", "normalized_key_cache"):
        setattr(layer.recoverssm_records, name, strided_view(getattr(layer.recoverssm_records, name), layout))


def pd_operator(
    qkv,
    g1,
    beta,
    g2,
    conv_taps,
    conv_history,
    a_log,
    dt_bias,
    norm_weight,
    checkpoint,
    query_start_loc,
    state_indices,
    conv_num_accepted,
    correction,
    key_gate,
    decay_cache,
    normalized_key_cache,
    *,
    lower_bound=-5.0,
    norm_eps=1e-6,
):
    return g2 + 2


def make_layer(capacity=6, dtype=torch.float32, *, batch=2, heads=HEADS, window=WINDOW, backend="fla"):
    channels = heads * DIM
    slots, rows = max(5, batch + 2), max(2, batch)
    if batch == 2 and window >= 5:
        lengths = [1, 5]
    else:
        lengths = [window] * batch
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    pages = [3, 1] if batch == 2 else list(range(1, batch + 1))
    accepted = [1, min(2, window)] if batch == 2 else [1] * batch
    layer = model_kda.Glm5NextLinearAttention.__new__(model_kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix, layer.tp_size = "kda", 1
    layer.local_num_heads, layer.head_dim = heads, DIM
    layer.local_projection_size = channels
    layer.is_pcp_decode_sharded = layer._conv_state_dim_first = False
    layer._pd_verify_backend = backend
    layer._use_fla_verify, layer._merged_conv_weight = backend is not None, None
    layer.kda_lower_bound = -5.0
    layer.A_log, layer.dt_bias = torch.zeros(1, 1, heads, 1), torch.zeros(channels)
    layer.o_norm = Mock(side_effect=lambda core, gate: core)
    layer.o_norm.weight, layer.o_norm.eps = torch.ones(DIM), 1e-6
    layer.conv1d = SimpleNamespace(weight=torch.full((3 * channels, 1, 4), 1.003))
    layer.kv_cache = (
        torch.empty(slots, window + 2, 3 * channels, dtype=torch.bfloat16),
        torch.empty(slots, heads, DIM, DIM, dtype=dtype),
    )
    layer.recoverssm_records = SimpleNamespace(
        correction=torch.empty(rows, heads, window, DIM),
        key_gate=torch.empty(rows, heads, window, 2 * DIM, dtype=torch.bfloat16),
        decay_cache=torch.empty(rows, heads, window, DIM, dtype=torch.bfloat16),
        normalized_key_cache=torch.empty(rows, heads, window, DIM, dtype=torch.bfloat16),
    )
    projections = (
        torch.zeros(capacity, 3 * channels, dtype=torch.bfloat16),
        torch.zeros(1, capacity, heads, DIM, dtype=torch.bfloat16),
        torch.zeros(1, capacity, heads, dtype=torch.bfloat16),
        torch.ones(capacity, heads, DIM, dtype=torch.bfloat16),
    )
    layer._verify_conv_weight = torch.zeros(4, 3 * channels, dtype=torch.bfloat16)
    layer._verify_norm_weight = layer.o_norm.weight.clone()
    layer._fla_verify_op = pd_operator
    layer.projection_tp = SimpleNamespace(project=lambda *_: projections)
    layer.o_proj = Mock(side_effect=lambda x: (x + 3,))
    meta = SimpleNamespace(
        num_spec_decodes=batch,
        num_decodes=0,
        num_prefills=0,
        num_actual_tokens=starts[-1],
        spec_query_start_loc=torch.tensor(starts, dtype=torch.int32),
        spec_state_indices_tensor=torch.tensor([[page, 0] for page in pages], dtype=torch.int32).reshape(batch, 2),
        spec_decode_metadata=SimpleNamespace(
            spec_causal_conv1d=SimpleNamespace(num_accepted_tokens=torch.tensor(accepted, dtype=torch.int32))
        ),
    )
    return layer, meta, projections


def context(monkeypatch, layer, meta, events):
    monkeypatch.setattr(model_kda, "get_forward_context", lambda: SimpleNamespace(attn_metadata={layer.prefix: meta}))
    monkeypatch.setattr(model_kda, "wait_for_kv_layer_from_connector", lambda _: events.append("wait"))
    monkeypatch.setattr(model_kda, "maybe_save_kv_layer_to_connector", lambda *_: events.append("save"))


@pytest.mark.parametrize(
    "batch,heads,eligible",
    [(batch, 96, 1 <= batch <= 16) for batch in range(18)] + [(1, 64, False), (1, 128, False)],
)
def test_h96_batch_range_matches_operator(batch, heads, eligible):
    layer, meta, projections = make_layer(6 * batch, batch=batch, heads=heads)
    assert layer._can_pd_verify(*projections, meta) is eligible


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("capacity,buffered", [(6, False), (192, True)])
@pytest.mark.parametrize("layout", ["dense", "padded", "permuted"])
def test_17_arguments_aliases_order_and_output_buffer(monkeypatch, dtype, capacity, buffered, layout):
    layer, meta, projections = make_layer(capacity, dtype)
    if layout != "dense":
        set_layout(layer, layout)
    events = []
    context(monkeypatch, layer, meta, events)
    layer.projection_tp.project = lambda *_: (events.append("projection") or projections)
    records = layer.recoverssm_records
    expected = (
        *projections,
        layer._verify_conv_weight,
        layer.kv_cache[0],
        layer.A_log.reshape(-1),
        layer.dt_bias,
        layer._verify_norm_weight,
        layer.kv_cache[1],
        meta.spec_query_start_loc,
        meta.spec_state_indices_tensor[:, 0],
        meta.spec_decode_metadata.spec_causal_conv1d.num_accepted_tokens,
        records.correction,
        records.key_gate,
        records.decay_cache,
        records.normalized_key_cache,
    )

    def verify(*args, **kwargs):
        events.append("verify")
        assert len(args) == 17
        for actual, wanted in zip(args, expected):
            assert actual.data_ptr() == wanted.data_ptr()
            assert actual.shape == wanted.shape and actual.stride() == wanted.stride()
            assert actual.storage_offset() == wanted.storage_offset()
        assert kwargs == {"lower_bound": -5.0, "norm_eps": 1e-6}
        return pd_operator(*args, **kwargs)

    layer._fla_verify_op = verify
    layer.o_proj = Mock(side_effect=lambda x: (events.append("o_projection") or x + 3,))
    hidden = torch.zeros(6, CHANNELS, dtype=torch.bfloat16)
    out = torch.empty_like(hidden) if buffered else None
    result = layer._forward(hidden, out)
    assert events == ["projection", "wait", "verify", "save", "o_projection"]
    assert layer.o_norm.call_count == 0 and (result is None) == buffered
    torch.testing.assert_close(out if buffered else result, torch.full_like(hidden, 6))
    assert layer.o_proj.call_args.args[0].shape == (capacity, CHANNELS)


def test_regular_projections_still_precede_verify(monkeypatch):
    layer, meta, projections = make_layer()
    context(monkeypatch, layer, meta, [])
    layer.projection_tp = None
    combined = torch.cat(
        (projections[0], projections[2].reshape(6, HEADS), torch.zeros(6, 2 * DIM, dtype=torch.bfloat16)), dim=-1
    )
    layer.in_proj_qkvbfg_a = Mock(return_value=(combined,))
    layer.f_b_proj = Mock(return_value=(projections[1].reshape(6, CHANNELS),))
    layer.g_b_proj = Mock(return_value=(projections[3].reshape(6, CHANNELS),))
    result = layer._forward(torch.zeros(6, CHANNELS, dtype=torch.bfloat16), None)
    assert layer.in_proj_qkvbfg_a.call_count == layer.f_b_proj.call_count == layer.g_b_proj.call_count == 1
    torch.testing.assert_close(result, torch.full_like(result, 6))


@pytest.mark.parametrize(
    "reason",
    [
        "prefill",
        "decode",
        "disabled",
        "norm_missing",
        "records_missing",
        "decay_missing",
        "key_missing",
        "starts_missing",
        "pages_missing",
        "accepted_missing",
        "state_dtype",
        "history_dtype",
        "ds_layout",
        "insufficient_rows",
        "too_many_tokens",
        "no_metadata",
    ],
)
def test_ineligible_batch_uses_original_core(monkeypatch, reason):
    layer, meta, _ = make_layer()
    if reason in ("prefill", "decode"):
        setattr(meta, "num_prefills" if reason == "prefill" else "num_decodes", 1)
    elif reason in ("disabled", "norm_missing"):
        setattr(layer, "_verify_conv_weight" if reason == "disabled" else "_verify_norm_weight", None)
    elif reason == "records_missing":
        layer.recoverssm_records = None
    elif reason in ("decay_missing", "key_missing"):
        setattr(layer.recoverssm_records, "decay_cache" if reason == "decay_missing" else "normalized_key_cache", None)
    elif reason in ("starts_missing", "pages_missing"):
        setattr(meta, "spec_query_start_loc" if reason == "starts_missing" else "spec_state_indices_tensor", None)
    elif reason == "accepted_missing":
        meta.spec_decode_metadata.spec_causal_conv1d.num_accepted_tokens = None
    elif reason == "state_dtype":
        layer.kv_cache = (layer.kv_cache[0], layer.kv_cache[1].half())
    elif reason == "history_dtype":
        layer.kv_cache = (layer.kv_cache[0].float(), layer.kv_cache[1])
    elif reason == "ds_layout":
        history, state = layer.kv_cache
        layer.kv_cache = (history.transpose(1, 2).contiguous(), state)
        layer._conv_state_dim_first = True
    elif reason == "insufficient_rows":
        layer.recoverssm_records.correction = layer.recoverssm_records.correction[:1]
    elif reason == "too_many_tokens":
        meta.num_actual_tokens = 7
    elif reason == "no_metadata":
        meta = None
    context(monkeypatch, layer, meta, [])
    layer._fla_verify_op = Mock(side_effect=AssertionError("ineligible FLA launch"))
    layer._forward_core = Mock(side_effect=lambda **kw: kw["core_attn_out"].zero_())
    result = layer._forward(torch.zeros(6, CHANNELS, dtype=torch.bfloat16), None)
    assert layer._forward_core.call_count == layer.o_norm.call_count == layer.o_proj.call_count == 1
    layer._fla_verify_op.assert_not_called()
    torch.testing.assert_close(result, torch.full_like(result, 3))


def test_dim_first_view_preserves_sd_physical_history():
    layer, meta, projections = make_layer()
    history, state = layer.kv_cache
    layer.kv_cache = (history.transpose(1, 2), state)
    layer._conv_state_dim_first = True
    assert layer._can_pd_verify(*projections, meta)


@pytest.mark.parametrize(
    "name", ["conv_history", "checkpoint", "correction", "key_gate", "decay_cache", "normalized_key_cache"]
)
@pytest.mark.parametrize("layout", ["last_strided", "overlapping"])
def test_unsupported_view_falls_back(name, layout):
    layer, meta, projections = make_layer()
    index = {"conv_history": 0, "checkpoint": 1}.get(name)
    value = layer.kv_cache[index] if index is not None else getattr(layer.recoverssm_records, name)
    if layout == "last_strided":
        value = torch.empty(*value.shape[:-1], value.shape[-1] * 2, dtype=value.dtype)[..., ::2]
    else:
        strides = (1, *value.stride()[1:])
        value = value.as_strided(value.shape, strides)
    if index is not None:
        caches = list(layer.kv_cache)
        caches[index] = value
        layer.kv_cache = tuple(caches)
    else:
        setattr(layer.recoverssm_records, name, value)
    assert not layer._can_pd_verify(*projections, meta)


def install_operator(monkeypatch, function, *, backend="fla"):
    if backend == "flashinfer":
        pkg = ModuleType("flashinfer")
        glm_mod = ModuleType("flashinfer.glm")
        glm_mod.glm_kda_pd_verify = function
        pkg.glm = glm_mod
        monkeypatch.setitem(sys.modules, "flashinfer", pkg)
        monkeypatch.setitem(sys.modules, "flashinfer.glm", glm_mod)
    else:
        extension = ModuleType("fla_npu.ops.ascendc")
        extension.npu_glm_kda_pd_verify = function
        monkeypatch.setitem(sys.modules, extension.__name__, extension)


@pytest.mark.parametrize(
    "heads,window,batch,eligible",
    [
        (96, 6, 1, True),
        (96, 6, 16, True),
        (48, 1, 12, True),
        (24, 8, 4, True),
        (12, 9, 4, True),
        (12, 16, 16, True),
        (96, 16, 12, True),
        (64, 6, 1, False),
        (128, 6, 1, False),
        (96, 17, 1, False),
        (96, 6, 0, False),
        (96, 6, 17, False),
    ],
)
def test_flashinfer_tp_mtp_batch_range_matches_operator(heads, window, batch, eligible):
    layer, meta, projections = make_layer(
        max(1, batch * window), batch=batch, heads=heads, window=window, backend="flashinfer"
    )
    assert layer._can_pd_verify(*projections, meta) is eligible


@pytest.mark.parametrize("heads,window", [(48, 1), (24, 8), (12, 16)])
@pytest.mark.parametrize("layout", ["dense", "padded", "permuted"])
def test_flashinfer_backend_loads_flashinfer_glm_and_dispatches(monkeypatch, heads, window, layout):
    capacity = 2 * window
    layer, meta, projections = make_layer(
        capacity, dtype=torch.bfloat16, batch=2, heads=heads, window=window, backend="flashinfer"
    )
    if layout != "dense":
        set_layout(layer, layout)
    called = []

    def verify(
        qkv,
        g1,
        beta,
        g2,
        conv_taps,
        conv_history,
        a_log,
        dt_bias,
        norm_weight,
        checkpoint,
        query_start_loc,
        state_indices,
        conv_num_accepted,
        correction,
        key_gate,
        decay_cache,
        normalized_key_cache,
        *,
        lower_bound=-5.0,
        norm_eps=1e-6,
    ):
        called.append((qkv.shape, checkpoint.shape, correction.shape, lower_bound, norm_eps))
        return g2 + 2

    install_operator(monkeypatch, verify, backend="flashinfer")
    layer._verify_norm_weight = None
    layer.process_weights_after_loading(torch.bfloat16)
    assert layer._fla_verify_op is verify
    context(monkeypatch, layer, meta, [])
    hidden = torch.zeros(capacity, heads * DIM, dtype=torch.bfloat16)
    result = layer._forward(hidden, None)
    assert called == [((capacity, 3 * heads * DIM), (5, heads, DIM, DIM), (2, heads, window, DIM), -5.0, 1e-6)]
    torch.testing.assert_close(result, torch.full_like(hidden, 6))


@pytest.mark.parametrize("backend", ["fla", "flashinfer"])
def test_tap_rounding_and_norm_weight_refit_preserve_addresses(monkeypatch, backend):
    layer, _, _ = make_layer(backend=backend)
    layer._verify_norm_weight = None
    install_operator(monkeypatch, pd_operator, backend=backend)
    layer.process_weights_after_loading(torch.bfloat16)
    taps, norm = layer._verify_conv_weight, layer._verify_norm_weight
    assert taps is layer._merged_conv_weight
    assert taps.dtype == torch.bfloat16 and norm.dtype == torch.float32
    torch.testing.assert_close(taps, layer.conv1d.weight.squeeze(1).T.bfloat16())
    assert not torch.equal(taps.float(), layer.conv1d.weight.squeeze(1).T)
    layer.conv1d.weight.add_(1)
    layer.o_norm.weight.add_(2)
    layer.process_weights_after_loading(torch.bfloat16)
    assert layer._verify_conv_weight is taps and layer._verify_norm_weight is norm
    torch.testing.assert_close(taps, layer.conv1d.weight.squeeze(1).T.bfloat16())
    torch.testing.assert_close(norm, layer.o_norm.weight)


@pytest.mark.parametrize("backend", ["fla", "flashinfer"])
def test_incompatible_operator_signature_is_rejected(monkeypatch, backend):
    install_operator(monkeypatch, lambda: None, backend=backend)
    with pytest.raises(RuntimeError, match="17-tensor PD Verify API"):
        make_layer(backend=backend)[0].process_weights_after_loading(torch.bfloat16)


def test_default_backend_does_not_import_fla(monkeypatch):
    layer, _, _ = make_layer(backend=None)
    layer._verify_conv_weight = layer._verify_norm_weight = None
    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", None)
    monkeypatch.setitem(sys.modules, "flashinfer.glm", None)
    layer.process_weights_after_loading(torch.bfloat16)
    assert layer._verify_conv_weight is None and layer._verify_norm_weight is None
