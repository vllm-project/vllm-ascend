# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm_ascend.models.glm5next.kda as model_kda


def make_layer():
    layer = model_kda.Glm5NextLinearAttention.__new__(model_kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "kda"
    layer.tp_size = 1
    layer.projection_tp = None
    layer.kda_lower_bound = -5.0
    layer._conv_state_dim_first = True
    layer._use_fla_verify = True
    layer._merged_conv_weight = None
    layer.A_log, layer.dt_bias = torch.zeros(1, 1, 1, 1), torch.zeros(128)
    layer.o_norm = SimpleNamespace(weight=torch.ones(128), eps=1e-6)
    layer.conv1d = SimpleNamespace(weight=torch.tensor([1.003, 2.006, 3.009, 4.012]).reshape(1, 1, 4))
    for name in ("in_proj_qkvbfg_a", "f_b_proj", "g_b_proj", "o_proj"):
        projection = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        projection.quant_method = model_kda.UnquantizedLinearMethod()
        setattr(layer, name, projection)
    layer.o_proj.input_is_parallel = True
    layer.o_proj.tp_size = layer.tp_size
    layer.o_proj.reduce_results = True
    layer.kv_cache = (torch.zeros(4, 3, 5, dtype=torch.bfloat16), torch.zeros(4, 1, 4, 4))
    layer.recoverssm_records = SimpleNamespace(
        correction=torch.zeros(2, 1, 3, 4),
        key_gate=torch.zeros(2, 1, 3, 8, dtype=torch.bfloat16),
        decay_cache=torch.zeros(2, 1, 3, 4, dtype=torch.bfloat16),
        normalized_key_cache=torch.zeros(2, 1, 3, 4, dtype=torch.bfloat16),
    )
    return layer


def metadata():
    return SimpleNamespace(
        num_spec_decodes=2,
        num_decodes=0,
        num_prefills=0,
        num_actual_tokens=4,
        spec_decode_metadata=SimpleNamespace(
            spec_causal_conv1d=SimpleNamespace(
                query_start_loc=torch.tensor([0, 1, 4], dtype=torch.int32),
                cache_indices=torch.tensor([[3, 0], [1, 0]], dtype=torch.int32)[:, 0],
                num_accepted_tokens=torch.tensor([1, 2], dtype=torch.int32),
            )
        ),
    )


@pytest.mark.parametrize(
    "dim_first,buffered,tp,reduce", [(True, False, 1, True), (False, True, 2, True), (True, True, 2, False)]
)
def test_verify_wires_live_records_and_output(monkeypatch, dim_first, buffered, tp, reduce):
    layer, meta = make_layer(), metadata()
    layer._conv_state_dim_first = dim_first
    layer.tp_size, layer.o_proj.reduce_results = tp, reduce
    layer._verify_conv_weight = torch.zeros(1)
    history, checkpoint = layer.kv_cache
    if not dim_first:
        layer.kv_cache = (history.transpose(1, 2), checkpoint)
    hidden = torch.ones(4, 4, dtype=torch.bfloat16)
    output = torch.empty_like(hidden) if buffered else None
    events = []

    def verify(*args, **kw):
        events.append("verify")
        assert args[0] is hidden
        assert args[9].stride() == history.stride() and args[9].data_ptr() == history.data_ptr()
        assert args[10] is checkpoint
        records = layer.recoverssm_records
        assert args[11] is records.correction and args[12] is records.key_gate
        conv_meta = meta.spec_decode_metadata.spec_causal_conv1d
        assert args[13] is conv_meta.query_start_loc and args[14] is conv_meta.cache_indices
        assert kw["conv_num_accepted"] is conv_meta.num_accepted_tokens
        assert kw["decay_cache"] is records.decay_cache and kw["normalized_key_cache"] is records.normalized_key_cache
        assert kw["store_raw_gate"] is False and "pending" not in kw and "record_rows" not in kw
        assert kw["out"] is output
        return hidden + 1 if output is None else torch.add(hidden, 1, out=output)

    layer._fla_verify_op = verify
    monkeypatch.setattr(model_kda, "get_forward_context", lambda: SimpleNamespace(attn_metadata={layer.prefix: meta}))
    monkeypatch.setattr(model_kda, "wait_for_kv_layer_from_connector", lambda _: events.append("wait"))
    monkeypatch.setattr(model_kda, "record_attention_compute_start", lambda: events.append("start"))
    monkeypatch.setattr(model_kda, "maybe_save_kv_layer_to_connector", lambda *_: events.append("save"))
    collective = Mock(side_effect=lambda x: x * 2)
    monkeypatch.setattr(model_kda, "get_tp_group", lambda: SimpleNamespace(all_reduce=collective))
    result = layer._forward(hidden, output)
    assert (result is None) == buffered
    assert events == ["wait", "start", "verify", "save"]
    assert collective.call_count == int(tp > 1 and reduce)
    torch.testing.assert_close(output if buffered else result, hidden * (4 if tp > 1 and reduce else 2))


@pytest.mark.parametrize(
    "reason", ["prefill", "decode", "padded", "state-dtype", "activation-dtype", "layout", "disabled"]
)
def test_ineligible_batch_uses_existing_projections(monkeypatch, reason):
    layer, meta = make_layer(), metadata()
    hidden = torch.ones(4, 4, dtype=torch.bfloat16)
    layer._verify_conv_weight = None if reason == "disabled" else torch.zeros(1)
    if reason == "state-dtype":
        layer.kv_cache = (layer.kv_cache[0].float(), layer.kv_cache[1])
    elif reason == "activation-dtype":
        hidden = hidden.float()
    elif reason == "layout":
        hidden = hidden.T
    meta.num_prefills = int(reason == "prefill")
    meta.num_decodes = int(reason == "decode")
    meta.num_actual_tokens -= int(reason == "padded")
    monkeypatch.setattr(model_kda, "get_forward_context", lambda: SimpleNamespace(attn_metadata={layer.prefix: meta}))
    layer.in_proj_qkvbfg_a.forward = Mock(side_effect=RuntimeError("ordinary projection invoked"))
    with pytest.raises(RuntimeError, match="ordinary projection invoked"):
        layer._forward(hidden, None)


def test_tap_rounding_and_refit(monkeypatch):
    layer = make_layer()
    extension = ModuleType("fla_npu.ops.ascendc")
    extension.npu_glm_kda_recover_ssm = lambda *, normalized_key_cache: None
    monkeypatch.setitem(sys.modules, extension.__name__, extension)
    layer.process_weights_after_loading(torch.bfloat16)
    taps = layer._verify_conv_weight
    assert torch.equal(taps, layer.conv1d.weight.bfloat16().float())
    assert not torch.equal(taps, layer.conv1d.weight)
    layer.conv1d.weight.add_(1)
    layer.process_weights_after_loading(torch.bfloat16)
    assert layer._verify_conv_weight is taps
    assert torch.equal(taps, layer.conv1d.weight.bfloat16().float())
    layer.o_proj.custom_op = object()
    layer.process_weights_after_loading(torch.bfloat16)
    assert layer._verify_conv_weight is None


def test_old_extension_reports_required_record_abi(monkeypatch):
    extension = ModuleType("fla_npu.ops.ascendc")
    extension.npu_glm_kda_recover_ssm = lambda: None
    monkeypatch.setitem(sys.modules, extension.__name__, extension)
    with pytest.raises(RuntimeError, match="V2 record caches"):
        make_layer().process_weights_after_loading(torch.bfloat16)


def test_legacy_mega_export_does_not_satisfy_glm_verify(monkeypatch):
    extension = ModuleType("fla_npu.ops.ascendc")
    extension.npu_mega_recurrent_kda = Mock()
    monkeypatch.setitem(sys.modules, extension.__name__, extension)
    with pytest.raises(RuntimeError, match="requires npu_glm_kda_recover_ssm"):
        make_layer().process_weights_after_loading(torch.bfloat16)
    extension.npu_mega_recurrent_kda.assert_not_called()


def make_pd_layer():
    layer = make_layer()
    layer.projection_tp = SimpleNamespace(size=8)
    layer.pcp_size = 1
    layer.num_heads = 64
    layer.num_spec = 5
    layer._conv_state_dim_first = False
    layer._use_fla_verify = False
    layer._pd_verify_op = Mock()
    layer._pd_norm_weight = None
    layer.kv_cache = (
        torch.empty(4, 8, 24576, dtype=torch.bfloat16),
        torch.empty(4, 64, 128, 128, dtype=torch.bfloat16),
    )
    return layer


def test_pd_verify_requires_flashinfer_export(monkeypatch):
    layer = make_pd_layer()
    profile = Mock()
    profile.supports.return_value = True
    monkeypatch.setattr(model_kda, "get_current_hardware_profile", lambda: profile)
    extension = ModuleType("flashinfer")
    monkeypatch.setitem(sys.modules, "flashinfer", extension)
    with pytest.raises(RuntimeError, match=r"flashinfer\.glm_kda_pd_verify"):
        layer._resolve_pd_verify_op()
    extension.glm_kda_pd_verify = Mock()
    assert layer._resolve_pd_verify_op() is extension.glm_kda_pd_verify
    profile.supports.assert_called_with(model_kda.HardwareCapability.FLASHINFER_GLM_KDA_PD_VERIFY)


@pytest.mark.parametrize(
    "overrides",
    [
        {"projection_tp": None},
        {"projection_tp": SimpleNamespace(size=4)},
        {"pcp_size": 2},
        {"tp_size": 2},
        {"num_heads": 96},
        {"num_spec": 3},
        {},
    ],
)
def test_pd_verify_skips_flashinfer_on_unsupported_layout_or_hardware(monkeypatch, overrides):
    layer = make_pd_layer()
    for name, value in overrides.items():
        setattr(layer, name, value)
    profile = Mock()
    profile.supports.return_value = bool(overrides)
    monkeypatch.setattr(model_kda, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    assert layer._resolve_pd_verify_op() is None


@pytest.mark.parametrize("buffered", [False, True])
def test_pd_verify_uses_post_tp_projections_and_returns_local_rows(monkeypatch, buffered):
    layer, meta = make_pd_layer(), metadata()
    hidden = torch.zeros(4, 4, dtype=torch.bfloat16)
    output = torch.empty_like(hidden) if buffered else None
    capacity = 6
    projections = tuple(
        torch.empty(shape, dtype=torch.bfloat16)
        for shape in ((capacity, 24576), (1, capacity, 64, 128), (1, capacity, 64), (capacity, 64, 128))
    )
    events = []
    layer.projection_tp = SimpleNamespace(project=Mock(return_value=projections))
    layer.process_weights_after_loading(torch.bfloat16)
    norm_weight = layer._pd_norm_weight
    layer.o_norm.weight = torch.full((128,), 2.5, dtype=torch.bfloat16)
    layer.process_weights_after_loading(torch.bfloat16)
    assert layer._pd_norm_weight is norm_weight and norm_weight.dtype == torch.float32
    torch.testing.assert_close(norm_weight, layer.o_norm.weight.float())
    gated = torch.empty_like(projections[-1])
    projected = torch.arange(capacity * 4, dtype=torch.bfloat16).reshape(capacity, 4)

    def verify(*args, **kwargs):
        events.append("verify")
        conv = meta.spec_decode_metadata.spec_causal_conv1d
        records = layer.recoverssm_records
        expected = (
            *projections,
            layer._merged_conv_weight,
            layer.kv_cache[0],
            layer.dt_bias,
            norm_weight,
            layer.kv_cache[1],
            conv.query_start_loc,
            conv.cache_indices,
            conv.num_accepted_tokens,
            records.correction,
            records.key_gate,
            records.decay_cache,
            records.normalized_key_cache,
        )
        assert args[6].data_ptr() == layer.A_log.data_ptr()
        assert all(actual is want for actual, want in zip(args[:6] + args[7:], expected, strict=True))
        assert kwargs == {"lower_bound": layer.kda_lower_bound, "norm_eps": layer.o_norm.eps}
        return gated

    layer._pd_verify_op.side_effect = verify
    layer.o_proj.forward = Mock(return_value=(projected, None))
    monkeypatch.setattr(model_kda, "get_forward_context", lambda: SimpleNamespace(attn_metadata={layer.prefix: meta}))
    monkeypatch.setattr(model_kda, "wait_for_kv_layer_from_connector", lambda _: events.append("wait"))
    monkeypatch.setattr(model_kda, "record_attention_compute_start", lambda: events.append("start"))
    monkeypatch.setattr(model_kda, "maybe_save_kv_layer_to_connector", lambda *_: events.append("save"))
    result = layer._forward(hidden, output)
    layer.projection_tp.project.assert_called_once_with(layer, hidden)
    assert events == ["wait", "start", "verify", "save"]
    flattened = layer.o_proj.forward.call_args.args[0]
    assert flattened.shape == (capacity, 8192) and flattened.data_ptr() == gated.data_ptr()
    assert (result is None) == buffered
    torch.testing.assert_close(output if buffered else result, projected[: hidden.size(0)])


@pytest.mark.parametrize("reason", ["missing-metadata", "no-spec", "mixed-decode", "mixed-prefill", "DS", "FP32"])
def test_pd_verify_falls_back_for_ineligible_batches_and_caches(reason):
    layer, meta = make_pd_layer(), metadata()
    history, checkpoint = layer.kv_cache
    if reason == "DS":
        layer._conv_state_dim_first = True
        layer.kv_cache = (history.transpose(1, 2).contiguous(), checkpoint)
    elif reason == "FP32":
        layer.kv_cache = (history, checkpoint.float())
    meta.num_spec_decodes = 0 if reason == "no-spec" else 2
    meta.num_decodes = int(reason == "mixed-decode")
    meta.num_prefills = int(reason == "mixed-prefill")
    projection = torch.empty(0)
    assert (
        layer._pd_verify(projection, projection, projection, projection, None if reason == "missing-metadata" else meta)
        is None
    )
    layer._pd_verify_op.assert_not_called()
