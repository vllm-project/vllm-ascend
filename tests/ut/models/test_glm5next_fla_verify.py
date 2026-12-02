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
