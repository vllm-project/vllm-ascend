# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import qsa


def make_indexer(*, skip_topk=False, pcp=False):
    layer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(layer)
    raw = SimpleNamespace(num_actual_tokens=2, pcp_context=object() if pcp else None)
    layer._metadata = Mock(return_value=(raw, raw))
    layer.skip_topk = skip_topk
    layer.index_n_heads, layer.index_kv_heads, layer.index_head_dim = 4, 1, 128
    layer.project_qk = Mock(side_effect=AssertionError("projection was duplicated"))
    layer._update_and_compress = Mock()
    layer._select = Mock(side_effect=lambda query, metadata, out: out)
    return layer, raw


@pytest.mark.parametrize("skip_topk", [False, True])
def test_precomputed_projection_preserves_cache_update_and_mtp_reuse(skip_topk):
    layer, raw = make_indexer(skip_topk=skip_topk)
    hidden, positions = torch.zeros(4, 8), torch.arange(4)
    query, key = torch.zeros(2, 4, 128), torch.ones(2, 1, 128)
    out = torch.full((2, 3), 7, dtype=torch.int32)
    actual, _ = layer(hidden, positions, out, attn=None, projected_query=query, projected_key=key)
    assert actual is out
    layer.project_qk.assert_not_called()
    args = layer._update_and_compress.call_args.args
    assert args[0] is key and args[2] is raw and args[3] is raw
    torch.testing.assert_close(args[1], positions[:2])
    assert layer._select.call_count == (0 if skip_topk else 1)


@pytest.mark.parametrize("invalid", ["unpaired", "shape", "pcp"])
def test_invalid_precomputed_projection_cannot_update_cache(invalid):
    layer, _ = make_indexer(pcp=invalid == "pcp")
    query = torch.zeros(3 if invalid == "shape" else 2, 4, 128)
    key = None if invalid == "unpaired" else torch.zeros(2, 1, 128)
    with pytest.raises(ValueError):
        layer(torch.zeros(4, 8), torch.arange(4), attn=None, projected_query=query, projected_key=key)
    layer._update_and_compress.assert_not_called()


@pytest.mark.parametrize("stage", ["prefill", "decode", "mtp"])
def test_overlap_submits_both_branches_before_cache_transaction(monkeypatch, stage):
    order = []

    class Tensor:
        def __getitem__(self, key):
            return self

        def record_stream(self, stream):
            order.append("retain_" + stream.name)

        def view(self, *shape):
            return self

        def view_as(self, other):
            return self

        def copy_(self, other):
            order.append("gate_copy")

    class Stream:
        def __init__(self, name):
            self.name = name

        def record_event(self):
            order.append("record_" + self.name)
            return self.name

        def wait_event(self, event):
            order.append("wait_" + self.name + "_" + event)

    @contextmanager
    def switch(stream):
        yield

    main, aux = Stream("main"), Stream("aux")
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.npu, "current_stream", lambda: main)
    monkeypatch.setattr(qsa, "attention_calculation_stream", lambda: aux)
    monkeypatch.setattr(qsa, "npu_stream_switch", switch)
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    raw = SimpleNamespace(num_actual_tokens=2, pcp_context=None, num_prefills=int(stage == "prefill"))
    rotary = SimpleNamespace(_match_cos_sin_cache_dtype=lambda _: order.append("rotary"))
    query, key, value, gate = Tensor(), Tensor(), Tensor(), Tensor()

    def index_project(*args):
        order.append("index_project")
        return query, key

    layer.indexer = SimpleNamespace(
        _metadata=lambda: (raw, raw), rotary_emb=rotary, skip_topk=stage == "mtp", project_qk=index_project
    )
    layer.rotary_emb = rotary
    layer.num_heads, layer.num_kv_heads, layer.head_dim = 2, 1, 256
    layer.qkv_proj = lambda _: (order.append("main_project") or Tensor(), None)
    layer._project_qkv_gate = lambda *args, **kwargs: (query, key, value, gate)

    def transaction(*args, **kwargs):
        order.append("cache_transaction")
        assert kwargs["index_query"] is query and kwargs["index_key"] is key
        assert kwargs["gate"] is gate
        return gate

    layer._qsa_dualstream_enabled = True
    layer._run_qsa = transaction
    assert layer._forward_dualstream_with_gate(Tensor(), Tensor(), Tensor()) is gate
    assert order[:2] == ["rotary", "rotary"]
    assert order.index("wait_aux_main") < order.index("index_project")
    assert order.index("main_project") < order.index("wait_main_aux") < order.index("cache_transaction")
    assert order.count("index_project") == order.count("main_project") == 1
    assert "gate_copy" not in order


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        (SimpleNamespace(num_actual_tokens=0), None),
        (SimpleNamespace(num_actual_tokens=2, pcp_context=object()), None),
    ],
)
def test_overlap_metadata_rejects_unavailable_or_pcp_work(metadata):
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.indexer = SimpleNamespace(_metadata=lambda: metadata)
    assert layer._indexer_overlap_metadata() is None


@pytest.mark.parametrize("mode", ["shared", "algorithm", "group", "padding", "communication", "scheme", "scale_rows"])
def test_shared_mx_input_requires_identical_quantization_contract(mode):
    from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
    from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

    methods = [AscendW8A8MXFP8DynamicLinearMethod.__new__(AscendW8A8MXFP8DynamicLinearMethod) for _ in range(2)]
    for method in methods:
        method.group_size = 32
        method.dynamic_mx_quant_scale_alg = 0
    prepared = PreparedLinearInput(
        torch.zeros(4, 2560), torch.ones(3 if mode == "scale_rows" else 4, 40, 2), torch.bfloat16
    )
    methods[0].prepare_input_for_overlap = Mock(return_value=prepared)
    if mode == "algorithm":
        methods[1].dynamic_mx_quant_scale_alg = 1
    if mode == "group":
        methods[1].group_size = 64
    main = SimpleNamespace(quant_method=SimpleNamespace(quant_method=methods[0]), custom_op=None)
    side = SimpleNamespace(quant_method=SimpleNamespace(quant_method=methods[1]))
    if mode == "padding":
        side.mxfp8_tp_padding = (0, 32)
    if mode == "communication":
        main.custom_op = object()
    if mode == "scheme":
        side.quant_method.quant_method = object()
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.qkv_proj = main
    layer.indexer = SimpleNamespace(index_qk_proj=side)
    actual = layer._prepare_shared_qsa_input(torch.zeros(4, 2560, dtype=torch.bfloat16))
    assert (actual is prepared) if mode == "shared" else (actual is None)
    assert methods[0].prepare_input_for_overlap.call_count == (1 if mode in ["shared", "scale_rows"] else 0)


@pytest.mark.parametrize("mtp", [False, True])
def test_eager_fallback_does_not_fork_or_change_packed_projection(monkeypatch, mtp):
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(qsa, "attention_calculation_stream", Mock(side_effect=AssertionError("Unexpected fork")))
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.layer_name = "mtp.layers.0.attn" if mtp else "layers.3.attn"
    rotary = SimpleNamespace(_match_cos_sin_cache_dtype=Mock())
    raw = SimpleNamespace(num_actual_tokens=2)
    layer.indexer = SimpleNamespace(_metadata=lambda: (raw, raw), rotary_emb=rotary)
    layer.rotary_emb = rotary
    layer._prepare_shared_qsa_input = Mock(return_value=None)
    packed = torch.zeros(2, 24)
    layer.qkv_proj = Mock(return_value=(packed, None))
    layer._run_qsa = Mock()
    h, p, out, gate = torch.zeros(2, 8), torch.arange(2), torch.zeros(2, 2, 4), torch.ones(2, 2, 4)
    layer._qsa_dualstream_enabled = True
    layer._run_qsa.return_value = gate
    assert layer._forward_dualstream_with_gate(h, p, out) is gate
    layer.qkv_proj.assert_called_once_with(h)
    assert layer._run_qsa.call_args.kwargs["qkv"] is packed
    assert "gate" not in layer._run_qsa.call_args.kwargs
    assert layer._prepare_shared_qsa_input.call_count == (0 if mtp else 1)
