# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip(
    "vllm.transformers_utils.configs.deepseek_v41",
    reason="DeepSeek V4.1 is unavailable on this vLLM release",
)

import torch

from tests.deepseek_v41_utils import hc_mixes_reference, hc_post_reference
from vllm_ascend.models.deepseek_v41 import model as deepseek_v41_module
from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer
from vllm_ascend.ops.linear import AscendRowParallelLinear


def _layer() -> DeepseekV41DecoderLayer:
    layer = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.hc_mult = 4
    layer.hc_sinkhorn_iters = 3
    layer.norm_eps = 1e-6
    layer.hc_eps = 1e-6
    return layer


def test_v41_hc_pre_dispatches_fused_operator_with_pre_mix():
    layer = _layer()
    x = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    hc_fn = torch.randn(24, 32, dtype=torch.float32)
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(24, dtype=torch.float32)
    pre_mix = torch.randn(2, 4, dtype=torch.float32)
    expected = (
        torch.randn(2, 8, dtype=torch.bfloat16),
        torch.randn(2, 4),
        torch.randn(2, 4, 4),
        torch.randn(2, 4),
    )

    with patch.object(
        torch.ops._C_ascend,
        "npu_hc_pre_v3",
        create=True,
        return_value=expected,
    ) as op:
        actual = layer.hc_pre(x, hc_fn, hc_scale, hc_base, pre_mix)

    assert actual is expected
    op.assert_called_once_with(
        x,
        hc_fn,
        hc_scale,
        hc_base,
        pre_mix,
        hc_mult=4,
        hc_sinkhorn_iters=3,
        norm_eps=1e-6,
        hc_eps=1e-6,
    )


@pytest.mark.parametrize("tp_mode", ["baseline", "fallback", "overlap", "graph", "decode", "mixed", "compile"])
def test_v41_forward_threads_pre_mix_through_fused_hc_pre(monkeypatch, tp_mode):
    layer = _layer()
    if tp_mode != "baseline":
        layer.tp_mhc_group = object()
    reduce = MagicMock(side_effect=lambda value: value)
    monkeypatch.setattr(deepseek_v41_module, "tensor_model_parallel_all_reduce", reduce, raising=False)
    monkeypatch.setattr(
        deepseek_v41_module.dist, "all_reduce", MagicMock(side_effect=AssertionError("unexpected chunked reduce"))
    )
    hidden_states = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    incoming_pre = torch.randn(2, 4, dtype=torch.float32)
    attn_pre = torch.randn(2, 4, dtype=torch.float32)
    ffn_pre = torch.randn(2, 4, dtype=torch.float32)
    post = torch.randn(2, 4, dtype=torch.float32)
    comb = torch.randn(2, 4, 4, dtype=torch.float32)
    collapsed = torch.randn(2, 8, dtype=torch.bfloat16)
    layer.hc_attn_fn = torch.nn.Parameter(torch.empty(24, 32))
    layer.hc_attn_scale = torch.nn.Parameter(torch.empty(3))
    layer.hc_attn_base = torch.nn.Parameter(torch.empty(24))
    layer.hc_ffn_fn = torch.nn.Parameter(torch.empty(24, 32))
    layer.hc_ffn_scale = torch.nn.Parameter(torch.empty(3))
    layer.hc_ffn_base = torch.nn.Parameter(torch.empty(24))
    layer.hc_pre = MagicMock(
        side_effect=[
            (collapsed, post, comb, attn_pre),
            (collapsed, post, comb, ffn_pre),
        ]
    )
    layer.input_layernorm = MagicMock(side_effect=lambda value: value)
    normalized = torch.randn_like(collapsed)
    layer.post_attention_layernorm = MagicMock(return_value=normalized)
    layer.self_attn = MagicMock(side_effect=lambda _positions, value, _scaling, **_kwargs: value)
    layer.mlp = MagicMock(side_effect=lambda value, **_kwargs: value)
    layer.hc_post = MagicMock(side_effect=lambda _x, residual, _post, _comb: residual)
    overlap = MagicMock(return_value=(hidden_states, collapsed, post, comb, ffn_pre))
    layer._overlap_tp_reduce_with_mhc = overlap
    if tp_mode not in ("baseline", "fallback"):
        monkeypatch.setattr(deepseek_v41_module, "_MIN_TP_MHC_OVERLAP_ROWS", 2)
    swa = SimpleNamespace(
        num_prefills=int(tp_mode != "decode"),
        num_decodes=int(tp_mode in ("decode", "mixed")),
        num_decode_tokens=int(tp_mode in ("decode", "mixed")),
    )
    layer.self_attn.v41_impl.swa_prefix = "swa"
    context = SimpleNamespace(
        cudagraph_runtime_mode=(
            deepseek_v41_module.CUDAGraphMode.FULL if tp_mode == "graph" else deepseek_v41_module.CUDAGraphMode.NONE
        ),
        attn_metadata={"swa": swa},
    )
    monkeypatch.setattr(deepseek_v41_module, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(deepseek_v41_module, "get_forward_context", lambda: context)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: tp_mode == "compile")
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False)

    input_ids = torch.tensor([11, 22])
    output, next_pre = layer.forward(torch.arange(2), hidden_states, incoming_pre, input_ids=input_ids)

    assert output is hidden_states
    assert next_pre is ffn_pre
    reduce.assert_not_called()
    assert layer.self_attn.call_args.kwargs == ({"defer_tp_reduce": True} if tp_mode == "overlap" else {})
    assert layer.hc_pre.call_args_list[0].args[-1] is incoming_pre
    if tp_mode == "overlap":
        overlap.assert_called_once_with(collapsed, hidden_states, post, comb, attn_pre)
        assert layer.hc_pre.call_count == 1
    else:
        overlap.assert_not_called()
        assert layer.hc_pre.call_args_list[1].args[-1] is attn_pre
    layer.post_attention_layernorm.assert_called_once_with(collapsed)
    layer.mlp.assert_called_once_with(
        normalized,
        input_ids=input_ids,
        already_sequence_parallel=False,
    )


def test_v41_tp_mhc_submits_both_reductions_and_writes_full_outputs(monkeypatch):
    layer = _layer()
    layer.tp_mhc_group = object()
    layer.hc_ffn_fn = torch.empty(24, 32)
    layer.hc_ffn_scale = torch.empty(3)
    layer.hc_ffn_base = torch.empty(24)
    events = []
    x = torch.arange(40, dtype=torch.bfloat16).view(5, 8)
    residual = torch.ones(5, 4, 8, dtype=torch.bfloat16)
    post = torch.ones(5, 4)
    comb = torch.ones(5, 4, 4)
    pre = torch.arange(20, dtype=torch.float32).view(5, 4)

    def all_reduce(part, *, group, async_op):
        assert async_op and group is layer.tp_mhc_group
        rows = part.shape[0]
        events.append(("submit", rows))

        def wait():
            events.append(("wait", rows))
            part.add_(2)

        return SimpleNamespace(wait=wait)

    def hc_post(part, inputs, post, comb, *, out):
        assert out.storage_offset() == inputs.storage_offset()
        events.append(("post", part.shape[1]))
        out.copy_(inputs + part.unsqueeze(-2))

    def hc_pre(part, fn, scale, base, previous_pre, *, y, post, comb, pre, **numeric):
        events.append(("pre", part.shape[0]))
        assert numeric["hc_mult"] == 4
        assert y.storage_offset() * 4 == part.storage_offset()
        y.copy_(part[:, 0])
        post.copy_(previous_pre + 1)
        comb.copy_(previous_pre.unsqueeze(-1).expand_as(comb))
        pre.copy_(previous_pre + 2)

    monkeypatch.setattr(deepseek_v41_module.dist, "all_reduce", all_reduce)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_post", SimpleNamespace(out=hc_post), raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_pre_v3", SimpleNamespace(out=hc_pre), raising=False)
    output, ffn, ffn_post, ffn_comb, ffn_pre = layer._overlap_tp_reduce_with_mhc(x, residual, post, comb, pre)

    assert events == [
        ("submit", 2),
        ("submit", 3),
        ("wait", 2),
        ("post", 2),
        ("pre", 2),
        ("wait", 3),
        ("post", 3),
        ("pre", 3),
    ]
    assert torch.equal(output, residual + x.unsqueeze(1))
    assert torch.equal(ffn, output[:, 0])
    assert torch.equal(ffn_post, pre + 1)
    assert torch.equal(ffn_comb, pre.unsqueeze(-1).expand_as(ffn_comb))
    assert torch.equal(ffn_pre, pre + 2)


def test_v41_forward_gathers_attention_and_keeps_moe_sharded(monkeypatch):
    layer = _layer()
    layer.use_sequence_parallel = True
    hidden_states = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    collapsed = torch.randn(2, 8, dtype=torch.bfloat16)
    post = torch.randn(2, 4, dtype=torch.float32)
    comb = torch.randn(2, 4, 4, dtype=torch.float32)
    pre = torch.randn(2, 4, dtype=torch.float32)
    layer.hc_attn_fn = torch.nn.Parameter(torch.empty(24, 32))
    layer.hc_attn_scale = torch.nn.Parameter(torch.empty(3))
    layer.hc_attn_base = torch.nn.Parameter(torch.empty(24))
    layer.hc_ffn_fn = torch.nn.Parameter(torch.empty(24, 32))
    layer.hc_ffn_scale = torch.nn.Parameter(torch.empty(3))
    layer.hc_ffn_base = torch.nn.Parameter(torch.empty(24))
    layer.hc_pre = MagicMock(side_effect=[(collapsed, post, comb, pre)] * 2)
    layer.input_layernorm = MagicMock(side_effect=lambda value: value)
    layer.post_attention_layernorm = MagicMock(return_value=collapsed)
    layer.self_attn = MagicMock(side_effect=lambda _positions, value, _scaling: value)
    layer.mlp = MagicMock(side_effect=lambda value, **_kwargs: value)
    layer.hc_post = MagicMock(side_effect=lambda _x, residual, _post, _comb: residual)
    all_gather = MagicMock(return_value=collapsed)
    reduce_scatter = MagicMock(return_value=collapsed)
    monkeypatch.setattr(deepseek_v41_module, "sp_all_gather", all_gather)
    monkeypatch.setattr(deepseek_v41_module, "sp_reduce_scatter", reduce_scatter)

    layer.forward(torch.arange(2), hidden_states, pre, input_ids=torch.tensor([1, 2]))

    all_gather.assert_called_once_with(collapsed)
    reduce_scatter.assert_called_once()
    torch.testing.assert_close(reduce_scatter.call_args.args[0], collapsed)
    assert layer.mlp.call_args.kwargs["already_sequence_parallel"] is True


def test_v41_hc_reference_supports_hidden_size_5120():
    torch.manual_seed(7)
    layer = _layer()
    x = torch.randn(2, 4, 5120, dtype=torch.bfloat16)
    hc_fn = torch.randn(24, 4 * 5120, dtype=torch.float32) / 5120
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(24, dtype=torch.float32)

    pre, post, comb = hc_mixes_reference(layer, x, hc_fn, hc_scale, hc_base)
    y = layer.hc_collapse(x, pre)

    assert y.shape == (2, 5120)
    assert y.dtype == torch.bfloat16
    assert post.shape == (2, 4)
    assert post.dtype == torch.float32
    assert comb.shape == (2, 4, 4)
    assert comb.dtype == torch.float32
    torch.testing.assert_close(comb.sum(-2), torch.ones(2, 4), atol=2e-5, rtol=2e-5)

    restored = hc_post_reference(y, x, post, comb)
    assert restored.shape == x.shape
    assert restored.dtype == x.dtype


def test_v41_hc_post_matches_reference_equation():
    torch.manual_seed(11)
    x = torch.randn(3, 5, dtype=torch.bfloat16)
    residual = torch.randn(3, 4, 5, dtype=torch.bfloat16)
    post = torch.randn(3, 4, dtype=torch.float32)
    comb = torch.randn(3, 4, 4, dtype=torch.float32)

    actual = hc_post_reference(x, residual, post, comb)
    expected = (post.unsqueeze(-1) * x.unsqueeze(-2) + (comb.unsqueeze(-1) * residual.unsqueeze(-2)).sum(dim=-3)).to(
        x.dtype
    )
    torch.testing.assert_close(actual, expected)


def test_v41_hc_post_dispatches_fused_operator_with_batch_dimension():
    layer = _layer()
    x = torch.randn(3, 5, dtype=torch.bfloat16)
    residual = torch.randn(3, 4, 5, dtype=torch.bfloat16)
    post = torch.randn(3, 4, dtype=torch.float32)
    comb = torch.randn(3, 4, 4, dtype=torch.float32)
    expected = torch.randn_like(residual).unsqueeze(0)

    with patch.object(
        torch.ops._C_ascend,
        "npu_hc_post",
        create=True,
        return_value=expected,
    ) as op:
        actual = layer.hc_post(x, residual, post, comb)

    torch.testing.assert_close(actual, expected.squeeze(0))
    op.assert_called_once()
    for actual_arg, expected_arg in zip(
        op.call_args.args,
        (
            x.unsqueeze(0),
            residual.unsqueeze(0),
            post.unsqueeze(0),
            comb.unsqueeze(0),
        ),
    ):
        torch.testing.assert_close(actual_arg, expected_arg)


def test_v41_dspark_propagates_delayed_mix_and_collapses_final_stream():
    from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkModel

    model = DeepseekV41DSparkModel.__new__(DeepseekV41DSparkModel)
    torch.nn.Module.__init__(model)
    model.hc_mult = 2
    model.needs_moe_input_ids = False
    model.decoder_replay_layers = None
    model.use_sequence_parallel_moe = False
    model.embed_tokens = torch.nn.Embedding(4, 3)
    seen = []

    class Layer(torch.nn.Module):
        hc_collapse = staticmethod(DeepseekV41DecoderLayer.hc_collapse)

        def forward(self, positions, hidden, pre_mix, llama_4_scaling=None, input_ids=None):
            seen.append(pre_mix.clone())
            return hidden + 1, pre_mix.flip(-1)

    model.layers = torch.nn.ModuleDict({"40": Layer(), "41": Layer(), "42": Layer()})
    ids = torch.tensor([0, 1])
    result = model(ids, torch.tensor([2, 3]))
    torch.testing.assert_close(result, model.embed_tokens(ids) + 3)
    assert [x[0].tolist() for x in seen] == [[1, 0], [0, 1], [1, 0]]


def test_v41_target_emits_input_residual_for_selected_aux_layers():
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41Model

    model = DeepseekV41Model.__new__(DeepseekV41Model)
    torch.nn.Module.__init__(model)
    model.decoder_replay_layers = None
    model.hc_mult = 2
    model.start_layer = 0
    model.end_layer = 3
    model.decoder_replay_start = 3
    model.decoder_replay_layers = None
    model.use_sequence_parallel = False
    model.needs_moe_input_ids = False
    model.embed_tokens = torch.nn.Embedding(4, 3)
    model.norm = torch.nn.Identity()
    model.shared_attention_state = MagicMock()
    # forward reads the MTP buffer (None = collapse locally), which __init__
    # normally allocates; the __new__-built fixture skips that.
    model._mtp_hidden_buffer = None
    model._set_aux_hidden_state_layers((0, 2))

    class Layer(torch.nn.Module):
        hc_collapse = staticmethod(DeepseekV41DecoderLayer.hc_collapse)

        def __init__(self, idx):
            super().__init__()
            self.layer_idx = idx
            self.engram = None

        def forward(self, positions, hidden, pre_mix, scaling, input_ids=None):
            return hidden + 1, pre_mix

    model.layers = torch.nn.ModuleList([Layer(i) for i in range(3)])
    ids = torch.tensor([0, 1])
    with patch(
        "vllm_ascend.models.deepseek_v41.model.get_pp_group",
        return_value=MagicMock(is_first_rank=True, is_last_rank=True),
    ):
        output, aux = model.forward(
            ids,
            torch.tensor([0, 1]),
            None,
            engram_lookups={},
            engram_mask=torch.empty(0, dtype=torch.bool),
        )
    embedded = model.embed_tokens(ids)
    torch.testing.assert_close(output, embedded + 3)
    assert len(aux) == 2
    torch.testing.assert_close(aux[0], embedded)
    torch.testing.assert_close(aux[1], embedded + 2)


def test_v41_dspark_decoder_uses_draft_experts_instead_of_target_config():
    from contextlib import ExitStack
    from types import SimpleNamespace

    import vllm_ascend.models.deepseek_v41.dspark as shared
    from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkModel

    draft = SimpleNamespace(
        hc_mult=4,
        hidden_size=8,
        head_dim=4,
        dspark_block_size=5,
        dspark_markov_rank=4,
        num_nextn_predict_layers=3,
        dspark_target_layer_ids=[37, 38, 39],
        num_hidden_layers=40,
        vocab_size=16,
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        n_routed_experts=128,
        num_experts_per_tok=3,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(n_routed_experts=384)),
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
        speculative_config=SimpleNamespace(draft_model_config=SimpleNamespace(hf_text_config=draft)),
        quant_config=None,
    )

    def make_layer(*args, **kwargs):
        layer = torch.nn.Module()
        layer.mlp = SimpleNamespace(gate=SimpleNamespace(tid2eid=None, bias_vl=None))
        layer.self_attn = SimpleNamespace(dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=object())))
        return layer

    factory = MagicMock(side_effect=make_layer)
    with ExitStack() as stack:
        for name in (
            "VocabParallelEmbedding",
            "ColumnParallelLinear",
            "MergedColumnParallelLinear",
            "RMSNorm",
            "DSparkMarkovHead",
            "DSparkConfidenceHead",
        ):
            stack.enter_context(patch.object(shared, name, side_effect=lambda *args, **kwargs: torch.nn.Identity()))
        stack.enter_context(patch.object(shared, "DeepseekV41DSparkDecoderLayer", factory))
        model = DeepseekV41DSparkModel(vllm_config=config)
    assert len(model.layers) == factory.call_count == 3
    for call in factory.call_args_list:
        assert call.kwargs["config"] is draft
        assert call.kwargs["config"].n_routed_experts == 128
        assert call.kwargs["is_draft_layer"]
    assert config.model_config.hf_config.n_routed_experts == 384


def test_deferred_row_projection_preserves_default_forward_and_hooks(monkeypatch):
    layer = AscendRowParallelLinear.__new__(AscendRowParallelLinear)
    torch.nn.Module.__init__(layer)
    layer.custom_op = None
    layer.input_is_parallel = True
    layer.reduce_results = True
    layer.tp_size = 8
    layer.bias = None
    layer.return_bias = False
    layer.out_dtype = None
    events = []

    def project(_layer, value, bias):
        assert _layer is layer and bias is None
        events.append("gemm")
        return value * 2

    def original_forward(_layer, value):
        result = project(_layer, value, None)
        events.append("internal_reduce")
        return result * layer.tp_size

    layer.quant_method = SimpleNamespace(apply=project)
    monkeypatch.setattr(AscendRowParallelLinear.__bases__[0], "forward", original_forward)
    hook = layer.register_forward_hook(lambda *_args: events.append("hook"))
    x = torch.ones(3, 8, dtype=torch.bfloat16)
    try:
        torch.testing.assert_close(layer(x), x * 16)
        assert events == ["gemm", "internal_reduce", "hook"]
        events.clear()
        torch.testing.assert_close(layer(x, defer_tp_reduce=True), x * 2)
        assert events == ["gemm", "hook"]
        assert layer.reduce_results is True
        events.clear()
        torch.testing.assert_close(layer(x), x * 16)
        assert events == ["gemm", "internal_reduce", "hook"]
    finally:
        hook.remove()


def test_v41_attention_schema_accepts_call_local_reduction_flag():
    schema = str(torch.ops.vllm.dsa_v41_forward.default._schema)
    assert "bool defer_tp_reduce=False" in schema


@pytest.mark.parametrize(
    "mode,metadata,prefills,decodes,decode_tokens,capturing,profile,expected",
    [
        ("NONE", "present", 1, 0, 0, False, False, True),
        ("NONE", "present", 2, 0, 0, False, False, True),
        ("FULL", "present", 1, 0, 0, False, False, False),
        ("PIECEWISE", "present", 1, 0, 0, False, False, False),
        (None, "present", 1, 0, 0, False, False, False),
        ("NONE", "present", 0, 1, 1, False, False, False),
        ("NONE", "present", 1, 1, 1, False, False, False),
        ("NONE", "present", 1, 0, 1, False, False, False),
        ("NONE", "missing", 1, 0, 0, False, False, False),
        ("NONE", None, 1, 0, 0, False, False, False),
        ("NONE", "present", 1, 0, 0, True, False, False),
        ("NONE", "present", 1, 0, 0, False, True, False),
    ],
)
def test_v41_tp_mhc_requires_actual_eager_pure_prefill(
    monkeypatch, mode, metadata, prefills, decodes, decode_tokens, capturing, profile, expected
):
    layer = _layer()
    layer.self_attn = SimpleNamespace(v41_impl=SimpleNamespace(swa_prefix="swa"))
    swa = SimpleNamespace(num_prefills=prefills, num_decodes=decodes, num_decode_tokens=decode_tokens)
    context = SimpleNamespace(
        cudagraph_runtime_mode=getattr(deepseek_v41_module.CUDAGraphMode, mode) if mode is not None else None,
        attn_metadata={"swa": swa} if metadata == "present" else {} if metadata == "missing" else None,
        in_profile_run=profile,
    )
    monkeypatch.setattr(deepseek_v41_module, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(deepseek_v41_module, "get_forward_context", lambda: context)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: capturing), raising=False)
    assert layer._is_eager_prefill() is expected


def test_v41_tp_mhc_without_context_falls_back(monkeypatch):
    layer = _layer()
    monkeypatch.setattr(deepseek_v41_module, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(deepseek_v41_module, "get_forward_context", MagicMock(side_effect=AssertionError))
    assert layer._is_eager_prefill() is False
