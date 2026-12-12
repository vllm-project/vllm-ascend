# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer ownership regressions; no NPU service is needed for these cases."""

from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
    pytest.skip("requires the minimal target PR #25711", allow_module_level=True)

import torch

from vllm_ascend.models.hy_v4_flash import attention, engram, ihc, moe
from vllm_ascend.models.hy_v4_flash import attention_backend as attention_metadata
from vllm_ascend.models.hy_v4_flash import native_model as model


def metadata(prefill=False, starts=(0, 2)):
    return attention.FlashAttentionMetadata(
        starts,
        (starts[-1],),
        torch.empty(0),
        torch.empty(0),
        precise_decode_reqs=(not prefill,),
        prefill_reqs=(prefill,),
    )


@pytest.fixture
def layer_context(monkeypatch):
    own = metadata()
    other = metadata(prefill=True, starts=(0, 7))
    context = SimpleNamespace(attn_metadata={"other.attn": other, "layers.8.attn": own})
    for reader in (attention_metadata, engram):
        monkeypatch.setattr(reader, "get_forward_context", lambda: context)
        monkeypatch.setattr(reader, "is_forward_context_available", lambda: True)
    return context, own, other


@pytest.mark.parametrize("first", ["other", "unrelated", "own"])
def test_explicit_metadata_ignores_dictionary_order(layer_context, first):
    context, own, other = layer_context
    entries = {"other.attn": other, "unrelated.attn": SimpleNamespace(), "layers.8.attn": own}
    first_key = {"other": "other.attn", "unrelated": "unrelated.attn", "own": "layers.8.attn"}[first]
    context.attn_metadata = {first_key: entries.pop(first_key), **entries}
    assert attention.get_flash_attention_metadata("layers.8.attn") is own
    assert attention.get_flash_attention_metadata("absent.attn") is None
    assert attention.get_flash_attention_metadata("unrelated.attn") is None


@pytest.mark.parametrize("own_decode", [True, False])
def test_native_gate_dispatch_uses_own_layer(layer_context, monkeypatch, own_decode):
    _, own, other = layer_context
    own.prefill_reqs = (not own_decode,)
    other.prefill_reqs = (own_decode,)
    own.decode_seq_lens = torch.tensor([2])
    layer = attention.AscendHYV4FlashAttention.__new__(attention.AscendHYV4FlashAttention)
    torch.nn.Module.__init__(layer)
    layer.layer_name = "layers.8.attn"
    layer.native_decode_attention = layer.fuse_attn_output_gate = True
    layer.use_cann_prefill = layer.overlap_attn_output_gate = layer.sequence_parallel_output = False
    layer.local_heads = 1
    layer.latent_dim = layer.nope_dim = layer.rope_dim = layer.v_dim = 2
    layer.post_proj_norm = None
    layer._project_query = lambda h: (h, h)
    layer.kv_a_proj_with_mqa = lambda h: (h,)
    layer.kv_a_layernorm = lambda x: x
    layer._rotate_qk = lambda pos, q, k: (q, k)
    layer._forward_paged = lambda *args, **kwargs: torch.ones_like(args[-1])
    layer._can_fuse_output_gate = lambda out: True
    gate = torch.zeros(2, 2)
    layer._project_output_gate = lambda h, fuse: gate
    layer.o_proj = lambda x: (x,)
    quantize = Mock(return_value=(torch.ones(2, 2), torch.ones(2, 1)))
    layer.ops = SimpleNamespace(gate_dynamic_mx_quant=quantize)
    cast = Mock(side_effect=lambda x, fmt: x)
    monkeypatch.setattr(attention.torch_npu, "npu_format_cast", cast)
    monkeypatch.setattr(attention.torch_npu, "get_npu_format", lambda g: -1)

    result = layer(torch.arange(2), torch.ones(2, 4))
    if own_decode:
        cast.assert_called_once_with(gate, attention.ACL_FORMAT_ND)
        quantize.assert_called_once()
        assert isinstance(result, attention.PreparedLinearInput)
    else:
        cast.assert_not_called()
        quantize.assert_not_called()
        torch.testing.assert_close(result, gate.sigmoid())


def test_indexpool_encoding_selects_own_layer(layer_context, monkeypatch):
    from vllm_ascend.ops.triton.hy_v4_flash import indexpool_ops

    pool = attention.FlashIndexPool.__new__(attention.FlashIndexPool)
    torch.nn.Module.__init__(pool)
    pool.metadata_layer_name = "layers.8.attn"
    encode = Mock(return_value="decode-fp8")
    monkeypatch.setattr(indexpool_ops, "encode_indexpool_fp8_fused", encode)
    vectors = torch.zeros(2, 128)
    assert pool._encode_fp8(vectors, full_graph=True) == "decode-fp8"
    encode.assert_called_once_with(vectors)


def test_engram_rms_receives_own_layer(layer_context, monkeypatch):
    _, _, other = layer_context
    value, weight = torch.ones(2, 4), torch.ones(4)
    inverse = torch.full((2, 1), 3.0)
    op = Mock(return_value=(None, inverse))
    monkeypatch.setattr(engram.torch_npu, "npu_rms_norm", op)
    assert engram._engram_inverse_rms(value, weight, 1e-6, False, layer_name="layers.8.attn") is inverse
    op.assert_called_once()
    op.reset_mock()
    actual = engram._engram_inverse_rms(value, weight, 1e-6, False, layer_name="other.attn")
    torch.testing.assert_close(actual, (value.square().mean(-1, keepdim=True) + 1e-6).rsqrt())
    assert other.prefill_reqs == (True,)
    op.assert_not_called()


def test_ihc_precise_reduction_uses_own_partition(layer_context, monkeypatch):
    lookup = Mock(wraps=ihc.get_flash_attention_metadata)
    monkeypatch.setattr(ihc, "get_flash_attention_metadata", lookup)
    values = torch.arange(8).reshape(2, 4).float()
    actual = ihc._inverse_rms(values, 1e-6, layer_name="layers.8.attn")
    expected = (values.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    lookup.assert_called_once_with("layers.8.attn")


def test_moe_prefill_does_not_follow_other_decode_layer(layer_context, monkeypatch):
    context, own, other = layer_context
    context.attn_metadata = {"other.attn": own, "layers.8.attn": other}
    layer = moe.AscendFlashMoE.__new__(moe.AscendFlashMoE)
    torch.nn.Module.__init__(layer)
    layer.metadata_layer_name = "layers.8.attn"
    monkeypatch.setattr(moe.HYV4FlashMoE, "forward", lambda self, x: "prefill")
    assert layer(torch.empty(2, 4)) == "prefill"


def test_model_binds_each_module_to_owner_and_head_to_last_layer():
    layers = []
    for index in (0, 8):
        expert = moe.AscendFlashMoE.__new__(moe.AscendFlashMoE)
        torch.nn.Module.__init__(expert)
        expert.gate = torch.nn.Identity()
        layers.append(
            SimpleNamespace(
                self_attn=SimpleNamespace(layer_name=f"model.layers.{index}.self_attn.attn"),
                hc_attn_layer=SimpleNamespace(enable_ihc=True, hc_pre=SimpleNamespace()),
                hc_mlp_layer=SimpleNamespace(enable_ihc=False),
                mlp=expert,
                engram_layer=SimpleNamespace(),
            )
        )
    head = ihc.FlashHCHeadLayer.__new__(ihc.FlashHCHeadLayer)
    torch.nn.Module.__init__(head)
    target = SimpleNamespace(layers=layers, hc_head=head)
    model.AscendHYV4FlashModel._bind_layer_metadata(target)
    for layer in layers:
        expected = layer.self_attn.layer_name
        assert layer.hc_attn_layer.metadata_layer_name == expected
        assert layer.hc_attn_layer.hc_pre.metadata_layer_name == expected
        assert layer.hc_mlp_layer.metadata_layer_name == expected
        assert layer.mlp.metadata_layer_name == layer.mlp.gate.metadata_layer_name == expected
        assert layer.engram_layer.metadata_layer_name == expected
    assert head.metadata_layer_name == layers[-1].self_attn.layer_name


def test_moe_normalizes_runner_output_for_its_own_decode_batch(layer_context, monkeypatch):
    layer = moe.AscendFlashMoE.__new__(moe.AscendFlashMoE)
    torch.nn.Module.__init__(layer)
    layer.metadata_layer_name = "layers.8.attn"
    weight = torch.ones(4)
    layer.combine_output_norm = SimpleNamespace(weight=weight, variance_epsilon=1e-5)
    hidden = torch.arange(8).view(1, 2, 4).float()
    flat = hidden.view(2, 4)
    layer.gate = lambda x: (x, None)
    combined = flat + 3
    layer.experts = Mock(return_value=combined)
    native_norm = Mock(return_value=(combined + 1, None))
    monkeypatch.setattr(moe, "is_950", lambda: True)
    monkeypatch.setattr(moe.torch_npu, "npu_rms_norm", native_norm)
    torch.testing.assert_close(layer(hidden), hidden + 4)
    assert set(layer.experts.call_args.kwargs) == {"hidden_states", "router_logits"}
    native_norm.assert_called_once_with(combined, weight, 1e-5)


def test_short_graph_checks_all_sparse_groups_and_ignores_other_layers():
    from vllm_ascend.models.hy_v4_flash.model_state import FlashAclGraphManager

    manager = object.__new__(FlashAclGraphManager)
    manager._short_limits = {"sparse1": 8, "sparse2": 16}
    groups = {"window": object(), "sparse2": metadata(starts=(0, 16)), "sparse1": metadata(starts=(0, 8))}
    assert manager._can_replay_short_graph(groups)
    groups["sparse2"] = metadata(starts=(0, 17))
    assert not manager._can_replay_short_graph(groups)
    del groups["sparse2"]
    assert not manager._can_replay_short_graph(groups)


@pytest.mark.parametrize(
    ("flags", "prefill", "decode"),
    [
        (None, False, False),
        ((), False, False),
        ((True, True), True, False),
        ((False, False), False, True),
        ((False, True), False, False),
    ],
)
def test_batch_classification_requires_known_uniform_request_flags(flags, prefill, decode):
    batch = None if flags is None else SimpleNamespace(prefill_reqs=flags)
    assert attention.is_prefill_batch(batch) is prefill
    assert attention.is_decode_batch(batch) is decode


def test_model_head_processor_preserves_options_and_dtype(monkeypatch):
    from vllm.config import set_current_vllm_config

    from vllm_ascend.models.hy_v4_flash.vocab import FlashLogitsProcessor
    from vllm_ascend.ops.vocab_parallel_embedding import AscendLogitsProcessor

    config = SimpleNamespace(model_config=SimpleNamespace(head_dtype=torch.bfloat16))
    with set_current_vllm_config(config):
        original = AscendLogitsProcessor(17, org_vocab_size=13, scale=0.75, soft_cap=7.0)
        original.head_dtype, original.use_all_gather = torch.float32, True
        original.custom_state = object()
        processor = FlashLogitsProcessor(original)
    assert type(processor) is FlashLogitsProcessor
    assert processor.custom_state is original.custom_state
    for field in (
        "vocab_size",
        "org_vocab_size",
        "scale",
        "soft_cap",
        "logits_as_input",
        "head_dtype",
        "use_all_gather",
    ):
        assert getattr(processor, field) == getattr(original, field)
    expected = object()
    fallback = Mock(return_value=expected)
    monkeypatch.setattr(AscendLogitsProcessor, "_apply_head", fallback)
    hidden = torch.ones(2, 7, dtype=torch.bfloat16)
    head = SimpleNamespace()
    assert processor._apply_head(head, hidden, None) is expected
    fallback.assert_called_once_with(head, hidden, None)


@pytest.mark.parametrize(
    "tp,bias,accept_hook", [(1, False, True), (1, False, False), (2, False, True), (1, True, True)]
)
def test_model_fp32_head_retains_hook_bias_and_shard_semantics(monkeypatch, tp, bias, accept_hook):
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    from vllm_ascend.models.hy_v4_flash.vocab import FlashLogitsProcessor

    class NpuTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("npu:0")

    hidden = torch.arange(14, dtype=torch.bfloat16).reshape(2, 7).as_subclass(NpuTensor)
    weight = torch.ones(5, 7, dtype=torch.bfloat16).as_subclass(NpuTensor)
    embedding_bias = torch.arange(5, dtype=torch.float32) if bias else None
    hooked = torch.full((2, 5), 123.0)
    hook = Mock(return_value=hooked if accept_hook else None)
    head = SimpleNamespace(
        weight=weight, quant_method=object.__new__(UnquantizedEmbeddingMethod), tp_size=tp, projection_hook=hook
    )
    processor = object.__new__(FlashLogitsProcessor)
    torch.nn.Module.__init__(processor)
    processor.head_dtype = torch.float32
    mm = Mock(
        side_effect=lambda x, w, *, out_dtype: x.as_subclass(torch.Tensor).float() @ w.as_subclass(torch.Tensor).float()
    )
    monkeypatch.setattr(torch, "mm", mm)
    actual = processor._apply_head(head, hidden, embedding_bias)
    hook_selected = tp == 1 and not bias
    assert hook.call_count == int(hook_selected)
    if hook_selected and accept_hook:
        assert actual is hooked
        mm.assert_not_called()
    else:
        expected = hidden.as_subclass(torch.Tensor).float().sum(-1, keepdim=True).expand(2, 5)
        if bias:
            expected = expected + embedding_bias
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert mm.call_args.kwargs["out_dtype"] == torch.float32
