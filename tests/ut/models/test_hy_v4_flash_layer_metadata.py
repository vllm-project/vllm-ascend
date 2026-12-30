# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer ownership regressions; no NPU service is needed for these cases."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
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


def test_layerwise_transfer_wraps_packed_cache_update(layer_context, monkeypatch):
    context, own, _ = layer_context
    layer = SimpleNamespace(layer_name="layers.8.attn", kv_cache=torch.zeros(2))
    monkeypatch.setattr(attention, "get_forward_context", lambda: context)

    def load(name):
        assert name == layer.layer_name
        layer.kv_cache[0] = 3

    def forward(target, meta, *args, **kwargs):
        assert meta is own
        target.kv_cache[1] = target.kv_cache[0] + 1
        return target.kv_cache[1:]

    saved = {}
    monkeypatch.setattr(attention, "wait_for_kv_layer_from_connector", load)
    monkeypatch.setattr(attention.FlashAttentionImpl, "forward_paged", forward)
    monkeypatch.setattr(
        attention, "maybe_save_kv_layer_to_connector", lambda name, pages: saved.update({name: pages[0].clone()})
    )
    result = attention.AscendHYV4FlashAttention._forward_paged(layer, *([None] * 8))
    torch.testing.assert_close(saved[layer.layer_name], torch.tensor([3.0, 4.0]))
    torch.testing.assert_close(result, torch.tensor([4.0]))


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
    "pp,role,last,existing_hook,wrap_logits",
    [
        (1, "kv_consumer", True, None, True),
        (1, "kv_consumer", True, Mock(return_value=None), True),
        (1, None, True, None, False),
        (2, None, False, None, False),
        (2, None, True, None, True),
        (2, "kv_producer", True, None, False),
        (2, "kv_consumer", False, None, False),
        (2, "kv_consumer", True, None, True),
    ],
)
def test_native_target_exposes_fp32_projection_to_the_shared_draft_head(
    monkeypatch, pp, role, last, existing_hook, wrap_logits
):
    from vllm_ascend.models.hy_v4_flash.vocab import FlashLogitsProcessor, project_fp32_head
    from vllm_ascend.ops.vocab_parallel_embedding import AscendLogitsProcessor

    head = SimpleNamespace(projection_hook=existing_hook)
    original = object.__new__(AscendLogitsProcessor)
    torch.nn.Module.__init__(original)
    original.head_dtype = torch.float32

    def init_target(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.model = SimpleNamespace(token_lookback_depth=3)
        self.lm_head = head
        self.logits_processor = original

    monkeypatch.setattr(model, "validate_runtime", lambda config: None)
    monkeypatch.setattr(model, "is_950", lambda: True)

    def pp_group():
        assert pp > 1, "PP1 must work without an initialized pipeline group"
        return SimpleNamespace(is_last_rank=last)

    monkeypatch.setattr(model, "get_pp_group", pp_group)
    monkeypatch.setattr(model.HYV4ForCausalLM, "__init__", init_target)
    monkeypatch.setattr(model.AscendHYV4FlashForCausalLM, "init_weight_loading", lambda self, config: None)
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role=role) if role else None,
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp, enable_eplb=False),
    )
    target = model.AscendHYV4FlashForCausalLM(vllm_config=config)
    assert target.lm_head is head
    if wrap_logits:
        assert isinstance(target.logits_processor, FlashLogitsProcessor)
    else:
        assert target.logits_processor is original
    expected_hook = project_fp32_head if wrap_logits and existing_hook is None else existing_hook
    assert head.projection_hook is expected_hook


@pytest.mark.parametrize("owner", ["head", "processor"])
@pytest.mark.parametrize("shape", [(3, 7), (2, 3, 7)])
def test_public_draft_processor_uses_the_shared_fp32_projection(monkeypatch, shape, owner):
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    from vllm_ascend.models.hy_v4_flash.vocab import project_fp32_head
    from vllm_ascend.ops.vocab_parallel_embedding import AscendLogitsProcessor, project_fp32_lm_head

    class NpuTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("npu:0")

    hidden = torch.arange(torch.tensor(shape).prod(), dtype=torch.bfloat16).reshape(shape).as_subclass(NpuTensor)
    weight = torch.ones(5, 7, dtype=torch.bfloat16).as_subclass(NpuTensor)
    head = SimpleNamespace(
        weight=weight,
        quant_method=object.__new__(UnquantizedEmbeddingMethod),
        tp_size=1 if owner == "head" else 4,
        projection_hook=project_fp32_head if owner == "head" else None,
    )
    processor = object.__new__(AscendLogitsProcessor)
    torch.nn.Module.__init__(processor)
    processor.head_dtype = torch.float32
    if owner == "processor":
        processor.projection_hook = project_fp32_lm_head
    mm = Mock(
        side_effect=lambda x, w, *, out_dtype: x.as_subclass(torch.Tensor).float() @ w.as_subclass(torch.Tensor).float()
    )
    monkeypatch.setattr(torch, "mm", mm)
    actual = processor._apply_head(head, hidden, None)
    expected = hidden.as_subclass(torch.Tensor).float().sum(-1, keepdim=True).expand(*shape[:-1], 5)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.dtype == torch.float32
    mm.assert_called_once()
    assert mm.call_args.args[0].dtype == mm.call_args.args[1].dtype == torch.bfloat16
    assert mm.call_args.kwargs["out_dtype"] == torch.float32
    assert head.projection_hook is (project_fp32_head if owner == "head" else None)
    assert project_fp32_head(head, hidden, torch.bfloat16) is None
    assert project_fp32_head(head, hidden.as_subclass(torch.Tensor), torch.float32) is None


def test_prefill_rope_effective_lengths_reuse_upstream_positions(monkeypatch):
    from vllm_ascend.models.hy_v4_flash.model_state import Hy4PrefillRopeState

    def make_buffer(count, dtype):
        return Mock(np=[0] * count, gpu=object())

    monkeypatch.setattr("vllm.v1.worker.gpu.buffer_utils.UvaBackedTensor", make_buffer)
    base = Mock(max_num_reqs=4, prefill_delta=SimpleNamespace(np=[9] * 4))
    state = Hy4PrefillRopeState(base)
    state.init_prefill_positions(1, None, [10, 11, 12], [], None)
    base.init_prefill_positions.assert_not_called()
    assert base.prefill_delta.np[1] == 0
    features = [object()]
    state.init_prefill_positions(2, None, [1, 2, 3, 4], features, None)
    base.init_prefill_positions.assert_called_once_with(2, None, [1, 2, 3, 4], features, position_delta=None)
    assert state.prefill_linear.np[1:3] == [1, 0]
    assert state.prefill_lens_effective.np[1:3] == [0, 4]
    state.apply_staged_writes()
    state.prefill_lens_effective.copy_to_uva.assert_called_once_with()
    state.prepare_positions("idx", "starts", "ignored", "positions")
    base.prepare_positions.assert_called_once_with("idx", "starts", state.prefill_lens_effective.gpu, "positions")
