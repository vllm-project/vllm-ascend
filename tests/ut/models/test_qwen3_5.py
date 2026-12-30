# SPDX-License-Identifier: Apache-2.0

from importlib import import_module
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm import ModelRegistry
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MultiTokenPredictor
from vllm.sequence import IntermediateTensors

from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention
from vllm_ascend.models import register_model
from vllm_ascend.models.qwen3_5 import model, vl_model
from vllm_ascend.models.qwen3_5 import mtp as mtp_model


def test_registered_qwen_architectures_resolve_to_ascend_models():
    expected = {
        "Qwen3_5ForCausalLM": model.AscendQwen3_5ForCausalLM,
        "Qwen3_5TextModel": model.AscendQwen3_5ForCausalLM,
        "Qwen3_5MoeForCausalLM": model.AscendQwen3_5MoeForCausalLM,
        "Qwen3NextForCausalLM": model.AscendQwen3NextForCausalLM,
        "Qwen3_5ForConditionalGeneration": vl_model.AscendQwen3_5ForConditionalGeneration,
        "Qwen3_5MoeForConditionalGeneration": vl_model.AscendQwen3_5MoeForConditionalGeneration,
        "Qwen3_5MTP": mtp_model.AscendQwen3_5MTP,
        "Qwen3_5MoeMTP": mtp_model.AscendQwen3_5MoeMTP,
    }
    registrations: dict[str, str] = {}
    with patch.object(ModelRegistry, "register_model", side_effect=registrations.__setitem__):
        register_model()

    for architecture, cls in expected.items():
        module, name = registrations[architecture].split(":")
        assert getattr(import_module(module), name) is cls


@pytest.mark.parametrize("checkpoint_enabled", [False, True])
def test_standard_gdn_constructor_registers_packed_weight_after_base_init(checkpoint_enabled: bool):
    def fake_original_init(layer, *args, **kwargs):
        del args, kwargs
        torch.nn.Module.__init__(layer)
        layer.model_config = SimpleNamespace(dtype=torch.bfloat16)
        # Match the packed Qwen3.5 layout set by the real base constructor.
        layer.gqa_interleaved_layout = False
        layer.key_dim = 2048
        layer.value_dim = 4096
        layer.num_v_heads = 32
        layer.head_v_dim = 128
        layer.tp_size = 2
        layer.in_proj_ba = SimpleNamespace(params_dtype=torch.bfloat16)
        layer.out_proj = SimpleNamespace()
        # The real base constructor sets this before checkpoint initialization.
        # This packed-weight test uses the non-checkpoint cache mode.
        layer.vllm_config = SimpleNamespace(
            model_config=layer.model_config,
            cache_config=SimpleNamespace(enable_prefix_caching=False, mamba_cache_mode="none", use_replayssm=False),
            speculative_config=None,
            scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
            compilation_config=SimpleNamespace(cudagraph_capture_sizes=[]),
        )
        layer.conv1d = torch.nn.Module()
        layer.conv1d.weight = torch.nn.Parameter(torch.empty(6, 1, 4))
        layer.conv1d.quant_method = UnquantizedLinearMethod()

    with (
        patch.object(QwenGatedDeltaNetAttention, "__init__", fake_original_init),
        patch(
            "vllm_ascend.ops.gdn_checkpoint.get_ascend_config",
            return_value=SimpleNamespace(gdn_internal_prefill_checkpoints=checkpoint_enabled),
        ),
    ):
        layer = AscendGatedDeltaNetAttention()

    packed = layer.conv1d.get_parameter("ascend_conv1d_weight")
    assert isinstance(packed, torch.nn.Parameter)
    assert packed.shape == (4, 6)
    assert packed.dtype == torch.bfloat16
    assert not packed.requires_grad
    assert not getattr(layer, "_ascend_internal_checkpoint_enabled", False)


@pytest.mark.parametrize(
    "layer_name,axes,cache_dtype,direct",
    [
        ("model.layers.3", 3, torch.bfloat16, True),
        ("model.layers.3", 1, torch.bfloat16, True),
        ("draft.mtp.layers.0", 1, torch.bfloat16, False),
        ("model.layers.3", 3, torch.float32, False),
    ],
)
def test_qwen3_5_mrope_inputs(layer_name, axes, cache_dtype, direct):
    positions = torch.arange(24).view(3, 8)[:, :4]
    if axes == 1:
        positions = positions[0]
    cache = torch.randn(32, 64, dtype=cache_dtype)
    qkv = torch.empty(4, 8704, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen3_5_moe_text", rms_norm_eps=1e-6),
        rotary_emb=SimpleNamespace(
            cos_sin_cache=cache, rotary_dim=64, mrope_section=[11, 11, 10], mrope_interleaved=True, is_neox_style=True
        ),
        qkv_proj=MagicMock(return_value=(qkv, None)),
        q_norm=SimpleNamespace(weight=torch.randn(256, dtype=torch.bfloat16)),
        k_norm=SimpleNamespace(weight=torch.randn(256, dtype=torch.bfloat16)),
        num_heads=16,
        num_kv_heads=1,
        head_dim=256,
        q_size=4096,
        kv_size=256,
        attn_output_gate=True,
        attn=MagicMock(layer_name=layer_name, return_value=torch.zeros(4, 4096)),
        o_proj=lambda x: (x, None),
    )
    with patch.object(torch.ops.vllm, "triton_split_qkv_rmsnorm_mrope", create=True) as split:
        split.return_value = (None, None, None, torch.zeros(4, 4096))
        model.AscendQwen3NextAttention._project_qkv_gate(cast(model.AscendQwen3NextAttention, layer), qkv, positions)

    args = split.call_args.kwargs
    if direct:
        assert args["positions"] is positions
        assert args["cos_sin"] is cache
        assert args["q_weight"] is layer.q_norm.weight
        assert args["k_weight"] is layer.k_norm.weight
    else:
        assert args["positions"] is None
        torch.testing.assert_close(args["cos_sin"], cache[positions.expand(3, -1)].to(qkv))
        torch.testing.assert_close(args["q_weight"], 1 + layer.q_norm.weight)
        torch.testing.assert_close(args["k_weight"], 1 + layer.k_norm.weight)


def test_qwen3_5_text_attention_uses_standard_rope():
    attention = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen3_5_moe_text"),
        rotary_emb=SimpleNamespace(),
    )
    assert not model._uses_multimodal_rope(attention)


def test_qwen3_5_multimodal_attention_uses_mrope():
    attention = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen3_5_moe"),
        rotary_emb=SimpleNamespace(mrope_section=[11, 11, 10]),
    )
    assert model._uses_multimodal_rope(attention)


@pytest.mark.parametrize("cls", [mtp_model.AscendQwen3_5MTP, mtp_model.AscendQwen3_5MoeMTP])
@pytest.mark.parametrize("last_rank", [True, False])
def test_mtp_uses_local_inputs_and_selected_step(cls, last_rank):
    mtp = object.__new__(cls)
    torch.nn.Module.__init__(mtp)
    predictor = object.__new__(Qwen3_5MultiTokenPredictor)
    torch.nn.Module.__init__(predictor)
    mtp.model = predictor
    predictor.num_mtp_layers = 2
    predictor.embed_input_ids = MagicMock(return_value=torch.ones(2, 4))
    predictor.pre_fc_norm_embedding = MagicMock(side_effect=lambda x: x + 1)
    predictor.pre_fc_norm_hidden = MagicMock(side_effect=lambda x: x + 2)
    predictor.fc = MagicMock(side_effect=lambda x: x[:, :4] + x[:, 4:])
    layer = MagicMock(side_effect=lambda hidden_states, **kw: (hidden_states, hidden_states + 1))
    layer.use_attn_reduce_scatter_for_moe = False
    predictor.layers = [MagicMock(side_effect=AssertionError("wrong MTP step")), layer]
    predictor.norm = MagicMock(side_effect=lambda x, y: (x + y, None))

    with patch.object(mtp_model, "get_pp_group", return_value=SimpleNamespace(is_last_rank=last_rank)):
        output = mtp(
            input_ids=torch.tensor([1, 2]),
            positions=torch.tensor([0, 1]),
            hidden_states=torch.zeros(2, 4),
            intermediate_tensors=IntermediateTensors({"hidden_states": torch.full((2, 4), 99.0)}),
            spec_step_idx=3,
        )
    if last_rank:
        torch.testing.assert_close(output, torch.full((2, 4), 9.0))
    else:
        assert isinstance(output, IntermediateTensors)
        torch.testing.assert_close(output["hidden_states"], torch.full((2, 4), 4.0))
        torch.testing.assert_close(output["residual"], torch.full((2, 4), 5.0))
        predictor.norm.assert_not_called()
