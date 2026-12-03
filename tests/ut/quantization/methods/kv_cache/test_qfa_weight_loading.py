# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Model,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeForConditionalGeneration,
)

from vllm_ascend.quantization.configs import modelslim_config
from vllm_ascend.quantization.methods.kv_cache import kv_c8


def _module_shell(cls):
    # Exercise the model's real nested loaders with tiny CPU leaf tensors.
    module = cls.__new__(cls)
    nn.Module.__init__(module)
    return module


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize(
    ("model_type", "total_kv_heads", "num_experts"),
    [
        pytest.param("qwen3_5_moe", 2, 512, id="qwen3.5-397b"),
        pytest.param("qwen3_5_moe", 2, 256, id="qwen3.6-35b"),
        pytest.param("qwen3_5", 4, 0, id="qwen3.8-27b"),
    ],
)
def test_qwen_loads_calibrated_qfa_v_scales(monkeypatch, model_type, total_kv_heads, num_experts, tp_size):
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
        cache_config=SimpleNamespace(cache_dtype="int8_qfa"),
    )
    monkeypatch.setattr(modelslim_config, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(modelslim_config, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(kv_c8, "get_tensor_model_parallel_world_size", lambda: tp_size)
    hf_layer = "model.language_model.layers.3"
    hf_attn = hf_layer + ".self_attn"
    runtime_attn = "language_model.model.layers.3.self_attn.attn"
    quant = modelslim_config.AscendModelSlimConfig(
        {
            "kv_cache_type": "C8",
            "fa_quant_type": "FAKQuant",
            hf_attn + ".k_proj.kv_cache_scale": "C8",
            hf_attn + ".fa_k.scale": "FAKQuant",
            hf_attn + ".fa_v.scale": "FAKQuant",
        }
    )
    root = _module_shell(Qwen3_5MoeForConditionalGeneration if num_experts else Qwen3_5ForConditionalGeneration)
    root.language_model = _module_shell(Qwen3_5MoeForCausalLM if num_experts else Qwen3_5ForCausalLM)
    root.language_model.quant_config = quant
    backbone = _module_shell(Qwen3_5Model)
    root.language_model.model = backbone
    backbone.quant_config = quant
    backbone.config = SimpleNamespace(model_type=model_type + "_text", num_experts=num_experts)
    backbone.fused_shared_expert_layers = set()
    linear_block, full_block = nn.Module(), nn.Module()
    backbone.layers = nn.ModuleDict({"0": linear_block, "3": full_block})
    linear_block.linear_attn = _module_shell(QwenGatedDeltaNetAttention)
    linear_block.linear_attn.conv1d = nn.Linear(1, 1, bias=False)
    assert quant.get_quant_method(linear_block.linear_attn, "language_model.model.layers.0.linear_attn") is None
    full_block.self_attn = nn.Module()
    attn = _module_shell(Attention)
    full_block.self_attn.attn = attn
    attn.num_kv_heads = max(1, total_kv_heads // tp_size)
    method = quant.get_quant_method(attn, runtime_attn)
    assert isinstance(method.quant_method, kv_c8.AscendQFAKVCacheAttentionMethod)
    method.create_weights(attn)
    full_block.mlp = nn.Module()
    if num_experts:
        full_block.mlp.experts = nn.ModuleList([nn.Module()])
        full_block.mlp.shared_expert = nn.Module()
        mlps = {"mlp.experts.0": full_block.mlp.experts[0], "mlp.shared_expert": full_block.mlp.shared_expert}
    else:
        mlps = {"mlp": full_block.mlp}
    full_scales = torch.arange(1, total_kv_heads + 1, dtype=torch.float32).view(-1, 1) / 8
    weights = [(hf_attn + ".fa_v.scale", full_scales)]
    # The two MoE checkpoints carry the same FA channel independently of
    # routed/shared expert weights; the dense checkpoint has its own MLP.
    for name, mlp in mlps.items():
        mlp.down_proj = nn.Linear(1, 1, bias=False)
        weights.append((hf_layer + "." + name + ".down_proj.weight", torch.full((1, 1), 5.0)))
    weights.append(("model.language_model.layers.0.linear_attn.conv1d.weight", torch.full((1, 1), 7.0)))
    for suffix in (
        ".fa_q.scale",
        ".fa_k.scale",
        ".fa_q.offset",
        ".fa_k.offset",
        ".fa_v.offset",
        ".k_proj.kv_cache_scale",
        ".k_proj.kv_cache_offset",
        ".v_proj.kv_cache_scale",
        ".v_proj.kv_cache_offset",
    ):
        weights.append((hf_attn + suffix, torch.tensor([-1.0])))

    expected_heads = (
        torch.arange(total_kv_heads).repeat_interleave(max(1, tp_size // total_kv_heads)).reshape(tp_size, -1)
    )
    for rank, head_ids in enumerate(expected_heads):
        monkeypatch.setattr(kv_c8, "get_tensor_model_parallel_rank", lambda rank=rank: rank)
        loaded = root.load_weights(iter(weights))
        method.process_weights_after_loading(attn)
        assert runtime_attn + ".v_cache_scale" in loaded and attn.v_cache_scale.qfa_scale_loaded
        assert attn.v_cache_scale.dtype == torch.float32
        torch.testing.assert_close(attn.v_cache_scale, full_scales[head_ids, 0], rtol=0, atol=0)
    assert linear_block.linear_attn.conv1d.weight.item() == 7
    for mlp in mlps.values():
        assert mlp.down_proj.weight.item() == 5
