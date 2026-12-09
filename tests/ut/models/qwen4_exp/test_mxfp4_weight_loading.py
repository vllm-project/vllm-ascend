# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_ascend.models.qwen4_exp import qsa
from vllm_ascend.models.qwen4_exp.model import AscendQwen4ExpForCausalLM, AscendQwen4ExpModel
from vllm_ascend.models.qwen4_exp.mtp import (
    AscendQwen4ExpMTP,
    AscendQwen4ExpMultiTokenPredictor,
    _remap_modelslim_mtp_layer_ids,
)
from vllm_ascend.quantization.configs import modelslim_config
from vllm_ascend.quantization.methods.kv_cache import mxfp_c8


def _bare_module(cls):
    module = cls.__new__(cls)
    nn.Module.__init__(module)
    return module


def test_mxfp4_qsa_scale_mapping_leaves_other_modelslim_models_unchanged(monkeypatch):
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="mxfp4"),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="kimi_k3")),
    )
    monkeypatch.setattr(modelslim_config, "get_current_vllm_config_or_none", lambda: config)
    quant = modelslim_config.AscendModelSlimConfig({"fa_quant_type": "FAKQuant"})
    mapper = quant.get_cache_scale_mapper()
    assert mapper.map_name("layers.3.self_attn.fa_v.scale") == "layers.3.self_attn.mla_attn.mla_attn.fa_v.scale"
    assert quant.enable_fa_quant


@pytest.mark.parametrize("skipped", [["3"], ["48"], ["3", "48"]])
def test_modelslim_mxfp4_static_scale_through_target_and_draft_loaders(monkeypatch, skipped):
    cache_config = SimpleNamespace(cache_dtype="mxfp4", kv_cache_dtype_skip_layers=skipped)
    config = SimpleNamespace(
        cache_config=cache_config,
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_text_config=SimpleNamespace(model_type="qwen4_exp_text")),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        attention_config=SimpleNamespace(hisparse_config=None),
    )

    def construct_projections(owner, **_kwargs):
        nn.Module.__init__(owner)
        owner.kv_cache_dtype = "auto"
        owner.head_dim, owner.num_kv_heads = 256, 1
        owner.impl = SimpleNamespace()
        owner.indexer = SimpleNamespace(raw_key_cache=SimpleNamespace(), compressed_key_cache=SimpleNamespace())
        owner.indexer.configure_cache_format = lambda fmt: qsa.AscendQSAIndexer.configure_cache_format(
            owner.indexer, fmt
        )

    monkeypatch.setattr(qsa, "validate_qsa_format_hardware_support", lambda *args: None)
    monkeypatch.setattr(qsa, "share_topk_buffer", lambda owner: None)
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "__init__", construct_projections)
    monkeypatch.setattr(modelslim_config, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(mxfp_c8, "get_tensor_model_parallel_rank", lambda: 5)
    monkeypatch.setattr(mxfp_c8, "get_tensor_model_parallel_world_size", lambda: 8)
    target_prefix = "model.language_model.layers.3.self_attn"
    mtp_prefix = "mtp.layers.0.self_attn"
    quant = modelslim_config.AscendModelSlimConfig(
        {
            "fa_quant_type": "FAKQuant",
            f"{target_prefix}.quant_type": "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL",
            f"{mtp_prefix}.quant_type": "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL",
        }
    )
    draft_quant = modelslim_config.AscendModelSlimConfig(quant.quant_description.copy())
    _remap_modelslim_mtp_layer_ids(draft_quant, 48, 1)
    # The export contains columns for both global KV heads. Rank 5/8 gets head 1.
    values = (
        torch.cat([torch.full((256, 1), byte, dtype=torch.uint8) for byte in pair]) for pair in ((121, 125), (122, 126))
    )
    checkpoint = [
        (f"{prefix}.fa_v.{suffix}", scale if suffix == "scale" else torch.zeros_like(scale))
        for prefix, scale in zip((target_prefix, mtp_prefix), values, strict=True)
        for suffix in ("scale", "offset")
    ]
    for outer, inner, local_id, runtime_id, expected in (
        (AscendQwen4ExpForCausalLM, AscendQwen4ExpModel, 3, 3, 125),
        (AscendQwen4ExpMTP, AscendQwen4ExpMultiTokenPredictor, 0, 48, 126),
    ):
        model = _bare_module(outer)
        model.vllm_config = config
        model.quant_config = quant
        model.model = _bare_module(inner)
        model.model._qsa_layer_ids = frozenset([local_id])
        model.model.fused_shared_expert_layers = set()
        model.model.hyper_connection_mixer = None
        model.model.config = SimpleNamespace(num_experts=0)
        model.model.layers = nn.ModuleList(nn.Module() for _ in range(local_id + 1))
        draft = outer is AscendQwen4ExpMTP
        owner = qsa.AscendQwen4ExpQSAAttention(
            vllm_config=config,
            config=SimpleNamespace(head_dim=256),
            layer_id=runtime_id,
            quant_config=draft_quant if draft else quant,
            prefix=f"{'mtp' if draft else 'model'}.layers.{runtime_id}.self_attn",
        )
        model.model.layers[local_id].self_attn = owner
        loaded = model.load_weights(iter(checkpoint))
        if str(runtime_id) in skipped:
            assert not loaded
        else:
            assert loaded == {f"model.layers.{local_id}.self_attn.attn.v_cache_scale"}
            assert torch.all(owner.attn.v_cache_scale == expected)
