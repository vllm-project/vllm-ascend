# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapter keys must resolve to the modules DeepSeek-V4.1 actually builds."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.lora.lora_model import LoRAModel
from vllm.lora.utils import parse_fine_tuned_lora_name, process_packed_modules_mapping
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models import supports_lora

import vllm_ascend.lora.deepseek_v41 as d41
import vllm_ascend.lora.utils as au
from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl
from vllm_ascend.models.deepseek_v41.engram.layer import AscendEngram
from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM


def test_deepseek_v41_lora_mapping_and_engram_guard() -> None:
    assert supports_lora(AscendDeepseekV41ForCausalLM)
    assert getattr(AscendDeepseekV41ForCausalLM, "hf_to_vllm_mapper", None) is None
    m = AscendDeepseekV41ForCausalLM.__new__(AscendDeepseekV41ForCausalLM)
    m.language_model = SimpleNamespace(lora_skip_prefixes=["mtp."])
    d41.configure_deepseek_v41_lora_model(m)
    m2 = d41.build_deepseek_v41_lora_weights_mapper()
    assert m.hf_to_vllm_mapper.orig_to_new_substr is not m2.orig_to_new_substr
    assert m.lora_skip_prefixes == ["mtp.", "vision.", "aligner."]
    mapper = m.hf_to_vllm_mapper.get_rename_mapper()
    pfx, out = "base_model.model.model.layers", "language_model.model.layers"
    cases = [
        (f"{pfx}.3.attn.{p}.lora_{s}.weight", f"{out}.3.self_attn.{p}", s == "A")
        for p, s in (("wq_a", "A"), ("wkv", "B"), ("wo_a", "B"), ("indexer.wq_b", "A"), ("indexer.weights_proj", "B"))
    ] + [
        ("base_model.model.lm_head.lora_A.weight", "language_model.lm_head", True),
        (f"{pfx}.5.ffn.gate.lora_A.weight", f"{out}.5.mlp.gate", True),
    ]
    for w, d, s in (("w1", "gate_proj", "A"), ("w2", "down_proj", "B"), ("w3", "up_proj", "A")):
        cases += [
            (f"{pfx}.0.ffn.{w}.lora_{s}.weight", f"{out}.0.mlp.{d}", s == "A"),
            (f"{pfx}.5.ffn.experts.{w}.lora_{s}.weight", f"{out}.5.mlp.experts.{w}", s == "A"),
            (f"{pfx}.5.ffn.experts.12.{w}.lora_{s}.weight", f"{out}.5.mlp.experts.12.{d}", s == "A"),
            (f"{pfx}.5.ffn.shared_experts.{w}.lora_{s}.weight", f"{out}.5.mlp.shared_experts.{d}", s == "A"),
        ]
    for raw_key, exp_mod, exp_a in cases:
        assert parse_fine_tuned_lora_name(raw_key, mapper) == (exp_mod, exp_a)

    engram, self_attn, mlp, layer, backbone, lang = (
        AscendEngram.__new__(AscendEngram),
        *(nn.Module() for _ in range(5)),
    )
    nn.Module.__init__(engram)
    for owner in (engram, self_attn):
        owner.wkv = ReplicatedLinear.__new__(ReplicatedLinear)
        nn.Module.__init__(owner.wkv)
    self_attn.v41_impl = object.__new__(AscendDSAV41Impl)
    layer.engram, layer.self_attn, layer.mlp = engram, self_attn, mlp
    backbone.layers, lang.model = nn.ModuleList([layer]), backbone
    vl = AscendDeepseekV41ForCausalLM.__new__(AscendDeepseekV41ForCausalLM)
    nn.Module.__init__(vl)
    vl.language_model = lang
    au.prepare_model_for_lora(vl)
    assert au._get_unsupported_lora_module_reason(engram.wkv, None) == d41.ENGRAM_WKV_LORA_UNSUPPORTED_REASON
    assert au._get_unsupported_lora_module_reason(self_attn.wkv, None) is None
    cfg = SimpleNamespace(max_loras=1, fully_sharded_loras=False, enable_mixed_moe_lora_format=True)
    rep = lambda lyr: au.AscendReplicatedLinearWithLoRA.can_replace_layer(
        source_layer=lyr, lora_config=cfg, packed_modules_list=[], model_config=None
    )
    assert not rep(engram.wkv) and rep(self_attn.wkv)
    attn_key = "language_model.model.layers.0.self_attn.wkv"
    exp_key = "language_model.model.layers.0.mlp.experts"
    exp_mod = au.FusedMoEWithLoRA.__new__(au.FusedMoEWithLoRA)
    am = SimpleNamespace(
        model=vl,
        modules={attn_key: nn.Module(), exp_key: exp_mod},
        packed_modules={},
        lora_config=cfg,
        unsupported_lora_modules=set(),
        supported_lora_modules=["wkv"],
    )
    wm = SimpleNamespace(_adapter_manager=am, _load_adapter=lambda req: SimpleNamespace(loras=req))
    pp_grp = SimpleNamespace(world_size=2, cpu_group=None)
    with pytest.MonkeyPatch.context() as mp:

        def _fake_ag(dst, src, group=None):
            dst[0] = src
            dst[1] = ["weights_proj"] if isinstance(src, list) else set()

        mp.setattr(torch.distributed, "all_gather_object", _fake_ag)
        au.finalize_mla_lora(vl, pp_group=pp_grp, lora_manager=wm)
    assert "weights_proj" in am.supported_lora_modules
    valid_req = {attn_key: torch.zeros(1), exp_key: torch.zeros(1), f"{exp_key}.base_layer": torch.zeros(1)}
    assert wm._load_adapter(valid_req).loras is valid_req
    with pytest.raises(ValueError, match=r"Incomplete 3D MoE LoRA adapter.*missing its paired"):
        wm._load_adapter({attn_key: torch.zeros(1), f"{exp_key}.base_layer": torch.zeros(1)})
    for bad_key, pat in (
        ("language_model.model.layers.0.engram.wkv", r"Engram wkv.*layers\.0\.engram\.wkv"),
        ("language_model.model.layers.9.engram.wkv", r"does not match any supported wrapped module"),
        ("language_model.model.layers.0.self_attn.indexer.wq_b", r"does not match any supported wrapped module"),
    ):
        with pytest.raises(NotImplementedError, match=pat):
            wm._load_adapter({attn_key: torch.zeros(1), bad_key: torch.zeros(1)})

    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    def _p(dp: int = 1, tp: int = 8, sp: bool = False) -> SimpleNamespace:
        return SimpleNamespace(data_parallel_size=dp, tensor_parallel_size=tp, use_sequence_parallel_moe=sp)

    for bad_vcfg, bad_acfg, pat in (
        (
            SimpleNamespace(
                lora_config=cfg,
                attention_config=SimpleNamespace(backend=AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41),
                parallel_config=_p(),
            ),
            SimpleNamespace(enable_shared_expert_dp=False),
            "FlashMLA attention backend on Atlas A5",
        ),
        (
            SimpleNamespace(lora_config=cfg, attention_config=SimpleNamespace(backend=None), parallel_config=_p()),
            SimpleNamespace(enable_shared_expert_dp=True),
            "enable_shared_expert_dp",
        ),
        (
            SimpleNamespace(lora_config=cfg, attention_config=SimpleNamespace(backend=None), parallel_config=_p(dp=2)),
            SimpleNamespace(enable_shared_expert_dp=False),
            "data_parallel_size=1",
        ),
        (
            SimpleNamespace(
                lora_config=cfg, attention_config=SimpleNamespace(backend=None), parallel_config=_p(sp=True)
            ),
            SimpleNamespace(enable_shared_expert_dp=False),
            "sequence parallelism",
        ),
        (
            SimpleNamespace(
                lora_config=SimpleNamespace(max_loras=1, fully_sharded_loras=True),
                attention_config=SimpleNamespace(backend=None),
                parallel_config=_p(),
            ),
            SimpleNamespace(enable_shared_expert_dp=False),
            "fully-sharded-loras",
        ),
    ):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("vllm.config.get_current_vllm_config_or_none", lambda vc=bad_vcfg: vc)
            mp.setattr("vllm_ascend.ascend_config.get_ascend_config", lambda ac=bad_acfg: ac)
            with pytest.raises(NotImplementedError, match=pat):
                d41.configure_deepseek_v41_lora_model(vl)

    from vllm_ascend.lora.fused_moe import get_moe_lora_unsupported_reason
    from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts

    sp_cfg = SimpleNamespace(use_ep=True, dp_size=1, is_sequence_parallel=True)
    sp_moe = SimpleNamespace(use_ep=True, moe_parallel_config=sp_cfg)
    assert "sequence parallelism" in (get_moe_lora_unsupported_reason(sp_moe) or "")
    se = AscendSharedExperts.__new__(AscendSharedExperts)
    se.layer = SimpleNamespace(gate_up_proj=au.BaseLayerWithLoRA.__new__(au.BaseLayerWithLoRA))
    se.weights_replicated = True
    for is_sp in (False, True):
        se.moe_config = SimpleNamespace(tp_group=SimpleNamespace(world_size=2), is_sequence_parallel=is_sp)
        with pytest.raises(NotImplementedError, match="enable_shared_expert_dp"):
            se.parallel_mode()


@pytest.mark.parametrize("shared_moe", [True, False])
def test_deepseek_v41_lora_loader_validation_shared_and_per_expert_moe(shared_moe: bool) -> None:
    class _Stub(nn.Module):
        is_3d_moe_weight = False
        packed_modules_mapping = AscendDeepseekV41ForCausalLM.packed_modules_mapping

        def __init__(self) -> None:
            super().__init__()
            self.experts = MoERunner.__new__(MoERunner)
            nn.Module.__init__(self.experts)

        get_expert_mapping = lambda s: [
            (f"experts.w{k}_weight", f"experts.0.{p}.", 0, f"w{i}")
            for k, p, i in (("13", "gate_proj", "1"), ("2", "down_proj", "2"), ("13", "up_proj", "3"))
        ]

    packed = process_packed_modules_mapping(_Stub(), enable_moe_shared_loras=shared_moe)
    base = {"wq_a", "wq_b", "wkv", "wo_a", "wo_b", "weights_proj", "down_proj", "lm_head"}
    expected = base | {s for subs in packed.values() for s in subs}
    mapper = d41.build_deepseek_v41_lora_weights_mapper().get_rename_mapper()
    peft, p = SimpleNamespace(modules_to_save=None), "base_model.model.model.layers.1"
    ks = ("attn.wq_a.lora_A", "attn.wkv.lora_B", "ffn.shared_experts.w1.lora_A")
    common = [f"{p}.{k}.weight" for k in (*ks, "ffn.shared_experts.w2.lora_B", "ffn.shared_experts.w3.lora_A")]
    shared = [f"{p}.ffn.experts.{w}.lora_{s}.weight" for w, s in (("w1", "A"), ("w2", "B"), ("w3", "A"))]
    per_exp = [f"{p}.ffn.experts.0.{w}.lora_{s}.weight" for w, s in (("w1", "A"), ("w2", "B"), ("w3", "A"))]
    valid, invalid = (common + shared, per_exp) if shared_moe else (common + per_exp, shared)
    kw = {"skip_prefixes": ["vision.", "aligner."], "unsupported_lora_modules": None}
    LoRAModel._validate_lora_modules(valid, expected, peft, mapper, **kw)
    with pytest.raises(ValueError, match="expected target modules"):
        LoRAModel._validate_lora_modules(invalid, expected, peft, mapper, **kw)
