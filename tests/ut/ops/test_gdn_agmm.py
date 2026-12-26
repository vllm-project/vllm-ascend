# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.ascend_config import AscendFusionConfig
from vllm_ascend.attention import gdn
from vllm_ascend.ops import gdn_agmm
from vllm_ascend.patch.worker import patch_qwen3_5


@pytest.fixture
def case(monkeypatch):
    config_stub = SimpleNamespace(ascend_fusion_config=AscendFusionConfig())
    monkeypatch.setattr(patch_qwen3_5, "get_ascend_config", lambda: config_stub)
    monkeypatch.setenv("HCCL_OP_EXPANSION_MODE", "CCU_SCHED")
    monkeypatch.delenv("HCCL_ALGO", raising=False)
    profile = Mock()
    profile.supports.return_value = True
    monkeypatch.setattr(gdn_agmm, "get_current_hardware_profile", lambda: profile)
    group = Mock(world_size=8, rank_in_group=2)
    group.device_group._get_backend.return_value.get_hccl_comm_name.return_value = "tp"
    monkeypatch.setattr(gdn_agmm, "get_tp_group", lambda: group)
    meta = SimpleNamespace(num_prefills=1, num_decodes=0, num_spec_decodes=0)
    context = SimpleNamespace(attn_metadata={"gdn": meta})
    monkeypatch.setattr(gdn_agmm, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(gdn_agmm, "get_forward_context", lambda: context)
    parallel = SimpleNamespace(tensor_parallel_size=8, prefill_context_parallel_size=1, decode_context_parallel_size=1)
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True), lora_config=None, parallel_config=parallel
    )
    proj = torch.nn.Linear(4096, 2560, bias=False, device="meta", dtype=torch.bfloat16)
    proj.quant_method = UnquantizedLinearMethod()
    proj.gather_output = False
    layer = torch.nn.Module()
    layer.vllm_config = config
    layer.prefix = "gdn"
    layer.gqa_interleaved_layout = False
    layer.in_proj_qkvz = proj
    layer.out_proj = None
    shard = torch.empty(2048, 4096, device="meta", dtype=torch.bfloat16)
    op = Mock(return_value=(object(), object()))
    monkeypatch.setattr(gdn_agmm.torch_npu, "npu_all_gather_base_mm", op, raising=False)
    return SimpleNamespace(layer=layer, shard=shard, op=op, meta=meta, context=context, profile=profile, group=group)


@pytest.mark.parametrize("has_gather_output", [True, False])
def test_gathered_input_and_projection_order(case, has_gather_output):
    if not has_gather_output:
        del case.layer.in_proj_qkvz.gather_output
    projected, gathered = case.op.return_value
    assert gdn_agmm.try_gdn_agmm(case.layer, case.shard, 16384) == (gathered, projected)
    args, kwargs = case.op.call_args
    assert args[0] is case.shard
    assert args[1].shape == (4096, 2560)
    assert args[1]._base is case.layer.in_proj_qkvz.weight
    assert args[2:] == ("tp", 8)
    assert kwargs == {"gather_output": True, "comm_mode": "ccu"}


def test_communicator_is_refreshed_after_recovery(case):
    backend = case.group.device_group._get_backend.return_value
    backend.get_hccl_comm_name.side_effect = ["tp", "rebuilt"]
    for name in ("tp", "rebuilt"):
        gdn_agmm.try_gdn_agmm(case.layer, case.shard, 16384)
        assert case.op.call_args.args[2] == name


def test_plain_linear_falls_back(case):
    case.layer.in_proj_qkvz = torch.nn.Linear(4096, 2560, bias=False, device="meta", dtype=torch.bfloat16)
    assert gdn_agmm.try_gdn_agmm(case.layer, case.shard, 16384) is None
    case.op.assert_not_called()


def test_gather_output_falls_back(case):
    case.layer.in_proj_qkvz.gather_output = True
    assert gdn_agmm.try_gdn_agmm(case.layer, case.shard, 16384) is None
    case.op.assert_not_called()


@pytest.mark.parametrize("tokens", [9217, 12288, 20479, 20480])
def test_trim_sp_padding(case, tokens):
    rows = (tokens + 7) // 8
    shard = case.shard.new_empty(rows, 4096)
    case.op.return_value = shard.new_empty(rows * 8, 2560), shard.new_empty(rows * 8, 4096)
    gathered, projected = gdn_agmm.try_gdn_agmm(case.layer, shard, tokens)
    assert gathered.shape == (tokens, 4096)
    assert projected.shape == (tokens, 2560)


@pytest.mark.parametrize("tokens", [0, 1, 16376, 16385])
def test_invalid_shard_size(case, tokens):
    assert gdn_agmm.try_gdn_agmm(case.layer, case.shard, tokens) is None
    case.op.assert_not_called()


@pytest.mark.parametrize("reason", ["pcp", "hardware", "mode", "graph", "lora", "tp"])
def test_static_eligibility(case, reason, monkeypatch):
    config = case.layer.vllm_config
    assert gdn_agmm.supports_gdn_agmm(case.layer, config)
    if reason == "pcp":
        config.parallel_config.prefill_context_parallel_size = 2
    elif reason == "hardware":
        case.profile.supports.return_value = False
    elif reason == "mode":
        monkeypatch.delenv("HCCL_OP_EXPANSION_MODE")
    elif reason == "graph":
        config.model_config.enforce_eager = False
    elif reason == "lora":
        config.lora_config = object()
    elif reason == "tp":
        config.parallel_config.tensor_parallel_size = 4
    assert not gdn_agmm.supports_gdn_agmm(case.layer, config)


@pytest.mark.parametrize(
    "reason", ["profile", "mixed", "spec", "quant", "layout", "hook", "override", "projection_override"]
)
def test_fallback_precedes_collective(case, reason, monkeypatch):
    if reason == "profile":
        case.context.attn_metadata = None
    elif reason == "mixed":
        case.meta.num_decodes = 1
    elif reason == "spec":
        case.meta.num_spec_decodes = 1
    elif reason == "quant":
        case.layer.in_proj_qkvz.quant_method = object()
    elif reason == "layout":
        monkeypatch.setattr(gdn_agmm, "is_internal_npu_format", lambda _: True)
    elif reason == "hook":
        case.layer.register_forward_pre_hook(Mock())
    elif reason == "override":
        case.layer.forward = Mock()
    elif reason == "projection_override":
        case.layer.in_proj_qkvz.forward = Mock()
    assert gdn_agmm.try_gdn_agmm(case.layer, case.shard, 16384) is None
    case.op.assert_not_called()


def test_standalone_collective_override_skips_mc2(case, monkeypatch):
    monkeypatch.setenv("HCCL_ALGO", "allgather:sole{level0=mesh};reducescatter:sole{level0=mesh}")
    assert gdn_agmm.try_gdn_agmm(case.layer, case.shard, 16384) is None
    case.op.assert_not_called()
    monkeypatch.delenv("HCCL_ALGO")
    assert gdn_agmm.try_gdn_agmm(case.layer, case.shard, 16384) is not None


def test_decoder_reuses_gathered_input(case, monkeypatch):
    class Attention(torch.nn.Module):
        forward = gdn.AscendGatedDeltaNetAttention.forward_with_projection

    attn = Attention()
    hook = Mock(return_value=None)
    attn.register_forward_hook(hook)
    attn.prefix = "gdn"
    attn.gqa_interleaved_layout = False
    attn.use_packed_gdn = True
    attn.tp_size, attn.num_v_heads, attn.head_v_dim = 8, 8, 2
    attn.in_proj_qkvz = case.layer.in_proj_qkvz
    attn.in_proj_ba = Mock(return_value=(object(), None))
    partial = torch.empty(16384, 4096, device="meta", dtype=torch.bfloat16)
    attn.out_proj = Mock(pcp_group=None, return_value=(partial, None))
    layer = Mock(
        spec=patch_qwen3_5.AscendQwen3_5DecoderLayer,
        use_attn_reduce_scatter_for_moe=True,
        layer_type="linear_attention",
        layer_scale=False,
        input_layernorm=lambda x: x,
        post_attention_layernorm=lambda x, r: (x, r),
        linear_attn=attn,
        mlp=None,
    )
    gather, core = Mock(), Mock()
    monkeypatch.setattr(patch_qwen3_5, "_QWEN3_5_LAYER_ORIGINAL_INIT", lambda *args, **kwargs: None)
    monkeypatch.setattr(patch_qwen3_5, "enable_dense_sp", lambda _: False)
    monkeypatch.setattr(patch_qwen3_5, "sp_all_gather", gather)
    reduce_scatter = Mock(return_value=case.shard)
    monkeypatch.setattr(patch_qwen3_5, "sp_reduce_scatter", reduce_scatter)
    monkeypatch.setattr(patch_qwen3_5, "_sequence_parallel_dense_mlp_forward", lambda _, x: x)
    monkeypatch.setattr(gdn, "get_forward_context", lambda: case.context)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_with_output", core, raising=False)
    projected = torch.empty(16384, 2560, device="meta", dtype=torch.bfloat16)
    gathered = torch.empty(16384, 4096, device="meta", dtype=torch.bfloat16)
    case.op.return_value = projected, gathered
    patch_qwen3_5._qwen3_5_decoder_layer_init_with_dense_sp(layer, case.layer.vllm_config, "linear_attention")
    assert layer._agmm_tokens == range(9216, 20481)
    patch_qwen3_5.AscendQwen3_5DecoderLayer.forward(layer, case.shard, None, torch.arange(16384))
    hook.assert_called_once()
    gather.assert_not_called()
    attn.out_proj.assert_called_once()
    reduce_scatter.assert_called_once_with(partial)
    attn.in_proj_ba.assert_called_once_with(gathered)
    assert core.call_args.args[0] is projected
