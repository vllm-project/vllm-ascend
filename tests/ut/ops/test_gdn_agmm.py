# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.ops import gdn_agmm
from vllm_ascend.patch.worker import patch_qwen3_5


@pytest.fixture
def case(monkeypatch):
    monkeypatch.setenv("HCCL_OP_EXPANSION_MODE", "CCU_SCHED")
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
    layer = SimpleNamespace(
        vllm_config=config, prefix="gdn", gqa_interleaved_layout=False, in_proj_qkvz=proj, out_proj=None
    )
    shard = torch.empty(2048, 4096, device="meta", dtype=torch.bfloat16)
    op = Mock(return_value=(object(), object()))
    monkeypatch.setattr(gdn_agmm.torch_npu, "npu_all_gather_base_mm", op, raising=False)
    return SimpleNamespace(layer=layer, shard=shard, op=op, meta=meta, context=context, profile=profile)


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


def test_plain_linear_falls_back(case):
    case.layer.in_proj_qkvz = torch.nn.Linear(4096, 2560, bias=False, device="meta", dtype=torch.bfloat16)
    assert gdn_agmm.try_gdn_agmm(case.layer, case.shard, 16384) is None
    case.op.assert_not_called()


def test_gather_output_falls_back(case):
    case.layer.in_proj_qkvz.gather_output = True
    assert gdn_agmm.try_gdn_agmm(case.layer, case.shard, 16384) is None
    case.op.assert_not_called()


@pytest.mark.parametrize("tokens", [0, 1, 16383, 16385])
def test_unvalidated_or_padded_rows(case, tokens):
    assert gdn_agmm.try_gdn_agmm(case.layer, case.shard, tokens) is None
    case.op.assert_not_called()


@pytest.mark.parametrize("reason", ["profile", "mixed", "spec", "pcp", "quant", "layout", "hardware", "mode", "graph"])
def test_fallback_precedes_collective(case, reason, monkeypatch):
    if reason == "profile":
        case.context.attn_metadata = None
    elif reason == "mixed":
        case.meta.num_decodes = 1
    elif reason == "spec":
        case.meta.num_spec_decodes = 1
    elif reason == "pcp":
        case.layer.vllm_config.parallel_config.prefill_context_parallel_size = 2
    elif reason == "quant":
        case.layer.in_proj_qkvz.quant_method = object()
    elif reason == "layout":
        monkeypatch.setattr(gdn_agmm, "is_internal_npu_format", lambda _: True)
    elif reason == "hardware":
        case.profile.supports.return_value = False
    elif reason == "mode":
        monkeypatch.delenv("HCCL_OP_EXPANSION_MODE")
    elif reason == "graph":
        case.layer.vllm_config.model_config.enforce_eager = False
    assert gdn_agmm.try_gdn_agmm(case.layer, case.shard, 16384) is None
    case.op.assert_not_called()


def test_decoder_reuses_gathered_input(monkeypatch):
    gathered, projected = object(), object()
    monkeypatch.setattr(patch_qwen3_5, "try_gdn_agmm", lambda *_: (gathered, projected))
    gather = Mock()
    monkeypatch.setattr(patch_qwen3_5, "sp_all_gather", gather)
    monkeypatch.setattr(patch_qwen3_5, "sp_reduce_scatter", lambda x: x)
    monkeypatch.setattr(patch_qwen3_5, "_sequence_parallel_dense_mlp_forward", lambda _, x: x)
    layer = Mock(
        spec=patch_qwen3_5.AscendQwen3_5DecoderLayer,
        use_attn_reduce_scatter_for_moe=True,
        layer_type="linear_attention",
        layer_scale=False,
        input_layernorm=lambda x: x,
        post_attention_layernorm=lambda x, r: (x, r),
        linear_attn=Mock(),
        mlp=None,
    )
    patch_qwen3_5.AscendQwen3_5DecoderLayer.forward(layer, torch.zeros(2, 2), None, torch.arange(4))
    gather.assert_not_called()
    layer.linear_attn.assert_called_once_with(hidden_states=gathered, projected_qkvz=projected)
