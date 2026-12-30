# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.ascend_config import AscendFusionConfig
from vllm_ascend.ops import linear_op, mmrs
from vllm_ascend.patch.worker import patch_qwen3_5 as qwen


@pytest.fixture
def case(monkeypatch):
    config_stub = SimpleNamespace(ascend_fusion_config=AscendFusionConfig())
    monkeypatch.setattr(qwen, "get_ascend_config", lambda: config_stub)
    monkeypatch.setenv("HCCL_OP_EXPANSION_MODE", "CCU_SCHED")
    monkeypatch.delenv("HCCL_ALGO", raising=False)
    group = Mock(world_size=8, rank_in_group=0)
    group.device_group._get_backend.return_value.get_hccl_comm_name.return_value = "tp"
    monkeypatch.setattr(linear_op, "get_tp_group", lambda: group)
    profile = Mock()
    profile.supports.return_value = True
    monkeypatch.setattr(qwen, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(mmrs, "get_current_hardware_profile", lambda: profile)
    parallel = SimpleNamespace(tensor_parallel_size=8, prefill_context_parallel_size=1, decode_context_parallel_size=1)
    config = SimpleNamespace(
        parallel_config=parallel,
        model_config=SimpleNamespace(enforce_eager=True),
        kv_transfer_config=None,
        lora_config=None,
    )
    monkeypatch.setattr(mmrs, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(mmrs, "is_forward_context_available", lambda: True)
    context = SimpleNamespace(attn_metadata={})
    monkeypatch.setattr(mmrs, "get_forward_context", lambda: context)
    monkeypatch.setattr(mmrs.torch_npu, "npu_mm_reduce_scatter_base", Mock(), raising=False)
    monkeypatch.setattr(mmrs.torch_npu, "get_npu_format", lambda _: mmrs.ACL_FORMAT_FRACTAL_ND, raising=False)
    proj = Mock(spec=qwen.AscendRowParallelLinear)
    proj.prefix = "projection"
    proj.input_size_per_partition, proj.output_size = 1024, 4096
    proj.bias = proj.custom_op = proj.out_dtype = None
    proj.reduce_results = proj.disable_tp = proj.skip_bias_add = False
    proj.input_is_parallel = proj.return_bias = True
    proj.weight = torch.empty(4096, 1024, device="meta", dtype=torch.bfloat16)
    proj.quant_method = UnquantizedLinearMethod()
    proj.quant_method.apply = Mock(side_effect=lambda owner, x, bias: x @ owner.weight.t())
    layer = SimpleNamespace(
        layer_scale=False,
        use_attn_reduce_scatter_for_moe=True,
        layer_type="linear_attention",
        linear_attn=SimpleNamespace(out_proj=proj, prefix="gdn"),
        self_attn=SimpleNamespace(o_proj=proj, attn=SimpleNamespace(layer_name="attn")),
    )
    return SimpleNamespace(layer=layer, proj=proj, config=config, context=context)


@pytest.mark.parametrize(("kind", "key"), [("linear_attention", "gdn"), ("full_attention", "attn")])
@pytest.mark.parametrize("mode", ["prefill", "tail", "upper", "above", "decode", "spec", "profile", "sole"])
def test_projection_owns_exactly_one_reduction(case, kind, key, mode, monkeypatch):
    layer = case.layer
    layer.layer_type = kind
    monkeypatch.setattr(qwen, "_QWEN3_5_LAYER_ORIGINAL_INIT", lambda *args, **kwargs: None)
    monkeypatch.setattr(qwen, "enable_dense_sp", lambda _: False)
    qwen._qwen3_5_decoder_layer_init_with_dense_sp(layer, case.config, kind)
    assert layer._attention_owns_reduce_scatter
    assert case.proj.custom_op.attention_layer_name == key
    if mode == "sole":
        monkeypatch.setenv("HCCL_ALGO", "allgather:sole{level0=mesh};reducescatter:sole{level0=mesh}")
    rows = {"tail": 7168, "upper": 20480, "above": 20481}.get(mode, 7169)
    if mode != "profile":
        case.context.attn_metadata[key] = SimpleNamespace(
            num_prefills=int(mode != "decode"), num_decodes=int(mode == "decode"), num_spec_decodes=int(mode == "spec")
        )
    shard = torch.empty((rows + 7) // 8, 4096, device="meta", dtype=torch.bfloat16)
    fused = Mock(return_value=shard)
    fallback = Mock(return_value=shard)
    external = Mock()
    monkeypatch.setattr(mmrs.DeviceOperator, "npu_mm_reduce_scatter_base", fused)
    monkeypatch.setattr(mmrs, "sp_reduce_scatter", fallback)
    monkeypatch.setattr(qwen, "sp_reduce_scatter", external)
    monkeypatch.setattr(qwen, "sp_all_gather", lambda x: x.repeat(8, 1))
    monkeypatch.setattr(qwen, "_sequence_parallel_dense_mlp_forward", lambda _, x: x)
    layer.input_layernorm = lambda x: x
    layer.post_attention_layernorm = lambda x, r: (x, r)
    layer.mlp = None

    def attention(hidden_states, **kwargs):
        return case.proj.custom_op.apply(hidden_states[:, :1024])[0]

    # Exercise the output projection independently of the packed GDN input layout.
    layer.linear_attn = layer.self_attn = Mock(
        side_effect=attention, vllm_config=case.config, gqa_interleaved_layout=True
    )
    result, _ = qwen.AscendQwen3_5DecoderLayer.forward(layer, shard, None, torch.arange(rows))
    assert result is shard
    external.assert_not_called()
    expect_fused = mode in ("prefill", "upper")
    assert fused.call_count == int(expect_fused)
    assert fallback.call_count == int(not expect_fused)


@pytest.mark.parametrize("reason", ["disabled", "scale", "custom", "lora", "pcp", "weight", "mode", "graph"])
def test_ineligible_layers_keep_external_reduction(case, reason, monkeypatch):
    if reason == "disabled":
        case.layer.use_attn_reduce_scatter_for_moe = False
    elif reason == "scale":
        case.layer.layer_scale = True
    elif reason == "custom":
        case.proj.custom_op = object()
    elif reason == "lora":
        case.config.lora_config = object()
    elif reason == "pcp":
        case.config.parallel_config.prefill_context_parallel_size = 2
    elif reason == "weight":
        case.proj.weight = case.proj.weight.float()
    elif reason == "mode":
        monkeypatch.delenv("HCCL_OP_EXPANSION_MODE")
    elif reason == "graph":
        case.config.model_config.enforce_eager = False
    original = case.proj.custom_op
    assert not qwen._install_attention_mmrs(case.layer, case.config)
    assert case.proj.custom_op is original
