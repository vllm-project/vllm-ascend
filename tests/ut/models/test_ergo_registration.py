# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm import ModelRegistry

from vllm_ascend.models import register_model
from vllm_ascend.utils import vllm_version_is


def test_ergo_registration_and_decoder(monkeypatch):
    pytest.importorskip("vllm.models.ergo")
    from vllm.models.ergo.nvidia import model as upstream
    from vllm.models.ergo.nvidia.attention import ErgoAttention
    from vllm.models.ergo.nvidia.moe import ErgoMLP, ErgoMoE
    from vllm.models.ergo.nvidia.ops import allreduce_norm
    from vllm.models.ergo.nvidia.ops.norm import residual_norm

    # A native instance may already exist when the Ascend adapter is imported.
    native_moe = ErgoMoE.__new__(ErgoMoE)
    monkeypatch.setattr(ModelRegistry, "models", ModelRegistry.models.copy())
    register_model()
    model_cls, arch = ModelRegistry.resolve_model_cls("ErgoForCausalLM", SimpleNamespace(model_impl="vllm"))
    assert arch == "ErgoForCausalLM"
    assert model_cls.__module__ == "vllm_ascend.models.ergo"

    from vllm_ascend.models import ergo

    assert upstream.ErgoAttention is ErgoAttention
    assert upstream.ErgoMoE is ErgoMoE
    assert isinstance(native_moe, upstream.ErgoMoE)
    assert upstream.residual_norm is residual_norm
    assert allreduce_norm.residual_norm is residual_norm

    # Construct the registered model with tiny stand-ins for the projections.
    def make_norm(hidden_size, eps, dtype):
        norm = torch.nn.RMSNorm(hidden_size, eps=eps, dtype=dtype)
        norm.variance_epsilon = eps
        return norm

    def init_attention(self, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.attn = SimpleNamespace(kv_cache_update_bypass=True)
        self.fuse_kv_insert = True

    def init_moe(self, vllm_config, config, prefix):
        assert vllm_config.model_config.dynamic_mx_quant_scale_alg == ergo.DynamicMXQuantScaleAlg.CEIL
        torch.nn.Module.__init__(self)
        self.eps = config.rms_norm_eps
        self.experts = torch.nn.Module()
        self.experts.routed_experts = torch.nn.Module()
        self.shared_expert_output_norm = SimpleNamespace(scale=torch.ones(config.hidden_size))
        self.n_logical_experts = self.n_physical_experts = self.n_local_physical_experts = config.num_experts
        self.n_redundant_experts = 0
        self.partial_outputs = False

    if not vllm_version_is("0.36.0"):
        monkeypatch.setattr(upstream, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    monkeypatch.setattr(ergo, "RMSNorm", make_norm)
    for name in ("VocabParallelEmbedding", "ParallelLMHead", "LogitsProcessor"):
        monkeypatch.setattr(ergo, name, lambda *args, **kwargs: torch.nn.Identity())
    monkeypatch.setattr(ErgoAttention, "__init__", init_attention)
    monkeypatch.setattr(ergo.AscendErgoAttention, "forward", lambda self, positions, x, sequence_parallel: x)
    monkeypatch.setattr(ErgoMoE, "__init__", init_moe)
    monkeypatch.setattr(ErgoMoE, "forward", lambda self, x: (x, x))
    monkeypatch.setattr(ErgoMLP, "__init__", lambda self, *args, **kwargs: torch.nn.Module.__init__(self))
    monkeypatch.setattr(ErgoMLP, "forward", lambda self, x, sequence_parallel: x)

    config = SimpleNamespace(
        hidden_size=4,
        vocab_size=8,
        num_hidden_layers=2,
        num_experts=2,
        rms_norm_eps=1e-5,
        is_moe_layer=lambda layer_id: layer_id == 1,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=config, dtype=torch.bfloat16),
        quant_config=ergo.AscendModelOptMxFp8Config(
            is_checkpoint_mxfp8_serialized=True, kv_cache_quant_algo=None, exclude_modules=[]
        ),
        parallel_config=SimpleNamespace(
            world_size_across_dp=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        kernel_config=SimpleNamespace(moe_backend="auto"),
        cache_config=None,
        additional_config={},
    )
    model = model_cls(vllm_config=vllm_config)
    assert isinstance(model.model, ergo.AscendErgoModel)
    dense, moe = model.model.layers
    assert all(isinstance(layer, ergo.AscendErgoDecoderLayer) for layer in (dense, moe))
    assert all(isinstance(layer.attention, ergo.AscendErgoAttention) for layer in (dense, moe))
    assert isinstance(dense.feed_forward, ErgoMLP)
    assert isinstance(moe.feed_forward, ergo.AscendErgoMoE)
    assert model.moe_layers == [moe.feed_forward.experts]
    for layer in (dense, moe):
        for residual in (layer.post_attention_residual, layer.post_ffn_residual):
            residual.branch_coefficient.fill_(1)
            residual.residual_coefficient.fill_(1)

    reduce = Mock(side_effect=lambda x: x)
    monkeypatch.setattr(ergo, "tensor_model_parallel_all_reduce", reduce)
    positions = torch.arange(2)
    inputs = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    output = model(None, positions, inputs_embeds=inputs)
    assert output.shape == inputs.shape
    assert reduce.call_count == 3

    moe.feed_forward.partial_outputs = True
    reduce.reset_mock()
    partial_output = model(None, positions, inputs_embeds=inputs)
    assert reduce.call_count == 4
    assert reduce.call_args.args[0].shape == (4, 4)
    torch.testing.assert_close(partial_output, output)

    vllm_config.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(NotImplementedError, match="pipeline parallelism"):
        model_cls(vllm_config=vllm_config)


def test_ergo_attention_forward(monkeypatch):
    pytest.importorskip("vllm.models.ergo")
    from vllm_ascend.models.ergo import AscendErgoAttention, ErgoAttention

    def init_attention(self):
        torch.nn.Module.__init__(self)
        self.attn = Mock(return_value=torch.ones(1, 2))
        self.attn.kv_cache_update_bypass = True
        self.fuse_kv_insert = True

    monkeypatch.setattr(ErgoAttention, "__init__", init_attention)
    attention = AscendErgoAttention()
    assert not attention.fuse_kv_insert
    assert not attention.attn.kv_cache_update_bypass

    attention.head_dim = attention.q_size = attention.kv_size = 2
    attention.wqkv = Mock(return_value=(torch.arange(6, dtype=torch.bfloat16).reshape(1, 6), None))
    attention.wqkv.num_heads = attention.wqkv.num_kv_heads = 1
    attention.q_norm = attention.k_norm = torch.nn.Identity()
    attention.rotary_emb = None
    expected = torch.ones(1, 2)
    attention.wo = Mock(return_value=(expected, None))

    positions, x = torch.tensor([0]), torch.ones(1, 2, dtype=torch.bfloat16)
    assert attention(positions, x, False) is expected
    attention.attn.assert_called_once()
    with pytest.raises(NotImplementedError, match="sequence-parallel"):
        attention(positions, x, True)


def test_ergo_allreduce_residual_norm(monkeypatch):
    pytest.importorskip("vllm.models.ergo")
    from vllm_ascend.models import ergo

    monkeypatch.setattr(ergo, "tensor_model_parallel_all_reduce", lambda x: 2 * x)
    branch = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    residual = torch.ones(2, 4, dtype=torch.float32)
    weight = torch.ones(4)
    args = (branch, residual, weight, weight, weight, weight, 1e-5)
    shared = torch.ones_like(branch)
    expected = ergo._residual_norm(2 * branch, *args[1:], shared=2 * shared, shared_scale=weight)
    torch.testing.assert_close(
        ergo._residual_norm(*args, shared=shared, shared_scale=weight, reduce_results=True), expected
    )
