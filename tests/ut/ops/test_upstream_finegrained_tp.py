# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NPU adapter must not split weights or join collectives a second time."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import LoadConfig, ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers import logits_processor, vocab_parallel_embedding

from vllm_ascend.ascend_config import FinegrainedTPConfig, _resolve_upstream_tp, draft_config_context
from vllm_ascend.ops.vocab_parallel_embedding import (
    AscendLogitsProcessor,
    AscendParallelLMHead,
    AscendVocabParallelEmbedding,
    VocabParallelMode,
    requires_draft_vocab_dp_sync,
)
from vllm_ascend.utils import should_skip_allreduce_across_dp_group
from vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils import (
    LmheadTPDraftSamplingMixin,
    draft_vocab_graph_context,
    replicated_draft_sync,
)

pytestmark = pytest.mark.skipif(
    not hasattr(VllmConfig, "validate_fine_grained_tp"),
    reason="This vLLM revision has no per-layer TP groups.",
)


def _config(tp=2, pcp=2, sizes=None, **legacy):
    parallel = ParallelConfig(
        tensor_parallel_size=tp,
        prefill_context_parallel_size=pcp,
        data_parallel_size=4,
        tensor_parallel_group_sizes=sizes or {},
    )
    model = SimpleNamespace(
        is_moe=True, runner_type="generate", hf_text_config=SimpleNamespace(tie_word_embeddings=False)
    )
    vc = object.__new__(VllmConfig)
    vc.parallel_config = parallel
    vc.load_config = LoadConfig()
    vc.model_config = model
    vc.lora_config = vc.speculative_config = None
    config = SimpleNamespace(
        enable_pcp_embedding_lmhead_weight_sharding=True,
        finegrained_tp_config=FinegrainedTPConfig(**legacy),
    )
    return vc, config


def test_legacy_factors_compose_with_tp_and_pcp():
    vc, config = _config(embedding_tensor_parallel_size=2, lmhead_tensor_parallel_size=4)
    _resolve_upstream_tp(config, vc)
    vc.validate_fine_grained_tp()
    assert vc.parallel_config.tensor_parallel_group_sizes == {"embed_tokens": 8, "lm_head": 16}
    assert config.finegrained_tp_config.embedding_tensor_parallel_size == 1
    assert config.finegrained_tp_config.lmhead_tensor_parallel_size == 1
    assert not config.enable_pcp_embedding_lmhead_weight_sharding
    assert not should_skip_allreduce_across_dp_group(vc)
    assert not should_skip_allreduce_across_dp_group(vc, is_draft_model=True)


def test_implicit_pcp_and_explicit_options():
    vc, config = _config()
    _resolve_upstream_tp(config, vc)
    assert vc.parallel_config.tensor_parallel_group_sizes == {"embed_tokens": 4, "lm_head": 4}
    assert not vc.parallel_config.has_cross_dp_tp

    vc, config = _config(sizes={"lm_head": 8})
    _resolve_upstream_tp(config, vc)
    assert vc.parallel_config.tensor_parallel_group_sizes == {"lm_head": 8}
    vc, config = _config(sizes={"lm_head": 8}, lmhead_tensor_parallel_size=4)
    with pytest.raises(ValueError, match="conflicts"):
        _resolve_upstream_tp(config, vc)
    assert vc.parallel_config.tensor_parallel_group_sizes == {"lm_head": 8}


def test_implicit_pcp_cannot_fall_back_to_colliding_checkpoint_shards():
    vc, config = _config()
    vc.load_config = LoadConfig(load_format="sharded_state")
    with pytest.raises(ValueError, match="per-layer TP"):
        _resolve_upstream_tp(config, vc)
        vc.validate_fine_grained_tp()


def test_implicit_pcp_preserves_special_models_and_drafts():
    vc, config = _config()
    vc.lora_config = object()
    _resolve_upstream_tp(config, vc)
    assert vc.parallel_config.tensor_parallel_group_sizes == {}
    assert config.enable_pcp_embedding_lmhead_weight_sharding

    vc, config = _config(pcp=1, lmhead_tensor_parallel_size=4)
    with draft_config_context():
        _resolve_upstream_tp(config, vc)
    assert vc.parallel_config.tensor_parallel_group_sizes == {}
    assert config.finegrained_tp_config.lmhead_tensor_parallel_size == 1


def test_projection_groups_select_npu_kernels_without_graph_only_restrictions():
    vc, config = _config(
        tp=1,
        pcp=1,
        sizes={"o_proj": 4, "qkv_iproj": 2, "g_proj": 4},
        mlp_tensor_parallel_size=2,
        shared_expert_tensor_parallel_size=4,
    )
    _resolve_upstream_tp(config, vc)
    fine = config.finegrained_tp_config
    assert (fine.oproj_tensor_parallel_size, fine.qkv_iproj_tensor_parallel_size, fine.gproj_tensor_parallel_size) == (
        4,
        2,
        4,
    )
    assert not fine.requires_graph(vc)
    assert vc.parallel_config.tensor_parallel_group_sizes["mlp"] == 2
    assert vc.parallel_config.tensor_parallel_group_sizes["shared_expert"] == 4
    assert not should_skip_allreduce_across_dp_group(vc)


@pytest.mark.parametrize("sizes", [{"g_proj": 4}, {"qkv_iproj": 2, "g_proj": 4}, {}])
def test_glm_gate_requires_shardable_kda_layers(sizes):
    legacy = {} if sizes else {"gproj_tensor_parallel_size": 4}
    vc, config = _config(tp=1, pcp=1, sizes=sizes, **legacy)
    vc.model_config.hf_config = SimpleNamespace(model_type="glm5_next")
    text = vc.model_config.hf_text_config
    text.model_type = "glm5_next_text"
    text.linear_num_heads = 64
    text.layer_types = ["linear_attention", "full_attention"]
    _resolve_upstream_tp(config, vc)
    fine = config.finegrained_tp_config
    fine._validate_preconditions(vc)
    assert vc.parallel_config.tensor_parallel_group_sizes["g_proj"] == 4
    assert not fine.requires_graph(vc)
    text.linear_num_heads = 6
    with pytest.raises(ValueError, match="g_proj must divide the KDA head count"):
        fine._validate_preconditions(vc)
    text.layer_types = ["full_attention"]
    with pytest.raises(ValueError, match="requires a GLM KDA"):
        fine._validate_preconditions(vc)


@pytest.mark.parametrize("sizes", [{"g_proj": 2}, {"qkv_iproj": 2}, {"qkv_iproj": 4, "g_proj": 2, "o_proj": 2}])
def test_glm_kda_constructor_binds_only_requested_groups(monkeypatch, sizes):
    import sys

    from vllm.config import CUDAGraphMode
    from vllm.forward_context import DPMetadata, override_forward_context
    from vllm.model_executor import custom_op, parameter
    from vllm.model_executor.layers import linear
    from vllm.model_executor.layers.mamba.gdn import base

    from vllm_ascend import utils
    from vllm_ascend.models.glm5next import kda
    from vllm_ascend.ops import linear_op
    from vllm_ascend.ops.linear import AscendColumnParallelLinear, AscendRowParallelLinear, unquantized_gemm

    vc, config = _config(tp=1, pcp=1, sizes=sizes)
    _resolve_upstream_tp(config, vc)
    vc.kernel_config = SimpleNamespace(linear_backend="auto")
    vc.compilation_config = SimpleNamespace(static_forward_context={}, cudagraph_mode=CUDAGraphMode.NONE)
    vc.quant_config = None
    vc.model_config.dtype = torch.bfloat16
    text = SimpleNamespace(
        hidden_size=8,
        hidden_act="silu",
        rms_norm_eps=1e-5,
        linear_num_heads=64,
        linear_head_dim=128,
        linear_conv_kernel_dim=4,
        linear_lower_bound=-5.0,
    )
    groups = {name: MagicMock(world_size=size, rank_in_group=0) for name, size in sizes.items()}
    for group in groups.values():
        group.all_gather.side_effect = lambda x, dim, size=group.world_size: x.repeat(size, 1)
        group.all_to_all_single.side_effect = lambda x: x.clone()
        group.reduce_scatter.side_effect = lambda x, dim, size=group.world_size: x.chunk(size, dim)[0]
    local = SimpleNamespace(rank_in_group=0, world_size=1)
    for module in (linear, parameter, base):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setitem(custom_op.op_registry_oot, "ColumnParallelLinear", AscendColumnParallelLinear)
    monkeypatch.setitem(custom_op.op_registry_oot, "RowParallelLinear", AscendRowParallelLinear)
    monkeypatch.setattr(torch.ops.vllm, "unquantized_gemm", unquantized_gemm)
    monkeypatch.setattr(kda, "get_ascend_config", lambda: config)
    monkeypatch.setattr(kda, "get_pcp_group", lambda: local)
    monkeypatch.setattr(kda, "get_qkv_iproj_tp_group", lambda: groups["qkv_iproj"])
    monkeypatch.setattr(kda, "use_glm_recoverssm", lambda vc: False)
    monkeypatch.setattr(linear_op, "get_tp_group", lambda: local)
    monkeypatch.setattr(linear_op, "oproj_tp_enable", lambda: "o_proj" in groups)
    monkeypatch.setattr(linear_op, "get_otp_group", lambda: groups["o_proj"])
    monkeypatch.setattr(linear_op, "get_gproj_tp_group", lambda: groups["g_proj"])
    monkeypatch.setattr(linear_op.projection_tp, "get_dp_group", lambda: local)
    monkeypatch.setattr(utils, "register_ascend_fla_customop", lambda: None)
    monkeypatch.setitem(
        sys.modules,
        "vllm.third_party.flash_linear_attention.ops.kda",
        SimpleNamespace(FusedRMSNormGated=lambda *a, **kw: torch.nn.Identity()),
    )
    with set_current_vllm_config(vc):
        layer = kda.Glm5NextLinearAttention(text, vc, "model.layers.0.self_attn")
    assert layer.projection_tp is None
    assert layer.g_b_proj.tp_size == sizes.get("g_proj", 1)
    assert layer.f_b_proj.tp_size == 1
    assert layer.in_proj_qkvbfg_a.tp_size == sizes.get("qkv_iproj", 1)
    assert layer.o_proj.tp_size == sizes.get("o_proj", 1)
    ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE, dp_metadata=DPMetadata(torch.tensor([0, 2, 3, 1])))
    with override_forward_context(ctx):
        out = layer(torch.empty(0, 8), torch.empty(0))
    assert out.shape == (0, 8)
    for group in groups.values():
        group.all_to_all_single.assert_called_once()


@pytest.mark.parametrize(("qkv_size", "gate_size"), [(4, 2), (2, 4)])
@pytest.mark.parametrize("rows", [0, 2])
def test_glm_kda_packed_and_gate_restore_local_rows(monkeypatch, qkv_size, gate_size, rows):
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import DPMetadata, override_forward_context
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    from vllm_ascend.models.glm5next import kda
    from vllm_ascend.ops import linear_op
    from vllm_ascend.ops.linear import AscendColumnParallelLinear, unquantized_gemm

    vc, _ = _config(tp=1, pcp=1, sizes={"qkv_iproj": qkv_size, "g_proj": gate_size})
    vc.kernel_config = SimpleNamespace(linear_backend="auto")
    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(torch.ops.vllm, "unquantized_gemm", unquantized_gemm)
    qkv_group = MagicMock(world_size=qkv_size, rank_in_group=1)
    gate_group = MagicMock(world_size=gate_size, rank_in_group=1)
    monkeypatch.setattr(linear_op, "get_gproj_tp_group", lambda: gate_group)
    monkeypatch.setattr(linear_op.projection_tp, "get_dp_group", lambda: gate_group)
    for group in (qkv_group, gate_group):
        # Model every peer with identical input and sharded columns.
        group.all_gather.side_effect = lambda x, dim, size=group.world_size: x.repeat(size, 1)
        group.all_to_all_single.side_effect = lambda x: x.clone()
    prefix = "model.layers.0.self_attn"
    widths = [8, 8, 8, 4, 2, 2]
    with set_current_vllm_config(vc):
        packed = kda.PCPGlm5NextMergedColumnParallelLinear(
            4, widths, (4, 5), tp_size=qkv_size, tp_group=qkv_group, bias=False, prefix=prefix + ".in_proj_qkvbfg_a"
        )
        gate = AscendColumnParallelLinear(2, 8, bias=False, prefix=prefix + ".g_b_proj")
    assert packed.dp_layout.group is qkv_group and gate.parallel_group is gate_group
    assert packed.requires_unquantized_input and gate.requires_unquantized_input
    assert gate.tp_rank == 1 and gate.tp_size == gate_size
    weights = [torch.arange(w * 4, dtype=torch.float32).view(w, 4) + i * 10 for i, w in enumerate(widths)]
    expected = []
    for i, weight in enumerate(weights):
        packed.weight.weight_loader(packed.weight, weight, i)
        expected.append(weight.chunk(qkv_size)[1] if i < 4 else weight)
    torch.testing.assert_close(packed.weight, torch.cat(expected))
    gate_weight = torch.arange(16, dtype=torch.float32).view(8, 2)
    gate.weight.weight_loader(gate.weight, gate_weight)
    torch.testing.assert_close(gate.weight, gate_weight.chunk(gate_size)[1])
    x = torch.arange(rows * 4, dtype=torch.float32).view(rows, 4)
    ctx = SimpleNamespace(
        cudagraph_runtime_mode=CUDAGraphMode.NONE, dp_metadata=DPMetadata(torch.tensor([3, rows, 7, 1]))
    )
    with override_forward_context(ctx):
        projected, _ = packed(x)
        gate_out, _ = gate(projected[:, -2:])
    torch.testing.assert_close(projected[:, -4:], x @ torch.cat(weights[-2:]).T)
    torch.testing.assert_close(gate_out, (projected[:, -2:] @ gate.weight.T).repeat(1, gate_size))
    for group, width in ((qkv_group, 28), (gate_group, 8)):
        capacity = 3 if group.world_size == 2 else 7
        group.all_gather.assert_called_once()
        group.all_to_all_single.assert_called_once()
        assert group.all_gather.call_args.args[0].shape[0] == capacity
        assert group.all_to_all_single.call_args.args[0].numel() == capacity * width


@pytest.mark.parametrize("rows", [0, 2])
def test_kimi_dsa_gate_without_fused_post_uses_upstream(monkeypatch, rows):
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import DPMetadata, override_forward_context

    from vllm_ascend.models.kimi_k3 import kimi_k3

    group = MagicMock(world_size=2, rank_in_group=0)
    group.all_gather.side_effect = lambda x, dim: x.repeat(2, 1)
    group.all_to_all_single.side_effect = lambda x: x.clone()
    monkeypatch.setattr(kimi_k3.projection_tp, "get_dp_group", lambda: group)
    monkeypatch.setattr(kimi_k3, "get_ascend_config", lambda: _config()[1])
    layer = torch.nn.Module()
    layer.prefix = "model.layers.1.self_attn.g_proj"
    layer.output_size = 4
    layer.bias = None
    layer.quant_method = SimpleNamespace(apply=lambda layer, data, bias: data[:, :2].contiguous())
    begin = kimi_k3._make_dsa_gate_projection(layer, group, 2, 2)
    ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE, dp_metadata=DPMetadata(torch.tensor([rows, 3])))
    x = torch.arange(rows * 4, dtype=torch.float32).view(rows, 4)
    with override_forward_context(ctx):
        finish = begin(x)()
        torch.testing.assert_close(finish().flatten(1), x[:, :2].repeat(1, 2))
    assert not hasattr(finish, "raw")
    group.all_gather.assert_called_once()
    group.all_to_all_single.assert_called_once()


def test_qwen3_projection_checks_report_nonexistent_layers():
    vc, config = _config(tp=1, pcp=1, sizes={"mlp": 4})
    text = vc.model_config.hf_text_config
    text.model_type = "qwen3_moe"
    text.decoder_sparse_step = 1
    _resolve_upstream_tp(config, vc)
    fine = config.finegrained_tp_config
    with pytest.raises(ValueError, match="dense decoder MLP"):
        fine._validate_preconditions(vc)
    text.mlp_only_layers = [0]
    fine._validate_preconditions(vc)
    fine.shared_expert_tensor_parallel_size = 2
    with pytest.raises(ValueError, match="model with shared experts"):
        fine._validate_preconditions(vc)


@pytest.mark.parametrize("rows", [0, 2])
@pytest.mark.parametrize("tied", [False, True])
def test_real_upstream_layers_on_an_ascend_shard(monkeypatch, rows, tied):
    vc = MagicMock()
    vc.model_config.head_dtype = None
    vc.model_config.get_vocab_size.return_value = 32
    vc.model_config.hf_text_config.vocab_size = 32
    vc.model_config.hf_text_config.tie_word_embeddings = tied
    vc.speculative_config = None
    vc.quant_config = None
    vc.parallel_config = _config(sizes={"lm_head": 8, "embed_tokens": 8})[0].parallel_config
    vc.num_speculative_tokens = 2
    vc.scheduler_config.max_num_batched_tokens = 1024
    vc.scheduler_config.max_num_seqs = 128
    vc.compilation_config.max_cudagraph_capture_size = 256
    vc.compilation_config.cudagraph_capture_sizes = [4, 256]
    vocab = MagicMock(world_size=8, rank_in_group=0)
    tokens = MagicMock(world_size=4, rank_in_group=0)
    dp = MagicMock(world_size=2, rank_in_group=0)
    tp = MagicMock(world_size=2, rank_in_group=0)
    module = vocab_parallel_embedding
    # The Ascend platform registers this op for PrivateUse1. Exercise the
    # same implementation with CPU tensors and simulated peer responses.
    monkeypatch.setattr(torch.ops.vllm, "embed_across_ranks", module._embed_across_ranks)
    monkeypatch.setattr(module, "peek_tp_group_for_parallel_group", lambda name: vocab)
    monkeypatch.setattr(module, "get_tp_group", lambda name=None: vocab if name else tp)
    monkeypatch.setattr(module, "get_pcp_tp_group", lambda: MagicMock(world_size=4))
    monkeypatch.setattr(module, "get_token_group", lambda name: tokens)
    monkeypatch.setattr(module, "get_dp_subgroup", lambda name: dp)
    # This rank owns tokens 0..3. The other seven vocabulary shards are zero.
    tokens.all_gather.side_effect = lambda ids, dim: ids.repeat(4)
    vocab.all_reduce.side_effect = lambda partial: partial
    dp.all_gather.side_effect = lambda data, dim: data.repeat(2, 1)
    vocab.all_gather.side_effect = lambda data, dim: torch.cat([data] + [torch.zeros_like(data)] * 7, dim=dim)
    with set_current_vllm_config(vc):
        embedding = AscendVocabParallelEmbedding(32, 3, padding_size=8, prefix="model.embed_tokens")
        head: Any = embedding if tied else AscendParallelLMHead(32, 3, padding_size=8, prefix="lm_head")
        processor = AscendLogitsProcessor(32)
    assert requires_draft_vocab_dp_sync(embedding, head)
    assert embedding.parallel_mode is head.parallel_mode is VocabParallelMode.FINE_GRAINED
    assert embedding.weight.shape == head.weight.shape == (4, 3)
    weight = torch.zeros(32, 3)
    weight[:4] = torch.arange(12).reshape(4, 3)
    embedding.weight_loader(embedding.weight, weight)
    head.weight_loader(head.weight, weight)
    ids = torch.arange(rows)
    hidden = torch.ones(rows, 3)
    with module.embedding_step_capacity_context(5), logits_processor.lmhead_step_capacity_context(3):
        torch.testing.assert_close(embedding(ids), weight[ids])
        torch.testing.assert_close(processor(head, hidden), hidden @ weight.T)
    assert tokens.all_gather.call_args.args[0].shape == (5,)
    assert dp.all_gather.call_args.args[0].shape == (3, 3)
    vocab.all_reduce.assert_called_once()
    vocab.all_gather.assert_called_once()
    tp.all_reduce.assert_not_called()
    tokens.reduce_scatter.assert_not_called()


def test_replicated_draft_sync_and_nested_step_context():
    from vllm.model_executor.layers import vocab_parallel_exchange
    from vllm.v1.worker.gpu.dp_utils import DPSyncState

    sync = DPSyncState(
        num_tokens_across_dp=torch.tensor([3, 6]),
        uniform_token_count=3,
        eager=False,
        num_reqs=2,
        max_query_len=3,
        vocab_num_reqs=5,
        vocab_logits_across_dp=torch.tensor([7, 13]),
    )
    draft = replicated_draft_sync(sync, object())
    assert draft is sync and draft.draft_num_reqs == 5 and sync.num_reqs == 2
    assert draft.vocab_logits_across_dp.tolist() == [7, 13]
    mixin: Any = LmheadTPDraftSamplingMixin()
    mixin.vllm_config, _ = _config(sizes={"lm_head": 8, "embed_tokens": 8})
    mixin.num_query_per_req = 3
    with mixin._lmhead_pad_size_context(sync), mixin._lmhead_pad_size_context(capture_num_reqs=1):
        assert logits_processor._step_lmhead_capacity.get() == 5
        with mixin._lmhead_pad_size_context(pad_size=8):
            assert logits_processor._step_lmhead_capacity.get() == 8
            assert vocab_parallel_embedding._step_embedding_capacity.get() == 24
        assert logits_processor._step_lmhead_capacity.get() == 5
    assert logits_processor._step_lmhead_capacity.get() is None
    with draft_vocab_graph_context(), mixin._lmhead_pad_size_context(capture_num_reqs=8):
        assert vocab_parallel_exchange._vocab_graph.get()
        assert logits_processor.get_lmhead_step_capacity() == 8
    assert not vocab_parallel_exchange._vocab_graph.get()


def test_local_encoder_and_private_draft_never_join_decoder_collectives(monkeypatch):
    from vllm_ascend.ops import linear_op

    monkeypatch.setattr(linear_op, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=1))
    monkeypatch.setattr(linear_op, "oproj_tp_enable", lambda: True)
    monkeypatch.setattr(linear_op, "mlp_tp_enable", lambda: True)
    monkeypatch.setattr(linear_op, "get_otp_group", lambda: SimpleNamespace(rank_in_group=2, world_size=4))
    prefix = "model.layers.0.self_attn.o_proj"
    assert linear_op.get_parallel_op(False, prefix, None, "row")[1:] == (2, 4)
    gdn = "model.layers.0.linear_attn.out_proj"
    assert linear_op.get_parallel_op(False, gdn, None, "row")[1:] == (2, 4)
    assert linear_op.get_parallel_op(False, "visual." + prefix, None, "row") == (None, 0, 1)
    assert linear_op.get_parallel_op(False, "vision_tower.mlp.gate_up_proj", None, "column") == (None, 0, 1)
    vc, _ = _config(tp=1, pcp=1)
    with set_current_vllm_config(vc), draft_config_context():
        assert linear_op.get_parallel_op(False, prefix, None, "row") == (None, 0, 1)


@pytest.mark.parametrize("rows,capacity,graph", [(0, 5, False), (2, 5, False), (8, 8, True)])
def test_projection_exchanges_use_dp_subgroup_or_selected_bucket(monkeypatch, rows, capacity, graph):
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import DPMetadata, override_forward_context

    from vllm_ascend.ops import linear_op
    from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts

    # DP ranks 0 and 1 form the active subgroup. The other subgroup's
    # 31-token step must not grow any communication on this one.
    group = MagicMock(world_size=2, rank_in_group=0)
    monkeypatch.setattr(linear_op.projection_tp, "get_dp_group", lambda: group)
    monkeypatch.setattr(linear_op, "get_otp_group", lambda: group)
    monkeypatch.setattr(linear_op, "get_mlp_tp_group", lambda: group)
    group.all_gather.side_effect = lambda data, dim: data.repeat(2, 1)
    group.reduce_scatter.side_effect = lambda data, dim: data.view(2, capacity, -1).sum(0)
    ctx = SimpleNamespace(
        cudagraph_runtime_mode=CUDAGraphMode.FULL if graph else CUDAGraphMode.NONE,
        dp_metadata=DPMetadata(torch.tensor([rows, 5, 31, 8])),
    )
    x = torch.arange(rows * 4, dtype=torch.float32).reshape(rows, 4)
    shared = AscendSharedExperts.__new__(AscendSharedExperts)
    shared.finegrained_tp_group = group
    layer = torch.nn.Module()
    layer.__dict__.update(
        prefix="mlp",
        input_is_parallel=True,
        input_size_per_partition=2,
        output_size=2,
        bias=None,
        skip_bias_add=False,
        return_bias=False,
        gather_output=False,
        reduce_results=True,
        quant_method=SimpleNamespace(apply=lambda layer, data, bias: data),
    )
    up = linear_op.MLPColumnParallelOp(layer)
    down = linear_op.MLPRowParallelOp(layer)
    out = linear_op.OProjRowParallelOp(layer)
    for op in (up, down, out):
        op.update_attrs()

    def exchange(send):
        assert send.shape == (2 * capacity, 2)
        return send.clone()

    group.all_to_all_single.side_effect = exchange
    with override_forward_context(ctx):
        torch.testing.assert_close(down.apply(up.apply(x)), 2 * x)
        full = shared._gather_sp_input(x)
        torch.testing.assert_close(shared._pad_and_reduce_scatter(full), 2 * x)
        torch.testing.assert_close(out.apply(x), x[:, :2] + x[:, 2:])
    group.all_to_all_single.assert_called_once()
    assert [call.args[0].shape[0] for call in group.all_gather.call_args_list] == [capacity] * 2
    assert [call.args[0].shape[0] for call in group.reduce_scatter.call_args_list] == [capacity * 2] * 3


def test_dsv4_dynamic_communication_preserves_capture_storage(monkeypatch):
    from vllm_ascend.attention import dsa_v1 as dsa

    impl = dsa.AscendDSAImpl.__new__(dsa.AscendDSAImpl)
    impl.n_local_groups = 2
    impl.wo_b = lambda x: x
    monkeypatch.setattr(impl, "_wo_a_bmm", lambda x: x)
    group = SimpleNamespace(world_size=2, device_group=object())
    monkeypatch.setattr(dsa, "oproj_tp_enable", lambda: True)
    monkeypatch.setattr(dsa, "get_otp_group", lambda: group)
    monkeypatch.setattr(dsa, "get_potential_max_tokens", lambda: 8)
    monkeypatch.setattr(dsa, "is_forward_context_available", lambda: True)
    counts = MagicMock()
    monkeypatch.setattr(dsa.projection_tp, "projection_token_counts", counts)
    exchanges, scatters = [], []

    def exchange(recv, send, *, group):
        exchanges.append((send.numel(), send.data_ptr()))
        recv.copy_(send)

    def scatter(out, partial, *, group):
        scatters.append((out.shape[0], out.data_ptr()))
        out.copy_(partial.reshape(2, -1, 2).sum(0))

    monkeypatch.setattr(dsa.dist, "all_to_all_single", exchange)
    monkeypatch.setattr(dsa.dist, "reduce_scatter_tensor", scatter)
    for rows, capacity in [(4, None), (1, 3), (0, 2), (9, 10), (2, None)]:
        counts.return_value = None if capacity is None else (rows, capacity)
        x = torch.arange(rows * 4, dtype=torch.float32).reshape(rows, 2, 2)
        output = torch.empty(rows, 2)
        impl._forward_o_proj(x, output)
        torch.testing.assert_close(output, x.sum(dim=1))
        assert exchanges[-1][0] == 4 * (capacity or rows)
        assert scatters[-1][0] == (capacity or rows)
        if rows <= 8:
            assert exchanges[-1][1] == exchanges[0][1]
            assert scatters[-1][1] == scatters[0][1]
    assert len(exchanges) == len(scatters) == 5
