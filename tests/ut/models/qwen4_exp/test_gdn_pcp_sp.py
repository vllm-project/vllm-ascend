# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import gdn
from vllm_ascend.attention.gdn_attn_builder import AscendGDNPCPMetadataBuilder
from vllm_ascend.models.qwen4_exp import model
from vllm_ascend.ops.head_parallel import HeadParallelRowLinear
from vllm_ascend.ops.recurrent_pcp import pcp_sp_gather_tokens, pcp_sp_reduce_scatter


def _metadata(rank, rows, restore, local_tokens, *, dummy=False):
    builder = object.__new__(AscendGDNPCPMetadataBuilder)
    builder.pcp_size = len(rows)
    builder.pcp_rank = rank
    capacity = local_tokens * len(rows)
    builder._pcp_restore_idx = torch.empty(capacity, dtype=torch.long)
    builder._pcp_restore_mask = torch.empty(capacity, dtype=torch.bool)
    builder._pcp_local_idx = torch.empty(local_tokens, dtype=torch.long)
    builder._pcp_local_mask = torch.empty(local_tokens, dtype=torch.bool)
    padded = [owner + [0] * (local_tokens - len(owner)) for owner in rows]
    context = SimpleNamespace(
        global_batch=SimpleNamespace(num_tokens=len(restore)),
        local_num_tokens=local_tokens,
        hidden_restore_idx=torch.tensor(restore),
        local_token_indices=None if dummy else torch.tensor(rows[rank], dtype=torch.long),
        padded_gather_idx=None if dummy else torch.tensor(padded).flatten(),
    )
    return builder._attach_pcp(SimpleNamespace(), context)


@pytest.mark.parametrize(
    ("rows", "restore", "local_tokens", "dummy"),
    [
        ([[0, 1, 6, 7], [2, 3, 4, 5]], [0, 1, 4, 5, 6, 7, 2, 3], 4, False),
        ([[0, 1, 4], [0, 2, 3]], [0, 1, 4, 5, 2], 3, False),
        ([[0, 2], [1]], [0, 3, 1], 3, False),
        ([[0], []], [0], 1, False),
        ([[0, 1], [0, 1]], [0, 1], 2, True),
        ([[0, 1], [2, 3]], [0, 1, 2, 3], 2, True),
    ],
)
def test_joint_collectives_preserve_token_ownership(rows, restore, local_tokens, dummy):
    # Two TP shards per PCP rank. Poison padding so a bad owner offset is visible.
    chunk = (local_tokens + 1) // 2
    gathered = torch.full((2, chunk * 2, 1), -100.0)
    for owner, indices in enumerate(rows):
        gathered[owner, : len(indices), 0] = torch.tensor(indices) + 1.0
    partials = []
    for rank in range(4):
        pcp, tp = divmod(rank, 2)
        metadata = _metadata(pcp, rows, restore, local_tokens, dummy=dummy)
        group = SimpleNamespace(world_size=4, rank_in_group=rank)
        group.all_gather = Mock(return_value=gathered.flatten(0, 1))
        local = gathered[pcp].chunk(2)[tp]
        sequence = pcp_sp_gather_tokens(local, group, 2, metadata)
        group.all_gather.assert_called_once_with(local, dim=0)
        assert sequence.flatten().tolist() == list(range(1, len(restore) + 1)) + [0] * (2 * local_tokens - len(restore))
        partials.append(sequence * (rank + 1))

    for rank in range(4):
        pcp, tp = divmod(rank, 2)
        metadata = _metadata(pcp, rows, restore, local_tokens, dummy=dummy)
        group = SimpleNamespace(world_size=4, rank_in_group=rank)
        group.reduce_scatter = Mock(side_effect=lambda x, dim, rank=rank: x.chunk(4, dim=dim)[rank].clone())
        # SUM and token reordering commute. Exercise the real permutation on the
        # sum of all head contributions and compare with the original local rows.
        result = pcp_sp_reduce_scatter(sum(partials), group, 2, metadata)
        group.reduce_scatter.assert_called_once()
        expected = gathered[pcp].chunk(2)[tp].clamp_min(0) * sum(range(1, 5))
        torch.testing.assert_close(result, expected)


def test_missing_or_invalid_permutation():
    metadata = _metadata(0, [[0], [1]], [0, 1], 1)
    group = SimpleNamespace(world_size=4)
    for invalid in (None, torch.tensor([0])):
        metadata.pcp_output_idx = invalid
        with pytest.raises(ValueError, match="permutation"):
            pcp_sp_reduce_scatter(torch.ones(2, 1), group, 2, metadata)


def test_profile_without_metadata():
    x = torch.ones(2, 3)
    group = SimpleNamespace(all_gather=Mock(return_value=x.repeat(4, 1)), reduce_scatter=Mock(return_value=x))
    full = pcp_sp_gather_tokens(x, group, 2, None)
    assert full.shape == (8, 3)
    assert pcp_sp_reduce_scatter(full, group, 2, None) is x
    group.reduce_scatter.assert_called_once_with(full, dim=0)


def test_gdn_forward_uses_one_gather_and_one_scatter(monkeypatch):
    metadata = _metadata(1, [[0, 3], [1, 2]], [0, 2, 3, 1], 2)
    ctx = SimpleNamespace(attn_metadata={"gdn": metadata})
    monkeypatch.setattr(gdn, "get_forward_context", lambda: ctx)
    rows = torch.tensor([[1.0], [4.0], [2.0], [3.0]])
    group = SimpleNamespace(
        world_size=4,
        rank_in_group=2,
        all_gather=Mock(return_value=rows),
        reduce_scatter=Mock(side_effect=lambda x, dim: x[2:3].clone()),
    )

    def core(qkv, b, a, out, prefix, *args):
        assert qkv.flatten().tolist() == [1, 2, 3, 4]
        out.copy_(qkv.view_as(out))

    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_attention_core", core, raising=False)
    proj = Mock(pcp_group=SimpleNamespace(world_size=2), side_effect=lambda x, return_partial: (x, None))
    layer = SimpleNamespace(
        prefix="gdn",
        pcp_sp_group=group,
        out_proj=proj,
        in_proj_qkv=lambda x: (x, None),
        in_proj_z=lambda x: (x, None),
        in_proj_ba=lambda x: (x, None),
        _split_ba_for_tp=lambda x: (x, x),
        norm=lambda x, z: x,
        num_v_heads=4,
        tp_size=4,
        head_v_dim=1,
    )
    local = rows[2:3]
    result = gdn.AscendGatedDeltaNetAttention.forward(layer, local)
    torch.testing.assert_close(result, local)
    group.all_gather.assert_called_once()
    assert proj.call_args.kwargs == {"return_partial": True}
    group.reduce_scatter.assert_called_once()
    torch.testing.assert_close(group.reduce_scatter.call_args.args[0], rows)


def test_partial_projection_defers_pcp_reduction():
    x = torch.ones(3, 2)
    pcp = SimpleNamespace(world_size=2, all_reduce=Mock(return_value=x * 2))
    proj = SimpleNamespace(
        input_is_parallel=True,
        tp_rank=0,
        skip_bias_add=False,
        bias=None,
        return_bias=True,
        quant_method=SimpleNamespace(apply=lambda layer, inputs, bias: inputs),
        pcp_group=pcp,
        reduce_results=False,
    )
    assert HeadParallelRowLinear.forward(proj, x, return_partial=True)[0] is x
    pcp.all_reduce.assert_not_called()
    torch.testing.assert_close(HeadParallelRowLinear.forward(proj, x)[0], x * 2)
    pcp.all_reduce.assert_called_once()


def test_decoder_keeps_hc_and_moe_local(monkeypatch):
    parallel = SimpleNamespace(
        tensor_parallel_size=2, data_parallel_size=1, enable_expert_parallel=True, use_ubatching=False
    )
    config = SimpleNamespace(
        parallel_config=parallel, model_config=SimpleNamespace(enforce_eager=True), lora_config=None
    )
    options = SimpleNamespace(enable_pcp_sp_fusion=False)
    group = SimpleNamespace(world_size=4, rank_in_group=2)
    monkeypatch.setattr(model, "get_ascend_config", lambda: options)
    monkeypatch.setattr(model, "get_ep_group", lambda: group)
    proj = SimpleNamespace(
        tp_group=SimpleNamespace(world_size=2, rank_in_group=0),
        pcp_group=SimpleNamespace(world_size=2, rank_in_group=1),
    )
    x = torch.ones(2, 3)
    layer = SimpleNamespace(
        use_hc_sequence_parallel=True,
        use_sequence_parallel=True,
        layer_type="linear_attention",
        ple=None,
        linear_attn=Mock(out_proj=proj, return_value=x),
        mlp=Mock(return_value=x),
        attn_hyper_connection=SimpleNamespace(mix=lambda hidden: (hidden, hidden, None)),
        mlp_hyper_connection=SimpleNamespace(combine_and_mix=lambda hidden, out, injection: (hidden, out, injection)),
    )
    model._configure_gdn_pcp_sp(layer, config)
    assert layer.use_hc_sequence_parallel
    options.enable_pcp_sp_fusion = True
    for obj, attr, bad in (
        (parallel, "data_parallel_size", 2),
        (config.model_config, "enforce_eager", False),
        (layer, "use_sequence_parallel", False),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(obj, attr, bad)
            model._configure_gdn_pcp_sp(layer, config)
            assert layer.use_hc_sequence_parallel
    with monkeypatch.context() as mp:
        mp.setattr(group, "rank_in_group", 1)
        with pytest.raises(ValueError, match="PCP-major"):
            model._configure_gdn_pcp_sp(layer, config)
    model._configure_gdn_pcp_sp(layer, config)
    assert layer.linear_attn.pcp_sp_group is group
    model.upstream_model.Qwen4ExpDecoderLayer.forward(
        layer, x, None, None, torch.arange(4), input_ids=None, query_start_loc=None, ngram_context=None
    )
    layer.linear_attn.assert_called_once_with(hidden_states=x)
    layer.mlp.assert_called_once_with(x, already_sequence_parallel=True)
