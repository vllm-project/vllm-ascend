# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.modelopt import ModelOptMixedPrecisionConfig
from vllm.model_executor.parameter import BlockQuantScaleParameter

from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNAttentionMetadataBuilder,
    AscendGDNHostMetadataBuilder,
    AscendGDNPCPMetadataBuilder,
)
from vllm_ascend.models.kimi_k3 import kimi_k3
from vllm_ascend.ops import head_parallel, recurrent_pcp
from vllm_ascend.ops.kimi_kda import AscendKimiK3DeltaAttention, KimiKDAHostMetadataBuilder, KimiKDAInputParallelLinear
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext


@contextmanager
def parallel_groups(tp, pcp):
    with (
        patch.object(head_parallel, "get_tp_group", return_value=tp),
        patch.object(head_parallel, "get_pcp_group", return_value=pcp),
        patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=tp.rank_in_group),
        patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=tp.world_size),
    ):
        yield


@pytest.mark.parametrize("pcp", [1, 2, 4])
@pytest.mark.parametrize(
    ("model", "upstream"),
    [
        (kimi_k3.AscendKimiLinearForCausalLM, kimi_k3.UpstreamKimiLinearForCausalLM),
        (kimi_k3.AscendKimiK3ForConditionalGeneration, kimi_k3.UpstreamKimiK3ForConditionalGeneration),
    ],
)
def test_kda_state_shapes_delegate_to_upstream_without_mutating_config(pcp, model, upstream):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=2, prefill_context_parallel_size=pcp),
        model_config=object(),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        cache_config=SimpleNamespace(use_kda_recoverssm=True),
    )
    shapes = object()
    with patch.object(upstream, "get_mamba_state_shape_from_config", return_value=shapes) as get_shape:
        assert model.get_mamba_state_shape_from_config(config) is shapes
    get_shape.assert_called_once()
    effective = get_shape.call_args.args[0]
    assert effective.parallel_config.tensor_parallel_size == 2 * pcp
    assert effective.model_config is config.model_config
    assert effective.speculative_config is config.speculative_config
    assert effective.cache_config is config.cache_config
    assert config.parallel_config.tensor_parallel_size == 2
    assert (effective is config) == (pcp == 1)


@pytest.mark.parametrize(("tp", "pcp"), [(1, 2), (2, 2), (2, 4)])
def test_kda_projections_cover_global_heads_once(tp, pcp):
    size, width, hidden = tp * pcp, 64, 8
    weights = [torch.arange(n * hidden, dtype=torch.float32).view(n, hidden) for n in [width] * 4 + [4, 16]]
    output_weight = torch.arange(hidden * width, dtype=torch.float32).view(hidden, width)
    inputs = torch.arange(2 * hidden, dtype=torch.float32).view(2, hidden)
    contributions = []
    for rank in range(size):
        tp_rank, pcp_rank = divmod(rank, pcp)
        tp_group = SimpleNamespace(world_size=tp, rank_in_group=tp_rank, all_reduce=lambda x: x)
        pcp_group = SimpleNamespace(world_size=pcp, rank_in_group=pcp_rank, all_reduce=lambda x: x)
        with parallel_groups(tp_group, pcp_group):
            projection = KimiKDAInputParallelLinear(hidden, [width] * 4 + [4, 16], size, bias=False)
            out = head_parallel.HeadParallelRowLinear(width, hidden, bias=False)
        for sid, weight in enumerate(weights):
            projection.weight.weight_loader(projection.weight, weight, sid)
        expected = torch.cat(
            [weight if sid == 4 else weight.chunk(size, dim=0)[rank] for sid, weight in enumerate(weights)]
        )
        torch.testing.assert_close(projection.weight, expected)
        torch.testing.assert_close(projection(inputs)[0], inputs @ expected.T)
        out.weight.weight_loader(out.weight, output_weight)
        torch.testing.assert_close(out.weight, output_weight.chunk(size, dim=1)[rank])
        head_input = torch.arange(2 * width, dtype=torch.float32).view(2, width).chunk(size, dim=1)[rank]
        contributions.append(out(head_input)[0])
    torch.testing.assert_close(sum(contributions), torch.arange(2 * width).view(2, width).float() @ output_weight.T)


@pytest.mark.parametrize("loader", ["weight_loader", "weight_loader_v2"])
@pytest.mark.parametrize("padding", [0, 3])
def test_kda_input_projection_preserves_upstream_padding_and_replication(loader, padding):
    tp = SimpleNamespace(world_size=2, rank_in_group=1)
    pcp = SimpleNamespace(world_size=2, rank_in_group=1)
    output_sizes = [32] * 4 + [4, 8]
    with parallel_groups(tp, pcp):
        projection = KimiKDAInputParallelLinear(8, output_sizes, 4, padding_size=padding, bias=False)
    projection.weight.data.fill_(9)
    weight = torch.arange(32).float().view(4, 8)
    getattr(projection, loader)(projection.weight, weight, 4)
    torch.testing.assert_close(projection.weight[32:36], weight)
    assert projection.tp_rank == projection.weight.tp_rank == 3
    if padding:
        assert projection.weight.weight_loader_numel == projection.weight[:-padding].numel()
        torch.testing.assert_close(projection.weight[-padding:], torch.zeros(padding, 8))


@pytest.mark.parametrize("loader", ["weight_loader", "weight_loader_v2"])
def test_kda_input_projection_replicates_small_block_scales(loader):
    tp = SimpleNamespace(world_size=2, rank_in_group=1)
    pcp = SimpleNamespace(world_size=4, rank_in_group=3)
    block_size = 128
    with parallel_groups(tp, pcp):
        projection = KimiKDAInputParallelLinear(
            block_size, [1024] * 4 + [block_size, 96], 8, padding_size=116, bias=False
        )
        load_weight = getattr(projection, loader)
        projection.weight_block_size = (block_size, block_size)
        projection.weight_scale = BlockQuantScaleParameter(
            data=torch.zeros(6, 1, 1, 1), input_dim=2, output_dim=0, weight_loader=load_weight
        )
        projection.update_param_tp_status()

    scale = projection.weight_scale
    q_scale = torch.arange(8, dtype=torch.float32).reshape(8, 1, 1, 1)
    beta_scale = torch.full((1, 1, 1, 1), 0.5)
    load_weight(scale, q_scale, 0)
    load_weight(scale, beta_scale, 5)
    torch.testing.assert_close(scale[:1], q_scale[7:8])
    torch.testing.assert_close(scale[5:], beta_scale)
    assert projection.tp_rank == scale.tp_rank == 7

    # Upstream Kimi uses rank 0's slice for any block count below the group size.
    small_scale = q_scale[1:3]
    load_weight(scale, small_scale, 0)
    torch.testing.assert_close(scale[:1], small_scale[:1])
    assert projection.tp_rank == scale.tp_rank == 7

    beta_weight = torch.arange(96, dtype=projection.weight.dtype)[:, None].expand(-1, block_size)
    load_weight(projection.weight, beta_weight, 5)
    torch.testing.assert_close(projection.weight[5 * block_size : 5 * block_size + 12], beta_weight[84:])


def test_replicated_projection_rejects_mismatched_parallel_size():
    tp = SimpleNamespace(world_size=2, rank_in_group=0)
    pcp = SimpleNamespace(world_size=2, rank_in_group=0)
    with parallel_groups(tp, pcp), pytest.raises(ValueError, match="does not match projection group size 4"):
        KimiKDAInputParallelLinear(8, [32] * 4 + [4, 8], 8, bias=False)


@pytest.mark.parametrize(("head_dim", "quant_algo", "padding"), [(4, None, 10), (14, None, 0), (4, "FP8_PB_WO", 90)])
@pytest.mark.parametrize("loader", ["weight_loader", "weight_loader_v2"])
def test_pcp_projection_allocates_padding_once(head_dim, quant_algo, padding, loader):
    layer = AscendKimiK3DeltaAttention.__new__(AscendKimiK3DeltaAttention)
    torch.nn.Module.__init__(layer)
    layer.num_heads = 8
    layer.head_dim = head_dim
    layer.projection_size = layer.num_heads * head_dim
    layer.hidden_size = 8
    layer.conv_size = 4
    layer.quant_config = None
    if quant_algo is not None:
        layer.quant_config = Mock(spec=ModelOptMixedPrecisionConfig)
        layer.quant_config.online_quantization_config = None
        layer.quant_config._resolve_quant_algo.return_value = quant_algo
        # Exercise the real allocation and loaders on CPU with the model's FP8 alignment.
        layer.quant_config.get_quant_method.side_effect = lambda *_args, **_kwargs: UnquantizedLinearMethod()
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2, prefill_context_parallel_size=2, pcp_shard_decode_requests=True
        )
    )
    tp = SimpleNamespace(world_size=2, rank_in_group=1)
    pcp = SimpleNamespace(world_size=2, rank_in_group=1)
    with parallel_groups(tp, pcp):
        layer._init_pcp_projections(config, "test")

    projection = layer.in_proj_qkvgfab
    assert layer.in_proj_padding == padding
    local_rows = 4 * layer.local_projection_size + head_dim + layer.local_num_heads
    assert projection.weight.shape == (local_rows + padding, layer.hidden_size)
    checkpoint_rows = [layer.projection_size] * 4 + [head_dim, layer.num_heads]
    weights = [
        torch.arange(rows * layer.hidden_size, dtype=projection.weight.dtype).view(rows, layer.hidden_size)
        for rows in checkpoint_rows
    ]
    for shard_id, weight in enumerate(weights):
        getattr(projection, loader)(projection.weight, weight, shard_id)
    expected = torch.cat(
        [
            weight if shard_id == 4 else weight.chunk(layer.tp_size, dim=0)[layer.tp_rank]
            for shard_id, weight in enumerate(weights)
        ]
        + [torch.zeros(padding, layer.hidden_size, dtype=projection.weight.dtype)]
    )
    torch.testing.assert_close(projection.weight, expected)
    inputs = torch.ones(2, layer.hidden_size, dtype=projection.weight.dtype)
    output = projection(inputs)[0]
    torch.testing.assert_close(output, inputs @ expected.T)
    split_sizes = [3 * layer.local_projection_size, layer.local_projection_size, head_dim, layer.local_num_heads]
    if padding:
        split_sizes.append(padding)
    assert len(output.split(split_sizes, dim=-1)) == len(split_sizes)
    assert projection.shard_ids == tuple(range(6))
    assert projection.pop_missing_shards() == []


@pytest.mark.parametrize("reduce_results", [False, True])
def test_kda_pcp_reduction_is_required_when_tp_reduction_is_deferred(reduce_results):
    calls = []

    def reduce_pcp(value):
        calls.append("pcp")
        return value * 2

    def reduce_tp(value):
        calls.append("tp")
        return value * 4

    tp = SimpleNamespace(world_size=4, rank_in_group=0, all_reduce=reduce_tp)
    pcp = SimpleNamespace(world_size=2, rank_in_group=0, all_reduce=reduce_pcp)
    with parallel_groups(tp, pcp):
        projection = head_parallel.HeadParallelRowLinear(64, 8, bias=False, reduce_results=reduce_results)
    assert projection.head_parallel_group is None
    projection.weight.data.fill_(1)
    output = projection(torch.ones(3, 8))[0]
    torch.testing.assert_close(output, torch.full((3, 8), 64.0 if reduce_results else 16.0))
    assert calls == (["pcp", "tp"] if reduce_results else ["pcp"])


def test_pcp_kda_output_projection_does_not_enter_tp_only_fusion(monkeypatch):
    tp = SimpleNamespace(world_size=4, rank_in_group=0)
    pcp = SimpleNamespace(world_size=2, rank_in_group=0)
    with parallel_groups(tp, pcp):
        projection = head_parallel.HeadParallelRowLinear(64, 8, bias=False)
    layer = kimi_k3.AscendKimiDecoderLayer.__new__(kimi_k3.AscendKimiDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.use_sequence_parallel = True
    layer.use_attn_residuals = True
    layer.self_attn = SimpleNamespace(o_proj=projection)
    monkeypatch.setattr(kimi_k3, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    monkeypatch.setattr(kimi_k3, "get_ascend_config", lambda: SimpleNamespace(weight_nz_mode=0))
    assert not layer._enable_o_proj_mm_reduce_scatter(SimpleNamespace(lora_config=None))


def make_builder(builder_cls=KimiKDAHostMetadataBuilder, *, shard_decode=False):
    builder = object.__new__(builder_cls)
    builder.pcp_size = 2
    builder._is_pcp_decode_sharded = shard_decode
    builder._init_pcp_buffers(8, torch.device("cpu"))
    return builder


def make_packed_context(restore, mapping, local_tokens, prefills):
    return AscendPCPAttentionContext(
        local_num_tokens=local_tokens,
        global_batch=SimpleNamespace(
            num_tokens=len(restore),
            has_prefill=any(prefills),
            is_prefilling_np=torch.tensor(prefills),
            is_dummy=False,
        ),
        global_block_tables=(),
        global_slot_mappings=torch.empty(0),
        hidden_restore_idx=torch.tensor(restore),
        padded_gather_idx=torch.tensor(mapping),
        is_pure_prefill=all(prefills),
    )


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize(
    ("rank_inputs", "restore", "mapping", "prefills", "shard_decode"),
    [
        ([[0, 1, 6, -1], [2, 3, 4, 5]], [0, 1, 4, 5, 6, 7, 2], [0, 1, 6, 0, 2, 3, 4, 5], [True], True),
        ([[0, 1, 6, -1], [2, 3, 4, 5]], [0, 1, 4, 5, 6, 7, 2], [0, 1, 6, 0, 2, 3, 4, 5], [True], False),
        ([[0, 2], [1, -1]], [0, 2, 1], [0, 2, 1, 0], [False], True),
        ([[0, 1], [2, -1]], [0, 1, 2], [0, 1, 2, 0], [False, True], True),
        ([[0], [-1]], [0], [0, 0], [False], True),
        ([[0], [-1]], [0], [0, 0], [True], False),
        ([[0, 1], [0, 2]], [0, 1, 3], [0, 1, 0, 2], [False, True], False),
        ([[0], [0]], [0], [0, 0], [False], False),
        ([[0, 1], [0, 1]], [0, 1], [0, 1, 0, 1], [False], False),
        ([[0, 1, -1], [0, 1, -1]], [0, 1], [0, 1, 0, 0, 1, 0], [False], False),
    ],
)
def test_pcp_causal_order_decode_sharding_and_padding(rank, rank_inputs, restore, mapping, prefills, shard_decode):
    gathered = torch.tensor(rank_inputs, dtype=torch.float32).reshape(-1, 1)
    local_tokens = len(rank_inputs[rank])
    local_input = gathered.chunk(2)[rank]
    builder = make_builder(shard_decode=shard_decode)
    context = make_packed_context(restore, mapping, local_tokens, prefills)
    local_mapping = context.padded_gather_idx.chunk(2)[rank]
    if not shard_decode and not any(prefills) and local_input[-1, 0] < 0:
        # The replicated graph can extend the local batch after partitioning.
        context = replace(context, padded_gather_idx=torch.arange(len(restore)).repeat(2))
    # Replicated decode rows are live on every rank but only one rank writes KV.
    writers = torch.zeros_like(context.padded_gather_idx, dtype=torch.bool)
    writers[restore] = True
    context = replace(
        context, local_token_indices=local_mapping[local_input[:, 0] >= 0], gathered_kv_write_mask=writers
    )
    group = SimpleNamespace(
        world_size=2,
        rank_in_group=rank,
        all_gather=Mock(return_value=gathered),
        all_reduce=Mock(side_effect=lambda rows: rows),
        reduce_scatter=Mock(side_effect=lambda rows, dim: rows.chunk(2, dim=dim)[rank]),
    )
    with patch.object(recurrent_pcp, "get_pcp_group", return_value=group):
        metadata = builder._attach_pcp(SimpleNamespace(), context)
    positions = torch.arange(local_tokens)

    def project(hidden, passed_positions):
        assert passed_positions is positions
        expected = torch.zeros_like(gathered)
        expected[: len(restore)] = gathered[restore]
        torch.testing.assert_close(hidden, expected)
        return projection(hidden)[0]

    projection = head_parallel.HeadParallelRowLinear.__new__(head_parallel.HeadParallelRowLinear)
    torch.nn.Module.__init__(projection)
    projection.pcp_group, projection.tp_group = group, SimpleNamespace(world_size=1)
    projection.pcp_output_layer_name = "kda"
    projection.pcp_shard_decode_requests = shard_decode
    projection.input_is_parallel = projection.return_bias = projection.reduce_results = True
    projection.tp_rank, projection.bias, projection.skip_bias_add = rank, None, False
    projection.quant_method = SimpleNamespace(apply=lambda layer, rows, bias: rows * 10 + 1)
    layer = AscendKimiK3DeltaAttention.__new__(AscendKimiK3DeltaAttention)
    torch.nn.Module.__init__(layer)
    layer.qkv_layout, layer.pcp_size, layer.prefix, layer.o_proj = None, 2, "kda", projection
    forward = SimpleNamespace(
        attn_metadata={"kda": metadata}, no_compile_layers={"kda": layer}, cudagraph_runtime_mode=CUDAGraphMode.NONE
    )
    with (
        patch.object(layer, "_forward_projections", project),
        patch.object(head_parallel, "get_forward_context", return_value=forward),
        patch.object(recurrent_pcp, "get_pcp_group", return_value=group),
        patch.object(recurrent_pcp, "get_forward_context", return_value=forward),
        patch.object(torch.ops.vllm, "pcp_gather_tokens", recurrent_pcp.pcp_gather_tokens),
        patch.object(torch.ops.vllm, "pcp_scatter_tokens", recurrent_pcp.pcp_scatter_tokens),
    ):
        result = layer(local_input, positions)
    assert group.all_gather.call_count == 1
    use_rs = shard_decode or all(prefills)
    assert group.reduce_scatter.call_count == int(use_rs)
    assert group.all_reduce.call_count == int(not use_rs)
    if shard_decode:
        packed = group.reduce_scatter.call_args.args[0]
        torch.testing.assert_close(packed, (gathered * 10 + 1).masked_fill(gathered < 0, 0))
    assert group.all_gather.call_args.args[0].shape == local_input.shape
    assert (metadata.pcp_output_indices is not None) == use_rs
    expected = gathered[restore][mapping].chunk(2)[rank]
    torch.testing.assert_close(result, (expected * 10 + 1).masked_fill(local_input < 0, 0))


def test_pcp_metadata_refresh_preserves_captured_addresses(monkeypatch):
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=0))
    builder = make_builder(shard_decode=True)
    shared_restore = torch.empty(4, dtype=torch.long)
    capture = AscendPCPAttentionContext(
        global_batch=SimpleNamespace(is_dummy=True, num_tokens=3, num_tokens_after_padding=4),
        global_block_tables=(),
        global_slot_mappings=torch.empty(0),
        hidden_restore_idx=torch.arange(3),
        local_num_tokens=2,
        _fixed_restore_buffer=lambda count: shared_restore[:count],
    )
    writers = torch.tensor([True, False, True, True])
    runtime = replace(
        make_packed_context([2, 3, 0], [2, 0, 0, 1], 2, [False]),
        gathered_kv_write_mask=writers,
        local_token_indices=torch.tensor([2]),
        _fixed_restore_buffer=capture._fixed_restore_buffer,
    )
    first = builder._attach_pcp(SimpleNamespace(), capture)
    assert first.pcp_scatter_mask.tolist() == [True, True, True, False]
    replay = builder._attach_pcp(SimpleNamespace(), runtime)
    assert first.pcp_scatter_mask.data_ptr() == replay.pcp_scatter_mask.data_ptr()
    assert replay.pcp_scatter_mask.data_ptr() != writers.data_ptr()
    assert first.pcp_scatter_mask.tolist() == [True, False, True, True]
    assert first.pcp_output_indices.data_ptr() == replay.pcp_output_indices.data_ptr()
    assert replay.pcp_output_indices.tolist() == [2, 0, 0, 1]
    assert first.pcp_fixed_hidden_restore_idx.data_ptr() == replay.pcp_fixed_hidden_restore_idx.data_ptr()
    assert replay.pcp_fixed_hidden_restore_idx.tolist() == [2, 3, 0, -1]
    assert first.pcp_local_padding.data_ptr() == replay.pcp_local_padding.data_ptr()
    assert replay.pcp_local_padding.tolist() == [False, True]
    # Replay reads the original views, including the new padding position.
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"kda": first}))
    partial = torch.tensor([[10], [20], [30], [40]])
    packed = recurrent_pcp.pcp_scatter_tokens(partial, 2, "kda", packed=True)
    torch.testing.assert_close(packed, torch.tensor([[30], [0], [10], [20]]))


def test_pcp_rejects_mismatched_writer_mask(monkeypatch):
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=0))
    builder = make_builder(shard_decode=True)
    context = replace(
        make_packed_context([0, 2, 1], [0, 2, 1, 0], 2, [False]),
        gathered_kv_write_mask=torch.tensor([True]),
    )
    with pytest.raises(ValueError, match="PCP write mask"):
        builder._attach_pcp(SimpleNamespace(), context)


def test_pcp_scatter_fallback_is_only_for_profiling(monkeypatch):
    context = SimpleNamespace(attn_metadata=None, cudagraph_runtime_mode=CUDAGraphMode.NONE)
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: context)
    partial = torch.arange(8).view(4, 2)
    torch.testing.assert_close(recurrent_pcp.pcp_scatter_tokens(partial, 2, "kda"), partial[:2])
    torch.testing.assert_close(recurrent_pcp.pcp_scatter_tokens(partial, 2, "kda", packed=True), partial)
    for mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL):
        context.cudagraph_runtime_mode = mode
        with pytest.raises(RuntimeError, match="Missing PCP scatter metadata"):
            recurrent_pcp.pcp_scatter_tokens(partial, 2, "kda", packed=True)


@pytest.mark.parametrize("for_capture", [False, True])
@pytest.mark.parametrize(
    ("builder_cls", "base_cls"),
    [
        (KimiKDAHostMetadataBuilder, AscendGDNHostMetadataBuilder),
        (AscendGDNPCPMetadataBuilder, AscendGDNAttentionMetadataBuilder),
    ],
)
def test_pcp_builder_consumes_common_metadata_context(for_capture, builder_cls, base_cls, monkeypatch):
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=0))
    builder = make_builder(builder_cls, shard_decode=True)
    context = make_packed_context([0, 2, 1], [0, 2, 1, 0], 2, [False])
    common = SimpleNamespace(pcp_context=context)

    def build_base(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        return SimpleNamespace()

    def capture_base(self, common_attn_metadata):
        return self.build(0, common_attn_metadata)

    with (
        patch.object(base_cls, "build", build_base),
        patch.object(base_cls, "build_for_cudagraph_capture", capture_base),
    ):
        if for_capture:
            result = builder.build_for_cudagraph_capture(common)
        else:
            result = builder.build(common_prefix_len=0, common_attn_metadata=common)
    assert result.pcp_needs_token_gather
    assert result.pcp_fixed_hidden_restore_idx.tolist() == [0, 2, 1, -1]
    assert result.pcp_output_indices.tolist() == [0, 2, 1, 0]
    assert result.pcp_local_output_indices.data_ptr() == result.pcp_output_indices.data_ptr()
    for buffer in ("_pcp_restore_idx", "_pcp_restore_mask", "_pcp_local_idx", "_pcp_local_mask"):
        assert not hasattr(builder, buffer)


@pytest.mark.parametrize("builder_cls", [KimiKDAHostMetadataBuilder, AscendGDNPCPMetadataBuilder])
def test_dcp_prefill_reuses_local_indices_without_combined_tp_scatter(builder_cls, monkeypatch):
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=1))
    builder = make_builder(builder_cls, shard_decode=False)
    mixed = replace(
        make_packed_context([0, 1, 3], [0, 1, 0, 2], 2, [False, True]),
        local_token_indices=torch.tensor([0, 2]),
    )
    prefill = replace(
        make_packed_context([0, 2, 1], [0, 2, 1, 0], 2, [True]),
        local_token_indices=torch.tensor([1]),
    )
    captured = builder._attach_pcp(SimpleNamespace(), mixed)
    assert captured.pcp_output_indices is None
    replay = builder._attach_pcp(SimpleNamespace(), prefill)
    assert replay.pcp_output_indices.tolist() == [0, 2, 1, 0]
    assert getattr(replay, "pcp_scatter_idx", None) is None
    assert not hasattr(builder, "_pcp_scatter_mask")
    # Compiled graphs still use the captured local selection after AllReduce.
    assert captured.pcp_local_output_indices.data_ptr() == replay.pcp_local_output_indices.data_ptr()
    assert captured.pcp_local_output_indices.tolist() == [1, 0]
    assert captured.pcp_local_padding.tolist() == [False, True]


def test_pcp_fake_ops_keep_shapes_traceable():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        local = torch.empty(7, 32)
        global_tokens = torch.ops.vllm.pcp_gather_tokens(local, 2, "kda")
        assert global_tokens.shape == (14, 32)
        packed = torch.ops.vllm.pcp_scatter_tokens(global_tokens, 2, "kda", True)
        assert packed.shape == global_tokens.shape
        assert torch.ops.vllm.pcp_scatter_tokens(global_tokens, 2, "kda").shape == local.shape


@pytest.mark.parametrize("mode,expected", [(CUDAGraphMode.PIECEWISE, 4), (CUDAGraphMode.FULL_DECODE_ONLY, 8)])
def test_capture_capacity_counts_global_kda_tokens_without_changing_runner(mode, expected):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2, tensor_parallel_size=1, pcp_shard_decode_requests=True
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=4),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=4, cudagraph_mode=mode),
    )

    def init_metadata(self, spec, layers, vllm_config, device):
        self.decode_cudagraph_max_bs = vllm_config.compilation_config.max_cudagraph_capture_size

    with (
        patch.object(AscendGDNHostMetadataBuilder, "__init__", init_metadata),
        patch.object(recurrent_pcp, "get_pcp_group", return_value=SimpleNamespace(rank_in_group=0)),
    ):
        builder = KimiKDAHostMetadataBuilder(None, [], config, torch.device("cpu"))
    assert builder.decode_cudagraph_max_bs == expected
    assert config.compilation_config.max_cudagraph_capture_size == 4


@pytest.mark.parametrize("rank", range(4))
def test_kimi_head_parameters_and_conv_load_the_same_combined_rank(rank):
    attention = AscendKimiK3DeltaAttention.__new__(AscendKimiK3DeltaAttention)
    torch.nn.Module.__init__(attention)
    attention.num_heads, attention.head_dim = 8, 4
    attention.hidden_size, attention.projection_size = 8, 32
    attention.conv_size, attention.quant_config = 4, None
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2, prefill_context_parallel_size=2, pcp_shard_decode_requests=True
        )
    )
    tp = SimpleNamespace(world_size=2, rank_in_group=rank // 2)
    pcp = SimpleNamespace(world_size=2, rank_in_group=rank % 2)
    with parallel_groups(tp, pcp):
        attention._init_pcp_projections(config, "kda")
    attention.A_log.weight_loader(attention.A_log, torch.arange(8).view(1, 1, 8, 1))
    attention.dt_bias.weight_loader(attention.dt_bias, torch.arange(32))
    torch.testing.assert_close(attention.A_log, torch.arange(rank * 2, rank * 2 + 2).float())
    torch.testing.assert_close(attention.dt_bias, torch.arange(rank * 8, rank * 8 + 8).float())
    conv = torch.arange(3 * 32 * 4).float().view(96, 1, 4)
    for shard_id, projection in enumerate(conv.chunk(3)):
        attention.conv1d.weight.weight_loader(attention.conv1d.weight, projection, shard_id)
    expected = torch.cat([projection.chunk(4)[rank] for projection in conv.chunk(3)])
    torch.testing.assert_close(attention.conv1d.weight, expected)


@pytest.mark.parametrize("size", [2, 4])
def test_explicit_projection_group_preserves_merged_checkpoint_shards(size):
    hidden, width = 4, 8
    inputs = torch.arange(2 * hidden, dtype=torch.float32).reshape(2, hidden)
    weights = [
        torch.arange(width * hidden, dtype=torch.float32).reshape(width, hidden) + offset for offset in (0, 100, 200)
    ]
    native = SimpleNamespace(world_size=2, rank_in_group=1)
    for rank in range(size):
        group = SimpleNamespace(world_size=size, rank_in_group=rank)
        with parallel_groups(native, native):
            layer = head_parallel.HeadParallelMergedColumnLinear(
                hidden, [width] * 3, tp_group=group, bias=False, params_dtype=torch.float32
            )
        for shard, weight in enumerate(weights):
            layer.weight.weight_loader(layer.weight, weight, shard)
        expected_weight = torch.cat([weight.chunk(size)[rank] for weight in weights])
        torch.testing.assert_close(layer.weight, expected_weight)
        output, _ = layer(inputs)
        torch.testing.assert_close(output, torch.nn.functional.linear(inputs, expected_weight))
        assert layer.tp_rank == rank and layer.tp_size == size
