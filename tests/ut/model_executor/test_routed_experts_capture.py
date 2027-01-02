# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from transformers import MixtralConfig
from vllm.config import DeviceConfig, ModelConfig, VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, DPMetadata, ForwardContext, override_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsCapturer,
    bind_routed_experts_capturer,
)
from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
from vllm.platforms.cpu import CpuPlatform

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.ops.fused_moe import fused_moe, prepare_finalize, routed_experts_capture
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAll2All, PrepareAndFinalizeWithMC2
from vllm_ascend.quantization.quant_type import QuantType


class _Router(BaseRouter):
    @property
    def routing_method_type(self):
        return RoutingMethodType.TopK

    def _compute_routing(self, hidden_states, router_logits, indices_type, *, input_ids=None):
        return torch.ones_like(router_logits), router_logits.to(torch.int32)


@pytest.fixture
def capture_runtime(tmp_path, monkeypatch):
    MixtralConfig(
        architectures=["MixtralForCausalLM"], num_hidden_layers=2, num_local_experts=64, num_experts_per_tok=2
    ).save_pretrained(tmp_path)
    monkeypatch.setattr("vllm.platforms.current_platform", CpuPlatform())
    monkeypatch.setattr("vllm.model_executor.layers.fused_moe.routed_experts_capturer.current_platform", CpuPlatform())
    # Inspect the real model in the same CPU runtime as the routing test.
    from vllm.model_executor.models.mixtral import MixtralForCausalLM
    from vllm.model_executor.models.registry import ModelRegistry

    with patch.dict(ModelRegistry.models):
        ModelRegistry.register_model("MixtralForCausalLM", MixtralForCausalLM)
        config = VllmConfig(
            model_config=ModelConfig(model=str(tmp_path), dtype="float32", max_model_len=32, skip_tokenizer_init=True),
            device_config=DeviceConfig(device="cpu"),
        )
    moe_config = FusedMoEConfig(
        num_experts=64,
        experts_per_token=2,
        hidden_dim=4,
        intermediate_size=4,
        num_local_experts=64,
        num_logical_experts=64,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.TopK,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.float32,
    )
    tp_group = MagicMock(world_size=2, rank_in_group=0)
    dp_group = MagicMock(world_size=1, rank_in_group=0)
    monkeypatch.setattr(fused_moe, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(fused_moe, "get_dp_group", lambda: dp_group)
    monkeypatch.setattr(routed_experts_capture, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(prepare_finalize, "get_tensor_model_parallel_world_size", lambda: tp_group.world_size)
    monkeypatch.setattr(prepare_finalize, "get_tensor_model_parallel_rank", lambda: tp_group.rank_in_group)

    # No expert kernels or NPU communication objects are needed for capture.
    def setup_moe_comm_method_for_capture(config, _quant_type, *, packed_weights):
        config.deepgemm_mega_moe = False

    monkeypatch.setattr(fused_moe, "setup_moe_comm_method", setup_moe_comm_method_for_capture)
    monkeypatch.setattr(fused_moe, "get_moe_comm_method", lambda *args: None)
    experts = SimpleNamespace(quant_type=QuantType.NONE, quant_method=SimpleNamespace(is_monolithic=False))
    with set_current_vllm_config(config):
        runners = torch.nn.ModuleList(
            [
                AscendMoERunner(f"model.layers.{i}.mlp", moe_config, _Router(top_k=2, global_num_experts=64), experts)
                for i in range(2)
            ]
        )
        capturer = RoutedExpertsCapturer(16, config)
        bind_routed_experts_capturer(runners, capturer)
        assert capturer.restore_rows.__self__ is runners[0]
        yield runners, capturer, tp_group, dp_group


_SHARDED_CASES = [
    (MoECommType.ALLTOALL, False, [5], 2, 0, 0),  # uneven 3+2
    (MoECommType.ALLTOALL, False, [1], 4, 0, 0),
    (MoECommType.ALLTOALL, False, [0], 2, 0, 0),
    (MoECommType.ALLTOALL, False, [5, 13], 2, 0, 0),
    (MoECommType.ALLTOALL, True, [5, 13], 2, 0, 0),
    (MoECommType.MC2, False, [5], 2, 0, 0),
    (MoECommType.MC2, False, [5, 13], 2, 0, 0),
    (MoECommType.MC2, True, [5, 13], 2, 0, 0),  # padding BETWEEN SP shards
    (MoECommType.MC2, True, [5, 13], 2, 0, 3),  # input padded BEFORE SP
    (MoECommType.MC2, True, [0, 13], 2, 0, 0),
    (MoECommType.FUSED_MC2, True, [13, 5], 2, 1, 0),
    (MoECommType.MC2, False, [5], 1, 0, 0),
]


@pytest.mark.parametrize(
    "comm,sp,counts,tp_size,dp_rank,input_padding",
    _SHARDED_CASES,
)
def test_prepare_router_capture_restores_exact_rows(capture_runtime, comm, sp, counts, tp_size, dp_rank, input_padding):
    """Run real prepare -> router -> upstream capture on every simulated TP rank."""
    runners, capturer, tp_group, dp_group = capture_runtime
    tp_group.world_size = tp_size
    dp_group.rank_in_group = dp_rank
    rows = counts[dp_rank]
    expected = torch.arange(rows * 2, dtype=torch.int32).reshape(rows, 2) + 1
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        dp_metadata=DPMetadata(torch.tensor(counts)) if len(counts) > 1 else None,
        batch_descriptor=BatchDescriptor(num_tokens=rows),
    )
    with override_forward_context(ctx):
        _EXTRA_CTX.num_tokens = rows
        _EXTRA_CTX.padded_num_tokens = ((max(counts) + tp_size - 1) // tp_size) * tp_size
        _EXTRA_CTX.moe_comm_type = comm
        _EXTRA_CTX.mc2_mask = torch.arange(_EXTRA_CTX.padded_num_tokens) < rows
        inputs = []
        prepares = []
        for rank in range(tp_size):
            tp_group.rank_in_group = rank
            cls = PrepareAndFinalizeWithAll2All if comm == MoECommType.ALLTOALL else PrepareAndFinalizeWithMC2
            prepare = cls(runners[0].moe_config)
            states = torch.nn.functional.pad(expected.float(), (0, 0, 0, input_padding))
            if sp:
                shard_rows = (states.shape[0] + tp_size - 1) // tp_size
                states = torch.nn.functional.pad(states, (0, 0, 0, shard_rows * tp_size - states.shape[0]))
                states = states[rank * shard_rows : (rank + 1) * shard_rows]
            output = prepare.prepare(states, states, replace_allreduce=sp)
            inputs.append(output.router_logits.to(torch.int32))
            prepares.append(prepare)

        def gather(outputs, local, group):
            assert group is tp_group.device_group
            torch.testing.assert_close(local, inputs[tp_group.rank_in_group])
            for dest, source in zip(outputs, inputs, strict=True):
                assert dest.shape == source.shape
                dest.copy_(source)

        with patch.object(routed_experts_capture.dist, "all_gather", side_effect=gather) as collective:
            for rank, ids in enumerate(inputs):
                tp_group.rank_in_group = rank
                _EXTRA_CTX.moe_comm_method = SimpleNamespace(prepare_finalize=prepares[rank])
                capturer.device_buffer.fill_(-1)
                original = ids.clone()
                for runner in runners:
                    runner.router.select_experts(torch.empty_like(ids), ids)
                wanted = torch.full_like(capturer.device_buffer, -1)
                wanted[:rows] = expected[:, None, :].expand(-1, 2, -1)
                torch.testing.assert_close(capturer.device_buffer, wanted)
                torch.testing.assert_close(capturer.snapshot_routing_data(rows).to(torch.int32), wanted[:rows])
                torch.testing.assert_close(ids, original)
            assert collective.call_count == (tp_size * 2 if tp_size > 1 and inputs[0].shape[0] > 0 else 0)


@pytest.mark.parametrize(
    "counts,dp_rank,physical,local_sizes,start",
    [
        ([5], 0, 5, None, 0),
        ([5, 7], 1, 12, None, 5),  # unpadded DP concatenation
        ([5, 7], 1, 7, None, 0),  # local batch
        ([5, 7], 1, 14, None, 7),  # padded DP concatenation
        ([5, 9], 1, 16, [3, 3, 5, 5], 6),  # EP gather retaining each DP's SP padding
    ],
)
def test_allgather_capture_selects_dp_rows(capture_runtime, counts, dp_rank, physical, local_sizes, start):
    runners, capturer, _, dp_group = capture_runtime
    dp_group.rank_in_group = dp_rank
    rows = counts[dp_rank]
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        dp_metadata=DPMetadata(torch.tensor(counts), local_sizes=local_sizes) if len(counts) > 1 else None,
    )
    ids = torch.arange(physical * 2, dtype=torch.int32).reshape(physical, 2)
    with override_forward_context(ctx), patch.object(routed_experts_capture.dist, "all_gather") as collective:
        _EXTRA_CTX.num_tokens = rows
        _EXTRA_CTX.moe_comm_type = MoECommType.ALLGATHER
        capturer.device_buffer.fill_(-1)
        runners[1].router.select_experts(torch.empty_like(ids), ids)
        wanted = torch.full_like(capturer.device_buffer, -1)
        wanted[:rows, 1] = ids[start : start + rows]
        torch.testing.assert_close(capturer.device_buffer, wanted)
        collective.assert_not_called()


def test_capture_rejects_unknown_rows(capture_runtime):
    _, capturer, _, _ = capture_runtime
    ctx = ForwardContext(
        no_compile_layers={}, attn_metadata={}, slot_mapping={}, dp_metadata=DPMetadata(torch.tensor([5, 7]))
    )
    with override_forward_context(ctx):
        _EXTRA_CTX.moe_comm_type = MoECommType.ALLGATHER
        with pytest.raises(AssertionError, match="Unexpected Ascend routing rows"):
            capturer.capture(0, torch.zeros(10, 2, dtype=torch.int32))


def test_capture_rejects_incomplete_dp_shard_groups(capture_runtime):
    _, capturer, _, _ = capture_runtime
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        dp_metadata=DPMetadata(torch.tensor([5, 7]), local_sizes=[2, 3, 6]),
    )
    with override_forward_context(ctx):
        _EXTRA_CTX.moe_comm_type = MoECommType.ALLGATHER

        with pytest.raises(ValueError, match="not divisible by DP rank count"):
            capturer.capture(0, torch.zeros(11, 2, dtype=torch.int32))


@pytest.mark.parametrize(
    "comm,sp,counts,tp_size,dp_rank,input_padding",
    _SHARDED_CASES,
)
def test_deferred_capture_batches_all_layers_into_single_all_gather(
    capture_runtime, comm, sp, counts, tp_size, dp_rank, input_padding
):
    """Deferred capture skips per-layer collectives and gathers all layers once post-forward."""
    runners, capturer, tp_group, dp_group = capture_runtime
    tp_group.world_size = tp_size
    dp_group.rank_in_group = dp_rank
    rows = counts[dp_rank]
    # Give layer 0 and layer 1 distinct expert IDs to verify layer dimensions are preserved.
    base = torch.arange(rows * 2, dtype=torch.int32).reshape(rows, 2) + 1
    expected_layers = [base, base + 32]
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        dp_metadata=DPMetadata(torch.tensor(counts)) if len(counts) > 1 else None,
        batch_descriptor=BatchDescriptor(num_tokens=rows),
    )
    with override_forward_context(ctx):
        _EXTRA_CTX.num_tokens = rows
        _EXTRA_CTX.padded_num_tokens = ((max(counts) + tp_size - 1) // tp_size) * tp_size
        _EXTRA_CTX.moe_comm_type = comm
        _EXTRA_CTX.mc2_mask = torch.arange(_EXTRA_CTX.padded_num_tokens) < rows

        # Prepare per-rank, per-layer sharded inputs.
        rank_layer_inputs: list[list[torch.Tensor]] = []
        prepares = []
        for rank in range(tp_size):
            tp_group.rank_in_group = rank
            cls = PrepareAndFinalizeWithAll2All if comm == MoECommType.ALLTOALL else PrepareAndFinalizeWithMC2
            prepare = cls(runners[0].moe_config)
            layer_inputs = []
            for layer_expected in expected_layers:
                states = torch.nn.functional.pad(layer_expected.float(), (0, 0, 0, input_padding))
                if sp:
                    shard_rows = (states.shape[0] + tp_size - 1) // tp_size
                    states = torch.nn.functional.pad(states, (0, 0, 0, shard_rows * tp_size - states.shape[0]))
                    states = states[rank * shard_rows : (rank + 1) * shard_rows]
                output = prepare.prepare(states, states, replace_allreduce=sp)
                layer_inputs.append(output.router_logits.to(torch.int32))
            rank_layer_inputs.append(layer_inputs)
            prepares.append(prepare)

        # Phase 1: run forward across all layers on each simulated TP rank with zero all_gather calls.
        rank_buffers: list[torch.Tensor] = []
        rank_gathers = []
        with patch.object(routed_experts_capture.dist, "all_gather") as forward_collective:
            for rank, layer_inputs in enumerate(rank_layer_inputs):
                tp_group.rank_in_group = rank
                _EXTRA_CTX.moe_comm_method = SimpleNamespace(prepare_finalize=prepares[rank])
                capturer.device_buffer.fill_(-1)
                with routed_experts_capture.deferred_routing_capture(
                    max_buffer_rows=capturer.device_buffer.shape[0]
                ) as state:
                    for runner, ids in zip(runners, layer_inputs, strict=True):
                        runner.router.select_experts(torch.empty_like(ids), ids)
                rank_buffers.append(capturer.device_buffer.clone())
                rank_gathers.append(state.gather)
            forward_collective.assert_not_called()

        # Phase 2: finalize once per TP rank and verify exact restoration across all layers.
        shard_tensors = [
            buf[: gather.shard_rows].clone()
            for buf, gather in zip(rank_buffers, rank_gathers, strict=True)
            if gather is not None
        ]

        def gather_all_layers(outputs, local, group):
            assert group is tp_group.device_group
            torch.testing.assert_close(local, shard_tensors[tp_group.rank_in_group])
            for dest, source in zip(outputs, shard_tensors, strict=True):
                assert dest.shape == source.shape
                dest.copy_(source)

        wanted_rows = torch.stack(expected_layers, dim=1)
        with patch.object(routed_experts_capture.dist, "all_gather", side_effect=gather_all_layers) as collective:
            for rank, (buf, gather) in enumerate(zip(rank_buffers, rank_gathers, strict=True)):
                tp_group.rank_in_group = rank
                capturer.device_buffer.copy_(buf)
                if gather is not None:
                    routed_experts_capture.finalize_deferred_routing_gather(capturer, gather)
                if rows == 0:
                    # The rank joins the all_gather but has no local rows to restore.
                    assert gather is not None and gather.local_rows == 0
                    torch.testing.assert_close(capturer.device_buffer, buf)
                torch.testing.assert_close(capturer.device_buffer[:rows], wanted_rows)
                torch.testing.assert_close(capturer.snapshot_routing_data(rows).to(torch.int32), wanted_rows)
            expected_calls = tp_size if tp_size > 1 else 0
            assert collective.call_count == expected_calls


@pytest.mark.parametrize(
    "cg_mode,ubatch_slices,max_buffer_rows",
    [
        (CUDAGraphMode.PIECEWISE, None, 16),
        (CUDAGraphMode.NONE, (object(), object()), 16),
        # ALLTOALL with 5 tokens across TP=2 has max shard width 3; rank 1 has 2 rows
        # but must still fall back to stay rank-consistent with rank 0.
        (CUDAGraphMode.NONE, None, 2),
    ],
)
def test_deferred_capture_falls_back_to_immediate_when_unsupported(
    capture_runtime, cg_mode, ubatch_slices, max_buffer_rows
):
    _, _, tp_group, _ = capture_runtime
    tp_group.world_size = 2
    tp_group.rank_in_group = 1
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        cudagraph_runtime_mode=cg_mode,
        ubatch_slices=ubatch_slices,
        batch_descriptor=BatchDescriptor(num_tokens=5),
    )
    shard = torch.arange(4, dtype=torch.int32).reshape(2, 2) + 1

    def gather(outputs, local, group):
        for dest in outputs:
            dest.fill_(7)

    with (
        override_forward_context(ctx),
        patch.object(routed_experts_capture.dist, "all_gather", side_effect=gather) as collective,
    ):
        _EXTRA_CTX.num_tokens = 5
        _EXTRA_CTX.moe_comm_type = MoECommType.ALLTOALL
        _EXTRA_CTX.moe_comm_method = SimpleNamespace(
            prepare_finalize=SimpleNamespace(replace_allreduce=False, num_tokens=5)
        )
        with routed_experts_capture.deferred_routing_capture(max_buffer_rows=max_buffer_rows) as state:
            rows = routed_experts_capture.collect_local_routing_rows(shard, ctx, dp_rank=0, tp_size=2)
        assert state.gather is None
        assert rows.shape == (5, 2)
        collective.assert_called_once()


@pytest.mark.parametrize(
    "local_rows,peer_max_rows,expect_error",
    [
        (5, 5, True),  # overflowing rank itself
        (2, 5, True),  # peer within capacity still raises with overflowing rank
        (0, 5, True),  # zero-row peer still joins the TP vote and raises
        (2, 2, False),  # padded total_rows > buf, but all ranks fit within buf
    ],
)
def test_deferred_gather_votes_across_tp_when_gathered_exceeds_buffer(local_rows, peer_max_rows, expect_error):
    capturer = SimpleNamespace(device_buffer=torch.full((3, 2, 2), -1, dtype=torch.int32))
    gather = routed_experts_capture.DeferredRoutingGather(
        comm_type=MoECommType.ALLTOALL,
        tp_size=2,
        total_rows=5,
        shard_rows=3,
        local_rows=local_rows,
        replace_allreduce=False,
        prepare_num_tokens=None,
    )
    tp_group = SimpleNamespace(device_group=object(), cpu_group=object())

    def fake_all_gather(outputs, local, group):
        assert group is tp_group.device_group
        for dest in outputs:
            dest.fill_(7)

    def fake_all_reduce(tensor, op, group):
        assert op == routed_experts_capture.dist.ReduceOp.MAX
        assert group is tp_group.cpu_group
        tensor.fill_(max(int(tensor.item()), peer_max_rows))

    with (
        patch.object(routed_experts_capture, "get_tp_group", return_value=tp_group),
        patch.object(routed_experts_capture.dist, "all_gather", side_effect=fake_all_gather) as collective,
        patch.object(routed_experts_capture.dist, "all_reduce", side_effect=fake_all_reduce) as vote,
    ):
        if expect_error:
            with pytest.raises(
                ValueError, match=f"Cannot restore {peer_max_rows} routed-expert rows into a capture buffer with 3 rows"
            ):
                routed_experts_capture.finalize_deferred_routing_gather(capturer, gather)
            assert torch.all(capturer.device_buffer == -1)
        else:
            routed_experts_capture.finalize_deferred_routing_gather(capturer, gather)
            assert torch.all(capturer.device_buffer[:local_rows] == 7)
            assert torch.all(capturer.device_buffer[local_rows:] == -1)
    collective.assert_called_once()
    vote.assert_called_once()


def test_deferred_gather_skips_tp_vote_when_gathered_fits_buffer():
    capturer = SimpleNamespace(device_buffer=torch.full((6, 2, 2), -1, dtype=torch.int32))
    gather = routed_experts_capture.DeferredRoutingGather(
        comm_type=MoECommType.ALLTOALL,
        tp_size=2,
        total_rows=5,
        shard_rows=3,
        local_rows=5,
        replace_allreduce=False,
        prepare_num_tokens=None,
    )
    tp_group = SimpleNamespace(device_group=object(), cpu_group=object())

    def fake_all_gather(outputs, local, group):
        for dest in outputs:
            dest.fill_(9)

    with (
        patch.object(routed_experts_capture, "get_tp_group", return_value=tp_group),
        patch.object(routed_experts_capture.dist, "all_gather", side_effect=fake_all_gather) as collective,
        patch.object(routed_experts_capture.dist, "all_reduce") as vote,
    ):
        routed_experts_capture.finalize_deferred_routing_gather(capturer, gather)
    collective.assert_called_once()
    vote.assert_not_called()
    assert torch.all(capturer.device_buffer[:5] == 9)
    assert torch.all(capturer.device_buffer[5:] == -1)


def test_deferred_capture_rejects_inconsistent_layer_layout(capture_runtime):
    _, _, tp_group, _ = capture_runtime
    tp_group.world_size = 2
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        batch_descriptor=BatchDescriptor(num_tokens=4),
    )
    shard = torch.zeros((2, 2), dtype=torch.int32)
    with override_forward_context(ctx):
        _EXTRA_CTX.num_tokens = 4
        _EXTRA_CTX.padded_num_tokens = 4
        _EXTRA_CTX.moe_comm_type = MoECommType.MC2
        with routed_experts_capture.deferred_routing_capture(max_buffer_rows=16):
            _EXTRA_CTX.moe_comm_method = SimpleNamespace(
                prepare_finalize=SimpleNamespace(replace_allreduce=False, num_tokens=4)
            )
            routed_experts_capture.collect_local_routing_rows(shard, ctx, dp_rank=0, tp_size=2)
            _EXTRA_CTX.moe_comm_method = SimpleNamespace(
                prepare_finalize=SimpleNamespace(replace_allreduce=True, num_tokens=2)
            )
            with pytest.raises(ValueError, match="Inconsistent deferred Ascend routing layout"):
                routed_experts_capture.collect_local_routing_rows(shard, ctx, dp_rank=0, tp_size=2)
