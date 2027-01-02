# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check pure SP and two-hop PCP/TP replay in one four-NPU HCCL run."""

from contextlib import nullcontext
from dataclasses import fields
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

from vllm_ascend.models.deepseek_v41 import decoder_replay_layers as layers_mod
from vllm_ascend.models.deepseek_v41 import decoder_replay_state as replay_mod
from vllm_ascend.models.deepseek_v41.decoder_replay_plan import build_replay_exchange_plans
from vllm_ascend.worker.v2.input_batch import AscendInputBatch
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext, AscendPCPManager


def _check_sp(rank, tp_group, device):
    # Split the pure-SP cases between the two independent TP2 groups.
    pcp, tp = divmod(rank, 2)
    cases = (
        ([4096], [128], 64),
        ([4096, 1], [128, 1], 65),
        ([33, 35, 2], [30, 2, 2], 17),
        ([16], [1], 1),
        ([4, 4], [0, 0], 2),  # Both TP ranks have zero rows.
    )
    for lengths, kept, compact_width in cases[pcp::2]:
        offsets = np.insert(np.cumsum(lengths), 0, 0)
        original_width = (sum(lengths) + 1) // 2
        rows = torch.tensor(
            [row for end, count in zip(offsets[1:], kept) for row in range(end - count, end)], dtype=torch.long
        )
        device_rows = torch.nn.functional.pad(rows, (0, compact_width * 2 - len(rows))).to(device)
        (plan,) = build_replay_exchange_plans(
            offsets,
            np.insert(np.cumsum(kept), 0, 0),
            sum(lengths),
            compact_width * 2,
            2,
            tp,
            device_rows,
            tp_group,
        )
        compact_rows = rows[tp * compact_width : (tp + 1) * compact_width]
        local_rows = rows[(rows >= tp * original_width) & (rows < (tp + 1) * original_width)]
        local_rows -= tp * original_width
        # BF16 hidden values stay exactly representable; FP32 pre-mix
        # fractions must survive the shared int8 payload bit-for-bit.
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            tokens = torch.arange(original_width * 2)
            full_hidden = (tokens % 31).to(dtype).reshape(-1, 1, 1).expand(-1, 4, 128).clone()
            full_mix = (tokens.float() / 7).reshape(-1, 1).expand(-1, 4).clone()
            full_mix.view(torch.int32)[:, 0] = -2147483648  # negative zero
            full_mix.view(torch.int32)[:, 1] = 0x7FC01234  # NaN payload
            shard = slice(tp * original_width, (tp + 1) * original_width)
            hidden, mix = full_hidden[shard].to(device), full_mix[shard].to(device)
            compact_hidden, compact_mix = layers_mod._exchange_replay_rows(plan, [hidden, mix])
            restored_hidden, restored_mix = layers_mod._exchange_replay_rows(
                plan, [compact_hidden, compact_mix], reverse=True
            )
            for compact, restored, full, source in (
                (compact_hidden, restored_hidden, full_hidden, hidden),
                (compact_mix, restored_mix, full_mix, mix),
            ):
                assert compact.is_contiguous() and restored.is_contiguous()
                expected = full.new_zeros((compact_width, *full.shape[1:]))
                expected[: len(compact_rows)] = full[compact_rows]
                assert torch.equal(compact.cpu().view(torch.int8), expected.view(torch.int8))
                expected_original = source.cpu().new_zeros(source.shape)
                expected_original[local_rows] = source.cpu()[local_rows]
                assert torch.equal(restored.cpu().view(torch.int8), expected_original.view(torch.int8))


def _prefill_batch(buffers, lengths, cached, prefill_lengths, req_ids):
    num_reqs, num_tokens = len(lengths), int(lengths.sum())
    ends = cached + lengths
    base = InputBatch.make_dummy(num_reqs, num_tokens, buffers, is_padding=False)
    base.req_ids = req_ids
    base.num_scheduled_tokens[:] = lengths
    np.cumsum(lengths, out=base.query_start_loc_np[1:])
    base.query_start_loc.copy_(torch.from_numpy(base.query_start_loc_np))
    base.logits_indices.copy_(base.query_start_loc[1:] - 1)
    base.max_query_len = int(lengths.max())
    base_fields = {field.name: getattr(base, field.name) for field in fields(InputBatch)}
    global_batch = AscendInputBatch(**base_fields, seq_lens_np=ends)
    global_batch.has_prefill = True
    global_batch.decode_graph_eligible = False
    global_batch.num_computed_tokens_np[:] = cached
    global_batch.num_computed_prefill_tokens_np[:] = cached
    global_batch.prefill_len_np[:] = prefill_lengths
    global_batch.seq_lens_cpu_upper_bound.copy_(torch.from_numpy(ends))
    global_batch.seq_lens.copy_(global_batch.seq_lens_cpu_upper_bound)
    global_batch.is_prefilling_np[:] = True
    global_batch.positions.copy_(torch.cat([torch.arange(start, end) for start, end in zip(cached, ends)]))
    global_batch.input_ids.copy_(global_batch.positions + 10)
    return global_batch


def _replay_config(num_reqs):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2,
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            data_parallel_size=1,
            pcp_shard_decode_requests=True,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=num_reqs, max_num_batched_tokens=16, enable_chunked_prefill=True),
        model_config=SimpleNamespace(runner_type="generate", max_model_len=64),
    )


def _check_tail(rank, pcp_device_group, tp_device_group, device, kept, num_reqs):
    pcp, tp = divmod(rank, 2)
    tp_group = SimpleNamespace(world_size=2, rank_in_group=tp, device_group=tp_device_group)
    pcp_group = SimpleNamespace(world_size=2, rank_in_group=pcp, device_group=pcp_device_group)
    lengths = np.full(num_reqs, 16 // num_reqs, dtype=np.int32)
    cached = np.arange(num_reqs, dtype=np.int32) * lengths
    global_batch = _prefill_batch(InputBuffers(2, 16, device), lengths, cached, cached + lengths, ["a", "b"][:num_reqs])
    config = _replay_config(num_reqs)
    manager = AscendPCPManager(2, pcp, device, shard_decode_requests=True, max_num_reqs=num_reqs, max_num_tokens=16)
    manager.vllm_config = config
    local = manager.partition_batch(global_batch, BatchExecutionDescriptor(CUDAGraphMode.NONE, 16, num_reqs))
    local_rows = local.positions
    context = AscendPCPAttentionContext(
        global_batch=global_batch,
        global_block_tables=(),
        global_slot_mappings=global_batch.positions.view(1, -1),
        hidden_restore_idx=manager._hidden_restore_idx,
    )
    # W=1 leaves an entire PCP rank with zero queries, W=5 has mixed senders.
    target = {1: [[15], [], [], []], 5: [[11, 12], [], [13, 14], [15]], 3: [[5, 13], [], [6, 7], [14, 15]]}[kept]
    buffer = local_rows.to(torch.int32)[:, None]

    def check_decoder(hidden, mix, positions, ids):
        expected = torch.zeros_like(ids)
        valid = len(target[rank])
        if valid:
            expected[:valid] = torch.tensor(target[rank], dtype=ids.dtype, device=device)
        assert torch.equal(hidden.flatten(), expected.to(hidden.dtype))
        assert torch.equal(mix.flatten(), expected.float() / 7)
        if valid:
            expected[:valid] += 10
        assert torch.equal(ids, expected)
        local_target = target[pcp * 2] + target[pcp * 2 + 1]
        padded = local_target + [0] * (positions.numel() - len(local_target))
        assert positions.tolist() == padded
        assert buffer[: len(padded), 0].tolist() == padded
        return hidden, mix

    layers = layers_mod.AscendDecoderReplayLayers(kept, check_decoder, [buffer])
    layers.sequence_parallel = True
    state = replay_mod.DecoderReplayState(config, layers, device)
    # This fixture starts after builder initialization and exercises prepare and
    # both data exchanges independently of a loaded checkpoint or attention ops.
    state.slots = torch.empty((1, 16), dtype=torch.long, device=device)
    floor = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    inputs = replay_mod.DecoderReplayInputs(
        local, (), context.global_slot_mappings, [], floor, context, pcp_manager=manager, global_replay_start=floor
    )
    rows = local_rows[4 * tp : 4 * tp + 4]
    hidden, mix = rows.to(torch.bfloat16)[:, None, None], (rows.float() / 7)[:, None]
    with (
        patch.object(replay_mod, "get_pcp_group", return_value=pcp_group),
        patch.object(replay_mod, "get_tp_group", return_value=tp_group),
        patch.object(layers_mod, "get_tp_group", return_value=tp_group),
        patch.object(
            replay_mod, "get_forward_context", return_value=SimpleNamespace(moe_layer_index=0, additional_kwargs={})
        ),
        patch.object(replay_mod, "set_forward_context", return_value=nullcontext()),
    ):
        state.prepare(inputs, CUDAGraphMode.NONE)
        assert [plan.group for plan in layers.exchange_plans] == [pcp_device_group, tp_device_group]
        restored_hidden, restored_mix = layers(hidden, mix, local_rows, local.input_ids[4 * tp : 4 * tp + 4])
    length = 16 // num_reqs
    mask = rows % length >= length - kept
    assert torch.equal(restored_hidden.flatten(), hidden.flatten() * mask)
    assert torch.equal(restored_mix.flatten(), mix.flatten() * mask)


def _check_cached_prefixes_across_steps(rank, pcp_device_group, tp_device_group, device):
    pcp, tp = divmod(rank, 2)
    tp_group = SimpleNamespace(world_size=2, rank_in_group=tp, device_group=tp_device_group)
    pcp_group = SimpleNamespace(world_size=2, rank_in_group=pcp, device_group=pcp_device_group)
    config = _replay_config(2)
    manager = AscendPCPManager(2, pcp, device, shard_decode_requests=True, max_num_reqs=2, max_num_tokens=16)
    manager.vllm_config = config
    buffers = InputBuffers(2, 16, device)
    window = 3
    cached = np.array([8, 24], dtype=np.int32)
    steps = np.array([[8, 8], [4, 12]], dtype=np.int32)
    prefill_lengths = cached + steps.sum(axis=0)

    def full_tail(hidden, mix, positions, ids):
        return hidden + positions.to(hidden.dtype)[:, None, None], mix + ids.float()[:, None]

    def sharded_tail(hidden, mix, positions, ids):
        return full_tail(hidden, mix, positions.chunk(2)[tp], ids)

    layers = layers_mod.AscendDecoderReplayLayers(window, sharded_tail, [])
    layers.sequence_parallel = True
    state = replay_mod.DecoderReplayState(config, layers, device)
    state.slots = torch.empty((1, 16), dtype=torch.long, device=device)
    floor = torch.zeros(2, dtype=torch.int32, device=device)

    with (
        patch.object(replay_mod, "get_pcp_group", return_value=pcp_group),
        patch.object(replay_mod, "get_tp_group", return_value=tp_group),
        patch.object(layers_mod, "get_tp_group", return_value=tp_group),
        patch.object(
            replay_mod, "get_forward_context", return_value=SimpleNamespace(moe_layer_index=0, additional_kwargs={})
        ),
        patch.object(replay_mod, "set_forward_context", return_value=nullcontext()),
    ):
        for lengths in steps:
            batch = _prefill_batch(buffers, lengths, cached, prefill_lengths, ["a", "b"])
            local = manager.partition_batch(batch, BatchExecutionDescriptor(CUDAGraphMode.NONE, 16, 2))
            slots = (batch.input_ids.long() * 3).view(1, -1)
            context = AscendPCPAttentionContext(
                global_batch=batch,
                global_block_tables=(),
                global_slot_mappings=slots,
                hidden_restore_idx=manager._hidden_restore_idx,
            )
            tail_rows = [row for end in batch.query_start_loc_np[1:] for row in range(end - window, end)]
            rows = torch.tensor(tail_rows, device=device)
            tail_ids = batch.input_ids[rows]
            # Both PCP ranks must own a piece of the first request's retained
            # tail before replay, in each step.
            matches = local.input_ids[:, None] == tail_ids
            assert matches[:, :window].any().item()
            keep = matches.any(dim=1)
            hidden, mix = local.input_ids.to(torch.bfloat16)[:, None, None], local.input_ids.float()[:, None] / 7
            full_hidden, full_mix = full_tail(hidden, mix, local.positions, local.input_ids)
            width = local.num_tokens_after_padding // 2
            shard = slice(tp * width, (tp + 1) * width)
            inputs = replay_mod.DecoderReplayInputs(
                local, (), slots, [], floor, context, pcp_manager=manager, global_replay_start=floor
            )
            state.prepare(inputs, CUDAGraphMode.NONE)
            assert [plan.group for plan in layers.exchange_plans] == [pcp_device_group, tp_device_group]
            replay_context = state.replay_pcp_context
            assert replay_context is not None
            assert torch.equal(replay_context.global_batch.input_ids, tail_ids)
            assert torch.equal(replay_context.global_slot_mappings, slots[:, rows])
            expected_floors = [(cached + lengths - window)[req] for req in replay_context.local_to_global_req_indices]
            assert state.replay_start[: len(expected_floors)].tolist() == expected_floors
            restored_hidden, restored_mix = layers(hidden[shard], mix[shard], local.positions, local.input_ids[shard])
            assert torch.equal(restored_hidden, full_hidden[shard].masked_fill(~keep[shard, None, None], 0))
            assert torch.equal(restored_mix, full_mix[shard].masked_fill(~keep[shard, None], 0))
            cached += lengths


def _worker(rank, init_method):
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("hccl", init_method=init_method, rank=rank, world_size=4, timeout=timedelta(seconds=90))
    try:
        tp_groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        pcp_groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        pcp_group, tp_group = pcp_groups[rank % 2], tp_groups[rank // 2]
        _check_sp(rank, tp_group, device)
        for kept, num_reqs in ((1, 1), (5, 1), (3, 2)):
            _check_tail(rank, pcp_group, tp_group, device, kept, num_reqs)
        _check_cached_prefixes_across_steps(rank, pcp_group, tp_group, device)
    finally:
        dist.destroy_process_group()


def test_sp_and_two_hop_pcp_tp_replay_hccl(tmp_path):
    mp.spawn(_worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=4, join=True)
