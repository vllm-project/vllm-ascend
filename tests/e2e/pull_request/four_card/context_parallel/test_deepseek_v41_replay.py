# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from dataclasses import fields
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

from vllm_ascend.models.deepseek_v41 import decoder_replay_layers as layers_mod
from vllm_ascend.models.deepseek_v41 import decoder_replay_state as replay_mod
from vllm_ascend.worker.v2.input_batch import AscendInputBatch
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext, AscendPCPManager


def _check_tail(rank, pcp_device_group, tp_device_group, device, kept, num_reqs):
    pcp, tp = divmod(rank, 2)
    tp_group = SimpleNamespace(world_size=2, rank_in_group=tp, device_group=tp_device_group)
    pcp_group = SimpleNamespace(world_size=2, rank_in_group=pcp, device_group=pcp_device_group)
    base = InputBatch.make_dummy(num_reqs, 16, InputBuffers(2, 16, device), is_padding=False)
    ends = base.query_start_loc_np[1:].copy()
    base_fields = {field.name: getattr(base, field.name) for field in fields(InputBatch)}
    global_batch = AscendInputBatch(**base_fields, seq_lens_np=ends)
    global_batch.has_prefill = True
    global_batch.decode_graph_eligible = False
    # With two requests, the second has eight cached tokens. Absolute positions
    # identify both requests' source rows across the replay boundary.
    global_batch.num_computed_tokens_np[:] = base.query_start_loc_np[:-1]
    global_batch.num_computed_prefill_tokens_np[:] = global_batch.num_computed_tokens_np
    global_batch.prefill_len_np[:] = ends
    global_batch.seq_lens_cpu_upper_bound.copy_(torch.from_numpy(ends))
    global_batch.seq_lens.copy_(global_batch.seq_lens_cpu_upper_bound)
    global_batch.is_prefilling_np[:] = True
    global_batch.positions.copy_(torch.arange(16, device=device))
    global_batch.input_ids.copy_(global_batch.positions + 10)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2,
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            data_parallel_size=1,
            pcp_shard_decode_requests=True,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=num_reqs, max_num_batched_tokens=16, enable_chunked_prefill=True),
        model_config=SimpleNamespace(runner_type="generate", max_model_len=16),
    )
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


def _worker(rank, init_method):
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("hccl", init_method=init_method, rank=rank, world_size=4, timeout=timedelta(seconds=90))
    try:
        tp_groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        pcp_groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        for kept, num_reqs in ((1, 1), (5, 1), (3, 2)):
            _check_tail(rank, pcp_groups[rank % 2], tp_groups[rank // 2], device, kept, num_reqs)
    finally:
        dist.destroy_process_group()


def test_two_hop_pcp_tp_replay_hccl(tmp_path):
    mp.spawn(_worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=4, join=True)
