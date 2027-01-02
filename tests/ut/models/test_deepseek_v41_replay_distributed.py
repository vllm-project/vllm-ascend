# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Exercise replay coordination with real DP, PCP and TP collectives on CPU."""

from contextlib import nullcontext
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# Spawned Gloo workers import this module outside pytest. Install the CPU
# dependency mocks before importing the Ascend plugin in those processes.
from tests.ut import conftest  # noqa: F401

# isort: split
import vllm.v1.utils as vllm_v1_utils
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.pcp_manager import PCPManager

from vllm_ascend.models.deepseek_v41 import decoder_replay_layers as layers_mod
from vllm_ascend.models.deepseek_v41 import decoder_replay_state as replay_mod
from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers
from vllm_ascend.models.deepseek_v41.decoder_replay_plan import (
    PCPReplayLayout,
    _get_rank_segments,
    build_replay_exchange_plans,
)
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext

PCP_SIZE = 2
SEGMENT = 4
LOCAL_WIDTH = 2 * SEGMENT


@dataclass
class ReplayBatch:
    num_reqs: int
    num_tokens: int
    num_tokens_after_padding: int
    num_scheduled_tokens: np.ndarray
    num_computed_tokens_np: np.ndarray
    query_start_loc_np: np.ndarray
    query_start_loc: torch.Tensor
    input_ids: torch.Tensor
    positions: torch.Tensor
    seq_lens_np: np.ndarray
    is_prefilling_np: np.ndarray
    idx_mapping_np: np.ndarray
    max_query_len: int
    seq_lens: torch.Tensor
    is_dummy: bool = False
    num_reqs_after_padding: int = 0
    attn_state: object = None
    prefill_runs_as_decode_np: np.ndarray | None = None

    @property
    def idx_mapping(self):
        return torch.from_numpy(self.idx_mapping_np)

    @property
    def is_padding(self):
        return torch.arange(self.num_tokens_after_padding) >= self.num_tokens


class PCPGroup:
    world_size = PCP_SIZE

    def __init__(self, group, rank):
        self.device_group = self.group = group
        self.rank_in_group = rank

    def all_gather(self, tensor, dim=0):
        outputs = [torch.empty_like(tensor) for _ in range(PCP_SIZE)]
        dist.all_gather(outputs, tensor, group=self.group)
        return torch.cat(outputs, dim=dim)


def _batch(segments, width, prefill, idle=False, cached=0):
    # In PCP prefill a request can have two non-adjacent local segments that
    # map to the same request state. Offsets index the packed local batch.
    starts, ends = np.array(segments, dtype=np.int32).T
    lens = ends - starts
    offsets: npt.NDArray[np.int32] = np.zeros(len(lens) + 1, dtype=np.int32)
    np.cumsum(lens, out=offsets[1:])
    positions = torch.zeros(width, dtype=torch.long)
    positions[: offsets[-1]] = torch.cat([torch.arange(begin, end) for begin, end in segments]) + cached
    return ReplayBatch(
        num_reqs=len(lens),
        num_tokens=int(offsets[-1]),
        num_tokens_after_padding=width,
        num_scheduled_tokens=lens,
        num_computed_tokens_np=starts + cached,
        query_start_loc_np=offsets,
        query_start_loc=torch.from_numpy(offsets),
        input_ids=positions + 10,
        positions=positions,
        seq_lens_np=ends + cached,
        seq_lens=torch.from_numpy(ends + cached),
        num_reqs_after_padding=len(lens),
        is_prefilling_np=np.full(len(lens), prefill),
        idx_mapping_np=np.zeros(len(lens), dtype=np.int32),
        max_query_len=int(lens.max()),
        is_dummy=idle,
    )


def _gather_cpu(
    query, dropped, seq_lens, floor, pos, slots, rows, offsets, out_pos, out_slots, starts, width, window, **_
):
    kept_offsets = query - dropped
    kept = kept_offsets.diff()
    valid_rows = torch.cat([torch.arange(end - count, end) for end, count in zip(query[1:], kept)])
    rows[:width].zero_()
    rows[: len(valid_rows)].copy_(valid_rows)
    offsets[: len(query)].copy_(kept_offsets)
    out_pos[:width].copy_(pos[rows[:width]])
    out_slots[:, :width].fill_(-1)
    out_slots[:, : len(valid_rows)].copy_(slots[:, valid_rows])
    history = torch.where(kept < query.diff(), 0, window - 1)
    starts[: len(kept)].copy_(torch.maximum((seq_lens - kept - history).clamp(min=0), floor))


def _exercise_batch(state, pcp, dp, tp, window, scenario):
    shards = tp.world_size if state.layers.sequence_parallel else 1
    lane = tp.rank_in_group if state.layers.sequence_parallel else 0
    prefill = dp.rank_in_group == 0 or scenario == "both-trim"
    idle = not prefill and scenario == "idle-peer"
    uneven = scenario == "capped-uneven-prefix"
    cached = 8 if uneven and prefill else 0
    # Seven scheduled rows split as [0,1,6] and [2,3,4,5] before replay.
    n, source_width = (7, 4) if uneven else (PCP_SIZE * LOCAL_WIDTH, LOCAL_WIDTH)
    source_chunk = (n + 2 * PCP_SIZE - 1) // (2 * PCP_SIZE)
    if prefill:
        segments = [
            (c * source_chunk, min((c + 1) * source_chunk, n))
            for c in (pcp.rank_in_group, 2 * PCP_SIZE - 1 - pcp.rank_in_group)
        ]
    else:
        segments = [(0, int(not idle and pcp.rank_in_group == 0))]
    batch = _batch(segments, source_width, prefill, idle, cached)
    global_batch = _batch([(0, n if prefill else 1)], n, prefill, idle, cached)
    slots = pcp.all_gather(batch.positions).view(1, -1)
    ctx = AscendPCPAttentionContext(
        global_batch=global_batch,
        global_block_tables=(),
        global_slot_mappings=torch.arange(n).view(1, -1),
        hidden_restore_idx=torch.empty(0, dtype=torch.int64),
        local_token_indices=batch.positions[: batch.num_tokens] - cached,
        local_num_tokens=source_width,
    )
    chunk = (window + 2 * PCP_SIZE - 1) // (2 * PCP_SIZE)
    per_rank = [
        [n - window + row for c in (p, 2 * PCP_SIZE - 1 - p) for row in range(c * chunk, min((c + 1) * chunk, window))]
        for p in range(PCP_SIZE)
    ]
    width = ((max(map(len, per_rank)) + shards - 1) // shards) * shards
    target_positions = per_rank[pcp.rank_in_group]
    compact = prefill and (width < source_width or uneven)
    original_buffer = batch.positions.int() * 3
    state.layers.row_buffers = [original_buffer.clone().view(-1, 1)]
    state.layers.output_row_buffers = [] if state.layers.sequence_parallel else state.layers.row_buffers

    def run_layers(h, m, pos, ids, image_token_mask=None):
        if scenario == "both-trim":
            assert torch.equal(image_token_mask, ids.remainder(2).bool())
        if compact:
            if not state.config.parallel_config.enable_expert_parallel:
                assert mc2_mask.tolist() == [i < len(target_positions) for i in range(mc2_mask.numel())]
            return h + 1, m + 2, state.layers.row_buffers[0][:width].clone()
        return h + 1, m + 2

    state.layers.run_layers = Mock(side_effect=run_layers)
    manager = PCPManager(PCP_SIZE, pcp.rank_in_group, torch.device("cpu"), shard_decode_requests=True)
    state.layers.window = window
    state.prepare(
        replay_mod.DecoderReplayInputs(
            batch,
            (),
            slots,
            [],
            torch.zeros(batch.num_reqs, dtype=torch.int32),
            ctx,
            pcp_manager=manager,
            global_replay_start=torch.zeros(1, dtype=torch.int32),
        ),
        CUDAGraphMode.NONE,
    )
    counts = [
        min(width, source_width) if d == 0 or scenario == "both-trim" else source_width for d in range(dp.world_size)
    ]
    assert (state.layers.context_factory is not None) == (width < source_width or uneven)
    assert (state.layers.rows is not None) == compact
    if state.layers.context_factory is not None and dp.world_size > 1:
        assert state.dp_tokens.tolist() == counts
    rows = torch.where(batch.positions >= cached + n - window)[0] if compact else torch.arange(source_width)
    assert (state.pcp_padding is not None) == (compact and not state.config.parallel_config.enable_expert_parallel)
    if compact:
        expected_rows = torch.tensor(target_positions, dtype=torch.long)
        assert torch.equal(state.layers.rows, expected_rows)
        assert state.num_actual_tokens == len(expected_rows)
        restored = pcp.all_gather(state.positions[:width])[state.replay_pcp_context.hidden_restore_idx]
        assert state.replay_pcp_context.local_num_tokens == state.layers.num_padded_rows == width <= source_width
        assert restored.tolist() == list(range(cached + n - window, cached + n))
    else:
        assert state.replay_pcp_context is None

    # Compare the actual decoder's inputs and restored SP outputs with a
    # reference in the original PCP-local token coordinates.
    shard = slice(lane * (source_width // shards), (lane + 1) * (source_width // shards))
    ids = batch.input_ids[shard]
    hidden, mix = ids.view(-1, 1, 1).to(torch.bfloat16), ids.view(-1, 1).float() / 7
    outer = SimpleNamespace(
        is_padding=batch.is_padding[shard], attn_metadata={}, slot_mapping={}, additional_kwargs={}, moe_layer_index=0
    )
    if not state.config.parallel_config.enable_expert_parallel:
        outer.is_padding = pcp.all_gather(batch.is_padding)
    mc2_mask = torch.ones(max(counts), dtype=torch.bool)
    install_context = Mock(side_effect=lambda *a, **kw: nullcontext())
    exchange = Mock(wraps=dist.all_to_all_single)
    with pytest.MonkeyPatch.context() as patch:
        if compact and not state.config.parallel_config.enable_expert_parallel:
            patch.setattr(replay_mod, "get_mc2_mask", lambda: mc2_mask)
            outer.additional_kwargs["mc2_mask"] = mc2_mask
        patch.setattr(dist, "all_to_all_single", exchange)
        patch.setattr(replay_mod, "get_forward_context", lambda: outer)
        patch.setattr(replay_mod, "set_forward_context", install_context)
        # The non-SP adapter works on full PCP-local rows and pads with zeros.
        result, result_mix, *aux = state.layers.forward(
            hidden,
            mix,
            batch.positions,
            ids,
            num_late_aux=int(compact),
            image_token_mask=ids.remainder(2).bool() if scenario == "both-trim" else None,
        )
    assert mc2_mask.all()
    groups = ([pcp.device_group, tp.device_group] if shards > 1 else [pcp.device_group]) if compact else []
    assert [call.kwargs["group"] for call in exchange.call_args_list] == groups + groups[::-1]
    if aux:
        full_selected = torch.isin(torch.arange(source_width), rows)
        assert torch.equal(aux[0].flatten(), original_buffer * full_selected)
    seen_hidden, seen_mix, seen_pos, seen_ids = state.layers.run_layers.call_args.args[:4]
    if compact:
        expected_ids = torch.zeros(width, dtype=ids.dtype)
        count = state.num_actual_tokens
        expected_ids[:count] = global_batch.input_ids[expected_rows]
        expected_pos = torch.zeros(width, dtype=batch.positions.dtype)
        expected_pos[:count] = global_batch.positions[expected_rows]
        expected_ids = expected_ids.chunk(shards)[lane]
        assert torch.equal(seen_pos, expected_pos)
        assert torch.equal(seen_ids, expected_ids)
        assert torch.equal(seen_hidden.flatten(), expected_ids.float())
        assert torch.equal(seen_mix.flatten(), expected_ids.float() / 7)
        padding = torch.arange(width) >= count
        if state.config.parallel_config.enable_expert_parallel:
            expected_mask = padding.chunk(shards)[lane]
        else:
            expected_mask = torch.cat([torch.arange(width) >= len(positions) for positions in per_rank])
            assert torch.equal(state.layers.output_row_buffers[0][:source_width, 0], original_buffer * full_selected)
        assert torch.equal(install_context.call_args.kwargs["is_padding"], expected_mask)
    else:
        assert torch.equal(seen_ids, ids)
        assert torch.equal(seen_pos, batch.positions)
    selected = torch.isin(torch.arange(source_width)[shard], rows)
    assert torch.equal(result.flatten(), (hidden.flatten() + 1) * selected)
    assert torch.equal(result_mix.flatten(), (mix.flatten() + 2) * selected)
    # AllGather MoE consumes DP then PCP gathers after padding to the largest replica.
    values = torch.nn.functional.pad(seen_ids, (0, max(counts) // shards - seen_ids.numel()))
    dp_outputs = [torch.empty_like(values) for _ in range(dp.world_size)]
    dist.all_gather(dp_outputs, values, group=dp.cpu_group)
    assert pcp.all_gather(torch.cat(dp_outputs)).numel() == len(values) * dp.world_size * PCP_SIZE


@pytest.mark.parametrize("shard_decode", [False, True])
@pytest.mark.parametrize("pcp_size,tp_size", [(2, 1), (2, 8), (3, 2), (4, 4)])
def test_replay_hops_match_original_tokens(pcp_size, tp_size, shard_decode):
    # Two decodes, a partial tail, a short prefill, a full-output request
    # and a second trimmed prefill. Rank-local TP cuts can cross requests.
    lengths = np.array([3, 73, 0, 1, 2, 19, 46], dtype=np.int32)
    kept = np.array([3, 9, 0, 1, 2, 19, 9], dtype=np.int32)
    prefill = np.array([False, True, True, False, True, True, True])
    offsets = np.insert(np.cumsum(lengths), 0, 0)
    manager = PCPManager(pcp_size, 0, torch.device("cpu"), shard_decode_requests=shard_decode)
    layout = PCPReplayLayout.build(manager, offsets, kept, prefill, tp_size)
    global_rows = layout.global_rows()
    gather, writers, restore = layout.gathered_layout()
    # The runner's method updates live input-batch state. Use an independent
    # manager as the oracle for all three compact maps at the replay TP width.
    oracle = PCPManager(pcp_size, 0, torch.device("cpu"), shard_decode_requests=shard_decode)
    oracle._build_batch_layout(kept, lengths - kept, prefill, layout.offsets, padded_num_tokens=layout.width)
    np.testing.assert_array_equal(gather, oracle._padded_gather_idx.numpy())
    np.testing.assert_array_equal(writers, oracle._gathered_kv_write_mask.numpy())
    np.testing.assert_array_equal(restore, oracle._hidden_restore_idx.numpy())
    assert np.array_equal(gather[restore], np.arange(kept.sum()))
    assert writers.sum() == kept.sum()

    def token_ids(segments):
        return torch.tensor(
            [i for s in segments for i in range(s.global_batch_slice.start, s.global_batch_slice.stop)],
            dtype=torch.int64,
        )

    before = [token_ids(_get_rank_segments(manager, p, lengths, prefill, offsets)) for p in range(pcp_size)]
    # Distinguish identical decode tokens on different PCPs to catch a wrong replica in either direction.
    decode = torch.from_numpy(np.repeat(~prefill, lengths))

    def tagged(ids, pcp):
        return ids + decode[ids] * (pcp * int(offsets[-1]))

    original_width = max(map(len, before))
    pcp_group, tp_group = Mock(), Mock()
    plans = [
        build_replay_exchange_plans(
            offsets,
            layout.offsets,
            original_width,
            layout.width,
            tp_size,
            rank,
            torch.empty(0),
            tp_group,
            layout,
            pcp_group,
        )
        for rank in range(pcp_size * tp_size)
    ]
    assert all(hops[0].group is pcp_group for hops in plans)
    grid = np.arange(pcp_size * tp_size).reshape(pcp_size, tp_size)
    groups = [grid.T, grid] if tp_size > 1 else [grid.T]

    def exchange(values, hop, reverse=False):
        result = [None] * len(plans)
        for peers in groups[hop]:
            messages = []
            for src in peers:
                plan = plans[src][hop]
                rows, counts = (plan.recv_rows, plan.recv_counts) if reverse else (plan.send_rows, plan.send_counts)
                messages.append(values[src][rows].split(counts))
            for lane, dst in enumerate(peers):
                plan = plans[dst][hop]
                rows, counts = (plan.send_rows, plan.send_counts) if reverse else (plan.recv_rows, plan.recv_counts)
                parts = [sender[lane] for sender in messages]
                assert list(map(len, parts)) == counts
                output = torch.full((plan.source_width if reverse else plan.target_width,), -1)
                output[rows] = torch.cat(parts)
                result[dst] = output
        return result

    original = []
    expected = []
    for rank, hops in enumerate(plans):
        p, t = divmod(rank, tp_size)
        width = hops[0].source_width
        original.append(before[p][t * width : (t + 1) * width])
        width = hops[-1].target_width
        target = global_rows[token_ids(layout.segments[p]).numpy()][t * width : (t + 1) * width]
        expected.append(tagged(torch.from_numpy(target), p))
    values = [tagged(ids, rank // tp_size) for rank, ids in enumerate(original)]
    for hop in range(len(groups)):
        values = exchange(values, hop)
    for actual, wanted in zip(values, expected):
        assert torch.equal(actual[: len(wanted)], wanted)
        assert actual[len(wanted) :].eq(-1).all()
    for hop in reversed(range(len(groups))):
        values = exchange(values, hop, reverse=True)
    retained = torch.from_numpy(global_rows)
    for rank, (restored, ids) in enumerate(zip(values, original)):
        expected_rows = torch.where(torch.isin(ids, retained), tagged(ids, rank // tp_size), -1)
        assert torch.equal(restored[: len(ids)], expected_rows)
        assert restored[len(ids) :].eq(-1).all()


@pytest.mark.parametrize("pcp_rank", [0, 1])
@pytest.mark.parametrize("defer", [True, False])
@pytest.mark.parametrize("short_prefill", [False, True])
def test_direct_prepare_rebuilds_segment_metadata(monkeypatch, pcp_rank, defer, short_prefill):
    # One replicated decode, one trimmed prefill with cached history, and
    # a prompt-logprobs request that must retain every row.
    lengths = np.array([2, 64, 5], dtype=np.int32)
    offsets = np.array([0, 2, 66, 71], dtype=np.int32)
    prefixes = np.array([90, 130, 28], dtype=np.int32)
    global_batch = _batch([(0, 2), (2, 66), (66, 71)], 71, True)
    compute_prefill = np.array([False, True, True])
    global_batch.is_prefilling_np[:] = [short_prefill, True, True]
    if short_prefill:
        global_batch.prefill_runs_as_decode_np = np.array([True, False, False])
    global_batch.idx_mapping_np[:] = [2, 0, 1]
    global_batch.seq_lens_np = prefixes + lengths
    global_batch.seq_lens = torch.from_numpy(global_batch.seq_lens_np.copy())
    if not short_prefill:
        # The host can still count a draft that the device has rejected.
        global_batch.seq_lens_np[0] += 1
    # Position IDs need not encode the number of tokens in the cache.
    global_batch.positions = torch.arange(71) * 2
    global_batch.input_ids = torch.arange(71) + 700
    manager = PCPManager(2, pcp_rank, torch.device("cpu"), shard_decode_requests=False)
    source = _get_rank_segments(manager, pcp_rank, lengths, compute_prefill, offsets)
    local = _batch([(s.global_batch_slice.start, s.global_batch_slice.stop) for s in source], 40, True)
    tables = (torch.tensor([[11], [22], [33]]),)
    slots = torch.arange(71).reshape(1, -1) + 500
    ctx = AscendPCPAttentionContext(
        global_batch=global_batch,
        global_block_tables=tables,
        global_slot_mappings=slots,
        hidden_restore_idx=torch.empty(0, dtype=torch.int64),
        local_token_indices=local.positions[: local.num_tokens],
        local_num_tokens=local.num_tokens_after_padding,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=512, runner_type="generate"),
        scheduler_config=SimpleNamespace(max_num_seqs=3, max_num_batched_tokens=128, enable_chunked_prefill=True),
        parallel_config=SimpleNamespace(
            data_parallel_size=1, prefill_context_parallel_size=2, tensor_parallel_size=2, enable_expert_parallel=True
        ),
    )
    layers = AscendDecoderReplayLayers(4, Mock(), [])
    layers.sequence_parallel = True
    monkeypatch.setattr(vllm_v1_utils, "PIN_MEMORY", False)
    state = replay_mod.DecoderReplayState(config, layers, torch.device("cpu"))
    state.slots = torch.empty(1, 128, dtype=torch.long)
    state.keeps_rows[1] = True
    group = SimpleNamespace(world_size=2, rank_in_group=pcp_rank, device_group=None)
    monkeypatch.setattr(replay_mod, "get_pcp_group", lambda: group)
    monkeypatch.setattr(
        replay_mod, "get_tp_group", lambda: SimpleNamespace(world_size=2, rank_in_group=1, device_group=None)
    )
    monkeypatch.setattr(replay_mod, "get_cos_and_sin_dsa", Mock(return_value=None))
    monkeypatch.setattr(replay_mod, "get_mrv2_in_profile_run", lambda: False)
    builder = Mock()
    main, producer, task = Mock(), Mock(), Mock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda: main)
    monkeypatch.setattr(torch.npu, "stream", lambda stream: nullcontext())
    builder.defer_device_metadata.return_value = nullcontext()
    builder.take_device_metadata_tasks.return_value = [task] if defer else []
    state.builders = [(0, ["swa"], builder)]
    state.prepare(
        replay_mod.DecoderReplayInputs(
            local,
            (),
            torch.empty(0),
            [],
            torch.zeros(local.num_reqs, dtype=torch.int32),
            ctx,
            pcp_manager=manager,
            global_replay_start=torch.tensor([0, 170, 30], dtype=torch.int32),
            metadata_producer_stream=producer if defer else None,
        ),
        CUDAGraphMode.NONE,
    )

    main.wait_stream.assert_not_called()
    if defer:
        producer.wait_stream.assert_called_once_with(main)
        task.run.assert_called_once_with()
        main.wait_event.assert_not_called()
        state.wait_for_metadata()
        main.wait_event.assert_called_once_with(producer.record_event.return_value)

    # Canonical paired PCP chunks of the retained [2, 4, 5] query lengths.
    ids = [[0, 1, 62, 65, 66, 67], [0, 1, 63, 64, 68, 69, 70]][pcp_rank]
    reqs = [[0, 1, 1, 2], [0, 1, 1, 2, 2]][pcp_rank]
    expected_offsets = [[0, 2, 3, 4, 6], [0, 2, 3, 4, 6, 7]][pcp_rank]
    common = builder.build.call_args.args[1]
    # The replay segments index the compact batch, including both copies of the decode request.
    context = common.pcp_context
    segments = context.segments_by_rank[pcp_rank]
    compact_ids = torch.cat([context.global_batch.input_ids[s.global_batch_slice] for s in segments])
    assert torch.equal(compact_ids, global_batch.input_ids[ids])
    assert common.num_input_tokens == 8
    assert common.query_start_loc.tolist() == expected_offsets
    assert common.query_start_loc_cpu.tolist() == expected_offsets
    assert common.block_table_tensor[:, 0].tolist() == [int(tables[0][r, 0]) for r in reqs]
    expected_lens = [[92, 191, 194, 30], [92, 192, 193, 32, 33]][pcp_rank]
    assert common.seq_lens.tolist() == expected_lens
    assert common.seq_lens_cpu.tolist() == [int(global_batch.seq_lens_np[0]), *expected_lens[1:]]
    assert common.replay_start.tolist() == [[87, 190, 190, 30], [87, 190, 190, 30, 30]][pcp_rank]
    assert common.positions[: len(ids)].tolist() == global_batch.positions[ids].tolist()
    assert layers.sp_replay_input_ids is not None
    assert layers.sp_replay_input_ids.tolist() == global_batch.input_ids[ids[4:]].tolist() + [0] * (8 - len(ids))
    assert common.is_prefilling.tolist() == [False] + [True] * (common.num_reqs - 1)
    # Replicated decode has two query copies and exactly one cache writer.
    combined = common.slot_mapping.view(2, 8)
    assert combined[0].tolist() == [500, 501, 562, 565, 566, 567, -1, -1]
    assert combined[1].tolist() == [-1, -1, 563, 564, 568, 569, 570, -1]
    assert combined.flatten()[common.pcp_context.hidden_restore_idx].tolist() == [500, 501, *range(562, 571)]


@pytest.mark.parametrize(
    "pcp,shards,expected",
    [
        (1, 1, [([6], [0, 1, 10, 11, 12, 13], [6], [0, 1, 2, 3, 4, 5])]),
        (
            1,
            2,
            [
                ([2, 0], [0, 1], [2, 1], [0, 1, 2]),
                ([1, 3], [3, 4, 5, 6], [0, 3], [0, 1, 2]),
            ],
        ),
        (
            2,
            1,
            [
                ([3, 2], [0, 1, 7, 5, 6], [3, 1], [0, 1, 3, 2]),
                ([1, 2], [7, 0, 1], [2, 2], [2, 3, 0, 1]),
            ],
        ),
    ],
)
def test_replicated_decode_and_prefill_tail_wire_order(pcp, shards, expected):
    # [d0, d1, p0, ..., p11] -> [d0, d1, p8, p9, p10, p11].
    offsets, kept = np.array([0, 2, 14]), np.array([2, 4])
    rows = torch.tensor([0, 1, 10, 11, 12, 13])
    layout = None
    if pcp > 1:
        manager = PCPManager(pcp, 0, rows.device, shard_decode_requests=False)
        layout = PCPReplayLayout.build(manager, offsets, kept, np.array([False, True]), shards)
    original_width, compact_width = (8, 4) if layout else (14, 6)
    for rank, peer_order in enumerate(expected):
        (plan,) = build_replay_exchange_plans(
            offsets, np.array([0, 2, 6]), original_width, compact_width, shards, rank, rows, None, layout
        )
        recv_rows = torch.arange(plan.target_width)[plan.recv_rows]
        assert (plan.send_counts, plan.send_rows.tolist(), plan.recv_counts, recv_rows.tolist()) == peer_order


def test_replicated_decode_and_prefill_two_hop_wire_order():
    offsets, kept = np.array([0, 2, 14]), np.array([2, 4])
    manager = PCPManager(2, 0, torch.device("cpu"), shard_decode_requests=False)
    layout = PCPReplayLayout.build(manager, offsets, kept, np.array([False, True]), 2)
    # Rank 1 receives p11 from itself and p8 from rank 3, then writes them to [1, 0].
    expected = [
        ([2, 0], [0, 1], [2, 0], [2, 0], [0, 1]),
        ([1, 2], [3, 1, 2], [1, 1], [0, 2], [1, 0]),
        ([0, 2], [0, 1], [0, 2], [2, 0], [0, 1]),
        ([1, 0], [3], [2, 0], [0, 2], [0, 1]),
    ]
    for rank, (sent, rows, received, local, final_rows) in enumerate(expected):
        pcp, tp = build_replay_exchange_plans(offsets, layout.offsets, 8, 4, 2, rank, torch.empty(0), None, layout)
        assert (pcp.send_counts, pcp.send_rows.tolist(), pcp.recv_counts) == (sent, rows, received)
        assert pcp.recv_rows == slice(0, 2)
        assert tp.source_width == pcp.target_width == 2
        assert tp.send_counts == tp.recv_counts == local
        assert tp.send_rows.tolist() == [0, 1]
        assert tp.recv_rows.tolist() == final_rows


def test_4096_to_128_two_hop_plan():
    manager = PCPManager(2, 0, torch.device("cpu"), shard_decode_requests=True)
    offsets, kept, prefill = np.array([0, 4096]), np.array([128]), np.array([True])
    layout = PCPReplayLayout.build(manager, offsets, kept, prefill, 8)
    for rank in range(16):
        pcp, tp = build_replay_exchange_plans(
            offsets, layout.offsets, 2048, layout.width, 8, rank, torch.empty(0), None, layout
        )
        mid_width = 64 if rank % 8 == 7 else 0
        assert pcp.source_width == 256 and tp.target_width == 8
        assert pcp.target_width == tp.source_width == mid_width
        assert pcp.send_counts == ([64, 64] if rank == 7 else [0, 0])
        assert pcp.recv_counts == [mid_width, 0]
        assert pcp.recv_rows == slice(0, mid_width)
        assert tp.send_counts == [mid_width // 8] * 8
        assert tp.recv_counts == [0] * 7 + [8]


def _distributed_replay_worker(rank, init_method, dp_size, tp_size, sp):
    world_size = dp_size * PCP_SIZE * tp_size
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=world_size, timeout=timedelta(seconds=45)
    )
    try:
        ranks = np.reshape(np.arange(world_size), (dp_size, PCP_SIZE, tp_size))
        d, p, t = np.unravel_index(rank, ranks.shape)
        tp_groups = [[dist.new_group(group.tolist()) for group in replica] for replica in ranks]
        pcp_groups = [[dist.new_group(group.tolist()) for group in replica.T] for replica in ranks]
        dp_groups = [[dist.new_group(group.tolist()) for group in replica.T] for replica in ranks.swapaxes(0, 1)]
        tp = SimpleNamespace(
            world_size=tp_size,
            rank_in_group=int(t),
            device_group=tp_groups[d][p],
            all_gather=PCPGroup(tp_groups[d][p], int(t)).all_gather,
        )
        pcp = PCPGroup(pcp_groups[d][t], int(p))
        dp = SimpleNamespace(world_size=dp_size, cpu_group=dp_groups[p][t], rank_in_group=int(d))
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(vllm_v1_utils, "PIN_MEMORY", False)
            patch.setattr(
                torch.Tensor,
                "pin_memory",
                Mock(side_effect=AssertionError("CPU replay must not pin accelerator memory")),
            )
            patch.setattr(replay_mod, "get_dp_group", lambda: dp)
            patch.setattr(replay_mod, "get_pcp_group", lambda: pcp)
            patch.setattr(replay_mod, "get_tp_group", lambda: tp)
            patch.setattr(layers_mod, "get_tp_group", lambda: tp)
            patch.setattr(replay_mod, "should_skip_allreduce_across_dp_group", lambda _: False)
            patch.setattr(replay_mod, "should_skip_dp_coordination", lambda: False)
            patch.setattr(replay_mod, "get_mrv2_in_profile_run", lambda: False)
            patch.setattr(replay_mod.envs, "VLLM_MOE_SKIP_PADDING", True)
            patch.setattr(replay_mod, "gather_replay_batch", _gather_cpu)
            patch.setattr(replay_mod, "get_cos_and_sin_dsa", lambda *args, **kwargs: None)
            config = SimpleNamespace(
                scheduler_config=SimpleNamespace(
                    max_num_seqs=1, max_num_batched_tokens=16, enable_chunked_prefill=True
                ),
                model_config=SimpleNamespace(max_model_len=128, runner_type="generate"),
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=tp_size,
                    enable_expert_parallel=sp,
                    prefill_context_parallel_size=PCP_SIZE,
                    data_parallel_size=dp_size,
                ),
            )
            layers = AscendDecoderReplayLayers(3, Mock(side_effect=lambda h, m, p, i: (h + 1, m + 2)), [])
            layers.sequence_parallel = sp
            state = replay_mod.DecoderReplayState(config, layers, torch.device("cpu"))
            state.slots = torch.empty(1, 16, dtype=torch.int64)
            # The original tails have different owners. Exercise redistributed tails
            # and the alignment boundary where replay ceases to save any rows.
            for window, scenario in (
                (1, "both-trim"),
                (3, "both-trim"),
                (5, "decode-peer"),
                (5, "capped-uneven-prefix"),
                (3, "idle-peer"),
                (7, "both-trim"),
                (8, "both-trim"),
                (15, "both-trim"),
            ):
                _exercise_batch(state, pcp, dp, tp, window, scenario)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="The replay test requires Gloo collectives")
@pytest.mark.parametrize("dp_size,tp_size,sp", [(2, 1, False), (1, 2, True), (2, 2, True), (2, 2, False)])
def test_pcp_dp_replay_collectives(tmp_path, dp_size, tp_size, sp):
    mp.spawn(
        _distributed_replay_worker,
        args=((tmp_path / "rendezvous").as_uri(), dp_size, tp_size, sp),
        nprocs=dp_size * PCP_SIZE * tp_size,
    )
