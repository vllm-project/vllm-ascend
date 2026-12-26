# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.v1.worker.gpu.pcp_manager import PCPManager

from vllm_ascend.models.deepseek_v41 import decoder_replay_state as replay_mod
from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers, _exchange_replay_rows
from vllm_ascend.models.deepseek_v41.decoder_replay_plan import build_replay_exchange_plans
from vllm_ascend.models.deepseek_v41.engram.model_state import EngramModelState
from vllm_ascend.worker.v2.model_states.default import AscendModelState


@pytest.fixture
def state(monkeypatch):
    monkeypatch.setattr(replay_mod, "get_mrv2_in_profile_run", lambda: False)
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=32),
        cache_config=SimpleNamespace(block_size=2),
        parallel_config=SimpleNamespace(data_parallel_size=1, tensor_parallel_size=1),
    )
    layers = AscendDecoderReplayLayers(2, lambda *states: states, [])
    state = replay_mod.DecoderReplayState(config, layers, torch.device("cpu"))
    state.slots = torch.empty((1, 32), dtype=torch.int64)
    monkeypatch.setattr(state, "_gather", Mock())
    monkeypatch.setattr(state, "_build_metadata", Mock(return_value={}))
    return state


def inputs(*, dummy=False):
    batch = SimpleNamespace(
        num_reqs=3,
        num_tokens_after_padding=16,
        query_start_loc_np=np.array([0, 1, 7, 13], dtype=np.int32),
        is_prefilling_np=np.array([False, True, True]),
        idx_mapping_np=np.array([2, 0, 1]),
        seq_lens_np=np.array([1, 6, 6], dtype=np.int32),
        is_dummy=dummy,
        input_ids=torch.arange(16, dtype=torch.int32) * 7 + 5,
        is_padding=torch.ones(16, dtype=torch.bool) if dummy else torch.arange(16) >= 13,
    )
    return replay_mod.DecoderReplayInputs(batch, (), torch.empty(1, 13), [], torch.zeros(3, dtype=torch.int32))


def test_gather_uses_current_kernel_argument_order(state, monkeypatch):
    gather = Mock()
    monkeypatch.setattr(replay_mod, "gather_replay_batch", gather)
    batch = SimpleNamespace(
        num_reqs=1,
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        seq_lens=torch.tensor([3], dtype=torch.int32),
        positions=torch.arange(3),
    )
    slots = torch.empty((1, 3), dtype=torch.int64)
    encoder_start = torch.zeros(1, dtype=torch.int32)
    replay_mod.DecoderReplayState._gather(
        state, replay_mod.DecoderReplayInputs(batch, (), slots, [], encoder_start), warmup=True
    )

    args = gather.call_args.args
    assert len(args) == 13
    assert args[2] is batch.seq_lens
    assert args[3] is encoder_start
    assert args[4] is batch.positions
    assert args[5] is slots
    assert gather.call_args.kwargs == {"warmup": True}


def test_prefill_trims_but_decode_and_prompt_logprobs_keep_rows(state):
    state.keeps_rows[0] = True
    state.prepare(inputs(), CUDAGraphMode.NONE)
    assert state.num_actual_tokens == 9
    assert state.dropped_before.np[:4].tolist() == [0, 0, 0, 4]
    assert state._build_metadata.call_args.args[1].tolist() == [0, 1, 7, 9]


@pytest.mark.parametrize("original_width", [13, 16])
def test_sp_keeps_all_valid_tokens_when_tp_rounding_erases_savings(state, original_width):
    state.layers.sequence_parallel = True
    state.config.parallel_config.tensor_parallel_size = 8
    state.layers.window = 5
    source = inputs()
    source.batch.num_tokens_after_padding = original_width
    # [1, 6, 6] would keep eleven rows, which needs sixteen execution rows at TP8.
    state.prepare(source, CUDAGraphMode.NONE)
    plan = state._build_replay_plan(source)
    assert plan.num_tokens == original_width and plan.kept_lens.sum() == 13
    assert state.layers.context_factory is None
    state._gather.assert_not_called()


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_sp_replay_plan_aligns_execution_and_preserves_row_ownership(state, monkeypatch, rank, ids_dtype):
    state.layers.sequence_parallel = True
    state.config.parallel_config.tensor_parallel_size = 2
    monkeypatch.setattr(
        replay_mod, "get_tp_group", lambda: SimpleNamespace(world_size=2, rank_in_group=rank, device_group=None)
    )
    source = inputs()
    source.batch.input_ids = source.batch.input_ids.to(ids_dtype)
    state.rows[:6].fill_(-1)

    def gather(*args, **kwargs):
        state.rows[:6] = torch.tensor([0, 5, 6, 11, 12, 0])

    state._gather.side_effect = gather
    state.prepare(source, CUDAGraphMode.NONE)
    assert state.num_actual_tokens == 5
    assert state.num_tokens == 6
    assert state.layers.exchange_plans[0].source_width == 8
    assert state.layers.exchange_plans[0].target_width == 3
    assert state.layers.exchange_plans[0].send_rows.tolist() == ([0, 5, 6] if rank == 0 else [3, 4])
    assert state._build_metadata.call_args.args[1].tolist() == [0, 1, 3, 5]
    assert state.layers.sp_replay_input_ids.tolist() == ([5, 40, 47] if rank == 0 else [82, 89, 0])
    assert state.layers.sp_replay_input_ids.dtype == source.batch.input_ids.dtype
    assert state.original_padding is source.batch.is_padding

    previous_plan = state.layers.exchange_plans

    # An unchanged or captured batch must not reuse the preceding SP plan.
    state.keeps_rows[:] = True
    state.prepare(inputs(), CUDAGraphMode.NONE)
    assert not state.layers.exchange_plans
    assert state.layers.rows is None
    assert state.layers.sp_replay_input_ids is None
    assert state.original_padding is None
    state.layers.exchange_plans = previous_plan
    state.layers.sp_replay_input_ids = torch.ones(3, dtype=torch.int32)
    state.original_padding = source.batch.is_padding
    state.prepare(inputs(), CUDAGraphMode.FULL, for_capture=True)
    assert not state.layers.exchange_plans
    assert state.layers.sp_replay_input_ids is None
    assert state.original_padding is None


@pytest.mark.parametrize("rank", [0, 1])
def test_sp_replay_keeps_adaptive_verification_prefix(state, monkeypatch, rank):
    state.layers.sequence_parallel = True
    state.config.parallel_config.tensor_parallel_size = 2
    state.config.model_config = SimpleNamespace(max_model_len=128)
    monkeypatch.setattr(
        replay_mod, "get_tp_group", lambda: SimpleNamespace(world_size=2, rank_in_group=rank, device_group=None)
    )
    monkeypatch.setattr(replay_mod, "get_cos_and_sin_dsa", Mock(return_value=None))
    monkeypatch.delattr(state, "_build_metadata")
    builder = Mock()
    builder.take_device_metadata_tasks.return_value = ()
    state.builders = [(0, ["decoder.swa_cache"], builder)]

    # Both layouts admit eight drafts across three verification requests.
    # The SP boundary at row 9 is in the third request on the host and the second on device.
    batch = SimpleNamespace(
        num_reqs=4,
        num_tokens_after_padding=18,
        num_scheduled_tokens=np.array([6, 6, 6, 7], dtype=np.int32),
        query_start_loc_np=np.array([0, 4, 8, 11, 18], dtype=np.int32),
        query_start_loc=torch.tensor([0, 6, 10, 11, 18], dtype=torch.int32),
        is_prefilling_np=np.array([False, False, False, True]),
        idx_mapping_np=np.arange(4),
        seq_lens_np=np.array([106, 106, 106, 7], dtype=np.int32),
        seq_lens=torch.tensor([106, 104, 101, 7], dtype=torch.int32),
        max_query_len=None,
        attn_state=None,
        is_dummy=False,
        input_ids=torch.arange(18, dtype=torch.int32) + 100,
        is_padding=torch.zeros(18, dtype=torch.bool),
    )

    def gather(inputs):
        query = inputs.batch.query_start_loc
        kept_offsets = query - state.dropped_before.gpu[: query.numel()]
        state.offsets[: query.numel()].copy_(kept_offsets)
        kept_rows = torch.cat([torch.arange(end - length, end) for end, length in zip(query[1:], kept_offsets.diff())])
        state.rows[: kept_rows.numel()].copy_(kept_rows)

    state._gather.side_effect = gather
    replay_inputs = replay_mod.DecoderReplayInputs(
        batch, (torch.zeros(4, 1),), torch.empty(1, 18), [], torch.zeros(4, dtype=torch.int32)
    )
    state.prepare(replay_inputs, CUDAGraphMode.NONE)

    assert state.dropped_before.np.tolist() == [0, 0, 0, 0, 5]
    assert state.num_actual_tokens == 13
    assert state.num_tokens == 14
    (sp_plan,) = state.layers.exchange_plans
    assert sp_plan.send_counts == ([7, 2] if rank == 0 else [0, 4])
    assert sp_plan.recv_counts == ([7, 0] if rank == 0 else [2, 4])
    assert sp_plan.send_rows.tolist() == (list(range(9)) if rank == 0 else [0, 1, 7, 8])
    assert state.layers.sp_replay_input_ids.tolist() == (
        list(range(100, 107)) if rank == 0 else [107, 108, 109, 110, 116, 117, 0]
    )
    common = builder.build.call_args.args[1]
    assert common.query_start_loc_cpu.tolist() == [0, 4, 8, 11, 13]
    assert common.query_start_loc.tolist() == [0, 6, 10, 11, 13]
    assert common.max_query_len == 6


@pytest.mark.parametrize("has_tasks", [False, True])
@pytest.mark.parametrize("task_fails", [False, True])
def test_compact_metadata_orders_production_and_first_consumption(state, monkeypatch, has_tasks, task_fails):
    calls = Mock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda: calls.main)

    @contextmanager
    def producer_scope(stream):
        assert stream is calls.producer
        calls.enter_producer()
        yield

    monkeypatch.setattr(torch.npu, "stream", producer_scope)
    metadata = {"swa": object()}

    def run():
        calls.run()
        if task_fails:
            raise RuntimeError("planner failed")

    slots = torch.zeros(1, 2, dtype=torch.long)

    def build(*args, tasks, gathered_slots):
        assert gathered_slots is slots
        if has_tasks:
            tasks.append(SimpleNamespace(run=run))
        return metadata

    monkeypatch.setattr(state, "_build_metadata", build)
    if has_tasks and task_fails:
        with pytest.raises(RuntimeError, match="planner failed"):
            state._submit_compact_metadata(
                replace(inputs(), metadata_producer_stream=calls.producer),
                np.array([0, 1]),
                gathered_slots=slots,
            )
        calls.main.wait_stream.assert_called_once_with(calls.producer)
        calls.producer.record_event.assert_not_called()
        assert state.metadata_ready is None
        return

    state._submit_compact_metadata(
        replace(inputs(), metadata_producer_stream=calls.producer), np.array([0, 1]), gathered_slots=slots
    )
    assert state.metadata is metadata
    if has_tasks:
        assert [call[0] for call in calls.mock_calls] == [
            "producer.wait_stream",
            "enter_producer",
            "run",
            "producer.record_event",
        ]
        calls.producer.wait_stream.assert_called_once_with(calls.main)
        calls.main.wait_event.assert_not_called()
        state.wait_for_metadata()
        state.wait_for_metadata()
        calls.main.wait_event.assert_called_once_with(calls.producer.record_event.return_value)
    else:
        assert not calls.mock_calls
    assert state.metadata_ready is None


@pytest.mark.parametrize("n, length, width", [(4, 256, 256), (2, 300, 128)])
@pytest.mark.parametrize("rank", [0, 1])
def test_non_sp_pcp_compares_local_widths(state, n, length, width, rank):
    state.layers.window = 128
    manager = PCPManager(2, rank, torch.device("cpu"), shard_decode_requests=True)
    global_batch = SimpleNamespace(
        num_reqs=n,
        query_start_loc_np=np.arange(n + 1, dtype=np.int32) * length,
        prefill_runs_as_decode_np=None,
        is_prefilling_np=np.ones(n, dtype=bool),
        idx_mapping_np=np.arange(n),
    )
    source = replace(
        inputs(),
        batch=SimpleNamespace(is_dummy=False, num_tokens_after_padding=n * length // 2),
        pcp_context=SimpleNamespace(global_batch=global_batch),
        pcp_manager=manager,
    )
    plan = state._build_pcp_plan(source)
    assert plan.num_tokens == width
    assert plan.kept_lens.sum() == width


@pytest.mark.parametrize("rank", range(8))
def test_pcp_short_cold_prefill_shrinks_each_rank(state, rank):
    state.layers.window = 128
    manager = PCPManager(8, rank, torch.device("cpu"), shard_decode_requests=False)
    global_batch = SimpleNamespace(
        num_reqs=1,
        query_start_loc_np=np.array([0, 129], dtype=np.int32),
        seq_lens_np=np.array([129], dtype=np.int32),
        prefill_runs_as_decode_np=None,
        is_prefilling_np=np.array([True]),
        idx_mapping_np=np.array([0], dtype=np.int32),
    )
    source = replace(
        inputs(),
        batch=SimpleNamespace(is_dummy=False, num_tokens_after_padding=18),
        pcp_context=SimpleNamespace(global_batch=global_batch),
        pcp_manager=manager,
    )
    # All eight ranks can compact now that replay redistributes the 128 retained rows.
    plan = state._build_pcp_plan(source)
    assert plan.num_tokens == 16
    assert plan.kept_lens.sum() == 16


@pytest.mark.parametrize("world,rank", [(p, r) for p in (2, 4) for r in range(p)])
def test_pcp_prefix_hit_prepare_keeps_window_and_history_floor(state, monkeypatch, world, rank):
    query_len = 2 * world
    batch = SimpleNamespace(
        num_reqs=1,
        query_start_loc_np=np.array([0, query_len], dtype=np.int32),
        seq_lens_np=np.array([16], dtype=np.int32),
        prefill_runs_as_decode_np=None,
        is_prefilling_np=np.array([True]),
        idx_mapping_np=np.array([0], dtype=np.int32),
    )
    source = replace(
        inputs(),
        batch=SimpleNamespace(is_dummy=False, num_reqs=2, num_tokens_after_padding=2, query_start_loc_np=np.arange(3)),
        pcp_context=SimpleNamespace(global_batch=batch),
        pcp_manager=PCPManager(world, rank, torch.device("cpu"), shard_decode_requests=False),
    )
    compact = Mock()
    monkeypatch.setattr(state, "_prepare_compact_replay", compact)
    state.prepare(source, CUDAGraphMode.NONE)
    plan = compact.call_args.args[1]
    layout = plan.pcp_layout
    assert layout.global_rows().tolist() == [query_len - 2, query_len - 1]
    assert plan.num_tokens == 1
    assert state.num_actual_tokens == (1 if rank < 2 else 0)
    lengths, _, seq_lens, (lookback, tail_offsets), _ = state._pcp_local_queries(batch, layout, rank, plan.kept_lens)
    if state.num_actual_tokens:
        assert tail_offsets.tolist() == [1 - rank]
        assert (seq_lens - lengths - lookback).tolist() == [14]
    else:
        assert seq_lens.tolist() == [0]


@pytest.mark.parametrize("prompt_logprob_reqs", [0, 1, 15])
def test_pcp_prefix_hit_keeps_global_window_with_local_padding(state, monkeypatch, prompt_logprob_reqs):
    # PCP4 gives each rank 64 rows per original query and 32 per trimmed query.
    num_reqs, query_len, chunk_len = 16, 256, 32
    prefix_len = 16384 - query_len
    request_ids: np.ndarray = np.arange(num_reqs, dtype=np.int32)
    local_width = num_reqs * 2 * chunk_len
    state.config.parallel_config.prefill_context_parallel_size = 4
    state.config.scheduler_config.max_num_seqs = num_reqs
    state.config.scheduler_config.max_num_batched_tokens = num_reqs * query_len
    state.layers.window = 128
    state = replay_mod.DecoderReplayState(state.config, state.layers, torch.device("cpu"))
    state.keeps_rows[:prompt_logprob_reqs] = True
    state.slots = torch.empty((1, num_reqs * query_len), dtype=torch.int64)
    compact = Mock()
    monkeypatch.setattr(state, "_prepare_compact_replay", compact)

    local_batch = SimpleNamespace(
        num_reqs=2 * num_reqs,
        is_dummy=False,
        num_tokens_after_padding=local_width,
        query_start_loc_np=np.arange(2 * num_reqs + 1, dtype=np.int32) * chunk_len,
        seq_lens_np=np.tile([prefix_len + chunk_len, prefix_len + query_len], num_reqs),
        idx_mapping_np=np.repeat(request_ids, 2),
    )
    global_batch = SimpleNamespace(
        num_reqs=num_reqs,
        query_start_loc_np=np.arange(num_reqs + 1, dtype=np.int32) * query_len,
        seq_lens_np=np.full(num_reqs, prefix_len + query_len, dtype=np.int32),
        prefill_runs_as_decode_np=None,
        is_prefilling_np=np.ones(num_reqs, dtype=np.bool_),
        idx_mapping_np=request_ids,
    )
    replay_inputs = replay_mod.DecoderReplayInputs(
        local_batch,
        (),
        state.slots,
        [],
        torch.zeros(local_batch.num_reqs, dtype=torch.int32),
        SimpleNamespace(global_batch=global_batch),
        pcp_manager=PCPManager(4, 0, torch.device("cpu"), shard_decode_requests=False),
    )

    state.prepare(replay_inputs, CUDAGraphMode.NONE)

    plan = compact.call_args.args[1]
    assert plan.pcp_layout.kept.tolist() == [query_len] * prompt_logprob_reqs + [128] * (num_reqs - prompt_logprob_reqs)
    assert state.num_actual_tokens == plan.num_tokens == (num_reqs + prompt_logprob_reqs) * chunk_len
    assert plan.num_tokens <= local_width


def test_pcp_decoder_replay_keeps_prompt_logprob_rows(state):
    state.keeps_rows[0] = True
    local_batch = SimpleNamespace(num_reqs=1, num_tokens_after_padding=4, is_dummy=False)
    global_batch = SimpleNamespace(
        num_reqs=1,
        query_start_loc_np=np.array([0, 8], dtype=np.int32),
        prefill_runs_as_decode_np=None,
        is_prefilling_np=np.array([True]),
        idx_mapping_np=np.array([0], dtype=np.int32),
    )
    replay_inputs = replay_mod.DecoderReplayInputs(
        local_batch,
        (),
        torch.empty(1, 8),
        [],
        torch.zeros(1, dtype=torch.int32),
        SimpleNamespace(global_batch=global_batch),
    )
    assert state._build_pcp_plan(replay_inputs) is None


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("rank", [0, 1])
def test_pcp_prefix_hit_compacts_at_equal_tp_aligned_width(state, cached, rank):
    # A replicated decode has history in both cases. Only the trimmed prefill
    # can require a new replay floor. Both layouts occupy four rows after TP padding.
    state.layers.window = 1
    state.layers.sequence_parallel = True
    state.config.parallel_config.tensor_parallel_size = 4
    global_batch = SimpleNamespace(
        num_reqs=2,
        query_start_loc_np=np.array([0, 1, 5], dtype=np.int32),
        seq_lens_np=np.array([21, 16 if cached else 4], dtype=np.int32),
        prefill_runs_as_decode_np=None,
        is_prefilling_np=np.array([False, True]),
        idx_mapping_np=np.arange(2),
    )
    source = replace(
        inputs(),
        batch=SimpleNamespace(is_dummy=False, num_tokens_after_padding=4),
        pcp_context=SimpleNamespace(global_batch=global_batch),
        pcp_manager=PCPManager(2, rank, torch.device("cpu"), shard_decode_requests=False),
    )
    plan = state._build_pcp_plan(source)
    if cached:
        assert plan is not None and plan.num_tokens == 4
        assert plan.pcp_layout.global_rows().tolist() == [0, 4]
        assert plan.kept_lens.sum() == (2 if rank == 0 else 1)
    else:
        assert plan is None


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("shards", [1, 2])
def test_pcp_mixed_tail_stays_within_original_sp_width(state, cached, shards):
    # PCP0 owns the four decode rows. Repartitioning the 128-row tail into
    # equal 32-row shards would grow its execution width from 34 to 36.
    state.layers.window = 128
    state.layers.sequence_parallel = shards > 1
    state.config.parallel_config.tensor_parallel_size = 2
    pcp_group, tp_group = Mock(), Mock()
    offsets = np.array([0, 4, 133], dtype=np.int32)
    batch = SimpleNamespace(
        num_reqs=2,
        query_start_loc_np=offsets,
        seq_lens_np=np.array([20, 1024 if cached else 129], dtype=np.int32),
        prefill_runs_as_decode_np=None,
        is_prefilling_np=np.array([False, True]),
        idx_mapping_np=np.arange(2),
    )
    # Original PCP chunks have 17 rows. Dropping prefill row 4 leaves
    # [30, 34, 34, 34] valid rows, with all four decode rows still on PCP0.
    expected = [
        [*range(4), *range(5, 21), *range(123, 133)],
        [*range(21, 38), *range(106, 123)],
        [*range(38, 55), *range(89, 106)],
        list(range(55, 89)),
    ]
    for rank, wanted in enumerate(expected):
        source = replace(
            inputs(),
            batch=SimpleNamespace(is_dummy=False, num_tokens_after_padding=34),
            pcp_context=SimpleNamespace(global_batch=batch),
            pcp_manager=PCPManager(4, rank, torch.device("cpu"), shard_decode_requests=True),
        )
        plan = state._build_pcp_plan(source)
        if not cached:
            assert plan is None
            continue
        assert plan.num_tokens == 34
        assert plan.kept_lens.sum() == len(wanted)
        layout = plan.pcp_layout
        gather, writers, restore = layout.gathered_layout()
        rows = layout.global_rows()
        assert rows.tolist() == [*range(4), *range(5, 133)]
        assert rows[gather[restore]].tolist() == rows.tolist()
        assert writers.sum() == len(rows)
        assert rows[gather.reshape(4, 34)[rank, : len(wanted)]].tolist() == wanted
        for lane in range(shards):
            plans = build_replay_exchange_plans(
                offsets,
                layout.offsets,
                34,
                34,
                shards,
                shards * rank + lane,
                torch.empty(0),
                tp_group,
                layout,
                pcp_group,
            )
            pcp = plans[0]
            assert pcp.group is None
            # Tag the original local rows 1..34. On PCP0 row 5 is dropped and
            # rows 32..34 are padding. The reverse hop restores those slots as zero.
            original = torch.arange(1, 35).chunk(shards)[lane]
            retained = original[(original != 5) & (original <= 31)] if rank == 0 else original
            (packed,) = _exchange_replay_rows(pcp, [original])
            assert packed.tolist() == retained.tolist() + [0] * (pcp.target_width - len(retained))
            (restored,) = _exchange_replay_rows(pcp, [packed], reverse=True)
            assert torch.equal(restored, torch.where(torch.isin(original, retained), original, 0))
            if shards == 1:
                continue
            _, tp = plans
            assert tp.group is tp_group
            # PCP owners stay fixed. Only PCP0 needs to move a row across TP:
            # its second shard supplies the missing 17th row of its first shard.
            count = (16, 14)[lane] if rank == 0 else 17
            assert pcp.send_counts == pcp.recv_counts == [count if peer == rank else 0 for peer in range(4)]
            if rank == 0:
                assert tp.send_counts == ([16, 0], [1, 13])[lane]
                assert tp.recv_counts == ([16, 1], [0, 13])[lane]
            else:
                assert tp.send_counts == tp.recv_counts == ([17, 0], [0, 17])[lane]


def test_lazy_decoder_replay_builder_uses_current_config(state, monkeypatch):
    class Backend:
        def get_builder_cls(self):
            assert get_current_vllm_config() is state.config
            return object

    monkeypatch.setattr(replay_mod, "is_circular_kv_cache_spec", lambda spec: False)
    state.slots = None
    group = SimpleNamespace(kv_cache_spec=object(), backend=Backend())
    replay_inputs = inputs()
    replay_inputs = replay_mod.DecoderReplayInputs(
        replay_inputs.batch,
        replay_inputs.block_tables,
        replay_inputs.slot_mappings,
        [[group]],
        replay_inputs.encoder_replay_start,
    )
    state.prepare(replay_inputs, CUDAGraphMode.FULL)
    state._gather.assert_called_once()


def test_decoder_replay_builder_prepares_pcp_rope(state, monkeypatch):
    prepared = Mock()

    class Builder:
        def __init__(self, *args):
            pass

        def prepare_source_rope(self):
            prepared()

    monkeypatch.setattr(replay_mod, "AscendDSAV41MetadataBuilder", Builder)
    monkeypatch.setattr(replay_mod, "is_circular_kv_cache_spec", lambda spec: False)
    state.slots = None
    group = SimpleNamespace(
        kv_cache_spec=object(),
        layer_names=["decoder.swa_cache"],
        backend=SimpleNamespace(get_builder_cls=lambda: Builder),
    )
    replay_inputs = replay_mod.DecoderReplayInputs(inputs().batch, (), torch.empty(1, 13), [[group]], torch.zeros(3))
    state._initialize(replay_inputs)
    prepared.assert_called_once_with()


@pytest.mark.parametrize("world", [1, 2, 16])
@pytest.mark.parametrize("num_reqs,actual_tokens", [(0, 0), (1, 0), (1, 2)])
@pytest.mark.parametrize("batch_max_query_len", [0, 4])
def test_replay_metadata_preserves_pcp_layout_contract(
    state, monkeypatch, actual_tokens, world, num_reqs, batch_max_query_len
):
    state.num_tokens = 2
    state.num_actual_tokens = actual_tokens
    state.replay_pcp_context = SimpleNamespace(global_batch=object()) if world > 1 else None
    state.config.model_config = SimpleNamespace(max_model_len=16)
    state.slots = torch.arange(64).reshape(2, 32)
    offsets = np.array([0, actual_tokens][: num_reqs + 1], dtype=np.int32)
    state.offsets[: num_reqs + 1] = torch.from_numpy(offsets)
    monkeypatch.setattr(replay_mod, "get_cos_and_sin_dsa", lambda *args, **kwargs: None)
    slots = state.slots[:, :2].repeat(1, world) if world > 1 else None
    metadata = object()

    def build(prefix, common, **kwargs):
        # Exercise the same layout guard as the real PCP attention builder.
        # Gathered slots are invalid unless the common metadata owns a context,
        # including on ranks with no retained suffix queries.
        assert common.pcp_partitioned == (world > 1)
        assert common.pcp_context is state.replay_pcp_context
        assert common.pcp_cache_group_idx == (1 if world > 1 else None)
        assert kwargs.get("build_compressor_metadata", True) == (world == 1)
        assert common.slot_mapping.tolist() == [32, 33] * world
        if world == 1:
            assert common.slot_mapping.data_ptr() == state.slots[1].data_ptr()
        assert common.num_actual_tokens == actual_tokens
        assert common.num_input_tokens == 2
        assert common.num_reqs == num_reqs
        assert common.max_query_len == max(actual_tokens, batch_max_query_len)
        return metadata

    state.builders = [(1, ["decoder.swa_cache"], SimpleNamespace(build=build, take_device_metadata_tasks=lambda: []))]
    batch = SimpleNamespace(
        num_reqs=num_reqs,
        num_scheduled_tokens=np.array([8], dtype=np.int32),
        seq_lens=torch.tensor([8], dtype=torch.int32),
        seq_lens_np=np.array([8], dtype=np.int32),
        max_query_len=batch_max_query_len,
        attn_state=None,
        is_prefilling_np=np.array([True]),
    )
    replay_inputs = replay_mod.DecoderReplayInputs(
        batch, (torch.zeros(1, 1), torch.zeros(1, 1)), state.slots, [], torch.zeros(1)
    )
    result = replay_mod.DecoderReplayState._build_metadata(state, replay_inputs, offsets, gathered_slots=slots)
    assert result["decoder.swa_cache"] is metadata


@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE])
def test_graph_step_clears_previous_replay(state, mode):
    state.layers.rows = torch.arange(2)
    state.layers.num_actual_rows = 2
    state.layers.context_factory = state.forward_context
    state.pcp_padding = torch.ones(4, dtype=torch.bool)
    state.prepare(inputs(), mode)
    assert state.layers.rows is None
    assert state.layers.num_actual_rows == 0
    assert state.layers.context_factory is None
    assert state.pcp_padding is None
    state._gather.assert_not_called()


def test_failed_prepare_waits_for_previous_metadata_and_keeps_replay_inactive(state, monkeypatch):
    source = inputs()
    state.prepare(source, CUDAGraphMode.NONE)
    event, stream = Mock(), Mock()
    state.metadata_ready = event
    monkeypatch.setattr(torch.npu, "current_stream", lambda: stream)

    def fail_build(*args, **kwargs):
        stream.wait_event.assert_called_once_with(event)
        assert state.layers.context_factory is None
        assert state.layers.rows is None
        raise RuntimeError("metadata build failed")

    state._build_metadata.side_effect = fail_build
    with pytest.raises(RuntimeError, match="metadata build failed"):
        state.prepare(source, CUDAGraphMode.NONE)
    assert state.metadata_ready is None
    assert state.layers.context_factory is None


def test_default_model_state_sets_and_clears_replay_rows(state):
    runner = AscendModelState.__new__(AscendModelState)
    runner.decoder_replay = state.layers
    runner.vllm_config = state.config
    runner._decoder_replay_builders = [object()]
    runner._decoder_replay_common_metadata = {0: object()}
    runner._decoder_replay_rows = state.rows
    runner._decoder_replay_offsets = SimpleNamespace(np=np.empty(4, dtype=np.int32))
    runner._decoder_replay_dropped_before = state.dropped_before
    runner.prompt_logprobs_worker = None
    runner._build_decoder_replay_metadata = Mock(return_value={"swa": object()})
    batch = inputs().batch
    batch.num_tokens = int(batch.query_start_loc_np[-1])
    runner._prepare_decoder_replay(batch, CUDAGraphMode.NONE, [], None)
    assert state.layers.context_factory == runner._decoder_replay_context
    assert state.layers.rows.data_ptr() == state.rows.data_ptr()
    assert state.layers.rows.numel() == state.layers.num_actual_rows == 5
    runner._prepare_decoder_replay(batch, CUDAGraphMode.FULL, [], None)
    assert state.layers.context_factory is None


@pytest.mark.parametrize("capture,profile", [(True, False), (False, True)])
def test_capture_and_profile_do_not_prepare_replay(state, monkeypatch, capture, profile):
    monkeypatch.setattr(replay_mod, "get_mrv2_in_profile_run", lambda: profile)
    state.prepare(inputs(), CUDAGraphMode.NONE, for_capture=capture)
    assert state.layers.context_factory is None
    state._gather.assert_not_called()


def test_idle_dp_rank_participates_when_peer_trims(state, monkeypatch):
    state.config.parallel_config.data_parallel_size = 2
    monkeypatch.setattr(replay_mod, "should_skip_allreduce_across_dp_group", lambda config: False)
    monkeypatch.setattr(replay_mod, "should_skip_dp_coordination", lambda: False)
    monkeypatch.setattr(replay_mod, "get_dp_group", lambda: SimpleNamespace(rank_in_group=0, cpu_group=None))

    def agree(values, group):
        values[:, 1] = torch.tensor([1, 2])

    monkeypatch.setattr(replay_mod.dist, "all_reduce", agree)
    state.prepare(inputs(dummy=True), CUDAGraphMode.NONE)
    assert state.layers.context_factory == state.forward_context
    assert state.layers.rows is None
    assert state.dp_tokens.tolist() == [16, 2]
    assert state.num_actual_tokens == 0
    state._gather.assert_not_called()
    state._build_metadata.assert_not_called()


def test_unsynchronized_dp_does_not_trim(state, monkeypatch):
    state.config.parallel_config.data_parallel_size = 2
    monkeypatch.setattr(replay_mod, "should_skip_allreduce_across_dp_group", lambda config: True)
    state.prepare(inputs(), CUDAGraphMode.NONE)
    assert state.layers.context_factory is None
    state._gather.assert_not_called()


@pytest.fixture
def synchronized_dp(state, monkeypatch):
    state.config.parallel_config.data_parallel_size = 2
    monkeypatch.setattr(replay_mod, "should_skip_allreduce_across_dp_group", lambda config: False)
    monkeypatch.setattr(replay_mod, "should_skip_dp_coordination", lambda: False)
    monkeypatch.setattr(replay_mod, "get_dp_group", lambda: SimpleNamespace(rank_in_group=0, cpu_group=None))

    def agree(values, group):
        values[:, 1] = torch.tensor([1, 2])

    monkeypatch.setattr(replay_mod.dist, "all_reduce", agree)
    return state


@pytest.mark.parametrize("local_tokens", [0, 1, 3])
def test_untrimmed_pcp_rank_keeps_collective_width(synchronized_dp, monkeypatch, local_tokens):
    state = synchronized_dp
    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens_after_padding=4,
        query_start_loc_np=np.array([0, local_tokens], dtype=np.int32),
        is_prefilling_np=np.array([False]),
        idx_mapping_np=np.array([0], dtype=np.int32),
        is_dummy=False,
    )
    context = SimpleNamespace(
        global_batch=SimpleNamespace(
            num_reqs=1,
            query_start_loc_np=np.array([0, 3], dtype=np.int32),
            prefill_runs_as_decode_np=None,
            is_prefilling_np=np.array([False]),
            idx_mapping_np=np.array([0], dtype=np.int32),
        )
    )
    state.prepare(
        replay_mod.DecoderReplayInputs(batch, (), torch.empty(1, 8), [], torch.zeros(1), context),
        CUDAGraphMode.NONE,
    )
    assert state.dp_tokens.tolist() == [4, 2]
    assert state.num_actual_tokens == local_tokens
    assert state.layers.context_factory == state.forward_context
    assert state.layers.rows is None
    state._gather.assert_not_called()
    state._build_metadata.assert_not_called()


def test_dummy_pcp_does_not_need_ownership_indices(synchronized_dp):
    source = inputs(dummy=True)
    source = replay_mod.DecoderReplayInputs(
        source.batch, (), source.slot_mappings, [], source.encoder_replay_start, SimpleNamespace()
    )
    synchronized_dp.prepare(source, CUDAGraphMode.NONE)
    assert synchronized_dp.dp_tokens.tolist() == [16, 2]
    assert synchronized_dp.layers.rows is None
    synchronized_dp._gather.assert_not_called()


def test_skipped_dp_coordination_never_publishes_partial_counts(synchronized_dp, monkeypatch):
    monkeypatch.setattr(replay_mod, "should_skip_dp_coordination", lambda: True)
    reduce = Mock()
    monkeypatch.setattr(replay_mod.dist, "all_reduce", reduce)
    synchronized_dp.prepare(inputs(), CUDAGraphMode.NONE)
    reduce.assert_not_called()
    assert synchronized_dp.dp_tokens is None


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("sequence_parallel", [False, True])
@pytest.mark.parametrize("skip_padding", [False, True])
def test_replay_context_preserves_layout_masks_moe_cursor_and_restores_mc2(
    state, monkeypatch, compact, fail, sequence_parallel, skip_padding
):
    original_padding = torch.tensor([False, True, False, True])
    monkeypatch.setattr(replay_mod.envs, "VLLM_MOE_SKIP_PADDING", skip_padding)
    sharded_padding = sequence_parallel and skip_padding
    state.layers.sequence_parallel = sequence_parallel
    gather_padding = Mock(side_effect=AssertionError("replay metadata must not communicate"))
    monkeypatch.setattr(replay_mod.dist, "all_gather", gather_padding)
    monkeypatch.setattr(replay_mod.dist, "all_to_all_single", gather_padding)
    monkeypatch.setattr(
        replay_mod, "get_tp_group", lambda: SimpleNamespace(world_size=2, rank_in_group=0, device_group=None)
    )
    outer = SimpleNamespace(
        attn_metadata={"original": object()},
        slot_mapping={"original": torch.arange(4)},
        is_padding=original_padding[:2] if sharded_padding else original_padding,
        moe_layer_index=21,
    )
    state.rows[:4] = torch.tensor([0, 2, 99, 99])
    state.num_tokens = 4
    state.num_actual_tokens = 2 if compact else 3
    state.layers.rows = state.rows[:2] if compact else None
    state.original_padding = original_padding if sequence_parallel else None
    state.dp_tokens = torch.tensor([4, 2])
    state.metadata = {"compacted": object()}
    mask = torch.tensor([False, True, False, True, True, False])
    saved_mask = mask.clone()
    monkeypatch.setattr(replay_mod, "get_mc2_mask", lambda: mask)
    replay_mask = mask[:4]
    inner = SimpleNamespace(additional_kwargs={"mc2_mask": replay_mask}, moe_layer_index=0)
    current = [outer]
    monkeypatch.setattr(replay_mod, "get_forward_context", lambda: current[0])

    @contextmanager
    def forward(metadata, config, **kwargs):
        assert metadata is (state.metadata if compact else outer.attn_metadata)
        assert kwargs["slot_mapping"] is (None if compact else outer.slot_mapping)
        assert kwargs["num_tokens_across_dp"].tolist() == [4, 2]
        expected = [False, False, True, True] if compact else original_padding.tolist()
        assert kwargs["is_padding"].tolist() == (expected[:2] if sharded_padding else expected)
        replay_mask.fill_(True)
        current[0] = inner
        try:
            yield
        finally:
            current[0] = outer

    monkeypatch.setattr(replay_mod, "set_forward_context", forward)
    try:
        with state.forward_context():
            assert replay_mask.tolist() == ([True, True, False, False] if compact else [True, False, True, False])
            assert inner.moe_layer_index == 21
            inner.moe_layer_index += 19
            if fail:
                raise RuntimeError("decoder failure")
    except RuntimeError:
        assert fail
    assert current[0] is outer and outer.moe_layer_index == 21
    assert torch.equal(mask, saved_mask)
    assert torch.equal(original_padding, torch.tensor([False, True, False, True]))
    gather_padding.assert_not_called()


def test_untrimmed_sp_peer_keeps_full_mask_before_tp_padding(state, monkeypatch):
    state.layers.sequence_parallel = True
    state.config.parallel_config.tensor_parallel_size = 2
    state.num_tokens = state.num_actual_tokens = 3
    state.original_padding = torch.tensor([False, True, False])
    state.dp_tokens = torch.tensor([4, 3])
    # Rank 1 owns original row 2 and one synthetic SP padding row.
    outer = SimpleNamespace(
        is_padding=torch.tensor([False, True]),
        attn_metadata={},
        slot_mapping={},
        additional_kwargs={},
        moe_layer_index=0,
    )
    mask = torch.tensor([False, True, False, True])
    saved_mask = mask.clone()
    monkeypatch.setattr(replay_mod, "get_mc2_mask", lambda: mask)
    current = [outer]
    monkeypatch.setattr(replay_mod.envs, "VLLM_MOE_SKIP_PADDING", True)
    monkeypatch.setattr(replay_mod, "get_forward_context", lambda: current[0])
    no_gather = Mock(side_effect=AssertionError("SP peer mask is already replicated"))
    monkeypatch.setattr(replay_mod.dist, "all_gather", no_gather)

    @contextmanager
    def forward(metadata, config, **kwargs):
        assert kwargs["is_padding"] is outer.is_padding
        mask[:3].fill_(True)
        mask[3:].fill_(False)
        current[0] = SimpleNamespace(additional_kwargs={"mc2_mask": mask})
        try:
            yield
        finally:
            current[0] = outer

    monkeypatch.setattr(replay_mod, "set_forward_context", forward)
    with state.forward_context():
        assert current[0].additional_kwargs["mc2_mask"].tolist() == [True, False, True, False]
    assert torch.equal(mask, saved_mask)
    no_gather.assert_not_called()


@pytest.mark.parametrize("dp_tokens,width", [(None, 4), (torch.tensor([3, 5]), 8)])
def test_mc2_restores_only_the_aligned_prefix_if_context_entry_fails(state, monkeypatch, dp_tokens, width):
    state.num_tokens = state.num_actual_tokens = 3
    state.dp_tokens = dp_tokens
    state.config.parallel_config.tensor_parallel_size = 4
    mask = torch.zeros(12, dtype=torch.bool)
    outer = SimpleNamespace(is_padding=torch.zeros(3, dtype=torch.bool), attn_metadata={}, slot_mapping={})
    monkeypatch.setattr(replay_mod, "get_forward_context", lambda: outer)
    monkeypatch.setattr(replay_mod, "get_mc2_mask", lambda: mask)

    class FailingContext(nullcontext):
        def __enter__(self):
            mask[:width].fill_(True)
            # An independent write outside the replay view must survive restoration.
            mask[width] = True
            raise RuntimeError("context entry failed")

    monkeypatch.setattr(replay_mod, "set_forward_context", Mock(return_value=FailingContext()))
    with pytest.raises(RuntimeError, match="context entry failed"), state.forward_context():
        pytest.fail("context entry should have failed")
    assert mask.nonzero().flatten().tolist() == [width]


@pytest.mark.parametrize(
    ("sampling_params", "keeps_rows"),
    [
        pytest.param(None, False, id="no-sampling-params"),
        pytest.param(
            SimpleNamespace(prompt_logprobs=None, prompt_logprob_token_ids=None),
            False,
            id="generation",
        ),
        pytest.param(
            SimpleNamespace(prompt_logprobs=0, prompt_logprob_token_ids=None),
            True,
            id="prompt-logprobs",
        ),
        pytest.param(
            SimpleNamespace(
                prompt_logprobs=None,
                prompt_logprob_token_ids=np.array([[1]], dtype=np.int32),
            ),
            True,
            id="target-token-scoring",
        ),
        pytest.param(None, True, id="return-routed-experts"),
    ],
)
def test_request_reuse_refreshes_prompt_scoring_retention(state, monkeypatch, request, sampling_params, keeps_rows):
    monkeypatch.setattr(AscendModelState, "add_request", lambda *args: None)
    model_state = EngramModelState.__new__(EngramModelState)
    model_state.decoder_replay_state = state
    model_state._replay_start_np = np.zeros(4, dtype=np.int32)
    if request.node.callspec.id == "return-routed-experts":
        model_state.vllm_config = SimpleNamespace(aux_output_config=SimpleNamespace(enable_return_routed_experts=True))
    state.keeps_rows[1] = True
    req_data = SimpleNamespace(replay_start=7, sampling_params=sampling_params)
    model_state.add_request(1, req_data)
    assert state.keeps_rows[1] == keeps_rows
    assert model_state._replay_start_np[1] == 7


def test_pcp_tail_only_initializes_consumed_cache_groups(state, monkeypatch):
    initialized = []

    class Builder:
        def __init__(self, spec, names, config, device):
            initialized.append(names)

        def prepare_source_rope(self):
            pass

    monkeypatch.setattr(replay_mod, "AscendDSAV41MetadataBuilder", Builder)
    monkeypatch.setattr(replay_mod, "is_circular_kv_cache_spec", lambda spec: False)
    state.layers.pcp_tail_cache_names = {"tail.swa", "source.long"}
    backend = SimpleNamespace(get_builder_cls=lambda: Builder)
    groups = [
        [SimpleNamespace(kv_cache_spec=object(), layer_names=names, backend=backend)]
        for names in (["early.swa"], ["source.long"], ["early.shared", "tail.swa"])
    ]
    state._initialize(replace(inputs(), attn_groups=groups))
    assert initialized == [["source.long"], ["tail.swa"]]
    assert [group_id for group_id, _, _ in state.builders] == [1, 2]
