# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode, get_current_vllm_config

from vllm_ascend.models.deepseek_v41 import decoder_replay_state as replay_mod
from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers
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


@pytest.mark.parametrize("uses_pcp_replay", [False, True])
def test_only_pcp_compaction_waits_for_batch_producer(state, monkeypatch, uses_pcp_replay):
    producer = object()
    calls = Mock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda: calls.stream)
    monkeypatch.setattr(state, "_prepare_compact_replay", calls.prepare_compact_replay)
    replay_inputs = replace(inputs(), metadata_producer_stream=producer)
    plan = replace(state._build_replay_plan(replay_inputs), uses_pcp_replay=uses_pcp_replay)
    monkeypatch.setattr(state, "_build_replay_plan", lambda _: plan)

    state.prepare(replay_inputs, CUDAGraphMode.NONE)

    calls.prepare_compact_replay.assert_called_once()
    if uses_pcp_replay:
        calls.stream.wait_stream.assert_called_once_with(producer)
        assert calls.mock_calls[0][0] == "stream.wait_stream"
    else:
        calls.stream.wait_stream.assert_not_called()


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

    def build(*args, tasks):
        if has_tasks:
            tasks.append(SimpleNamespace(run=run))
        return metadata

    monkeypatch.setattr(state, "_build_metadata", build)
    if has_tasks and task_fails:
        with pytest.raises(RuntimeError, match="planner failed"):
            state._submit_compact_metadata(inputs(), np.array([0, 1]), calls.producer)
        calls.main.wait_stream.assert_called_once_with(calls.producer)
        calls.producer.record_event.assert_not_called()
        assert state.metadata_ready is None
        return

    state._submit_compact_metadata(inputs(), np.array([0, 1]), calls.producer)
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


@pytest.mark.parametrize(
    ("local_end", "expected_kept"),
    [(4, 0), (8, 2)],
    ids=["owner-before-global-tail", "owner-of-global-tail"],
)
def test_pcp_decoder_replay_keeps_only_original_tail_owners(state, local_end, expected_kept):
    state.config.parallel_config.prefill_context_parallel_size = 2
    local_batch = SimpleNamespace(
        num_reqs=1,
        is_dummy=False,
        num_tokens_after_padding=4,
        query_start_loc_np=np.array([0, 4], dtype=np.int32),
        seq_lens_np=np.array([local_end], dtype=np.int32),
        idx_mapping_np=np.array([0], dtype=np.int32),
    )
    global_batch = SimpleNamespace(
        num_reqs=1,
        query_start_loc_np=np.array([0, 8], dtype=np.int32),
        seq_lens_np=np.array([8], dtype=np.int32),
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
    kept_lens, padded, replay_start = state._pcp_kept_lengths(replay_inputs)
    assert kept_lens.tolist() == [expected_kept]
    assert padded == 2
    assert replay_start.tolist() == [6]


def test_pcp_short_cold_prefill_keeps_ordinary_replay(state):
    # A cold 129-token query on PCP8 leaves each rank an 18-row slice. Compacting
    # would pad every rank to the 128-row global window, so keep the ordinary
    # replay, which already covers the window when no context is cached.
    state.layers.window = 128
    state.config.parallel_config.prefill_context_parallel_size = 8
    local_batch = SimpleNamespace(
        num_reqs=1,
        is_dummy=False,
        num_tokens_after_padding=18,
        query_start_loc_np=np.array([0, 18], dtype=np.int32),
        seq_lens_np=np.array([129], dtype=np.int32),
        is_prefilling_np=np.array([True]),
        idx_mapping_np=np.array([0], dtype=np.int32),
    )
    global_batch = SimpleNamespace(
        num_reqs=1,
        query_start_loc_np=np.array([0, 129], dtype=np.int32),
        seq_lens_np=np.array([129], dtype=np.int32),
        is_prefilling_np=np.array([True]),
        idx_mapping_np=np.array([0], dtype=np.int32),
    )
    replay_inputs = replay_mod.DecoderReplayInputs(
        local_batch,
        (),
        torch.empty(1, 18),
        [],
        torch.zeros(1, dtype=torch.int32),
        SimpleNamespace(global_batch=global_batch),
    )
    assert state._pcp_kept_lengths(replay_inputs) is None

    state.prepare(replay_inputs, CUDAGraphMode.NONE)
    assert state.layers.rows is None
    assert state.layers.num_padded_rows is None


def pcp_prefix_hit_inputs(world, rank, *, seq_len=16):
    # A prefix hit schedules the hit's last replay window plus the uncached tail.
    # PCP splits that query into 2 * world chunks (one token each here); each rank
    # owns chunks ``rank`` and ``2 * world - 1 - rank`` as two local segments.
    num_chunks = query_len = 2 * world
    num_computed = seq_len - query_len
    owned = (rank, num_chunks - 1 - rank)
    local_batch = SimpleNamespace(
        num_reqs=2,
        is_dummy=False,
        num_tokens_after_padding=2,
        query_start_loc_np=np.array([0, 1, 2], dtype=np.int32),
        seq_lens_np=np.array([num_computed + chunk + 1 for chunk in owned], dtype=np.int32),
        idx_mapping_np=np.array([0, 0], dtype=np.int32),
    )
    global_batch = SimpleNamespace(
        num_reqs=1,
        query_start_loc_np=np.array([0, query_len], dtype=np.int32),
        seq_lens_np=np.array([num_computed + query_len], dtype=np.int32),
        is_prefilling_np=np.array([True]),
        idx_mapping_np=np.array([0], dtype=np.int32),
    )
    context = SimpleNamespace(
        global_batch=global_batch,
        local_token_indices=torch.tensor(owned),
    )
    return replay_mod.DecoderReplayInputs(
        local_batch, (), torch.empty(1, query_len), [], torch.zeros(2, dtype=torch.int32), context
    )


@pytest.mark.parametrize(
    ("world", "rank", "expected_kept", "expected_rows"),
    [
        (2, 0, [0, 1], [3]),
        (2, 1, [0, 1], [2]),
        (4, 0, [0, 1], [7]),
        (4, 1, [0, 1], [6]),
        (4, 2, [0, 0], []),
    ],
    ids=[
        "pcp2-owner-of-tail",
        "pcp2-owner-before-tail",
        "pcp4-owner-of-tail",
        "pcp4-owner-before-tail",
        "pcp4-no-owner",
    ],
)
def test_pcp_decoder_replay_spreads_prefix_hit_window_across_ranks(state, world, rank, expected_kept, expected_rows):
    # The global window (2 rows) is as wide as each rank's padded width, so the
    # decision must not depend on the rank-local width.
    replay_inputs = pcp_prefix_hit_inputs(world, rank)
    kept_lens, padded, replay_start = state._pcp_kept_lengths(replay_inputs)
    assert kept_lens.tolist() == expected_kept
    assert padded == 2
    assert replay_start.tolist() == [14, 14]
    # Each rank keeps the tail of its local segments; map them to global rows.
    local_ends = replay_inputs.batch.query_start_loc_np[1:]
    local_rows = [row for end, kept in zip(local_ends, kept_lens) for row in range(end - kept, end)]
    assert replay_inputs.pcp_context.local_token_indices[local_rows].tolist() == expected_rows


def test_pcp_prefix_hit_prepare_uses_compact_replay(state, monkeypatch):
    replay_inputs = pcp_prefix_hit_inputs(2, 0)
    replay_context = object()
    builder = Mock(return_value=replay_context)
    monkeypatch.setattr(state, "_build_replay_pcp_context", builder)
    state.prepare(replay_inputs, CUDAGraphMode.NONE)
    assert state.layers.rows is not None
    assert state.layers.rows.numel() == 1
    assert state.layers.num_padded_rows == 2
    assert state.replay_pcp_context is replay_context
    assert builder.call_args.args[1].tolist() == [2]
    assert state._gather.call_args.args[0].encoder_replay_start.tolist() == [14, 14]


@pytest.mark.parametrize("prompt_logprob_reqs", [0, 1, 15])
def test_pcp_prefix_hit_keeps_global_window_with_local_padding(state, monkeypatch, prompt_logprob_reqs):
    # PCP4 splits each 256-token query into eight 32-token chunks.
    # Rank 0 owns the first and last chunks of each of the 16 queries.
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
    monkeypatch.setattr(state, "_gather", Mock())
    monkeypatch.setattr(state, "_build_metadata", Mock(return_value={}))
    build_pcp_context = Mock(return_value=object())
    monkeypatch.setattr(state, "_build_replay_pcp_context", build_pcp_context)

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
    )

    state.prepare(replay_inputs, CUDAGraphMode.NONE)

    assert state.layers.num_padded_rows == local_width
    assert state.layers.rows.numel() == (num_reqs + prompt_logprob_reqs) * chunk_len
    assert state.layers.rows.numel() <= state.layers.num_padded_rows
    global_kept = build_pcp_context.call_args.args[1]
    assert global_kept.tolist() == [query_len] * prompt_logprob_reqs + [128] * (num_reqs - prompt_logprob_reqs)


def test_pcp_decoder_replay_keeps_prompt_logprob_rows(state):
    state.keeps_rows[0] = True
    local_batch = SimpleNamespace(num_reqs=1, num_tokens_after_padding=4, is_dummy=False)
    global_batch = SimpleNamespace(
        num_reqs=1,
        query_start_loc_np=np.array([0, 8], dtype=np.int32),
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
    assert state._pcp_kept_lengths(replay_inputs) is None


def test_lazy_decoder_replay_builder_uses_current_config(state, monkeypatch):
    class Backend:
        def get_builder_cls(self):
            assert get_current_vllm_config() is state.config
            return object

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
    state.config.model_config = SimpleNamespace(max_model_len=16)
    state.slots = torch.arange(64).reshape(2, 32)
    state.replay_pcp_context = SimpleNamespace(global_batch=object()) if world > 1 else None
    offsets = np.array([0, actual_tokens][: num_reqs + 1], dtype=np.int32)
    state.offsets[: num_reqs + 1] = torch.from_numpy(offsets)
    monkeypatch.setattr(replay_mod, "get_cos_and_sin_dsa", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        replay_mod,
        "get_pcp_group",
        lambda: SimpleNamespace(all_gather=lambda tensor, dim: torch.cat([tensor] * world, dim=dim)),
    )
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
        seq_lens=torch.tensor([8], dtype=torch.int32),
        seq_lens_np=np.array([8], dtype=np.int32),
        max_query_len=batch_max_query_len,
        attn_state=None,
        is_prefilling_np=np.array([True]),
    )
    replay_inputs = replay_mod.DecoderReplayInputs(
        batch, (torch.zeros(1, 1), torch.zeros(1, 1)), state.slots, [], torch.zeros(1)
    )
    result = replay_mod.DecoderReplayState._build_metadata(state, replay_inputs, offsets)
    assert result["decoder.swa_cache"] is metadata


@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE])
def test_graph_step_clears_previous_replay(state, mode):
    state.layers.rows = torch.arange(2)
    state.prepare(inputs(), mode)
    assert state.layers.rows is None
    state._gather.assert_not_called()


@pytest.mark.parametrize("capture,profile", [(True, False), (False, True)])
def test_capture_and_profile_do_not_prepare_replay(state, monkeypatch, capture, profile):
    monkeypatch.setattr(replay_mod, "get_mrv2_in_profile_run", lambda: profile)
    state.prepare(inputs(), CUDAGraphMode.NONE, for_capture=capture)
    assert state.layers.rows is None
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
    assert state.layers.rows is None
    assert state.layers.context_factory is not None
    assert state.dp_tokens.tolist() == [16, 2]
    assert state.num_actual_tokens == 0
    state._gather.assert_not_called()
    state._build_metadata.assert_not_called()


def test_unsynchronized_dp_does_not_trim(state, monkeypatch):
    state.config.parallel_config.data_parallel_size = 2
    monkeypatch.setattr(replay_mod, "should_skip_allreduce_across_dp_group", lambda config: True)
    state.prepare(inputs(), CUDAGraphMode.NONE)
    assert state.layers.rows is None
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
    assert state.layers.rows is None
    assert state.layers.context_factory is not None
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
    assert synchronized_dp.layers.context_factory is None


@pytest.mark.parametrize("actual_tokens", [0, 2])
def test_compacted_pcp_rank_uses_padded_dp_count(synchronized_dp, monkeypatch, actual_tokens):
    state = synchronized_dp
    source = inputs()
    source = replay_mod.DecoderReplayInputs(
        source.batch,
        (),
        source.slot_mappings,
        [],
        source.encoder_replay_start,
        SimpleNamespace(global_batch=source.batch),
    )
    monkeypatch.setattr(
        state,
        "_pcp_kept_lengths",
        lambda _: (np.array([0, actual_tokens, 0], dtype=np.int32), 2, torch.zeros(3)),
    )
    builder = Mock(return_value=object())
    monkeypatch.setattr(state, "_build_replay_pcp_context", builder)
    state.prepare(source, CUDAGraphMode.NONE)
    assert state.dp_tokens.tolist() == [2, 2]
    assert state.layers.rows.numel() == actual_tokens
    assert state.layers.num_padded_rows == 2
    builder.assert_called_once()


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_replay_context_preserves_moe_cursor_and_restores_mc2(state, monkeypatch, compact, fail, sequence_parallel):
    original_padding = torch.tensor([False, True, False, True])
    state.layers.sequence_parallel = sequence_parallel
    gather_padding = Mock(side_effect=lambda *args, **kwargs: original_padding.clone())
    monkeypatch.setattr(replay_mod, "tensor_model_parallel_all_gather", gather_padding)
    monkeypatch.setattr(replay_mod, "get_tp_group", lambda: SimpleNamespace(world_size=2, rank_in_group=0))
    outer = SimpleNamespace(
        attn_metadata={"original": object()},
        slot_mapping={"original": torch.arange(4)},
        is_padding=original_padding[:2] if sequence_parallel else original_padding,
        moe_layer_index=21,
    )
    state.num_tokens = 4
    state.num_actual_tokens = 2 if compact else 3
    state.dp_tokens = torch.tensor([4, 2])
    state.rows[:4] = torch.tensor([0, 2, 99, 99])
    state.layers.rows = state.rows[:2] if compact else None
    state.metadata = {"compacted": object()}
    mask = torch.tensor([False, True, False, True, True, False])
    saved_mask = mask.clone()
    inner = SimpleNamespace(additional_kwargs={"mc2_mask": mask}, moe_layer_index=0)
    current = [outer]
    monkeypatch.setattr(replay_mod, "get_forward_context", lambda: current[0])
    monkeypatch.setattr(replay_mod, "get_mc2_mask", lambda: mask)

    @contextmanager
    def forward(metadata, config, **kwargs):
        assert metadata is (state.metadata if compact else outer.attn_metadata)
        assert kwargs["slot_mapping"] is (None if compact else outer.slot_mapping)
        assert kwargs["num_tokens_across_dp"].tolist() == [4, 2]
        expected = [False, False, True, True] if compact else original_padding.tolist()
        assert kwargs["is_padding"].tolist() == (expected[:2] if sequence_parallel else expected)
        mask.fill_(True)  # Platform hook rewrites the shared MC2 buffer.
        current[0] = inner
        try:
            yield
        finally:
            current[0] = outer

    monkeypatch.setattr(replay_mod, "set_forward_context", forward)
    try:
        with state.forward_context():
            assert mask.tolist() == (
                [True, True, False, False, False, False] if compact else [True, False, True, False, False, False]
            )
            assert inner.moe_layer_index == 21
            inner.moe_layer_index += 19
            if fail:
                raise RuntimeError("decoder failure")
    except RuntimeError:
        assert fail
    assert current[0] is outer and outer.moe_layer_index == 21
    assert torch.equal(mask, saved_mask)
    assert torch.equal(original_padding, torch.tensor([False, True, False, True]))
    assert gather_padding.call_count == int(sequence_parallel)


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


def _lossless_state(monkeypatch, *, dp_size: int = 1, pp_size: int = 1, window: int = 2816, swa_window: int = 128):
    monkeypatch.setattr(replay_mod, "get_mrv2_in_profile_run", lambda: False)
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=6144),
        cache_config=SimpleNamespace(block_size=128),
        parallel_config=SimpleNamespace(
            data_parallel_size=dp_size,
            pipeline_parallel_size=pp_size,
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
    )
    layers = AscendDecoderReplayLayers(
        window,
        lambda *states: states,
        [],
        swa_window=swa_window,
        lossless=True,
    )
    state = replay_mod.DecoderReplayState(config, layers, torch.device("cpu"))
    state.slots = torch.empty((1, 6144), dtype=torch.int64)
    monkeypatch.setattr(state, "_gather", Mock())
    monkeypatch.setattr(state, "_build_metadata", Mock(return_value={}))
    return state


def test_lossless_nonfinal_chunk_skips_all_on_dp1_and_compacts_to_one_row_on_dp2(monkeypatch):
    def _chunk_inputs():
        batch = SimpleNamespace(
            num_reqs=1,
            num_tokens_after_padding=6144,
            query_start_loc_np=np.array([0, 6144], dtype=np.int32),
            is_prefilling_np=np.array([True]),
            idx_mapping_np=np.array([0]),
            seq_lens_np=np.array([6144], dtype=np.int32),
            is_dummy=False,
        )
        return replay_mod.DecoderReplayInputs(batch, (), torch.empty(1, 6144), [], torch.zeros(1, dtype=torch.int32))

    state_dp1 = _lossless_state(monkeypatch, dp_size=1)
    state_dp1.prefill_ends[0] = 30000
    state_dp1.prepare(_chunk_inputs(), CUDAGraphMode.NONE)
    assert state_dp1.layers.skip_decoder is True
    assert state_dp1.layers.rows is None

    state_dp2 = _lossless_state(monkeypatch, dp_size=2)
    state_dp2.prefill_ends[0] = 30000
    plan = state_dp2._build_replay_plan(_chunk_inputs())
    assert plan.skip_all_local is True
    assert plan.requires_compaction is True
    assert plan.kept_lens.tolist() == [1]
    assert plan.decoder_replay_floor is not None
    assert plan.decoder_replay_floor.tolist() == [6143]


def test_lossless_boundary_clamping_vs_warm_prefix_continuation(monkeypatch):
    state = _lossless_state(monkeypatch)
    # Cold prompt P=30000 -> win_start=27184. Chunk [24576, 30000) keeps 2816 rows with floor=27184.
    state.prefill_ends[0] = 30000
    state.prefill_prefix_hits[0] = 0
    batch_tail = SimpleNamespace(
        num_reqs=1,
        num_tokens_after_padding=5424,
        query_start_loc_np=np.array([0, 5424], dtype=np.int32),
        is_prefilling_np=np.array([True]),
        idx_mapping_np=np.array([0]),
        seq_lens_np=np.array([30000], dtype=np.int32),
        is_dummy=False,
    )
    plan_tail = state._build_replay_plan(
        replay_mod.DecoderReplayInputs(batch_tail, (), torch.empty(1, 5424), [], torch.zeros(1, dtype=torch.int32))
    )
    assert plan_tail.skip_all_local is False
    assert plan_tail.requires_compaction is True
    assert plan_tail.kept_lens.tolist() == [2816]
    assert plan_tail.decoder_replay_floor is not None
    assert plan_tail.decoder_replay_floor.tolist() == [27184]

    # Exact-boundary chunk [27184, 30000): kept == query_len (no compaction needed),
    # still sets decoder_replay_floor so prepare() runs floor-only metadata!
    batch_exact = SimpleNamespace(
        num_reqs=1,
        num_tokens_after_padding=2816,
        query_start_loc_np=np.array([0, 2816], dtype=np.int32),
        is_prefilling_np=np.array([True]),
        idx_mapping_np=np.array([0]),
        seq_lens_np=np.array([30000], dtype=np.int32),
        is_dummy=False,
    )
    plan_exact = state._build_replay_plan(
        replay_mod.DecoderReplayInputs(batch_exact, (), torch.empty(1, 2816), [], torch.zeros(1, dtype=torch.int32))
    )
    assert plan_exact.requires_compaction is False
    assert plan_exact.kept_lens.tolist() == [2816]
    assert plan_exact.decoder_replay_floor is not None
    assert plan_exact.decoder_replay_floor.tolist() == [27184]

    # Warm continuation: P=30500 (win_start=27684), prefix hit=29952 >= win_start -> NO floor clamp!
    state.prefill_ends[1] = 30500
    state.prefill_prefix_hits[1] = 29952
    batch_warm = SimpleNamespace(
        num_reqs=1,
        num_tokens_after_padding=548,
        query_start_loc_np=np.array([0, 548], dtype=np.int32),
        is_prefilling_np=np.array([True]),
        idx_mapping_np=np.array([1]),
        seq_lens_np=np.array([30500], dtype=np.int32),
        is_dummy=False,
    )
    plan_warm = state._build_replay_plan(
        replay_mod.DecoderReplayInputs(batch_warm, (), torch.empty(1, 548), [], torch.zeros(1, dtype=torch.int32))
    )
    assert plan_warm.requires_compaction is False
    assert plan_warm.kept_lens.tolist() == [548]
    assert plan_warm.decoder_replay_floor is None

    # Unknown prompt end in lossless mode keeps all rows untouched (100% lossless fallback).
    state.prefill_ends[2] = 0
    batch_unknown = SimpleNamespace(
        num_reqs=1,
        num_tokens_after_padding=4096,
        query_start_loc_np=np.array([0, 4096], dtype=np.int32),
        is_prefilling_np=np.array([True]),
        idx_mapping_np=np.array([2]),
        seq_lens_np=np.array([4096], dtype=np.int32),
        is_dummy=False,
    )
    plan_unknown = state._build_replay_plan(
        replay_mod.DecoderReplayInputs(batch_unknown, (), torch.empty(1, 4096), [], torch.zeros(1, dtype=torch.int32))
    )
    assert plan_unknown.requires_compaction is False
    assert plan_unknown.kept_lens.tolist() == [4096]
    assert plan_unknown.decoder_replay_floor is None

    # Short prefill chunks with floors == 0 must never trigger floor clamping or compaction,
    # even when co-scheduled with another request whose floors > 0 has already passed its
    # SWA floor horizon (chunk_start >= floors + swa_window - 1).
    state.prefill_ends[3] = 500
    state.prefill_prefix_hits[3] = 0
    batch_short_only = SimpleNamespace(
        num_reqs=1,
        num_tokens_after_padding=64,
        query_start_loc_np=np.array([0, 64], dtype=np.int32),
        is_prefilling_np=np.array([True]),
        idx_mapping_np=np.array([3]),
        seq_lens_np=np.array([64], dtype=np.int32),
        is_dummy=False,
    )
    plan_short_only = state._build_replay_plan(
        replay_mod.DecoderReplayInputs(batch_short_only, (), torch.empty(1, 64), [], torch.zeros(1, dtype=torch.int32))
    )
    assert plan_short_only.requires_compaction is False
    assert plan_short_only.decoder_replay_floor is None
    assert plan_short_only.kept_lens.tolist() == [64]

    # Mixed batch: req 3 has floors == 0 with chunk_start=0 < swa_window - 1, while req 0
    # has floors == 27184 > 0 with chunk_start == 27184 + 127 (past the clamp horizon).
    # Without per-row (floors > 0) gating, req 3 would falsely satisfy
    # `chunk_starts < floors + swa_window - 1` and trigger compaction/floor clamping.
    batch_mixed_no_clamp = SimpleNamespace(
        num_reqs=2,
        num_tokens_after_padding=2753,
        query_start_loc_np=np.array([0, 64, 2753], dtype=np.int32),
        is_prefilling_np=np.array([True, True]),
        idx_mapping_np=np.array([3, 0]),
        seq_lens_np=np.array([64, 30000], dtype=np.int32),
        is_dummy=False,
    )
    inputs_mixed_no_clamp = replay_mod.DecoderReplayInputs(
        batch_mixed_no_clamp, (), torch.empty(1, 2753), [], torch.zeros(2, dtype=torch.int32)
    )
    plan_mixed_no_clamp = state._build_replay_plan(inputs_mixed_no_clamp)
    assert plan_mixed_no_clamp.requires_compaction is False
    assert plan_mixed_no_clamp.decoder_replay_floor is None
    assert plan_mixed_no_clamp.kept_lens.tolist() == [64, 2689]
    state.prepare(inputs_mixed_no_clamp, CUDAGraphMode.NONE)
    assert state.layers.rows is None
    assert state.layers.context_factory is None
    state._gather.assert_not_called()

    # Mixed batch: req 3 (floors == 0, short prefill) + req 0 (exact-boundary chunk
    # starting at win_start=27184) uses floor-only replay with req 3 left unclamped (0).
    batch_mixed_floor_only = SimpleNamespace(
        num_reqs=2,
        num_tokens_after_padding=2880,
        query_start_loc_np=np.array([0, 64, 2880], dtype=np.int32),
        is_prefilling_np=np.array([True, True]),
        idx_mapping_np=np.array([3, 0]),
        seq_lens_np=np.array([64, 30000], dtype=np.int32),
        is_dummy=False,
    )
    inputs_mixed_floor_only = replay_mod.DecoderReplayInputs(
        batch_mixed_floor_only, (), torch.empty(1, 2880), [], torch.zeros(2, dtype=torch.int32)
    )
    plan_mixed_floor_only = state._build_replay_plan(inputs_mixed_floor_only)
    assert plan_mixed_floor_only.requires_compaction is False
    assert plan_mixed_floor_only.decoder_replay_floor is not None
    assert plan_mixed_floor_only.decoder_replay_floor.tolist() == [0, 27184]
    state.prepare(inputs_mixed_floor_only, CUDAGraphMode.NONE)
    assert state.layers.rows is None
    assert state.layers.context_factory is not None
    assert state._has_floor_metadata is True
    assert state.replay_start[:2].tolist() == [0, 27184]
    state._gather.assert_not_called()


def test_lossless_gather_passes_swa_window_not_replay_window(monkeypatch):
    gather = Mock()
    monkeypatch.setattr(replay_mod, "gather_replay_batch", gather)
    state = _lossless_state(monkeypatch, window=2816, swa_window=128)
    batch = SimpleNamespace(
        num_reqs=1,
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        seq_lens=torch.tensor([3], dtype=torch.int32),
        positions=torch.arange(3),
    )
    replay_mod.DecoderReplayState._gather(
        state,
        replay_mod.DecoderReplayInputs(batch, (), torch.empty(1, 3), [], torch.zeros(1, dtype=torch.int32)),
        warmup=True,
    )
    assert gather.call_args.args[12] == 128


def test_lossless_warmup_ramp_cache_guard():
    from vllm_ascend.patch.platform.patch_kv_cache_coordinator import _LosslessDecoderReplayCacheGuard

    class _BaseCoordinator:
        def __init__(self, groups, managers):
            self.kv_cache_config = SimpleNamespace(kv_cache_groups=groups)
            self.single_type_managers = managers
            self.cached_ranges: list[tuple[int, int]] = []

        def allocate_new_computed_blocks(self, request_id, new_computed_blocks, num_local, num_ext):
            for mgr in self.single_type_managers:
                mgr.num_cached_block[request_id] = (num_local + num_ext) // mgr.block_size

        def cache_blocks(self, request, num_computed_tokens):
            for mgr in self.single_type_managers:
                start = mgr.num_cached_block.get(request.request_id, 0)
                end = num_computed_tokens // mgr.block_size
                if start < end:
                    self.cached_ranges.append((start, end))
                    mgr.num_cached_block[request.request_id] = end

        def free(self, request_id):
            for mgr in self.single_type_managers:
                mgr.num_cached_block.pop(request_id, None)

    class _GuardedCoordinator(_LosslessDecoderReplayCacheGuard, _BaseCoordinator):
        pass

    dec_spec = SimpleNamespace(lossless_decoder_replay_window=2816, lossless_decoder_warmup_tokens=2413)
    draft_spec = SimpleNamespace(lossless_decoder_replay_window=2816, lossless_decoder_warmup_tokens=2540)
    groups = [SimpleNamespace(kv_cache_spec=dec_spec), SimpleNamespace(kv_cache_spec=draft_spec)]
    dec_mgr = SimpleNamespace(enable_caching=True, block_size=128, num_cached_block={})
    draft_mgr = SimpleNamespace(enable_caching=True, block_size=128, num_cached_block={})
    coord = _GuardedCoordinator(groups, [dec_mgr, draft_mgr])

    # Cold request P=30000: win_start=27184 -> target exact [232, 234), draft exact [233, 234).
    cold_req = SimpleNamespace(request_id="cold", num_prompt_tokens=30000)
    coord.allocate_new_computed_blocks("cold", ((), ()), 0, 0)
    coord.cache_blocks(cold_req, 6144)  # non-final chunk (48 blocks) -> must cache nothing
    assert coord.cached_ranges == []
    assert dec_mgr.num_cached_block["cold"] == 48
    assert draft_mgr.num_cached_block["cold"] == 48
    coord.cache_blocks(cold_req, 30000)  # final chunk -> only exact tail blocks
    assert coord.cached_ranges == [(232, 234), (233, 234)]
    coord.free("cold")
    assert "cold" not in coord._lossless_replay_hit_tokens

    # Warm continuation P=30500, hit=29952 >= win_start=27684 -> caches all new blocks [234, 238).
    coord.cached_ranges.clear()
    warm_req = SimpleNamespace(request_id="warm", num_prompt_tokens=30500)
    coord.allocate_new_computed_blocks("warm", ((), ()), 29952, 0)
    coord.cache_blocks(warm_req, 30500)
    assert coord.cached_ranges == [(234, 238), (234, 238)]

    # Requests with prompt_logprobs keep all decoder rows and remain fully cacheable.
    coord.cached_ranges.clear()
    lp_req = SimpleNamespace(
        request_id="lp",
        num_prompt_tokens=30000,
        sampling_params=SimpleNamespace(prompt_logprobs=1, prompt_logprob_token_ids=None),
    )
    coord.allocate_new_computed_blocks("lp", ((), ()), 0, 0)
    coord.cache_blocks(lp_req, 6144)
    assert coord.cached_ranges == [(0, 48), (0, 48)]

    # Preempted+resumed request (P=20000, P+O=24000, hit=19968 < win_start=21184):
    # guard must use resumed length (24000), blocking unwarmed [156, 185)/[156, 186)
    # while caching exact tail [185, 187)/[186, 187) and later decode blocks [187, 189).
    coord.cached_ranges.clear()
    resumed_req = SimpleNamespace(request_id="resumed", num_prompt_tokens=20000, num_tokens=24000, num_preemptions=1)
    coord.allocate_new_computed_blocks("resumed", ((), ()), 19968, 0)
    coord.cache_blocks(resumed_req, 24000)
    assert coord.cached_ranges == [(185, 187), (186, 187)]
    coord.cached_ranges.clear()
    resumed_req.num_tokens = 29000
    coord.cache_blocks(resumed_req, 24256)
    assert coord.cached_ranges == [(187, 189), (187, 189)]
    coord.free("resumed")
    assert "resumed" not in coord._lossless_replay_hit_tokens
    assert "resumed" not in coord._lossless_replay_prefill_ends


def test_engram_add_request_prefers_prefill_token_ids_for_preempted_resumption(monkeypatch):
    from vllm_ascend.models.deepseek_v41.engram.model_state import EngramModelState
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    monkeypatch.setattr(AscendModelState, "add_request", lambda *_args, **_kwargs: None)
    engram_state = EngramModelState.__new__(EngramModelState)
    engram_state._replay_start_np = np.zeros(4, dtype=np.int32)
    engram_state.decoder_replay_state = SimpleNamespace(
        keeps_rows=np.zeros(4, dtype=np.bool_),
        has_mm_req=np.zeros(4, dtype=np.bool_),
        prefill_ends=np.zeros(4, dtype=np.int32),
        prefill_prefix_hits=np.zeros(4, dtype=np.int32),
    )

    resumed_req = SimpleNamespace(
        sampling_params=None,
        prompt_token_ids=[1] * 20000,
        prefill_token_ids=[1] * 24000,
        num_computed_tokens=19968,
        replay_start=0,
    )
    engram_state.add_request(0, resumed_req)
    assert int(engram_state.decoder_replay_state.prefill_ends[0]) == 24000
    assert int(engram_state.decoder_replay_state.prefill_prefix_hits[0]) == 19968

    fresh_req = SimpleNamespace(
        sampling_params=None,
        prompt_token_ids=[1] * 12000,
        num_computed_tokens=0,
        replay_start=0,
    )
    engram_state.add_request(1, fresh_req)
    assert int(engram_state.decoder_replay_state.prefill_ends[1]) == 12000
