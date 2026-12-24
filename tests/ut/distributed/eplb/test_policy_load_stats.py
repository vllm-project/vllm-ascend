# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.distributed.eplb import eplb_state as upstream_eplb_state
from vllm.distributed.eplb.eplb_utils import CpuGpuEvent

from vllm_ascend.distributed.eplb import eplb_state as state_module
from vllm_ascend.distributed.eplb import load_stats
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbLayerState, AscendEplbState
from vllm_ascend.distributed.eplb.policy import PreparedLoadStats, RoundRobinLayers


def _new_state():
    state = AscendEplbState.__new__(AscendEplbState)
    state.model_states = {}
    state.ft_reset_epoch = state._load_stats_epoch = 0
    return state


def _reduce(state, stats, group, *, generations=None):
    state._ensure_aligned_eplb_groups(group)
    elastic = getattr(getattr(state, "parallel_config", None), "enable_elastic_ep", False)
    return state.collector.reduce(
        stats, group, assignment=None if elastic else RoundRobinLayers, generations=generations
    )


def _custom_policy():
    return SimpleNamespace(prepare_local_load_stats=lambda samples: PreparedLoadStats(samples))


def _model_state(**kwargs):
    defaults = dict(
        _load_mapping_generation=0,
        _observed_load_mapping_generation=0,
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def test_step_keeps_skipped_samples_on_shared_time_axis(monkeypatch):
    upstream_step = MagicMock()
    monkeypatch.setattr(upstream_eplb_state.EplbState, "step", upstream_step)
    state = _new_state()
    state._hixl_session = None
    state._close_error = None
    state.policy = _custom_policy()
    state.model_states = {"model": _model_state()}
    state.expert_load_window_size = 2
    state.expert_load_window_step = 0
    state._local_load_collection_mask = torch.zeros(2, dtype=torch.int32)
    state._physical_load_sample_slots = torch.full((2,), -1)
    state._num_recorded_load_steps = 0
    state._load_stats_window_start_index = 0
    state._load_stats_window_write_index = 0
    state._is_load_sampling_step = True
    state._should_collect_local_load = False

    state.step()
    state.expert_load_window_step = 1
    state._is_load_sampling_step = True
    state._should_collect_local_load = True
    state.step()

    torch.testing.assert_close(
        state._local_load_collection_mask,
        torch.tensor([0, 1], dtype=torch.int32),
    )
    torch.testing.assert_close(state._physical_load_sample_slots, torch.tensor([-1, 1]))
    assert state._num_recorded_load_steps == 2
    assert upstream_step.call_count == 2


@pytest.mark.parametrize(
    "is_dummy,source_eligible,gathered,expected",
    [
        (True, False, 1, True),
        (False, False, 1, True),
        (False, True, 0, False),
        (True, False, 0, False),
    ],
)
def test_allgather_step_uses_remote_eligibility_for_owner_load(
    monkeypatch, is_dummy, source_eligible, gathered, expected
):
    upstream_step = MagicMock()
    monkeypatch.setattr(upstream_eplb_state.EplbState, "step", upstream_step)
    state = _new_state()
    state._hixl_session = None
    state._close_error = None
    state.policy = None
    state._is_load_sampling_step = True
    state._should_collect_local_load = source_eligible
    state._uses_phase_filter = True
    state.allgather_record_tensor = torch.tensor(gathered)
    state._has_fresh_recorded_load = False
    state.step(is_dummy=is_dummy)
    assert state._has_fresh_recorded_load == expected
    assert upstream_step.call_args.kwargs["is_dummy"] == (is_dummy and not expected)


def test_a5_default_policy_marks_freshness_only_on_actual_step(monkeypatch):
    monkeypatch.setattr(upstream_eplb_state.EplbState, "step", MagicMock())
    state = _new_state()
    state._hixl_session = None
    state._close_error = None
    state.policy = None
    state._is_load_sampling_step = True
    state._should_collect_local_load = True
    state.allgather_record_tensor = torch.tensor(1)
    state._has_fresh_recorded_load = False
    state.step(is_profile=True)
    assert not state._has_fresh_recorded_load
    state._is_load_sampling_step = True
    state.step()
    # step consumes the forward flags: a new forward must publish eligibility.
    assert not state._has_fresh_recorded_load
    state._is_load_sampling_step = True
    state._should_collect_local_load = True
    state.step()
    assert state._has_fresh_recorded_load


def test_mapping_change_discards_old_samples():
    state = _new_state()
    model_state = _model_state(
        _load_mapping_generation=2,
        _observed_load_mapping_generation=1,
    )
    state.model_states = {"model": model_state}
    state._local_load_collection_mask = torch.ones(3, dtype=torch.int32)
    state._physical_load_sample_slots = torch.arange(3)
    state._num_recorded_load_steps = 3
    state._load_stats_window_start_index = 1
    state._load_stats_window_write_index = 2

    state._discard_samples_from_old_mapping()

    assert not state._local_load_collection_mask.any()
    assert bool((state._physical_load_sample_slots == -1).all())
    assert state._num_recorded_load_steps == 0
    assert model_state._observed_load_mapping_generation == 2


def test_initialize_load_stats_adds_empty_commit_anchors():
    state = _new_state()
    state.expert_load_window_size = 3
    model_state = _model_state(model=SimpleNamespace(num_moe_layers=2))

    state._initialize_load_stats_state(model_state)

    np.testing.assert_array_equal(
        np.isnan(model_state._last_committed_mean_ratios),
        [True, True],
    )


def test_collect_global_load_stats_maps_physical_to_logical(monkeypatch):
    cpu_group = object()
    device_group = object()
    monkeypatch.setattr(
        state_module,
        "get_eplb_group",
        lambda: SimpleNamespace(cpu_group=cpu_group, device_group=device_group),
    )
    all_reduce = MagicMock()
    monkeypatch.setattr(state_module, "all_reduce", all_reduce)
    monkeypatch.setattr(load_stats, "all_reduce", all_reduce)
    model_state = _model_state(
        model=SimpleNamespace(num_logical_experts=2),
        physical_to_logical_map=torch.tensor([[1, 0, 1]]),
        expert_load_window=torch.tensor([[[2, 3, 5]], [[7, 11, 13]], [[17, 19, 23]]]),
    )
    state = _new_state()
    state.policy = _custom_policy()
    state.model_states = {"model": model_state}
    state.expert_load_window_size = 3
    state._local_load_collection_mask = torch.tensor([1, 0, 1])
    state._physical_load_sample_slots = torch.tensor([0, -1, 2])
    state._num_recorded_load_steps = 3
    state._load_stats_window_start_index = 0

    result = state.collect_global_load_stats()

    assert result is not None
    torch.testing.assert_close(
        result["model"].values,
        torch.tensor([[[3, 7]], [[19, 40]]]),
    )
    assert [call.kwargs["group"] for call in all_reduce.call_args_list] == [
        cpu_group,
        device_group,
    ]


def test_maps_aggregated_physical_stats_to_logical():
    model_state = _model_state(
        model=SimpleNamespace(num_logical_experts=2),
        physical_to_logical_map=torch.tensor([[1, 0, 1]]),
    )

    result = load_stats.LoadStatsCollector._map_physical_stats_to_logical(
        model_state,
        PreparedLoadStats(torch.tensor([[2, 3, 5]])),
    )

    torch.testing.assert_close(result.values, torch.tensor([[3, 7]]))


def test_logical_indices_follow_live_mapping_generation_slice_and_reset():
    state = _new_state()
    model = _model_state(
        model=SimpleNamespace(num_logical_experts=2),
        physical_to_logical_map=torch.tensor([[1, -1, 0, 0]], dtype=torch.int32),
    )
    state.model_states = {"model": model}

    def project(start, bins=1, snapshot=None):
        samples = torch.tensor([[[3, 5]]]).expand(bins, -1, -1)
        return state.collector._map_physical_stats_to_logical(
            model,
            PreparedLoadStats(samples),
            local_slot_start=start,
            local_slot_count=2,
            physical_to_logical_map=snapshot,
        ).values

    with torch.inference_mode():
        assert project(0).tolist() == [[[0, 3]]]
    cached = model._cached_logical_indices
    assert project(0, bins=2).tolist() == [[[0, 3]], [[0, 3]]]
    assert model._cached_logical_indices is cached
    assert project(0, snapshot=torch.tensor([[0, 1, 0, 1]])).tolist() == [[[3, 5]]]
    assert model._cached_logical_indices is cached
    assert project(2).tolist() == [[[8, 0]]]
    model.physical_to_logical_map[0, 2] = 1
    model._load_mapping_generation += 1
    assert project(2).tolist() == [[[5, 3]]]
    model.physical_to_logical_map = torch.tensor([[0, 1, 1, 1]])
    assert project(2).tolist() == [[[0, 8]]]
    state.reset_load_sampling_window()
    assert model._cached_logical_indices is None
    model.physical_to_logical_map[0, 3] = 0
    assert project(2).tolist() == [[[5, 3]]]


def test_collect_global_load_stats_skips_empty_window(monkeypatch):
    state = _new_state()
    state.policy = _custom_policy()
    state.model_states = {"model": _model_state()}
    state._num_recorded_load_steps = 0
    state._discard_samples_from_old_mapping = MagicMock()
    get_group = MagicMock()
    monkeypatch.setattr(state_module, "get_eplb_group", get_group)

    assert state.collect_global_load_stats() is None
    get_group.assert_not_called()


def test_publish_async_load_stats_is_atomic(monkeypatch):
    device_group = MagicMock()
    device_group.size.return_value = 4
    monkeypatch.setattr(
        state_module,
        "get_eplb_group",
        lambda: SimpleNamespace(device_group=device_group),
    )
    model_state = _model_state(
        model=SimpleNamespace(
            num_physical_experts=8,
            num_expert_groups=1,
        ),
        rebalanced=False,
    )
    state = _new_state()
    state.model_states = {"model": model_state}
    state.get_rank_node_ids = MagicMock(return_value=np.array([0, 0, 1, 1]))
    monkeypatch.setattr(torch, "Event", MagicMock)
    state._stop_async = Event()
    state.rearrange_event = CpuGpuEvent()
    stats = PreparedLoadStats(torch.ones(2, 1, 3), np.array([2, 1]))
    state.ft_reset_epoch = 1
    state.publish_async_load_stats({"model": stats})
    assert not model_state.rebalanced

    state.reset_load_sampling_window()
    model_state.num_committed_layers = 5
    model_state.worker_progress = 9
    state.publish_async_load_stats({"model": stats})
    assert (model_state.num_committed_layers, model_state.worker_progress) == (0, -1)
    with pytest.raises(RuntimeError, match="consumed"):
        state.publish_async_load_stats({"model": PreparedLoadStats(stats.values + 1)})

    state.rearrange_event._recorded.clear()
    with pytest.raises(RuntimeError, match="active consumers"):
        state.publish_async_load_stats({"model": PreparedLoadStats(stats.values + 1)})
    assert model_state.eplb_stats.global_expert_load_window is stats.values
    assert model_state.eplb_stats.num_nodes == 2
    assert model_state.eplb_stats.num_gpus == 4
    assert model_state.rebalanced
    state.ft_reset_epoch += 1
    assert state.rearrange_epoch == 1


def test_rank_node_ids_are_discovered_once(monkeypatch):
    cpu_group = MagicMock()
    cpu_group.size.return_value = 5
    monkeypatch.setattr(
        state_module,
        "get_eplb_group",
        lambda: SimpleNamespace(cpu_group=cpu_group),
    )
    same_node = MagicMock(
        side_effect=(
            [True, False, True, False, False],
            [False, True, False, True, False],
            [False, False, False, False, True],
        )
    )
    monkeypatch.setattr(state_module, "in_the_same_node_as", same_node)
    state = _new_state()

    first = state.get_rank_node_ids()
    second = state.get_rank_node_ids()

    np.testing.assert_array_equal(first, [0, 1, 0, 1, 2])
    np.testing.assert_array_equal(second, first)
    assert [call.args for call in same_node.call_args_list] == [
        (cpu_group, 0),
        (cpu_group, 1),
        (cpu_group, 4),
    ]


def test_coalesced_freshness_and_included_steps_single_allreduce(monkeypatch):
    cpu_group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    monkeypatch.setattr(
        state_module,
        "get_eplb_group",
        lambda: SimpleNamespace(cpu_group=cpu_group, device_group=MagicMock()),
    )
    calls = []

    def fake_all_reduce(tensor, *, group):
        calls.append((tensor.clone(), group))
        # Payload header is [has_fresh, mismatch], followed by ordered indices [1, 2, 0].
        # Local mask has step 1 active at payload[2]; simulate another rank having
        # fresh load (payload[0]) and step 2 active at payload[3].
        tensor[0] += 1
        tensor[3] += 1

    monkeypatch.setattr(state_module, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(load_stats, "all_reduce", fake_all_reduce)
    state = _new_state()
    state.model_states = {"model": _model_state()}
    state.expert_load_window_size = 3
    state._local_load_collection_mask = torch.tensor([0, 1, 0], dtype=torch.int32)
    state._num_recorded_load_steps = 3
    state._load_stats_window_start_index = 1
    state._has_fresh_recorded_load = False

    has_fresh, included = state._resolve_fresh_and_included_load_steps(check_fresh=True)

    assert len(calls) == 1
    assert calls[0][1] is cpu_group
    assert has_fresh is True
    torch.testing.assert_close(included, torch.tensor([1, 2]))


def test_local_slice_mapping_matches_full_width_and_falls_back_for_non_ascend_layers():
    layer = SimpleNamespace(eplb_state=AscendEplbLayerState())
    layer.eplb_state.local_expert_start = 2
    layer.eplb_state.local_expert_count = 2
    full_window = torch.tensor(
        [
            [[0, 0, 5, 7]],
            [[0, 0, 11, 13]],
        ],
        dtype=torch.int32,
    )
    p2l = torch.tensor([[0, 1, 1, 0]], dtype=torch.int32)
    model_state = _model_state(
        model=SimpleNamespace(num_logical_experts=2, moe_layers=[layer]),
        physical_to_logical_map=p2l,
        expert_load_window=full_window,
    )

    slot_start, slot_count, is_local = state_module._resolve_local_expert_slice(model_state, 4)
    assert (slot_start, slot_count, is_local) == (2, 2, True)

    sliced = load_stats.LoadStatsCollector._map_physical_stats_to_logical(
        model_state,
        PreparedLoadStats(full_window[:, :, slot_start : slot_start + slot_count], np.array([1, 1])),
        local_slot_start=slot_start,
        local_slot_count=slot_count,
    )
    full = load_stats.LoadStatsCollector._map_physical_stats_to_logical(
        model_state,
        PreparedLoadStats(full_window, np.array([1, 1])),
    )
    torch.testing.assert_close(sliced.values, full.values)

    non_ascend = _model_state(
        model=SimpleNamespace(num_logical_experts=2, moe_layers=[SimpleNamespace(eplb_state=None)])
    )
    assert state_module._resolve_local_expert_slice(non_ascend, 4) == (0, 4, False)


def test_reduce_local_load_stats_reduce_scatter_multi_model_and_padding(monkeypatch):
    # Two ranks, heterogeneous models: target has L=3, E=2; draft has L=1, E=4.
    rank_inputs = {
        0: {
            "target": PreparedLoadStats(torch.arange(1, 13, dtype=torch.int32).reshape(2, 3, 2), np.array([1, 2])),
            "draft": PreparedLoadStats(torch.arange(1, 9, dtype=torch.int32).reshape(2, 1, 4), np.array([1, 2])),
        },
        1: {
            "target": PreparedLoadStats(torch.arange(101, 113, dtype=torch.int32).reshape(2, 3, 2), np.array([1, 2])),
            "draft": PreparedLoadStats(torch.arange(201, 209, dtype=torch.int32).reshape(2, 1, 4), np.array([1, 2])),
        },
    }
    # Each model occupies a [bins, padded_owned_layers, experts] block per rank.
    expected_sends = []
    for inputs in rank_inputs.values():
        expected = torch.zeros((2, 16), dtype=torch.int32)
        expected[0, 8:] = inputs["target"].values[:, ::2].reshape(-1)
        expected[1, 8:].view(2, 2, 2)[:, 0] = inputs["target"].values[:, 1]
        expected[0, :8] = inputs["draft"].values.reshape(-1)
        expected_sends.append(expected)

    outputs = {}
    receives = {}
    for rank in (0, 1):
        group = SimpleNamespace(
            device_group=SimpleNamespace(rank=lambda r=rank: r, size=lambda: 2),
            cpu_group=SimpleNamespace(rank=lambda r=rank: r, size=lambda: 2),
        )

        def fake_rs(recv_buf, send_flat, *, op, group, r=rank):
            assert op is state_module.ReduceOp.SUM
            torch.testing.assert_close(send_flat.view(2, -1), expected_sends[r])
            receives[r] = recv_buf
            recv_buf.copy_(expected_sends[0][r] + expected_sends[1][r])

        monkeypatch.setattr(load_stats, "reduce_scatter_tensor", fake_rs)
        cpu_consensus_calls: list[torch.Tensor] = []

        def fake_consensus_all_reduce(tensor, *, group, cpu_grp=group.cpu_group, calls=cpu_consensus_calls):
            assert group is cpu_grp
            calls.append(tensor.clone())

        monkeypatch.setattr(state_module, "all_reduce", fake_consensus_all_reduce)
        state = _new_state()
        state.parallel_config = SimpleNamespace(enable_elastic_ep=False)
        reduced = _reduce(
            state,
            rank_inputs[rank],
            group,
            generations={"target": 3, "draft": 4},
        )
        assert len(cpu_consensus_calls) == 1
        outputs[rank] = reduced

    # Owners without layer padding read the receive buffer directly.
    assert outputs[0]["target"].values.data_ptr() == receives[0][8:].data_ptr()
    assert outputs[0]["draft"].values.data_ptr() == receives[0].data_ptr()
    assert outputs[1]["target"].values.is_contiguous()
    full_target = rank_inputs[0]["target"].values + rank_inputs[1]["target"].values
    full_draft = rank_inputs[0]["draft"].values + rank_inputs[1]["draft"].values

    assert isinstance(outputs[0]["target"], PreparedLoadStats)
    assert isinstance(outputs[1]["target"], PreparedLoadStats)
    np.testing.assert_array_equal(outputs[0]["target"].layer_indices, [0, 2])
    np.testing.assert_array_equal(outputs[1]["target"].layer_indices, [1])
    torch.testing.assert_close(outputs[0]["target"].values, full_target[:, [0, 2], :])
    torch.testing.assert_close(outputs[1]["target"].values, full_target[:, [1], :])
    assert outputs[0]["target"].generation == 3

    # Draft has L=1, EP=2: rank 0 owns layer 0, rank 1 owns 0 layers.
    np.testing.assert_array_equal(outputs[0]["draft"].layer_indices, [0])
    np.testing.assert_array_equal(outputs[1]["draft"].layer_indices, [])
    torch.testing.assert_close(outputs[0]["draft"].values, full_draft)
    assert outputs[1]["draft"].values.shape == (2, 0, 4)


def test_owner_layout_tracks_rank_and_shapes_without_caching_statistics(monkeypatch):
    state = _new_state()
    monkeypatch.setattr(state_module, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(load_stats, "all_reduce", lambda *args, **kwargs: None)

    def reduce_local(recv, send, *, op, group):
        recv.copy_(send.view(group.size(), -1)[group.rank()])

    scatter = MagicMock(side_effect=reduce_local)
    monkeypatch.setattr(load_stats, "reduce_scatter_tensor", scatter)
    previous = None
    for step, (rank, layers, bins) in enumerate(((0, 5, 3), (0, 5, 3), (1, 5, 3), (1, 6, 2), (1, 1, 2))):
        device = SimpleNamespace(rank=lambda r=rank: r, size=lambda: 2)
        group = SimpleNamespace(cpu_group=device, device_group=device)
        values = torch.arange(bins * layers * 3, dtype=torch.int32).reshape(bins, layers, 3) + step
        stats = PreparedLoadStats(values, np.full(bins, step + 1))
        result = _reduce(state, {"model": stats}, group, generations={"model": step})
        owned = result["model"]
        assert scatter.called == (layers > 1)
        scatter.reset_mock()
        assert (state.collector.layout is previous) == (step == 1)
        assert owned.sample_counts is stats.sample_counts
        assert owned.generation == step
        assert not owned.layer_indices.flags.writeable
        np.testing.assert_array_equal(owned.layer_indices, np.arange(rank, layers, 2))
        torch.testing.assert_close(owned.values, values[:, rank::2])
        previous = state.collector.layout


def test_owner_workspace_reuses_only_after_all_models_ack_and_clears_padding(monkeypatch):
    state = _new_state()
    model = _model_state(rebalanced=False)
    draft = _model_state(rebalanced=False)
    state.model_states = {"target": model, "draft": draft}
    device = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    group = SimpleNamespace(cpu_group=device, device_group=device)
    monkeypatch.setattr(state_module, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(load_stats, "all_reduce", lambda *args, **kwargs: None)

    def reduce_local(recv, send, *, op, group):
        chunks = send.view(2, -1)
        # Both layer padding and alignment padding must stay zero across resizes.
        assert chunks[1, : bins * 9].view(bins, 3, 3)[:, -1].count_nonzero() == 0
        assert chunks[:, bins * 9 :].count_nonzero() == 0
        recv.copy_(chunks[0])

    def collect(value, dtype=torch.int32):
        values = torch.full((bins, 5, 3), value, dtype=dtype)
        result = _reduce(state, {"target": PreparedLoadStats(values)}, group)
        owned = result["target"].values
        torch.testing.assert_close(owned, values[:, ::2])
        return owned

    monkeypatch.setattr(load_stats, "reduce_scatter_tensor", reduce_local)
    bins = 4
    with torch.inference_mode():
        first = collect(1)
    workspace = state.collector.workspace
    assert not workspace.send.is_inference() and not workspace.recv.is_inference()
    assert first.data_ptr() == workspace.recv.data_ptr()
    state.collector.publish(state.model_states)
    state_module._retire_load(model)
    assert collect(2).data_ptr() != first.data_ptr()
    assert first.eq(1).all()
    state_module._retire_load(draft)
    assert collect(3).data_ptr() == first.data_ptr()
    bins = 2
    assert collect(4).data_ptr() == first.data_ptr()
    bins = 4
    assert collect(5).data_ptr() == first.data_ptr()
    assert state.collector.workspace is workspace
    bins = 7
    assert collect(6).data_ptr() != first.data_ptr()
    assert collect(7, torch.int64).dtype == torch.int64
    previous = state.collector.workspace
    group.device_group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    collect(8, torch.int64)
    assert state.collector.workspace is not previous
    state.ft_reset_epoch += 1
    state._discard_samples_from_old_mapping()
    assert state.collector.workspace is None
    assert state.collector.layout is None


def test_reduce_local_load_stats_uses_unaligned_chunk_when_alignment_exceeds_budget(monkeypatch):
    # L=3, EP=2, B=1, E=2 -> total_raw=6, chunk_elems=4 (8 < 12), aligned_8=8 (16 >= 12).
    group = SimpleNamespace(
        device_group=SimpleNamespace(rank=lambda: 1, size=lambda: 2),
        cpu_group=SimpleNamespace(rank=lambda: 1, size=lambda: 2),
    )
    local = PreparedLoadStats(torch.tensor([[[1, 2], [3, 4], [5, 6]]], dtype=torch.int32), np.array([1]))

    def fake_rs(recv_buf, send_flat, *, op, group):
        assert recv_buf.numel() == 4
        summed = send_flat.view(2, 4) * 3
        recv_buf.copy_(summed[1])

    monkeypatch.setattr(load_stats, "reduce_scatter_tensor", fake_rs)
    cpu_consensus_calls: list[torch.Tensor] = []

    def fake_consensus_all_reduce(tensor, *, group):
        assert group is cpu_grp
        cpu_consensus_calls.append(tensor.clone())

    cpu_grp = group.cpu_group
    monkeypatch.setattr(state_module, "all_reduce", fake_consensus_all_reduce)
    monkeypatch.setattr(load_stats, "all_reduce", fake_consensus_all_reduce)
    state = _new_state()
    state.parallel_config = SimpleNamespace(enable_elastic_ep=False)
    reduced = _reduce(state, {"model": local}, group)
    assert len(cpu_consensus_calls) == 1
    assert isinstance(reduced["model"], PreparedLoadStats)
    np.testing.assert_array_equal(reduced["model"].layer_indices, [1])
    torch.testing.assert_close(reduced["model"].values, torch.tensor([[[9, 12]]], dtype=torch.int32))


@pytest.mark.parametrize("sentinel", [False, True])
def test_reduce_local_load_stats_falls_back_on_high_padding_or_elastic_ep(monkeypatch, sentinel):
    monkeypatch.setattr(
        load_stats,
        "reduce_scatter_tensor",
        lambda *_args, **_kwargs: pytest.fail("reduce_scatter_tensor must not run on fallback"),
    )
    all_reduce_groups = []

    def fake_all_reduce(tensor, *, group):
        all_reduce_groups.append(group)
        if group is dev_grp:
            assert tensor.ndim == 1 and tensor.is_contiguous()
            tensor.mul_(2)

    monkeypatch.setattr(state_module, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(load_stats, "all_reduce", fake_all_reduce)
    dev_grp = SimpleNamespace(rank=lambda: 0, size=lambda: 16)
    cpu_grp = SimpleNamespace(rank=lambda: 0, size=lambda: 16)
    group = SimpleNamespace(device_group=dev_grp, cpu_group=cpu_grp)
    state = _new_state()
    state.parallel_config = SimpleNamespace(enable_elastic_ep=False)
    # Single-layer model at EP=16 has 16x padding expansion (>= 2x), so fallback to 1D AllReduce
    # while still sharding owned layers on foreground.
    # The logical counts exclude a sentinel column and can have a gap between bins.
    source = torch.ones((2, 1, 4 + int(sentinel)), dtype=torch.int32)[..., :4]
    stats = {"model": PreparedLoadStats(source, np.array([1, 1]))}
    reduced = _reduce(state, stats, group, generations={"model": 5})
    assert all_reduce_groups == [cpu_grp, dev_grp]
    assert source.eq(1).all()
    owned = reduced["model"]
    assert isinstance(owned, PreparedLoadStats)
    assert owned.values.is_contiguous()
    assert owned.generation == 5
    np.testing.assert_array_equal(owned.layer_indices, [0])
    torch.testing.assert_close(owned.values, torch.full((2, 1, 4), 2, dtype=torch.int32))

    # Non-owner rank gets empty contiguous shard with owned layer indices = [].
    dev_grp_non_owner = SimpleNamespace(rank=lambda: 3, size=lambda: 16)
    cpu_grp_non_owner = SimpleNamespace(rank=lambda: 3, size=lambda: 16)
    all_reduce_groups.clear()

    def fake_all_reduce_non_owner(tensor, *, group):
        all_reduce_groups.append(group)

    monkeypatch.setattr(state_module, "all_reduce", fake_all_reduce_non_owner)
    monkeypatch.setattr(load_stats, "all_reduce", fake_all_reduce_non_owner)
    state_non_owner = _new_state()
    state_non_owner.parallel_config = SimpleNamespace(enable_elastic_ep=False)
    reduced_non_owner = _reduce(
        state_non_owner,
        stats,
        SimpleNamespace(device_group=dev_grp_non_owner, cpu_group=cpu_grp_non_owner),
    )
    assert all_reduce_groups == [cpu_grp_non_owner, dev_grp_non_owner]
    empty_owned = reduced_non_owner["model"]
    assert isinstance(empty_owned, PreparedLoadStats)
    assert empty_owned.values.is_contiguous()
    assert empty_owned.values.shape == (2, 0, 4)
    np.testing.assert_array_equal(empty_owned.layer_indices, [])

    all_reduce_groups.clear()
    monkeypatch.setattr(state_module, "all_reduce", lambda tensor, *, group: all_reduce_groups.append(group))
    monkeypatch.setattr(load_stats, "all_reduce", lambda tensor, *, group: all_reduce_groups.append(group))
    state.parallel_config.enable_elastic_ep = True
    stats_big = {"model": PreparedLoadStats(torch.ones((2, 32, 4), dtype=torch.int32), np.array([1, 1]))}
    reduced_elastic = _reduce(state, stats_big, group)
    assert all_reduce_groups == [dev_grp]
    assert isinstance(reduced_elastic["model"], PreparedLoadStats)


@pytest.mark.parametrize("rank", range(4))
def test_misaligned_cpu_and_device_groups_fail_fast_across_all_ranks(monkeypatch, rank):
    # Only ranks 1 and 2 are swapped, but all ranks must skip the collective.
    cpu = SimpleNamespace(rank=lambda: (0, 2, 1, 3)[rank], size=lambda: 4)
    device = SimpleNamespace(rank=lambda: rank, size=lambda: 4)
    group = SimpleNamespace(cpu_group=cpu, device_group=device)
    monkeypatch.setattr(state_module, "get_eplb_group", lambda: group)
    state = _new_state()
    state._suspended = False
    state.is_async = True
    state.parallel_config = SimpleNamespace(enable_elastic_ep=False)
    state.policy = _custom_policy()
    state.model_states = {"model": _model_state(rebalanced=False)}
    state.rearrange_event = MagicMock()
    state.expert_load_window_size = 2
    state._local_load_collection_mask = torch.ones(2, dtype=torch.int32)
    state._num_recorded_load_steps = 2
    state._load_stats_window_start_index = 0
    state._has_fresh_recorded_load = True
    stats = {"model": PreparedLoadStats(torch.ones(2, 8, 2))}
    votes = []

    def vote(tensor, *, group):
        votes.append(group)
        if group is cpu:
            mismatch = 1 if tensor.numel() > 1 else 0
            assert tensor[mismatch].item() == int(rank in (1, 2))
            tensor[mismatch] = 2

    monkeypatch.setattr(state_module, "all_reduce", vote)
    monkeypatch.setattr(load_stats, "all_reduce", vote)
    message = "cpu_group and device_group must share identical rank ordering"
    with pytest.raises(RuntimeError, match=message):
        state.rearrange()
    with pytest.raises(RuntimeError, match=message):
        _reduce(state, stats, group)
    with pytest.raises(RuntimeError, match=message):
        state.publish_async_load_stats(stats)
    assert votes == [cpu]
    state.rearrange_event.record.assert_not_called()
    assert not state.model_states["model"].rebalanced

    # Replacing the CPU group invalidates the cached decision.
    group.cpu_group = SimpleNamespace(rank=lambda: rank, size=lambda: 4)
    scatter = MagicMock(side_effect=lambda recv, *args, **kwargs: recv.zero_())
    monkeypatch.setattr(load_stats, "reduce_scatter_tensor", scatter)
    _reduce(state, stats, group)
    scatter.assert_called_once()
    assert votes == [cpu, group.cpu_group]


def test_reduce_local_load_stats_all_reduce_fallback_shards_owned_layers_on_foreground(monkeypatch):
    monkeypatch.setattr(
        load_stats,
        "reduce_scatter_tensor",
        lambda *_args, **_kwargs: pytest.fail("high padding ratio must fall back to AllReduce"),
    )
    # Target has 3 layers across EP=16 -> rank 1 owns [1], rank 5 owns [].
    # Draft has 2 layers across EP=16 -> rank 1 owns [1], rank 5 owns [].
    target_rank1 = torch.arange(1, 2 * 3 * 2 + 1, dtype=torch.int32).reshape(2, 3, 2)
    draft_rank1 = torch.arange(101, 101 + 2 * 2 * 4, dtype=torch.int32).reshape(2, 2, 4)

    for rank, expected_target_layers, expected_draft_layers in ((1, [1], [1]), (5, [], [])):
        dev_grp = SimpleNamespace(rank=lambda r=rank: r, size=lambda: 16)
        cpu_grp = SimpleNamespace(rank=lambda r=rank: r, size=lambda: 16)
        group = SimpleNamespace(device_group=dev_grp, cpu_group=cpu_grp)

        def fake_all_reduce(tensor, *, group, expected_dev=dev_grp):
            if group is expected_dev:
                tensor.mul_(3)

        monkeypatch.setattr(state_module, "all_reduce", fake_all_reduce)
        monkeypatch.setattr(load_stats, "all_reduce", fake_all_reduce)
        state = _new_state()
        state.parallel_config = SimpleNamespace(enable_elastic_ep=False)
        reduced = _reduce(
            state,
            {
                "target": PreparedLoadStats(target_rank1.clone(), np.array([1, 2])),
                "draft": PreparedLoadStats(draft_rank1.clone(), np.array([1, 2])),
            },
            group,
            generations={"target": 9, "draft": 10},
        )
        t_out = reduced["target"]
        d_out = reduced["draft"]
        assert isinstance(t_out, PreparedLoadStats)
        assert isinstance(d_out, PreparedLoadStats)
        assert t_out.generation == 9 and d_out.generation == 10
        assert t_out.values.is_contiguous() and d_out.values.is_contiguous()
        np.testing.assert_array_equal(t_out.layer_indices, expected_target_layers)
        np.testing.assert_array_equal(d_out.layer_indices, expected_draft_layers)
        if expected_target_layers:
            torch.testing.assert_close(t_out.values, target_rank1[:, expected_target_layers, :] * 3)
        else:
            assert t_out.values.shape == (2, 0, 2)
        if expected_draft_layers:
            torch.testing.assert_close(d_out.values, draft_rank1[:, expected_draft_layers, :] * 3)
        else:
            assert d_out.values.shape == (2, 0, 4)


def test_rearrange_runs_foreground_reduce_scatter_and_publishes_owned_stats(monkeypatch):
    group = SimpleNamespace(
        device_group=SimpleNamespace(rank=lambda: 1, size=lambda: 2),
        cpu_group=SimpleNamespace(rank=lambda: 1, size=lambda: 2),
    )
    monkeypatch.setattr(state_module, "get_eplb_group", lambda: group)

    cpu_calls = []
    rs_calls: list[torch.Tensor] = []

    def fake_all_reduce(tensor, *, group):
        cpu_calls.append((tensor.clone(), group))

    # Full logical sums expected across rank 0 + rank 1 for layer 1 (owned by rank 1):
    # layer 1 p2l=[1, 0, 0, 1]: rank 0 slots [5, 3] + rank 1 slots [7, 11] -> logical [10, 16]; step 1 -> [48, 54].
    def fake_rs(recv_buf, send_flat, *, op, group):
        assert op is state_module.ReduceOp.SUM
        assert group is group_coord.device_group
        rs_calls.append(send_flat.clone())
        # Rank 0 contributed logical [3, 5] for step 0 and [19, 23] for step 1 on layer 1.
        rank0_layer1 = torch.tensor([[3, 5], [19, 23]], dtype=torch.int32)
        send_view = send_flat.view(2, -1)
        # Rank 1 owns the first layer in each bin of its padded chunk.
        recv_buf.copy_(send_view[1])
        recv_buf.view(2, 2, 2)[:, 0].add_(rank0_layer1)

    group_coord = group
    monkeypatch.setattr(state_module, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(load_stats, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(load_stats, "reduce_scatter_tensor", fake_rs)

    layers = []
    for _ in range(3):
        layer = SimpleNamespace(eplb_state=AscendEplbLayerState())
        layer.eplb_state.local_expert_start = 2
        layer.eplb_state.local_expert_count = 2
        layers.append(layer)

    window = torch.tensor(
        [
            [[0, 0, 3, 5], [0, 0, 7, 11], [0, 0, 13, 17]],
            [[0, 0, 19, 23], [0, 0, 29, 31], [0, 0, 37, 41]],
        ],
        dtype=torch.int32,
    )
    p2l = torch.tensor([[0, 1, 1, 0], [1, 0, 0, 1], [0, 1, 0, 1]], dtype=torch.int32)
    model_state = _model_state(
        model=SimpleNamespace(
            moe_layers=layers,
            num_logical_experts=2,
            num_physical_experts=4,
            num_expert_groups=1,
        ),
        physical_to_logical_map=p2l.clone(),
        expert_load_window=window,
        rebalanced=False,
        _load_mapping_generation=7,
        _observed_load_mapping_generation=7,
    )
    state = _new_state()
    state._suspended = False
    state.static_mode = False
    state.is_async = True
    state.device = torch.device("cpu")
    state.parallel_config = SimpleNamespace(enable_elastic_ep=False)
    state.policy = SimpleNamespace(
        layer_assignment=RoundRobinLayers,
        prepare_local_load_stats=lambda samples: PreparedLoadStats(samples, np.ones(samples.shape[0], dtype=np.int64)),
    )
    state.model_states = {"model": model_state}
    state.expert_load_window_size = 2
    state._local_load_collection_mask = torch.tensor([1, 1], dtype=torch.int32)
    state._physical_load_sample_slots = torch.tensor([0, 1], dtype=torch.long)
    state._num_recorded_load_steps = 2
    state._load_stats_window_start_index = 0
    state._has_fresh_recorded_load = True
    state.get_rank_node_ids = lambda: np.array([0, 0])
    state.rearrange_event = MagicMock()

    state.rearrange()

    assert len(cpu_calls) == 1
    assert cpu_calls[0][1] is group.cpu_group
    assert len(rs_calls) == 1
    assert model_state.rebalanced is True
    assert state._has_fresh_recorded_load is False
    assert isinstance(model_state.eplb_stats, state_module.AscendEplbStats)
    owned = model_state.eplb_stats.prepared()
    assert isinstance(owned, PreparedLoadStats)
    assert owned.generation == 7
    np.testing.assert_array_equal(owned.layer_indices, [1])
    torch.testing.assert_close(owned.values, torch.tensor([[[10, 16]], [[48, 54]]], dtype=torch.int32))


def test_rearrange_falls_back_to_all_reduce_under_elastic_ep(monkeypatch):
    group = SimpleNamespace(
        device_group=SimpleNamespace(rank=lambda: 0, size=lambda: 2),
        cpu_group=SimpleNamespace(rank=lambda: 0, size=lambda: 2),
    )
    monkeypatch.setattr(state_module, "get_eplb_group", lambda: group)
    monkeypatch.setattr(
        load_stats,
        "reduce_scatter_tensor",
        lambda *_args, **_kwargs: pytest.fail("elastic EP must not call reduce_scatter_tensor"),
    )
    dev_all_reduce_calls: list[torch.Tensor] = []

    def fake_all_reduce(tensor, *, group):
        if group is group_coord.device_group:
            dev_all_reduce_calls.append(tensor.clone())
            tensor.mul_(2)

    group_coord = group
    monkeypatch.setattr(state_module, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(load_stats, "all_reduce", fake_all_reduce)

    layers = [SimpleNamespace(eplb_state=AscendEplbLayerState()) for _ in range(2)]
    for layer in layers:
        layer.eplb_state.local_expert_start = 0
        layer.eplb_state.local_expert_count = 2
    model_state = _model_state(
        model=SimpleNamespace(
            moe_layers=layers,
            num_logical_experts=2,
            num_physical_experts=4,
            num_expert_groups=1,
        ),
        physical_to_logical_map=torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=torch.int32),
        expert_load_window=torch.full((2, 2, 4), 3, dtype=torch.int32),
        rebalanced=False,
    )
    state = _new_state()
    state._suspended = False
    state.static_mode = False
    state.is_async = True
    state.device = torch.device("cpu")
    state.parallel_config = SimpleNamespace(enable_elastic_ep=True)
    state.policy = SimpleNamespace(
        layer_assignment=RoundRobinLayers,
        prepare_local_load_stats=lambda samples: PreparedLoadStats(samples, np.ones(samples.shape[0], dtype=np.int64)),
    )
    state.model_states = {"model": model_state}
    state.expert_load_window_size = 2
    state._local_load_collection_mask = torch.tensor([1, 1], dtype=torch.int32)
    state._physical_load_sample_slots = torch.tensor([0, 1], dtype=torch.long)
    state._num_recorded_load_steps = 2
    state._load_stats_window_start_index = 0
    state._has_fresh_recorded_load = True
    state.get_rank_node_ids = lambda: np.array([0, 0])
    state.rearrange_event = MagicMock()

    state.rearrange()

    assert len(dev_all_reduce_calls) == 1
    assert isinstance(model_state.eplb_stats.prepared(), PreparedLoadStats)
    assert model_state.rebalanced is True


def test_coalesced_steps_does_not_diverge_when_one_rank_has_empty_local_window(monkeypatch):
    group = SimpleNamespace(
        device_group=SimpleNamespace(rank=lambda: 0, size=lambda: 2),
        cpu_group=SimpleNamespace(rank=lambda: 0, size=lambda: 2),
    )
    monkeypatch.setattr(state_module, "get_eplb_group", lambda: group)

    rank0_state = _new_state()
    rank0_state.expert_load_window_size = 2
    rank0_state._local_load_collection_mask = torch.zeros(2, dtype=torch.int32)
    rank0_state._physical_load_sample_slots = torch.full((2,), -1, dtype=torch.long)
    rank0_state._num_recorded_load_steps = 0
    rank0_state._load_stats_window_start_index = 0
    rank0_state._has_fresh_recorded_load = False
    rank0_state.model_states = {}

    rank1_state = _new_state()
    rank1_state.expert_load_window_size = 2
    rank1_state._local_load_collection_mask = torch.tensor([1, 0], dtype=torch.int32)
    rank1_state._physical_load_sample_slots = torch.tensor([0, -1], dtype=torch.long)
    rank1_state._num_recorded_load_steps = 1
    rank1_state._load_stats_window_start_index = 0
    rank1_state._has_fresh_recorded_load = True
    rank1_state.model_states = {}

    reduced_payload = torch.tensor([1, 0, 1, 0], dtype=torch.int32)
    monkeypatch.setattr(
        state_module,
        "all_reduce",
        lambda tensor, *, group: tensor.copy_(reduced_payload),
    )

    fresh0, steps0 = rank0_state._resolve_fresh_and_included_load_steps(check_fresh=True)
    fresh1, steps1 = rank1_state._resolve_fresh_and_included_load_steps(check_fresh=True)

    assert fresh0 is True and fresh1 is True
    torch.testing.assert_close(steps0, torch.tensor([0], dtype=torch.long))
    torch.testing.assert_close(steps1, torch.tensor([0], dtype=torch.long))


@pytest.mark.parametrize("slots", [[0, 1], [2, 3, 0, 1], [3, 1, 0], [-1, 2, -1, 0], [-1, -1]])
def test_gather_physical_samples_preserves_order_and_missing_slots(slots):
    window = torch.arange(4 * 2 * 6, dtype=torch.int32).reshape(4, 2, 6)[:, :, 2:4]
    expected = torch.stack([window[i] if i >= 0 else torch.zeros_like(window[0]) for i in slots])
    torch.testing.assert_close(load_stats.gather_physical_samples(window, torch.tensor(slots)), expected)
