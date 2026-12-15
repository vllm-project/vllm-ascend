# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.distributed.eplb import eplb_state as upstream_eplb_state

from vllm_ascend.ascend_config import StairConfig
from vllm_ascend.distributed.eplb import eplb_state as state_module
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbState
from vllm_ascend.distributed.eplb.policy import PreparedLoadStats
from vllm_ascend.distributed.eplb.policy.stair import StairEplbPolicy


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
    state = AscendEplbState.__new__(AscendEplbState)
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
    state = AscendEplbState.__new__(AscendEplbState)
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
    state = AscendEplbState.__new__(AscendEplbState)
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
    state = AscendEplbState.__new__(AscendEplbState)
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
    state = AscendEplbState.__new__(AscendEplbState)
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
    model_state = _model_state(
        model=SimpleNamespace(num_logical_experts=2),
        physical_to_logical_map=torch.tensor([[1, 0, 1]]),
        expert_load_window=torch.tensor([[[2, 3, 5]], [[7, 11, 13]], [[17, 19, 23]]]),
    )
    state = AscendEplbState.__new__(AscendEplbState)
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

    result = AscendEplbState._map_physical_stats_to_logical(
        model_state,
        PreparedLoadStats(torch.tensor([[2, 3, 5]])),
    )

    torch.testing.assert_close(result.values, torch.tensor([[3, 7]]))


def _new_stair_state(window_size):
    state = AscendEplbState.__new__(AscendEplbState)
    state._hixl_session = None
    state._close_error = None
    state.device = torch.device("cpu")
    state.policy = StairEplbPolicy(StairConfig(load_window_bins=2))
    state._configured_policy = state.policy
    state.is_async = True
    state.parallel_config = SimpleNamespace(
        enable_elastic_ep=False, eplb_config=SimpleNamespace(policy="stair", log_balancedness_interval=4)
    )
    state.expert_load_window_size = window_size
    state.expert_load_window_step = 0
    state.expert_rearrangement_step = 1
    state.expert_rearrangement_step_interval = 100
    state.should_record_tensor = torch.tensor(False)
    state._should_record_value = False
    state._pending_balancedness = deque()
    state._has_local_load_windows = False
    state._local_window_write_pending = False
    state.model_states = {}
    return state


def _stair_state(rank, compact_models=()):
    state = _new_stair_state(window_size=4)
    for name, physical_to_logical in {
        "target": torch.tensor([[0, 1, 2, 0], [2, 1, 0, 1]]),
        "draft": torch.tensor([[2, 0, 1, 2, 0, -1]]),
    }.items():
        load_pass = torch.zeros_like(physical_to_logical, dtype=torch.int32)
        model_state = _model_state(
            model=SimpleNamespace(num_moe_layers=load_pass.shape[0], num_logical_experts=3),
            model_name=name,
            physical_to_logical_map=physical_to_logical,
            expert_load_pass=load_pass,
            expert_load_window=load_pass.new_zeros((state.expert_load_window_size, *load_pass.shape)),
            rebalanced=False,
        )
        state.model_states[name] = model_state
        state._initialize_load_stats_state(model_state)
        if name in compact_models:
            state._init_local_load_window(model_state, 2, rank)
    return state


@pytest.mark.parametrize("compact_models", [("target", "draft"), ("target",)], ids=["both-local", "mixed-widths"])
def test_local_stair_window_matches_full_window_through_upstream_step(monkeypatch, compact_models):
    ranks = [SimpleNamespace(size=lambda: 2, rank=lambda rank=rank: rank) for rank in range(2)]
    groups = [
        SimpleNamespace(world_size=2, rank_in_group=rank, device_group=device_group, cpu_group=object())
        for rank, device_group in enumerate(ranks)
    ]
    ep_group = groups[0]
    monkeypatch.setattr(state_module, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(upstream_eplb_state, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(state_module, "get_eplb_group", lambda: ep_group)
    monkeypatch.setattr(torch, "Event", lambda: SimpleNamespace(record=lambda: None, query=lambda: False))
    # The logging path reads the pass before sampling resets it.
    logged_passes = []

    def reduce_log_passes(state, values):
        logged_passes.extend(tensor.clone() for tensor in values)
        return values

    monkeypatch.setattr(AscendEplbState, "_allreduce_list", reduce_log_passes)
    full_states = [_stair_state(rank) for rank in range(2)]
    compact_states = [_stair_state(rank, compact_models) for rank in range(2)]
    rank_counts = (
        {"target": torch.tensor([[1, 80], [70, 2]]), "draft": torch.tensor([[3, 5, 7]])},
        {"target": torch.tensor([[2, 1], [1, 1]]), "draft": torch.tensor([[11, 13, 2000]])},
    )
    for rank, (full, compact) in enumerate(zip(full_states, compact_states)):
        ep_group = groups[rank]
        for state in (full, compact):
            target_pass = state.model_states["target"].expert_load_pass
            target_pass[0, 2 * rank] = 1
            state.step()
            assert state.expert_load_window_step == 0
            assert not state.should_record_tensor.item()
            assert target_pass[0, 2 * rank].item() == 1
            target_pass.zero_()
        for sample in range(6):
            eligible = sample != 3 and (sample != 2 or rank == 0)
            for state in (full, compact):
                state._is_load_sampling_step = True
                state._should_collect_local_load = eligible
                for name, model_state in state.model_states.items():
                    width = rank_counts[rank][name].shape[-1]
                    slots = slice(rank * width, (rank + 1) * width)
                    if eligible:
                        model_state.expert_load_pass[..., slots] = rank_counts[rank][name] * (sample + 1)
                if sample == 0:
                    target = state.model_states["target"]
                    assert state._should_record_current_step(log_stats=True)
                    assert state.expert_load_window_step == 0
                    assert not target.expert_load_window.any()
                    assert target.expert_load_pass[0, 2 * rank].item() == rank_counts[rank]["target"][0, 0].item()
                state.step(log_stats=True)
                assert state.expert_load_window_step == (sample + 1) % state.expert_load_window_size
                assert state.should_record_tensor.item()
                for model_state in state.model_states.values():
                    assert not model_state.expert_load_pass.any()
            for name, full_model in full.model_states.items():
                local_model = compact.model_states[name]
                width = rank_counts[rank][name].shape[-1]
                slots = slice(rank * width, (rank + 1) * width)
                if name in compact_models:
                    assert local_model._local_load_window_slice == slots
                    assert local_model.expert_load_window.shape[-1] == width
                    torch.testing.assert_close(
                        local_model.expert_load_window, full_model.expert_load_window[..., slots]
                    )
                else:
                    assert not hasattr(local_model, "_local_load_window_slice")
                    torch.testing.assert_close(local_model.expert_load_window, full_model.expert_load_window)
    assert len(logged_passes) == 8
    assert logged_passes[0].any()
    for full_index, compact_index in ((0, 2), (1, 3), (4, 6), (5, 7)):
        torch.testing.assert_close(logged_passes[full_index], logged_passes[compact_index])

    def collect_stats(states):
        nonlocal ep_group
        # Replay the other rank's input to each collective in a single CPU process.
        global_mask = sum(state._local_load_collection_mask for state in states)
        local_values = []

        def reduce_stats(values, *, group):
            if group is ep_group.cpu_group:
                order = states[ep_group.rank_in_group]._ordered_load_step_indices()
                values.copy_(global_mask[order])
            elif ep_group.rank_in_group == 0:
                local_values.append(values.clone())
            else:
                values.add_(local_values[0])

        monkeypatch.setattr(state_module, "all_reduce", reduce_stats)
        global_stats = None
        for ep_group, state in zip(groups, states):
            global_stats = state.collect_global_load_stats()
            torch.testing.assert_close(state._last_included_load_steps, torch.tensor([3, 1, 2]))
        assert global_stats is not None
        return global_stats

    expected = collect_stats(full_states)
    actual = collect_stats(compact_states)
    for name in ("target", "draft"):
        torch.testing.assert_close(actual[name].values, expected[name].values)
        np.testing.assert_array_equal(actual[name].sample_counts, [1, 2])
        np.testing.assert_array_equal(actual[name].sample_counts, expected[name].sample_counts)
    # Draft's padding contributes no logical load, despite a nonzero sentinel on rank 1.
    torch.testing.assert_close(
        actual["draft"].values, torch.tensor([[[15, 21, 9]], [[198, 77, 154]]], dtype=torch.int32)
    )

    rank_layout = full_states[0].model_states["target"].physical_to_logical_map.numpy().reshape(2, 2, 2)

    def plan(stats):
        return StairEplbPolicy.plan_rebalance(
            stats.values.numpy(),
            rank_layout,
            np.full(2, np.nan),
            np.zeros(2, dtype=np.int64),
            full_states[0].policy.config,
            stats.sample_counts,
        )

    full_plan = plan(expected["target"])
    compact_plan = plan(actual["target"])
    assert np.any(full_plan.rank_expert_ids != rank_layout)
    for attribute in ("rank_expert_ids", "source_rank_ids", "source_slot_ids"):
        np.testing.assert_array_equal(getattr(compact_plan, attribute), getattr(full_plan, attribute))
    np.testing.assert_allclose(compact_plan.imbalance_ratios, full_plan.imbalance_ratios)

    ep_group = groups[1]
    included = full_states[1]._last_included_load_steps
    for name in ("target", "draft"):
        width = rank_counts[0][name].shape[-1]
        peer_slots = full_states[0]._physical_load_sample_slots[included]
        peer_window = full_states[0].model_states[name].expert_load_window
        peer_load = peer_window[peer_slots, :, :width].sum(dim=-1, dtype=torch.float32)

        def reduce_ratio(values, *, op, group, peer_load=peer_load):
            assert group is ep_group.cpu_group
            if op == state_module.ReduceOp.MAX:
                values.copy_(torch.maximum(values, peer_load))
            else:
                assert op == state_module.ReduceOp.SUM
                values.add_(peer_load)

        monkeypatch.setattr(state_module, "all_reduce", reduce_ratio)
        full_ratio = full_states[1]._compute_model_window_ratio_stats(full_states[1].model_states[name], included)
        local_ratio = compact_states[1]._compute_model_window_ratio_stats(
            compact_states[1].model_states[name], included
        )
        assert local_ratio == full_ratio
        assert local_ratio[1] == included.numel() * peer_window.shape[1]

    for state in (*full_states, *compact_states):
        state.model_states["draft"]._load_mapping_generation += 1
        assert state.collect_global_load_stats() is None


@pytest.mark.parametrize(
    ("redundant_experts", "expected_full_bytes", "expected_local_bytes"),
    [
        pytest.param(0, 61_440_000, 3_840_000, id="384-physical-slots"),
        pytest.param(16, 64_000_000, 4_000_000, id="400-physical-slots"),
    ],
)
def test_target_sized_local_stair_window_storage_and_samples(
    monkeypatch, record_property, redundant_experts, expected_full_bytes, expected_local_bytes
):
    window_size, layers, logical_experts, ep_size = 1000, 40, 384, 16
    physical_experts = logical_experts + redundant_experts
    local_experts = physical_experts // ep_size
    full_shape = (window_size, layers, physical_experts)
    local_shape = (window_size, layers, local_experts)
    full_window = torch.zeros(full_shape, dtype=torch.int32)
    full_bytes = full_window.untyped_storage().nbytes()
    assert full_bytes == expected_full_bytes

    # Rotate the placement per layer and give any extra slots to that layer's first experts.
    layer_ids = torch.arange(layers).unsqueeze(1)
    slot_ids = torch.arange(physical_experts)
    physical_to_logical = (slot_ids + layer_ids + 1) % logical_experts
    logical_to_physical = physical_to_logical[..., :logical_experts].argsort(dim=-1)
    replica_logical_ids = physical_to_logical[..., logical_experts:]
    pass_loads = torch.stack([slot_ids + layer_ids * 2 + 1, slot_ids * 3 + layer_ids + 2]).to(torch.int32)
    gather_indices = logical_to_physical.expand(2, -1, -1)

    def expected_logical_loads(samples):
        # Gather the primary slot, then add its replica where one exists.
        bins = samples[..., :logical_experts].gather(-1, gather_indices)
        bins[:, layer_ids, replica_logical_ids] += samples[..., logical_experts:]
        return bins

    expected_bins = expected_logical_loads(pass_loads)
    model = SimpleNamespace(num_moe_layers=layers, num_logical_experts=logical_experts)

    def upstream_add_model(state, model, model_config, model_name=None):
        state.model_states["target"] = _model_state(
            model=model,
            model_name="target",
            physical_to_logical_map=physical_to_logical,
            expert_load_pass=torch.zeros_like(physical_to_logical, dtype=torch.int32),
            expert_load_window=full_window,
            rebalanced=False,
        )

    monkeypatch.setattr(upstream_eplb_state.EplbState, "add_model", upstream_add_model)
    monkeypatch.setattr(state_module, "hash_config_cached", lambda _: "target")
    ep_rank = 0
    device_group = SimpleNamespace(rank=lambda: ep_rank, size=lambda: ep_size)
    ep_group = SimpleNamespace(world_size=ep_size, rank_in_group=ep_rank, device_group=device_group, cpu_group=object())
    monkeypatch.setattr(state_module, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(upstream_eplb_state, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(state_module, "get_eplb_group", lambda: ep_group)
    peer_bins = None

    def reduce_with_peers(values, *, group):
        if group is ep_group.cpu_group:
            assert values.nonzero().flatten().tolist() == [0, 1]
            values[:2] += ep_size - 1
        else:
            assert group is device_group
            values.add_(peer_bins.reshape(values.shape))

    monkeypatch.setattr(state_module, "all_reduce", reduce_with_peers)
    local_bytes = None
    for ep_rank, compact in ((1, True), (15, True), (15, False)):
        ep_group.rank_in_group = ep_rank
        state = _new_stair_state(window_size)
        state.parallel_config.enable_elastic_ep = not compact
        state.expert_rearrangement_step = window_size
        state.expert_rearrangement_step_interval = 2 * window_size
        state.expert_load_window_step = window_size - 1
        state.add_model(model, object())
        model_state = state.model_states["target"]
        load_pass = model_state.expert_load_pass
        window = model_state.expert_load_window
        owned_slots = slice(ep_rank * local_experts, (ep_rank + 1) * local_experts)
        assert load_pass.shape == physical_to_logical.shape == (layers, physical_experts)
        if compact:
            assert model_state._local_load_window_slice == owned_slots
            assert window.shape == local_shape
            local_bytes = window.untyped_storage().nbytes()
            assert local_bytes == expected_local_bytes
        else:
            assert window is full_window

        for sample, cursor in enumerate((window_size - 1, 0)):
            load_pass[..., owned_slots] = pass_loads[sample, ..., owned_slots]
            state._is_load_sampling_step = True
            state._should_collect_local_load = True
            state.step()
            assert state.expert_load_window_step == (cursor + 1) % window_size
            assert not load_pass.any()
            row = window[cursor] if compact else window[cursor, ..., owned_slots]
            torch.testing.assert_close(row, pass_loads[sample, ..., owned_slots])

        peer_pass = pass_loads.clone()
        peer_pass[..., owned_slots] = 0
        peer_bins = expected_logical_loads(peer_pass)
        global_stats = state.collect_global_load_stats()
        assert global_stats is not None
        stats = global_stats["target"]
        torch.testing.assert_close(stats.values, expected_bins)
        np.testing.assert_array_equal(stats.sample_counts, [1, 1])
        torch.testing.assert_close(state._physical_load_sample_slots[:2], torch.tensor([window_size - 1, 0]))

    record_property("full_window_bytes", full_bytes)
    record_property("local_window_bytes", local_bytes)
    record_property("saved_window_bytes", full_bytes - local_bytes)
    record_property("physical_experts", physical_experts)
    record_property("redundant_experts", redundant_experts)
    record_property("bins_shape", str(tuple(stats.values.shape)))
    record_property("sample_count", int(stats.sample_counts.sum()))
    record_property("samples_per_bin", str(stats.sample_counts.tolist()))
    record_property("tested_ranks", "1,15")


def test_collect_global_load_stats_skips_empty_window(monkeypatch):
    state = AscendEplbState.__new__(AscendEplbState)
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
    state = AscendEplbState.__new__(AscendEplbState)
    state.model_states = {"model": model_state}
    state.get_rank_node_ids = MagicMock(return_value=np.array([0, 0, 1, 1]))
    state.rearrange_event = MagicMock()
    stats = PreparedLoadStats(torch.ones(2, 1, 3), np.array([2, 1]))

    state.publish_async_load_stats({"model": stats})

    assert model_state._policy_load_stats is stats
    assert model_state.eplb_stats.num_nodes == 2
    assert model_state.eplb_stats.num_gpus == 4
    assert model_state.rebalanced
    state.get_rank_node_ids.assert_called_once_with()
    state.rearrange_event.record.assert_called_once_with()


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
    state = AscendEplbState.__new__(AscendEplbState)

    first = state.get_rank_node_ids()
    second = state.get_rank_node_ids()

    np.testing.assert_array_equal(first, [0, 1, 0, 1, 2])
    np.testing.assert_array_equal(second, first)
    assert [call.args for call in same_node.call_args_list] == [
        (cpu_group, 0),
        (cpu_group, 1),
        (cpu_group, 4),
    ]
