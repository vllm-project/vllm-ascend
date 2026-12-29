# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.distributed.eplb import eplb_state as upstream_eplb_state

from vllm_ascend.distributed.eplb import eplb_state as state_module
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbState
from vllm_ascend.distributed.eplb.policy import PreparedLoadStats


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
    state.ft_reset_epoch = state._load_stats_epoch = 0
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
    state.ft_reset_epoch = state._load_stats_epoch = 0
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
    state.ft_reset_epoch = state._load_stats_epoch = 0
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
    state.ft_reset_epoch = state._load_stats_epoch = 0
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
    state.ft_reset_epoch = state._load_stats_epoch = 0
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
    state.ft_reset_epoch = state._load_stats_epoch = 0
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


def test_collect_global_load_stats_skips_empty_window(monkeypatch):
    state = AscendEplbState.__new__(AscendEplbState)
    state.ft_reset_epoch = state._load_stats_epoch = 0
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
    state.ft_reset_epoch = state._load_stats_epoch = 0
    state.model_states = {"model": model_state}
    state.get_rank_node_ids = MagicMock(return_value=np.array([0, 0, 1, 1]))
    state.rearrange_event = MagicMock()
    stats = PreparedLoadStats(torch.ones(2, 1, 3), np.array([2, 1]))

    state.publish_async_load_stats({"model": stats})

    assert model_state.eplb_stats.global_expert_load_window is stats.values
    assert model_state.eplb_stats.sample_counts is stats.sample_counts
    assert model_state.eplb_stats.num_nodes == 2
    assert model_state.eplb_stats.num_gpus == 4
    assert model_state.rebalanced
    state.get_rank_node_ids.assert_called_once_with()
    state.rearrange_event.record.assert_called_once_with()


def test_publish_async_load_stats_reports_fatal_error_before_ensure(monkeypatch):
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
    state.ft_reset_epoch = state._load_stats_epoch = 0
    state.model_states = {"model": model_state}
    state.get_rank_node_ids = MagicMock(return_value=np.array([0, 0, 1, 1]))
    state.rearrange_event = MagicMock()
    state.rearrange_event.ensure_unrecorded.side_effect = AssertionError("fatal error must win")
    state.async_worker_fatal_error = RuntimeError("background worker died")
    state.async_worker_error = None
    stats = PreparedLoadStats(torch.ones(2, 1, 3), np.array([2, 1]))

    state.publish_async_load_stats({"model": stats})

    state.rearrange_event.ensure_unrecorded.assert_not_called()
    state.rearrange_event.record.assert_not_called()
    assert model_state.rebalanced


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
    state.ft_reset_epoch = state._load_stats_epoch = 0

    first = state.get_rank_node_ids()
    second = state.get_rank_node_ids()

    np.testing.assert_array_equal(first, [0, 1, 0, 1, 2])
    np.testing.assert_array_equal(second, first)
    assert [call.args for call in same_node.call_args_list] == [
        (cpu_group, 0),
        (cpu_group, 1),
        (cpu_group, 4),
    ]


def test_rank_node_ids_cache_tracks_group_identity(monkeypatch):
    first_group = MagicMock()
    first_group.size.return_value = 2
    second_group = MagicMock()
    second_group.size.return_value = 2
    current = {"group": first_group}
    monkeypatch.setattr(
        state_module,
        "get_eplb_group",
        lambda: SimpleNamespace(cpu_group=current["group"]),
    )
    same_node = MagicMock(side_effect=([True, False], [False, True], [True, False], [False, True]))
    monkeypatch.setattr(state_module, "in_the_same_node_as", same_node)
    state = AscendEplbState.__new__(AscendEplbState)
    state.ft_reset_epoch = state._load_stats_epoch = 0

    first = state.get_rank_node_ids()
    current["group"] = second_group
    second = state.get_rank_node_ids()

    np.testing.assert_array_equal(first, [0, 1])
    np.testing.assert_array_equal(second, [0, 1])
    assert len(same_node.call_args_list) == 4


def test_update_communicator_invalidates_rank_node_cache(monkeypatch):
    calls = []
    monkeypatch.setattr(
        upstream_eplb_state.EplbState,
        "update_communicator",
        lambda self, model_config, communicator: calls.append((model_config, communicator)),
    )
    state = AscendEplbState.__new__(AscendEplbState)
    state._rank_node_ids = np.array([0, 1])
    state._rank_node_ids_group = object()
    state._rank_node_ids_group_size = 2
    model_config = object()
    communicator = object()

    state.update_communicator(model_config, communicator)

    assert calls == [(model_config, communicator)]
    assert state._rank_node_ids is None
    assert state._rank_node_ids_group is None
    assert state._rank_node_ids_group_size == -1
