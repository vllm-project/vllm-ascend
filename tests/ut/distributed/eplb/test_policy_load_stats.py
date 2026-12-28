# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from typing import Any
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


@pytest.mark.parametrize("has_cpu_group", [True, False])
def test_collect_global_load_stats_maps_physical_to_logical(monkeypatch, has_cpu_group):
    cpu_group = object() if has_cpu_group else None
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
    state.device = torch.device("cpu")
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
    expected_group = cpu_group if has_cpu_group else device_group
    assert [call.kwargs["group"] for call in all_reduce.call_args_list] == [
        expected_group,
        expected_group,
    ]
    assert not model_state._pending_cpu_reduce_required
    assert model_state._pending_cpu_reduce_event is None


def test_collect_global_load_stats_deferred_cpu_reduce_double_buffers(monkeypatch):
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
    state.device = torch.device("cpu")
    state.policy = _custom_policy()
    state.model_states = {"model": model_state}
    state.expert_load_window_size = 3
    state._local_load_collection_mask = torch.tensor([1, 0, 1])
    state._physical_load_sample_slots = torch.tensor([0, -1, 2])
    state._num_recorded_load_steps = 3
    state._load_stats_window_start_index = 0

    first = state.collect_global_load_stats(defer_cpu_reduce=True)
    second = state.collect_global_load_stats(defer_cpu_reduce=True)
    third = state.collect_global_load_stats(defer_cpu_reduce=True)

    assert first is not None and second is not None and third is not None
    # Only _resolve_included_load_steps reduces on cpu_group; zero stats all_reduce on foreground.
    assert [call.kwargs["group"] for call in all_reduce.call_args_list] == [cpu_group, cpu_group, cpu_group]
    assert model_state._pending_cpu_reduce_required is True
    assert first["model"].values.data_ptr() != second["model"].values.data_ptr()
    assert first["model"].values.data_ptr() == third["model"].values.data_ptr()
    torch.testing.assert_close(
        first["model"].values,
        torch.tensor([[[3, 7]], [[19, 40]]]),
    )


def test_snapshot_to_pinned_double_buffer_pin_oom_fallback_and_non_oom_reraise(monkeypatch):
    state = AscendEplbState.__new__(AscendEplbState)
    state.device = torch.device("cpu")
    model_state = _model_state()

    class _FakeNpuTensor:
        def __init__(self, backing: torch.Tensor) -> None:
            self._backing = backing
            self.shape = backing.shape
            self.dtype = backing.dtype
            self.device = SimpleNamespace(type="npu")

        def copy_(self, src, non_blocking: bool = False):
            self._backing.copy_(src._backing if isinstance(src, _FakeNpuTensor) else src)
            return self

    src_tensor: Any = _FakeNpuTensor(torch.tensor([[[4, 6]]], dtype=torch.int32))
    pin_attempts: list[bool] = []
    copy_non_blocking: list[bool] = []
    real_empty = torch.empty

    def _fake_empty(*args, **kwargs):
        if kwargs.get("device") == "cpu":
            pin_attempts.append(bool(kwargs.get("pin_memory", False)))
            if kwargs.get("pin_memory", False):
                raise RuntimeError("ACL_ERROR_RT_MEMORY_ALLOCATION 207001")
        buf = real_empty(*args, **{k: v for k, v in kwargs.items() if k != "pin_memory"})

        class _UnpinnedBuf:
            shape = buf.shape
            dtype = buf.dtype
            device = buf.device

            def is_pinned(self) -> bool:
                return False

            def copy_(self, other, non_blocking: bool = False):
                copy_non_blocking.append(non_blocking)
                buf.copy_(other._backing if isinstance(other, _FakeNpuTensor) else other)
                return self

            def tolist(self):
                return buf.tolist()

        return _UnpinnedBuf()

    monkeypatch.setattr(state_module, "PIN_MEMORY", True)
    monkeypatch.setattr(torch, "empty", _fake_empty)
    monkeypatch.setattr(torch, "empty_like", lambda t: _FakeNpuTensor(torch.zeros_like(t._backing)))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(), raising=False)

    host_buf, event = state._snapshot_to_pinned_double_buffer(model_state, src_tensor)
    assert event is None
    assert model_state._local_logical_pin_oom is True
    assert pin_attempts == [True, False]
    assert copy_non_blocking == [False]
    assert host_buf.tolist() == [[[4, 6]]]

    # Sticky latch skips pin_memory=True on subsequent snapshots for the same model.
    host_buf_2, event_2 = state._snapshot_to_pinned_double_buffer(model_state, src_tensor)
    assert event_2 is None
    assert pin_attempts == [True, False, False]
    assert host_buf_2.tolist() == [[[4, 6]]]

    # Unrelated RuntimeError must propagate rather than silently degrading.
    fresh_model_state = _model_state()

    def _unexpected_error(*args, **kwargs):
        if kwargs.get("pin_memory", False):
            raise RuntimeError("unrelated device fault")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _unexpected_error)
    with pytest.raises(RuntimeError, match="unrelated device fault"):
        state._snapshot_to_pinned_double_buffer(fresh_model_state, src_tensor)


def test_compute_model_window_ratio_stats_offloads_non_cpu_load_to_cpu_group(monkeypatch):
    cpu_group = object()
    device_group = object()
    reduce_groups: list[object] = []

    def _fake_reduce(tensor, op=None, group=None):
        reduce_groups.append(group)
        assert tensor.is_cpu

    monkeypatch.setattr(state_module, "get_ep_group", lambda: SimpleNamespace(rank_in_group=0, world_size=2))
    monkeypatch.setattr(
        state_module, "get_eplb_group", lambda: SimpleNamespace(cpu_group=cpu_group, device_group=device_group)
    )
    monkeypatch.setattr(state_module, "all_reduce", _fake_reduce)

    class _FakeDeviceWindow:
        shape = (1, 1, 2)
        device = SimpleNamespace(type="npu")

        def __getitem__(self, _idx):
            return SimpleNamespace(
                sum=lambda **_kwargs: SimpleNamespace(
                    is_cpu=False,
                    cpu=lambda: torch.tensor([[4.0]], dtype=torch.float32),
                )
            )

    state = AscendEplbState.__new__(AscendEplbState)
    model_state = SimpleNamespace(expert_load_window=_FakeDeviceWindow())

    stats = state._compute_model_window_ratio_stats(model_state)

    assert stats == (2.0, 1)
    assert reduce_groups == [cpu_group, cpu_group]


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
