# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""The connector hands the worker the device-only answer per residency class."""

from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as _core

from vllm_ascend.hisparse import worker as worker_module
from vllm_ascend.hisparse.connector import (
    AscendHiSparseConnectorMetadata,
    AscendHiSparseConnectorScheduler,
    HiSparseConnector,
)
from vllm_ascend.hisparse.tiered.coordinator import AscendHiSparseCoordinator
from vllm_ascend.hisparse.worker import _STATS_INTERVAL, AscendHiSparseConnectorWorker

_BY_CLASS = {"leader": True, "follower": False}


def test_scheduler_role_builds_the_ascend_scheduler(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import connector as core_connector

    monkeypatch.setattr(KVConnectorBase_V1, "__init__", lambda *args: None)
    monkeypatch.setattr(core_connector, "get_hisparse_steady_state_concurrency", lambda *args: 1.0)
    vllm_config = NS(
        scheduler_config=NS(async_scheduling=False),
        speculative_config=None,
        num_lookahead_tokens=0,
        num_speculative_tokens=0,
        model_config=NS(max_model_len=128),
        attention_config=NS(hisparse_config=NS()),
        additional_config={"hisparse_residency_config": {"role_tiered_offload": True}},
    )
    connector = HiSparseConnector(vllm_config, KVConnectorRole.SCHEDULER, NS(hisparse_host_num_blocks=64))
    scheduler = connector.connector_scheduler
    assert type(scheduler) is AscendHiSparseConnectorScheduler
    assert scheduler.async_speculative is False
    assert scheduler.coordinator is None


def test_scheduler_without_role_tiered_keeps_core_scheduler_and_coordinator(monkeypatch):
    """With the layout off the connector leaves Core's scheduler in place and
    Core binds its coordinator: the feature adds nothing to that flow."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import connector as core_connector

    bound = []
    monkeypatch.setattr(KVConnectorBase_V1, "__init__", lambda *args: None)
    monkeypatch.setattr(core_connector, "get_hisparse_steady_state_concurrency", lambda *args: 1.0)
    monkeypatch.setattr(core_connector.HiSparseConnector, "bind_kv_cache_manager", lambda self, m: bound.append(m))
    vllm_config = NS(
        scheduler_config=NS(async_scheduling=False),
        speculative_config=None,
        num_lookahead_tokens=0,
        num_speculative_tokens=0,
        model_config=NS(max_model_len=128),
        attention_config=NS(hisparse_config=NS()),
        additional_config={},
    )
    connector = HiSparseConnector(vllm_config, KVConnectorRole.SCHEDULER, NS(hisparse_host_num_blocks=64))
    assert type(connector.connector_scheduler) is core_connector.HiSparseConnectorScheduler

    connector.bind_kv_cache_manager("manager")

    assert bound == ["manager"]


def test_scheduler_metadata_carries_the_device_only_answer_per_class():
    """Core's scheduler builds its metadata around ``all_context_pages_on_device``;
    the Ascend metadata also carries what the coordinator answered per class."""
    scheduled = NS(
        has_sync_kv_loads=False,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[], new_block_ids=[]),
        num_scheduled_tokens={},
    )
    coordinator = MagicMock(spec=AscendHiSparseCoordinator)
    coordinator.host_group_id = 0
    coordinator.all_context_pages_on_device.return_value = False
    coordinator.last_pages_on_device_by_class = dict(_BY_CLASS)
    coordinator.take_residency_updates.return_value = {}
    scheduler = AscendHiSparseConnectorScheduler(async_speculative=False)
    scheduler.bind_coordinator(coordinator)

    metadata = scheduler.build_connector_meta(scheduled)

    assert isinstance(metadata, AscendHiSparseConnectorMetadata)
    assert metadata.all_context_pages_on_device is False
    assert metadata.all_pages_on_device_by_class == _BY_CLASS
    assert scheduled.has_sync_kv_loads is True


def test_start_load_kv_marks_pages_per_class_after_the_core_step(monkeypatch):
    """Core's step flags every layer from the all-classes answer; each class
    has its own, so the connector re-flags each handle from its class."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole

    monkeypatch.setattr(KVConnectorBase_V1, "__init__", lambda *args: None)
    worker = NS(start_step=Mock(), prepare_forward=Mock())
    connector = HiSparseConnector(NS(), KVConnectorRole.WORKER, NS(hisparse_host_num_blocks=64))
    connector.connector_worker.start_step = worker.start_step
    connector.connector_worker.prepare_forward = worker.prepare_forward
    # Each handle is flagged from its runtime's class; a KV-sharing reader
    # reads through its target's class.
    leader = NS(runtime=NS(residency_class_name="leader"))
    follower = NS(runtime=NS(residency_class_name="follower"))
    reader = NS(runtime=NS(residency_class_name="follower"))
    connector.connector_worker.cache_handles = [leader, follower]
    connector.connector_worker.kv_sharing_handles = [reader]
    metadata = AscendHiSparseConnectorMetadata(
        None, (), (), {}, False, {}, all_pages_on_device_by_class=dict(_BY_CLASS)
    )
    monkeypatch.setattr(connector, "_get_connector_metadata", lambda: metadata)
    state_indices = torch.zeros(1, dtype=torch.int32)

    connector.start_load_kv(None, request_state_indices=state_indices, request_ids=["r"], num_tokens=1)

    worker.start_step.assert_called_once_with(metadata, state_indices, ["r"], num_tokens=1)
    # Core hands the batch size to the worker's prepare_forward since vLLM 0.36.
    worker.prepare_forward.assert_called_once_with(None, 1, 1)
    assert leader.all_context_pages_on_device is True
    assert follower.all_context_pages_on_device is False
    assert reader.all_context_pages_on_device is False


def test_worker_stats_drain_every_residency_class(monkeypatch):
    """Each class keeps its own hit/miss counters on the stream its resolver
    ran on; a snapshot sums them and the periodic read waits for each class."""
    compute_stream = MagicMock()
    leader_group = NS(copy_stream=MagicMock())
    follower_group = NS(copy_stream=MagicMock())
    # The host copies hold what the previous periodic read brought back.
    leader_cls = NS(
        name="leader",
        swap_stats=torch.tensor([12, 4], dtype=torch.int64),
        swap_stats_host=torch.tensor([12, 4], dtype=torch.int64),
        stats_row_bytes=16,
        members=[NS(index_group=leader_group)],
    )
    follower_cls = NS(
        name="follower",
        swap_stats=torch.tensor([3, 5], dtype=torch.int64),
        swap_stats_host=torch.tensor([3, 5], dtype=torch.int64),
        stats_row_bytes=32,
        members=[NS(index_group=follower_group)],
    )
    leader_group.residency_classes = lambda: [leader_cls]
    follower_group.residency_classes = lambda: [follower_cls]
    worker = AscendHiSparseConnectorWorker.__new__(AscendHiSparseConnectorWorker)
    worker.leader_runtimes = [leader_cls.members[0], follower_cls.members[0]]
    worker._metrics_pending = True
    worker._metrics_calls = 0
    worker._metrics_event = MagicMock()
    worker._metrics_event.query.return_value = True
    worker.backend = NS(is_current_stream_capturing=lambda: False)
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda *a, **k: compute_stream)
    monkeypatch.setattr(_core, "get_tensor_model_parallel_rank", lambda: 0)

    info = Mock()
    monkeypatch.setattr(worker_module, "logger", NS(info=info))
    stats = worker.get_kv_connector_stats()
    # 15 hits, 9 misses; the miss bytes weigh each class's own row size.
    assert stats is not None
    assert (stats.data["cache_hits"], stats.data["cache_misses"]) == ([15], [9])
    assert stats.data["host_to_device_bytes"] == [4 * 16 + 5 * 32]
    # The per-class split is logged for rank 0: misses over lookups per class.
    assert info.call_args.args[1] == "leader#0:4/16 follower#1:5/8"

    # The periodic read: two classes, each waited for on its group's stream,
    # then zeroed.
    worker._metrics_pending = False
    worker._metrics_calls = _STATS_INTERVAL - 1
    compute_stream.wait_stream.reset_mock()
    assert worker.get_kv_connector_stats() is None
    assert {id(call.args[0]) for call in compute_stream.wait_stream.call_args_list} == {
        id(leader_group.copy_stream),
        id(follower_group.copy_stream),
    }
    assert leader_cls.swap_stats.tolist() == [0, 0]
    assert follower_cls.swap_stats.tolist() == [0, 0]
    worker._metrics_event.record.assert_called_once_with()
