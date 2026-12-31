# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnectorScheduler
from vllm.v1.hisparse import runtime
from vllm.v1.hisparse.coordinator import HiSparseCoordinator

from vllm_ascend.hisparse import host_pool
from vllm_ascend.hisparse.backend import AscendHiSparseBackend


def test_scheduler_keeps_host_copies_and_source_ids():
    scheduler = HiSparseConnectorScheduler(async_speculative=False)
    coordinator = Mock(spec=HiSparseCoordinator)
    coordinator.host_group_id = 0
    coordinator.resident_managers = ()
    coordinator.take_host_block_copies.return_value = (object(),)
    scheduler.bind_coordinator(coordinator)
    scheduler.requests = {"r": SimpleNamespace(num_tokens=12)}
    output = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="r", num_computed_tokens=0, block_ids=([1, 2],))],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[], new_block_ids=[([3],)]),
        num_scheduled_tokens={"r": 12},
    )
    metadata = scheduler.build_connector_meta(output)
    assert metadata.host_block_copies == coordinator.take_host_block_copies.return_value
    assert metadata.source_block_ids == (1, 2, 3)


@pytest.mark.parametrize("enabled", [None, False, True])
def test_shared_pool_uses_avsg_host_policy_only_when_enabled(enabled):
    extra = {} if enabled is None else {"enable_avsg": enabled}
    child = {"kv_connector": "HiSparseConnector", "kv_connector_extra_config": extra}
    cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="MultiConnector", kv_connector_extra_config={"connectors": [child]}
        )
    )
    pool = SimpleNamespace(
        backing=None, kv_cache_config=SimpleNamespace(hisparse_shared_host_pool=True), vllm_config=cfg
    )
    backend = Mock(spec=AscendHiSparseBackend)
    with (
        patch.object(runtime.HiSparseHostPool, "allocate", runtime.HiSparseHostPool.allocate),
        patch.object(runtime, "allocate_pinned_host_pool", runtime.allocate_pinned_host_pool),
        patch("vllm.v1.hisparse.backend.get_hisparse_backend", return_value=backend),
        patch.object(host_pool, "uses_memfabric_pd", return_value=True),
        patch.object(host_pool, "AscendHiSparseOffloadManager") as manager,
    ):
        host_pool.install()
        registered = torch.empty(16, dtype=torch.int8)
        manager.return_value.source._hisparse_registration.tensor = registered
        view = runtime.HiSparseHostPool.allocate(pool, 16)
    manager.assert_called_once_with(16, shared=True, prefer_memfd=enabled is True)
    assert view.data_ptr() == registered.data_ptr()
