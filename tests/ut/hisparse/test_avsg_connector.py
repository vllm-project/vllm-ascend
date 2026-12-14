# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config.attention import HiSparseConfig
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnectorScheduler
from vllm.v1.hisparse import runtime
from vllm.v1.hisparse.coordinator import HiSparseCoordinator

from vllm_ascend.hisparse import host_pool
from vllm_ascend.hisparse.backend import AscendHiSparseBackend


@pytest.mark.parametrize("resident", [False, True])
def test_scheduler_keeps_host_copies_and_source_ids(resident):
    if not resident and not hasattr(HiSparseConfig(), "enable_avsg"):
        pytest.skip("Resident-free scheduling requires the companion AVSG Core patch")
    scheduler = HiSparseConnectorScheduler(async_speculative=False)
    coordinator = Mock(spec=HiSparseCoordinator)
    coordinator.host_group_id = 0
    coordinator.resident_managers = (object(),) if resident else ()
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
    assert coordinator.build_row_mirrors.call_count == int(resident)
    assert coordinator.take_residency_updates.call_count == int(resident)


@pytest.mark.parametrize("sparse_config", [SimpleNamespace(), SimpleNamespace(enable_avsg=False)])
def test_native_shared_pool_does_not_request_avsg_hugepages(sparse_config):
    cfg = SimpleNamespace(attention_config=SimpleNamespace(hisparse_config=sparse_config), kv_transfer_config=None)
    pool = SimpleNamespace(backing=None, kv_cache_config=SimpleNamespace(hisparse_shared_host_pool=True),
                           vllm_config=cfg)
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
    manager.assert_called_once_with(16, shared=True, a2_pd=False, place_pages=False)
    assert view.data_ptr() == registered.data_ptr()
