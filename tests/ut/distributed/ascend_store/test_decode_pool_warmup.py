# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
from vllm_ascend.worker import worker as worker_module


@pytest.mark.parametrize("tokens,expected_calls", [(0, 0), (6, 1)])
def test_store_init_follows_scheduled_tokens(tokens, expected_calls):
    step = MagicMock(total_num_scheduled_tokens=tokens)
    scheduler = MagicMock()
    metadata = KVPoolScheduler.build_connector_meta(scheduler, step)
    connector = MagicMock(spec=AscendStoreConnector)
    connector._get_connector_metadata.return_value = metadata
    connector.connector_worker = MagicMock()
    connector.connector_worker.get_finished.return_value = (set(), set())

    # The runner supplies a context in both cases, including no_forward().
    AscendStoreConnector.start_load_kv(connector, SimpleNamespace(attn_metadata=None))
    AscendStoreConnector.get_finished(connector, set())

    assert connector.connector_worker.m_store.ensure_initialized.call_count == expected_calls
    connector.connector_worker.get_finished.assert_called_once_with(set(), metadata)


@pytest.mark.parametrize("wrapped", [False, True])
def test_ep_decode_store_is_ready_before_workers_leave_warmup(wrapped):
    calls = Mock()
    consumer = Mock(spec=AscendStoreConnector)
    consumer.kv_role = "kv_consumer"
    consumer.backend_name = "memcache"
    consumer.connector_worker = Mock()
    consumer.connector_worker.m_store.ensure_initialized = calls.store
    group = SimpleNamespace(sub_connectors=[object(), consumer]) if wrapped else consumer
    parallel = SimpleNamespace(enable_expert_parallel=True, data_parallel_size=16, is_moe_model=True)
    worker = SimpleNamespace(parallel_config=parallel)

    with (
        patch.object(worker_module, "has_kv_transfer_group", return_value=True),
        patch.object(worker_module, "get_kv_transfer_group", return_value=group),
        patch.object(worker_module, "get_ep_group", return_value=calls),
        patch.object(worker_module.torch.npu, "synchronize", calls.sync),
    ):
        worker_module.NPUWorker._initialize_decode_pool_after_warmup(worker)

    assert [item[0] for item in calls.mock_calls] == ["sync", "barrier", "store", "barrier"]
