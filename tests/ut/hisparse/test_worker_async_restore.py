# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from collections import deque
from concurrent.futures import Future
from unittest.mock import MagicMock, patch

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as _core

from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker


def test_take_transfer_updates_pops_failed_restore_future():
    worker = object.__new__(AscendHiSparseConnectorWorker)
    worker._restore_executor = MagicMock()
    failed = Future()
    failed.set_exception(RuntimeError("dma restore failed"))
    event = MagicMock()
    event.query.return_value = True
    ready = Future()
    ready.set_result((event, (42,)))
    worker._restore_futures = deque([failed, ready])

    with patch.object(_core.HiSparseConnectorWorker, "take_transfer_updates", return_value=([], [])):
        with pytest.raises(RuntimeError, match="dma restore failed"):
            worker.take_transfer_updates()
        _, completed = worker.take_transfer_updates()

    assert completed == [42]
    assert not worker._restore_futures


def test_shutdown_clears_restore_state_and_calls_super_on_sync_error():
    worker = object.__new__(AscendHiSparseConnectorWorker)
    worker._restore_executor = MagicMock()
    worker._restore_stream = MagicMock()
    worker._restore_stream.synchronize.side_effect = RuntimeError("stream sync failed")
    worker._restore_worker = object()
    worker._restore_futures = deque([Future()])

    with (
        patch.object(_core.HiSparseConnectorWorker, "shutdown") as super_shutdown,
        pytest.raises(RuntimeError, match="stream sync failed"),
    ):
        worker.shutdown()

    assert worker._restore_executor is None
    assert not worker._restore_futures
    assert not hasattr(worker, "_restore_worker")
    super_shutdown.assert_called_once()
