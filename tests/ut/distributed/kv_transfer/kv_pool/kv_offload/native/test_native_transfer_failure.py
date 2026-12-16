# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch
from vllm.v1.kv_offload.base import CanonicalKVCacheRef, DevicePointers, TransferResult
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec

from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native import cpu_npu


@pytest.fixture
def dma(monkeypatch):
    npu = MagicMock()
    npu.Stream.side_effect = Mock
    npu.Event.side_effect = lambda **_: Mock()
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    copy = Mock()
    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", copy, raising=False)
    monkeypatch.setattr(cpu_npu, "is_pin_memory_available", lambda: False)
    return copy


@pytest.fixture(params=[True, False], ids=["store", "load"])
def handler(request, dma):
    host = torch.empty((2, 16), dtype=torch.int8)
    device = SimpleNamespace(ndim=2, dtype=host.dtype, shape=host.shape, device=SimpleNamespace(type="npu"))
    return cpu_npu.SingleDirectionNPUOffloadingHandler(
        [device], [host], 1, [[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=16)]], npu_to_cpu=request.param
    )


def submit(handler, job_id):
    device = DevicePointers(
        ptrs=np.array([0], dtype=np.uint64),
        sizes=np.array([16], dtype=np.uint64),
        group_block_counts=(1,),
        group_data_ref_counts=(1,),
        block_indices=(0,),
    )
    host = CPULoadStoreSpec([0])
    src, dst = (device, host) if handler.npu_to_cpu else (host, device)
    assert handler.transfer_async(job_id, src, dst)
    return handler._transfers[-1]


@pytest.mark.parametrize("stream_fence", [False, True])
def test_compute_wait_uses_latest_requested_fence(handler, stream_fence):
    submit(handler, 1)
    target = submit(handler, 2)
    target.use_stream_fence = stream_fence
    submit(handler, 3)
    compute = torch.npu.current_stream()
    handler.make_compute_wait({1, 2, 99})
    if stream_fence:
        compute.wait_stream.assert_called_once_with(target.stream)
        compute.wait_event.assert_not_called()
    else:
        compute.wait_event.assert_called_once_with(target.end_event)
        compute.wait_stream.assert_not_called()
    target.stream.synchronize.assert_not_called()
    target.end_event.synchronize.assert_not_called()


def test_partial_submission_keeps_order_and_reports_once(handler, dma):
    dma.side_effect = [RuntimeError("batch submission failed"), None]
    failed = submit(handler, 1)
    failed.end_event.record.assert_called_with(failed.stream)
    failed.end_event.query.side_effect = [False, True]
    assert handler.get_finished() == []
    assert not handler._buffer_pool

    following = submit(handler, 2)
    following.stream.wait_event.assert_called_once_with(failed.end_event)
    following.start_event.elapsed_time.return_value = 5
    assert handler.get_finished() == [
        TransferResult(job_id=1, success=False),
        TransferResult(job_id=2, success=True, transfer_size=16, transfer_time=0.005),
    ]
    assert handler.get_finished() == []
    assert handler._stream_pool == [following.stream]
    assert handler._event_pool == [following.end_event, following.start_event]
    assert len(handler._buffer_pool) == 2
    assert handler._buffer_pool[0][0] is failed.batch_src
    assert handler._buffer_pool[1][0] is following.batch_src


def test_poll_error_drains_before_releasing_blocks(handler):
    transfer = submit(handler, 1)
    transfer.end_event.query.side_effect = RuntimeError("event query failed")
    transfer.stream.synchronize.side_effect = RuntimeError("device unavailable")
    with pytest.raises(RuntimeError, match="device unavailable"):
        handler.get_finished()
    assert handler._transfers[0] is transfer
    assert not handler._buffer_pool

    transfer.stream.synchronize.side_effect = None
    transfer.stream.query.return_value = True
    assert handler.get_finished() == [TransferResult(job_id=1, success=False)]
    assert not handler._stream_pool
    assert not handler._event_pool

    following = submit(handler, 2)
    assert following.batch_src is transfer.batch_src
    assert following.batch_dst is transfer.batch_dst
    assert following.batch_sizes is transfer.batch_sizes
    assert not handler._buffer_pool


@pytest.mark.parametrize("failure", ["submit", "wait"])
def test_wait_flushes_stores_and_stops_failed_sync_loads(handler, dma, failure):
    if failure == "submit":
        dma.side_effect = RuntimeError("copy failed")
    transfer = submit(handler, 1)
    if failure == "wait":
        transfer.end_event.synchronize.side_effect = RuntimeError("event wait failed")
    if handler.npu_to_cpu:
        handler.wait({1})
    else:
        with pytest.raises(RuntimeError, match="sync load job 1 failed"):
            handler.wait({1})
    transfer.end_event.synchronize.assert_called_once_with()
    if failure == "wait":
        transfer.stream.synchronize.assert_called_once_with()
    assert handler.get_finished() == [TransferResult(job_id=1, success=False)]


def test_missing_end_event_uses_stream_fence(handler):
    start, end = Mock(), Mock()
    end.record.side_effect = RuntimeError("cannot record event")
    handler._event_pool.extend([end, start])
    failed = submit(handler, 1)
    failed.stream.synchronize.assert_called_once_with()
    following = submit(handler, 2)
    following.stream.wait_stream.assert_any_call(failed.stream)
    following.end_event.query.return_value = False
    assert handler.get_finished() == [TransferResult(job_id=1, success=False)]
    end.query.assert_not_called()
    handler.shutdown()
    following.end_event.synchronize.assert_called_once_with()


def test_shutdown_retains_descriptors_until_each_transfer_completes(handler, dma):
    first = submit(handler, 1)
    second = submit(handler, 2)
    first_buffers, second_buffers = [
        [weakref.ref(buffer) for buffer in (transfer.batch_src, transfer.batch_dst, transfer.batch_sizes)]
        for transfer in (first, second)
    ]
    # The mock records tensor views passed to the native copy and would pin their bases.
    dma.reset_mock()
    first.end_event.synchronize.side_effect = RuntimeError("event wait failed")
    synchronized = []

    def drain_first_stream():
        assert all(ref() is not None for ref in first_buffers + second_buffers)
        synchronized.append(1)

    def wait_for_second_event():
        assert all(ref() is not None for ref in second_buffers)
        synchronized.append(2)

    first.stream.synchronize.side_effect = drain_first_stream
    second.end_event.synchronize.side_effect = wait_for_second_event
    del first, second

    handler.shutdown()
    assert synchronized == [1, 2]
    assert not handler._transfers
    assert not handler._transfers_by_id


def test_shutdown_retains_pending_jobs_after_failed_stream_drain(handler):
    first = submit(handler, 1)
    second = submit(handler, 2)
    first.end_event.synchronize.side_effect = RuntimeError("event wait failed")
    first.stream.synchronize.side_effect = RuntimeError("stream drain failed")

    with pytest.raises(RuntimeError, match="stream drain failed"):
        handler.shutdown()
    assert list(handler._transfers) == [first, second]
    assert handler._transfers_by_id == {1: first, 2: second}
    assert handler.src_tensors and handler.dst_tensors
    second.end_event.synchronize.assert_not_called()

    first.stream.synchronize.side_effect = None
    handler.shutdown()
    first.end_event.synchronize.assert_called_once_with()
    assert first.stream.synchronize.call_count == 2
    second.end_event.synchronize.assert_called_once_with()
