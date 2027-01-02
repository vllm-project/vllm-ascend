# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exercise inherited worker synchronization without replacing Core methods."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("vllm.v1.hisparse.backend")
from vllm_ascend.hisparse.backend import AscendHiSparseBackend  # noqa: E402


@pytest.mark.parametrize("extra_position", [None, "before", "between", "after"])
@pytest.mark.parametrize("num_tokens_after_padding", [1, 8])
def test_pd_host_mirror_defers_only_shared_consumer_writer(monkeypatch, extra_position, num_tokens_after_padding):
    from vllm.distributed import parallel_state
    from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

    from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
    from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import _HiSparseMooncakePullConnector, _HiSparsePDWorker
    from vllm_ascend.hisparse import host_mirror
    from vllm_ascend.hisparse.connector import HiSparseConnector
    from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker

    calls = []
    device = NS(type="npu")
    output = NS(device=device, stream_id=1, device_index=0, device_type=20)
    output.wait_event = lambda event: calls.append("output wait")
    compute = NS(device=device, wait_event=lambda event: calls.append("compute wait"))
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: compute)
    monkeypatch.setattr(torch, "Stream", lambda **kwargs: output)
    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(host_mirror._DirectMirrorSources, "bind", Mock(return_value=NS(can_defer=lambda worker: True)))

    worker = AscendHiSparseConnectorWorker.__new__(AscendHiSparseConnectorWorker)
    worker._initialized = worker.is_host_writer = True
    worker.backend = AscendHiSparseBackend()
    worker.shared_host_region = object()
    worker.cache_handles = [NS(runtime=NS(device=device))]
    worker._forward_ready_event = worker.host_write_event = Mock()
    worker._pending_dma_descriptors = []
    worker._dma_submitted = False
    worker._in_step = True
    worker._release_completed_dma_descriptors = Mock()

    def submit_mirror(event):
        calls.append("target DMA")
        worker._dma_submitted = True
        worker._pending_dma_descriptors.append(object())

    worker._finish_mirror_phase = submit_mirror
    hisparse = HiSparseConnector.__new__(HiSparseConnector)
    hisparse.connector_worker = worker
    hisparse.finish_forward = lambda: calls.append("regular HiSparse")
    mooncake = _HiSparseMooncakePullConnector.__new__(_HiSparseMooncakePullConnector)
    mooncake.connector_worker = _HiSparsePDWorker.__new__(_HiSparsePDWorker)
    mooncake.connector_worker.kv_transfer_config = NS(is_kv_consumer=True)
    mooncake.finish_forward = lambda: calls.append("Mooncake")
    extra = NS(finish_forward=lambda: calls.append("extra"))
    order = ["hisparse", "Mooncake"]
    if extra_position is not None:
        order.insert({"before": 0, "between": 1, "after": 2}[extra_position], "extra")
    children = {"hisparse": hisparse, "Mooncake": mooncake, "extra": extra}
    multi = AscendMultiConnector.__new__(AscendMultiConnector)
    multi._connectors = [children[name] for name in order]
    inner = ActiveKVConnector.__new__(ActiveKVConnector)
    inner.kv_connector, inner._disabled = multi, False
    inner.pre_forward = Mock()
    inner.post_forward = Mock()
    inner.finalize_step = Mock(side_effect=lambda: calls.append("finalize"))
    runner = NS(kv_connector=inner, output_copy_stream=output, speculator=object())

    proxy = host_mirror.overlap_target_host_mirror(runner)
    assert isinstance(proxy, host_mirror.HostMirrorConnector)
    scheduler_output = NS(has_sync_kv_loads=True, skip_drafts=False)
    batch = NS(has_prefill=False, num_tokens=1, num_tokens_after_padding=num_tokens_after_padding)
    proxy.begin_execution(True)
    proxy.pre_forward(scheduler_output, batch, attn_metadata={})
    proxy.finish_forward()
    assert not worker._in_step
    proxy.post_forward(set(), defer_finalize=True)
    expected = [step for name in order for step in (["target DMA", "output wait"] if name == "hisparse" else [name])]
    assert calls == expected
    proxy.finalize_step()
    assert calls == [*expected, "compute wait", "finalize"]

    calls.clear()
    scheduler_output.skip_drafts = True
    proxy.begin_execution(True)
    proxy.pre_forward(scheduler_output, batch, attn_metadata={})
    proxy.finish_forward()
    assert calls == ["regular HiSparse" if name == "hisparse" else name for name in order]
    worker.is_host_writer = False
    assert host_mirror.overlap_target_host_mirror(runner) is inner
    worker.is_host_writer = True
    mooncake.connector_worker.kv_transfer_config.is_kv_consumer = False
    assert host_mirror.overlap_target_host_mirror(runner) is inner


@pytest.mark.parametrize(
    "reason",
    ["step_disabled", "no_sync_loads", "prefill", "zero_tokens", "missing_batch", "missing_metadata"],
)
def test_host_mirror_ineligible_forward_keeps_connector_finish(monkeypatch, reason):
    from vllm_ascend.hisparse.host_mirror import HostMirrorConnector

    current_stream = Mock()
    monkeypatch.setattr(torch.accelerator, "current_stream", current_stream)
    connector = Mock(_disabled=False)
    worker, output_stream, sources = Mock(), Mock(), Mock()
    proxy = HostMirrorConnector(connector, worker, output_stream, sources)
    scheduler_output = NS(has_sync_kv_loads=reason != "no_sync_loads")
    batch: NS | None = NS(
        has_prefill=reason == "prefill",
        num_tokens=0 if reason == "zero_tokens" else 1,
        num_tokens_after_padding=8,
    )
    if reason == "missing_batch":
        batch = None
    metadata: dict[str, object] | None = None if reason == "missing_metadata" else {}

    proxy.begin_execution(reason != "step_disabled")
    result = proxy.pre_forward(scheduler_output, batch, attn_metadata=metadata)
    proxy.finish_forward()

    assert result is connector.pre_forward.return_value
    connector.pre_forward.assert_called_once_with(scheduler_output, batch, attn_metadata=metadata)
    connector.finish_forward.assert_called_once_with()
    sources.can_defer.assert_not_called()
    worker._finish_mirror_phase.assert_not_called()
    output_stream.wait_event.assert_not_called()
    current_stream.assert_not_called()


@pytest.mark.parametrize("shared", [False, True])
def test_finish_previous_step_orders_local_wait_before_shared_broadcast(monkeypatch, shared):
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker

    from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker

    calls: list[object] = []
    stream = NS(wait_event=lambda event: calls.append(("wait", event)))
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: stream)
    group = NS(broadcast=lambda tensor, src: calls.append(("broadcast", tensor, src)))
    monkeypatch.setattr(worker, "get_tp_group", lambda: group)
    monkeypatch.setattr(worker.HiSparseConnectorWorker, "_finish_previous_step", lambda self: calls.append("finish"))

    state = AscendHiSparseConnectorWorker.__new__(AscendHiSparseConnectorWorker)
    state.host_write_event = object()
    state.shared_host_region = object() if shared else None
    state._host_write_sync = object() if shared else None
    state._finish_previous_step()

    expected: list[object] = ["finish"]
    if shared:
        expected += [("wait", state.host_write_event), ("broadcast", state._host_write_sync, 0)]
    assert calls == expected


def test_worker_extends_core_dma_setup(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as core_worker

    from vllm_ascend.hisparse import worker

    calls = []
    monkeypatch.setattr(worker, "initialize_worker_dma", lambda state: calls.append("ascend"))
    monkeypatch.setattr(core_worker.HiSparseConnectorWorker, "_init_dma", lambda state: calls.append("core"))
    state = worker.AscendHiSparseConnectorWorker.__new__(worker.AscendHiSparseConnectorWorker)
    state._init_dma()
    assert calls == ["core", "ascend"]


def test_worker_inherits_core_step_dma_and_finish():
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import HiSparseConnectorWorker

    from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker

    for name in ("start_step", "_submit_dma_descriptors", "finish_forward"):
        assert getattr(AscendHiSparseConnectorWorker, name) is getattr(HiSparseConnectorWorker, name)


def test_worker_uses_h2d_for_restore_and_resets_direction_on_failure(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import HiSparseConnectorWorker

    from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker

    submit = Mock()
    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", submit, raising=False)
    descriptors = torch.empty(1, dtype=torch.int64)

    def restore(worker, transfers):
        worker.backend.swap_blocks_batch(descriptors, descriptors, descriptors)
        if not transfers:
            raise RuntimeError("restore failed")

    monkeypatch.setattr(HiSparseConnectorWorker, "_restore_pages", restore)
    worker = AscendHiSparseConnectorWorker.__new__(AscendHiSparseConnectorWorker)
    worker.backend = AscendHiSparseBackend()
    worker.shared_host_region = None

    worker._restore_pages([object()])
    with pytest.raises(RuntimeError, match="restore failed"):
        worker._restore_pages([])
    worker.backend.swap_blocks_batch(descriptors, descriptors, descriptors)

    assert [call.args[3] for call in submit.call_args_list] == [0, 0, 1]


@pytest.mark.parametrize(
    ("background", "count", "expected"),
    [
        (True, 32, [32]),
        (True, 33, [33]),
        (True, 2047, [2047]),
        (True, 2048, [2047, 1]),
        (False, 65, [65]),
    ],
)
def test_unmapped_restore_uses_dma_batches_without_waiting(monkeypatch, background, count, expected):
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import HiSparseConnectorWorker

    from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker

    calls = []
    stream = Mock()
    stream.synchronize.side_effect = lambda: calls.append("wait")
    monkeypatch.setattr(torch.npu, "current_stream", lambda: stream)
    descriptors = torch.arange(count, dtype=torch.int64)

    offset = 0

    def submit(src, dst, sizes, direction, *, prefer_small_async):
        nonlocal offset
        assert direction == 0
        assert torch.equal(src, descriptors[offset : offset + len(src)])
        offset += len(src)
        assert torch.equal(dst, src + 1)
        assert torch.equal(sizes, src + 2)
        calls.append(len(src))

    def restore(worker, transfers):
        worker.backend.swap_blocks_batch(descriptors, descriptors + 1, descriptors + 2)

    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", submit, raising=False)
    monkeypatch.setattr(HiSparseConnectorWorker, "_restore_pages", restore)
    worker = AscendHiSparseConnectorWorker.__new__(AscendHiSparseConnectorWorker)
    worker.async_restore = background
    worker.backend = AscendHiSparseBackend()
    worker.shared_host_region = None
    worker._copy_pages([object()])
    assert calls == expected


def test_mapped_restore_failure_retains_descriptors_and_prevents_resubmission(monkeypatch):
    backend = AscendHiSparseBackend()
    mapping = NS(host_address=4096, nbytes=64, closed=False)
    submit = Mock(side_effect=[None, RuntimeError("mapped restore failed")])
    monkeypatch.setattr(backend, "_restore_mapped_pages", submit)
    src = torch.full((513,), 4096, dtype=torch.int64)
    sizes = torch.full_like(src, 64)
    with (
        pytest.raises(RuntimeError, match="mapped restore failed"),
        backend.host_to_device_dma(mapping, background=True),
    ):
        backend.swap_blocks_batch(src, src, sizes)
    assert backend._failed_dma_batches[0][0] is src
    with pytest.raises(RuntimeError, match="previously failed"):
        backend.swap_blocks_batch(src, src, sizes)
    assert submit.call_count == 2


@pytest.mark.parametrize(
    ("device_base", "device_type", "batch_size"),
    [
        (4096, "A5", 2),
        (8192, "A5", 2),
        (8192, "A5", 64),
        (8192, "A5", 65),
        (8192, "A3", 48),
        (8192, "A3", 49),
        (8192, "A3", 257),
    ],
)
@pytest.mark.parametrize("background", [False, True])
def test_follower_restores_from_local_device_mapping(monkeypatch, device_base, device_type, batch_size, background):
    import sys

    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import HiSparseConnectorWorker

    from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker

    submit = Mock()
    sparse_copy = Mock(return_value=0)
    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", submit, raising=False)
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", NS(offload=NS(sparse_copy=sparse_copy)))

    page_bytes = (1152 if device_type == "A3" else 656) * 128
    offsets = torch.arange(batch_size, dtype=torch.int64) * page_bytes + 16
    source = 4096 + offsets
    destination = 16384 + offsets
    sizes = torch.full_like(source, page_bytes)

    def restore(worker, transfers):
        worker.backend.swap_blocks_batch(source, destination, sizes)

    monkeypatch.setattr(HiSparseConnectorWorker, "_restore_pages", restore)
    worker = AscendHiSparseConnectorWorker.__new__(AscendHiSparseConnectorWorker)
    worker.backend = AscendHiSparseBackend()
    worker.is_host_writer = False
    mapping = NS(host_address=4096, device_ptr=device_base, device=torch.device("cpu"))
    worker.shared_host_region = NS(base_tensor=NS(_hisparse_registration=mapping))

    if background:
        worker.async_restore = True
        worker._copy_pages([object()])
    else:
        worker._restore_pages([object()])

    submit.assert_not_called()
    sparse_copy.assert_called_once()
    src, dst, lengths, count, device = sparse_copy.call_args.args
    assert src.tolist() == (device_base + offsets).tolist()
    assert dst.tolist() == destination.tolist()
    assert lengths.dtype == count.dtype == torch.int32
    assert lengths.tolist() == [page_bytes] * batch_size
    assert count.tolist() == [batch_size]
    assert device == mapping.device
    assert source.tolist() == (4096 + offsets).tolist()

    worker.backend.swap_blocks_batch(source, destination, sizes)
    assert submit.call_args.args[3] == 1


@pytest.mark.parametrize("writer", [False, True])
def test_worker_reuses_core_local_events(monkeypatch, writer):
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import HiSparseConnectorWorker

    from vllm_ascend.hisparse import worker

    events = (object(), object())
    manager = NS(is_host_writer=writer, shared_region=None, source=NS(_hisparse_registration=NS(_urma_pool=object())))
    monkeypatch.setattr(worker, "uses_memfabric_pd", lambda transfer: True)
    monkeypatch.setattr(worker.AscendHiSparseOffloadManager, "from_host_pool", lambda pool: manager)

    def initialize(state, *args, **kwargs):
        assert kwargs["shared_host_region"] is None
        assert kwargs["is_host_writer"] is writer
        state.host_write_events = events
        state.host_write_event = events[1]

    monkeypatch.setattr(HiSparseConnectorWorker, "initialize", initialize)
    state = worker.AscendHiSparseConnectorWorker.__new__(worker.AscendHiSparseConnectorWorker)
    state.kv_cache_config = object()
    state.initialize([NS(runtime=NS(host_pool=NS(vllm_config=NS(kv_transfer_config=None))))], [], 1, 1, "cpu", [])
    assert state._owner_mapping is None
    assert state.host_write_events is events
    assert state.host_write_event is events[1]


@pytest.mark.parametrize("source_first", [True, False])
def test_pd_defers_decode_but_not_pull_ack(monkeypatch, source_first):
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiKVConnectorWorkerMetadata
    from vllm.v1.hisparse.coordinator import _HiSparseRequestState

    from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
    from vllm_ascend.hisparse.connector import CoreHiSparseConnector, HiSparseConnector

    class PendingTransfers(dict):
        def values(self):
            pytest.fail("Do not scan all requests for restores")

    connector = HiSparseConnector.__new__(HiSparseConnector)
    states = {key: _HiSparseRequestState() for key in ("a", "b", "spill", "empty")}
    pages = {k: v.in_flight_transfers for k, v in states.items()}
    pending = PendingTransfers()
    coordinator = NS(request_states=states)
    coordinator.pending_transfers = pending
    for i, (key, page) in enumerate((("a", 0), ("a", 1), ("b", 0), ("spill", 0)), 1):
        pages[key][page] = i
        pending[i] = NS(is_restore=key != "spill")
    connector.connector_scheduler = NS(coordinator=coordinator)
    connector._restoring = set()
    multi = AscendMultiConnector.__new__(AscendMultiConnector)
    pull = Mock()
    acks: list[str] = []
    pull.update_connector_output.side_effect = lambda out: acks.extend(out.finished_recving or ())
    multi._connectors = [connector, pull] if source_first else [pull, connector]
    multi._async_restore_source = connector
    monkeypatch.setattr(CoreHiSparseConnector, "update_connector_output", lambda self, output: None)
    output = NS(
        kv_connector_worker_meta=None,
        finished_recving={"a", "b", "spill", "empty", "failed"},
        failed_recving={"failed"},
    )
    multi.update_connector_output(output)
    assert output.finished_recving == {"spill", "failed", "empty"}
    assert set(acks) == {"a", "b", "spill", "empty", "failed"}
    output.finished_recving = None
    coordinator.request_states = Mock()
    multi.update_connector_output(output)
    coordinator.request_states.get.assert_not_called()
    coordinator.request_states = states
    progress = NS(completed_transfer_counts={1: 1})
    output.kv_connector_worker_meta = MultiKVConnectorWorkerMetadata(
        metadata=(progress, None) if source_first else (None, progress)
    )
    del pages["a"][0], pages["b"][0]
    del pending[1], pending[3]
    output.finished_recving = None
    multi.update_connector_output(output)
    assert output.finished_recving == {"b"}
    del pages["a"][1], pending[2]
    output.finished_recving = None
    multi.update_connector_output(output)
    assert output.finished_recving == {"a"}
    output.finished_recving = None
    multi.update_connector_output(output)
    assert not output.finished_recving
    assert len(acks) == 5


def test_async_restore_does_not_block_spill(monkeypatch):
    from collections import deque
    from threading import Event
    from unittest.mock import MagicMock

    from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker

    worker = AscendHiSparseConnectorWorker.__new__(AscendHiSparseConnectorWorker)
    worker._initialized = False
    worker.async_restore = True
    worker._pending_transfer_events = deque()
    worker._enqueued_transfer_ids = []
    npu = MagicMock()
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    release = Event()
    device_done = Event()

    def restore(self, transfers):
        assert release.wait(10)
        self._pending_transfer_events.append((NS(query=device_done.is_set), (100,)))

    monkeypatch.setattr(AscendHiSparseConnectorWorker, "_copy_pages", restore)
    worker._restore_pages([NS(transfer_id=100)])
    try:
        worker._pending_transfer_events.append((NS(query=lambda: True), (200,)))
        worker._enqueued_transfer_ids.append(200)
        assert worker.take_transfer_updates() == ([100, 200], [200])
        release.set()
        worker._restore_executor.submit(lambda: None).result(timeout=10)
        assert worker.take_transfer_updates() == ([], [])
        device_done.set()
        assert worker.take_transfer_updates() == ([], [100])
        assert worker.take_transfer_updates() == ([], [])
    finally:
        release.set()
        worker.shutdown()
    npu.Stream.return_value.synchronize.assert_called_once()
    assert worker._restore_executor is None


def test_async_restore_propagates_submission_failure():
    from collections import deque
    from concurrent.futures import Future

    from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker

    worker = AscendHiSparseConnectorWorker.__new__(AscendHiSparseConnectorWorker)
    worker._enqueued_transfer_ids = []
    worker._pending_transfer_events = deque()
    worker._restore_executor = Mock()
    failed: Future = Future()
    failed.set_exception(RuntimeError("restore failed"))
    worker._restore_futures = deque([failed])
    with pytest.raises(RuntimeError, match="restore failed"):
        worker.take_transfer_updates()


@pytest.mark.parametrize(("count", "chunks"), [(1, [1]), (256, [256]), (257, [256, 1]), (512, [256, 256])])
@pytest.mark.parametrize("shared", [False, True], ids=["private", "shared-tp0"])
def test_mte_owner_background_restore(monkeypatch, count, chunks, shared):
    import sys

    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import HiSparseConnectorWorker

    from vllm_ascend.hisparse import worker

    mapping = NS(
        host_address=4096, device_ptr=8192, nbytes=count * 64, device=torch.device("cpu"), closed=False, _urma_pool=None
    )
    source = NS(_hisparse_registration=mapping)
    region = NS(base_tensor=source) if shared else None
    manager = NS(is_host_writer=True, shared_region=region, source=source)
    monkeypatch.setattr(worker, "uses_memfabric_pd", lambda transfer: True)
    monkeypatch.setattr(worker.AscendHiSparseOffloadManager, "from_host_pool", lambda pool: manager)

    def initialize(state, *args, **kwargs):
        state.is_host_writer = kwargs["is_host_writer"]

    monkeypatch.setattr(HiSparseConnectorWorker, "initialize", initialize)
    state = worker.AscendHiSparseConnectorWorker.__new__(worker.AscendHiSparseConnectorWorker)
    state.initialize(
        [NS(runtime=NS(host_pool=NS(vllm_config=NS(kv_transfer_config=None))))],
        [],
        1,
        1,
        "cpu",
        [],
        shared_host_region=region,
    )
    state.async_restore = True
    state.backend = AscendHiSparseBackend()
    copy = Mock(return_value=0)
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", NS(offload=NS(sparse_copy=copy)))
    dma = Mock()
    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", dma, raising=False)
    stream = Mock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda: stream)
    offsets = torch.arange(count - 1, -1, -1, dtype=torch.int64) * 64
    src, dst, sizes = 4096 + offsets, 16384 + offsets, torch.full_like(offsets, 64)

    def restore(worker, transfers):
        worker.backend.swap_blocks_batch(src, dst, sizes)

    monkeypatch.setattr(HiSparseConnectorWorker, "_restore_pages", restore)
    state._copy_pages([object()])
    dma.assert_not_called()
    stream.synchronize.assert_not_called()
    calls = [call.args for call in copy.call_args_list]
    assert [args[3].item() for args in calls] == chunks
    assert torch.equal(torch.cat([args[0] for args in calls]), 8192 + offsets)
    assert torch.equal(torch.cat([args[1] for args in calls]), dst)
    assert torch.equal(torch.cat([args[2] for args in calls]), sizes)
    state.async_restore = False
    state._copy_pages([object()])
    assert dma.call_args.args[3] == 0
    state.backend.swap_blocks_batch(src, dst, sizes)
    assert dma.call_args.args[3] == 1
    assert copy.call_count == len(chunks)


def test_owner_restore_rejects_invalid_range_and_retains_failed_batch(monkeypatch):
    backend = AscendHiSparseBackend()
    mapping = NS(host_address=4096, nbytes=64, closed=False)
    submit = Mock()
    monkeypatch.setattr(backend, "_restore_mapped_pages", submit)
    src = torch.tensor([4097])
    with backend.host_to_device_dma(mapping, background=True), pytest.raises(ValueError, match="mapped"):
        backend.swap_blocks_batch(src, src, torch.tensor([64]))
    submit.assert_not_called()
    assert backend._failed_dma_batches[0][0] is src
