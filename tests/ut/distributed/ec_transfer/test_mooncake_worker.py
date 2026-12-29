import ctypes
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from threading import Event
from unittest.mock import MagicMock

import pytest
import torch

from tests.ut.distributed.ec_transfer.test_mooncake_loading import pool_get as pool_get
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake import (
    worker as worker_module,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.store_backend import (
    AscendDeferredStoreBackend,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.worker import (
    AscendECMooncakeWorker,
)


def _make_push(transfer_id: str, nbytes: int = 10) -> MagicMock:
    push = MagicMock()
    push.spec.transfer_id = transfer_id
    push.spec.mm_hash = f"hash-{transfer_id}"
    push.source_tensor = MagicMock(nbytes=nbytes)
    return push


def _make_writable_shard(
    session: str,
    destination: int,
    nbytes: int = 10,
) -> dict[str, object]:
    return {
        "ready": True,
        "cached": False,
        "cancelled": False,
        "write": True,
        "nbytes": nbytes,
        "dst_session": session,
        "dst_ptr": destination,
    }


def _make_lifecycle_worker() -> AscendECMooncakeWorker:
    worker = object.__new__(AscendECMooncakeWorker)
    worker.is_producer = True
    worker._store_loader = None
    worker._get_executor = MagicMock()
    worker._output_store = None
    worker._producer_memory = MagicMock()
    worker._producer_memory.capacity = 1024
    worker._producer_memory._allocator.alignment = 256
    worker._transfer = MagicMock()
    worker._buffer_device = "npu"
    worker._shutdown = False
    worker._dispatcher = None
    worker._control_server = None
    worker._producer_pushes = MagicMock()
    worker._producer_pushes.cancel_requests.return_value = []
    worker._control_executor = MagicMock()
    worker._io_executor = MagicMock()
    worker._shard_pool = None
    worker._control_client = MagicMock()
    worker._cleanup_executor = MagicMock()
    worker._consumer_memory = MagicMock()
    worker._flush_pending_pushes = MagicMock()
    return worker


def test_core_loaded_hit_binds_an_earlier_push_without_repeating_spec(request):
    from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import ECMooncakeConnectorMetadata
    from vllm.distributed.ec_transfer.ec_connector.mooncake.store.loading import StoreLoadSpec

    executor, store, _, _, _, source, spec, _ = request.getfixturevalue("pool_get")
    worker = _make_lifecycle_worker()
    worker._output_store = store
    worker._store_loader = executor
    worker._bind_push_source = MagicMock()
    worker._send_loaded_payloads = lambda identifiers, payloads: []
    cache = {}
    # Gate the native read so the first model step cannot publish the result.
    release = Event()
    receive = store.store_client.store.batch_get_into.side_effect

    def get(*args):
        assert release.wait(3)
        return receive(*args)

    store.store_client.store.batch_get_into.side_effect = get
    try:
        worker.start_save_caches(ECMooncakeConnectorMetadata(store_loads={"0": StoreLoadSpec("image", spec, 0)}), cache)
    finally:
        release.set()
    executor._loads["0"][1].result(timeout=3)
    worker.start_save_caches(ECMooncakeConnectorMetadata(), cache)
    assert torch.equal(cache["image"], source)
    worker._bind_push_source.assert_called_once_with(cache["image"], "image")
    assert worker._store_copy_done == {"0"}
    worker.start_save_caches(ECMooncakeConnectorMetadata(), cache)
    assert not worker._store_copy_done


def _make_capacity_worker(capacity):
    from tests.ut.distributed.ec_transfer.test_mooncake_store_client import _client

    worker = _make_lifecycle_worker()
    client, pool, store = _client(capacity)
    worker._producer_memory = pool
    worker._use_store_independent_te = False
    worker._validate_push_source = MagicMock()
    worker._notify_completions = MagicMock()
    worker._abandon_pushes = MagicMock()
    worker._run_fanout = lambda tasks, on_submit: [task() for task in tasks]
    worker._producer_pushes.resolve_reservations.side_effect = lambda push: [
        _make_writable_shard(push.spec.transfer_id, 1000, push.source_tensor.nbytes)
    ]
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = lambda keys, *args: [0] * len(keys)
    worker._output_store = backend = AscendDeferredStoreBackend(client, "namespace", max_pending_bytes=8192)
    return worker, backend, store


def _admit_outputs(worker, backend, pushes):
    backend.prepare_saves(dict.fromkeys(push.spec.mm_hash for push in pushes))

    def bind(tensor, identifier):
        assert identifier in backend._pending, "PUT admission must precede source publication"
        assert backend._pending[identifier][1].tensor is tensor

    worker._bind_push_source = bind
    for push in pushes:
        worker.save_caches({push.spec.mm_hash: push.source_tensor}, push.spec.mm_hash)


@pytest.mark.parametrize("collect_stats", [False, True])
def test_capacity_boundaries_preserve_delivery_and_reclaim_budgets(collect_stats):
    capacity, nbytes, count = 768, 512, 2
    worker, backend, store = _make_capacity_worker(capacity)
    from vllm.distributed.ec_transfer.ec_connector.mooncake.metrics import (
        ECMooncakeConnectorStats,
        ECMooncakeMetricName,
    )

    worker._collect_stats = collect_stats
    worker._stats = ECMooncakeConnectorStats()
    pushes = [_make_push(str(i), nbytes) for i in range(count)]
    for i, push in enumerate(pushes):
        push.source_tensor = torch.full((1, nbytes // 4), i + 1, dtype=torch.float32)
    _admit_outputs(worker, backend, pushes)
    sent = []
    worker._transfer.write.side_effect = lambda session, addresses, destinations, sizes: sent.append(
        (session, [ctypes.string_at(address, size) for address, size in zip(addresses, sizes, strict=True)])
    )
    pool = worker._producer_memory
    try:
        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(worker._push_batch, pushes)
            try:
                future.result(timeout=3)
            finally:
                if not future.done():
                    pool.poison()  # Wake a broken wave wait instead of hanging the test.
        backend._executor.submit(lambda: None).result(timeout=3)
        backend.reap()
        assert sent == [(p.spec.transfer_id, [p.source_tensor.numpy().tobytes()]) for p in pushes]
        worker._notify_completions.assert_called_once()
        worker._producer_pushes.fail.assert_not_called()
        assert store.batch_put_from_multi_buffers.call_count == count
        snapshot = worker.get_ec_connector_stats()
        if collect_stats:
            stats = snapshot.reduce()
            assert stats[ECMooncakeMetricName.PUSH_BYTES] == nbytes * count
            assert stats[ECMooncakeMetricName.PUSH_SIZE + "_count"] == 1
            assert stats[ECMooncakeMetricName.PUSH_SIZE + "_sum"] == nbytes * count
            assert stats[ECMooncakeMetricName.PUSH_TIME] >= 0
            from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

            from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.connector import AscendECMooncakeConnector

            registry = CollectorRegistry()
            prom = AscendECMooncakeConnector.build_prom_metrics(
                MagicMock(),
                {kind: partial(kind, registry=registry) for kind in (Counter, Gauge, Histogram)},
                ["engine"],
                {0: ["0"]},
            )
            prom.observe(snapshot.data)
            assert (
                registry.get_sample_value(ECMooncakeMetricName.PUSH_BYTES + "_total", {"engine": "0"}) == nbytes * count
            )
            assert registry.get_sample_value(ECMooncakeMetricName.PUSH_SIZE + "_count", {"engine": "0"}) == 1
        else:
            assert snapshot is None and worker._stats.is_empty()
        assert worker.get_ec_connector_stats() is None
        assert backend._pending == {} and backend._pending_bytes == 0 and backend._pending_storages == {}
        assert pool._allocator._free == [(0, capacity)] and not pool._poisoned
    finally:
        backend.shutdown()


def test_unknown_write_in_later_wave_retains_lease_and_never_notifies():
    worker, backend, store = _make_capacity_worker(768)
    worker._output_store = None
    pool = worker._producer_memory
    pushes = [_make_push("first", 512), _make_push("second", 512)]
    for push in pushes:
        push.source_tensor = torch.ones((1, 128))
    worker._transfer.write.side_effect = [None, TimeoutError("native completion unknown")]
    retained = len(worker_module._PROCESS_LIFETIME_EC_OWNERS)
    try:
        worker._push_batch(pushes)
        assert worker._transfer.write.call_count == 2
        worker._notify_completions.assert_not_called()
        worker._producer_pushes.fail.assert_called_once()
        assert pool._poisoned and pool._allocator._free != [(0, 768)]
        assert len(worker_module._PROCESS_LIFETIME_EC_OWNERS) > retained
        with pytest.raises(RuntimeError, match="poisoned"):
            pool.reserve_bytes([1], torch.device("cpu"))
    finally:
        with pytest.raises(RuntimeError, match="poisoned"):
            backend.shutdown()
        del worker_module._PROCESS_LIFETIME_EC_OWNERS[retained:]


def test_direct_get_batch_writes_multiple_payloads_in_one_native_call():
    from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import ECMooncakePushSpec

    from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.worker import AscendProducerPushManager

    worker = _make_lifecycle_worker()
    worker._output_store = None
    manager = AscendProducerPushManager()
    worker._producer_pushes = manager
    worker._notify_completions = MagicMock()
    worker._run_fanout = lambda tasks, on_submit: [task() for task in tasks]
    payloads = {
        "first": torch.arange(4, dtype=torch.float32),
        "second": torch.arange(6, dtype=torch.float32),
    }
    reservations, records = [], []
    for index, (mm_hash, payload) in enumerate(payloads.items()):
        spec = ECMooncakePushSpec(
            mm_hash,
            payload.nbytes,
            tuple(payload.shape),
            "float32",
            "consumer",
            f"transfer-{index}",
            "request",
        )
        reservation: Future[list[dict[str, object]]] = Future()
        record, _ = manager.reserve(spec, lambda reservation=reservation: reservation)
        records.append(record)
        reservations.append(reservation)

    with ThreadPoolExecutor(1) as executor:
        future = manager.submit_loaded_batch(
            payloads,
            executor,
            partial(worker._push_batch, loaded_payloads=payloads),
        )
        assert future is not None
        assert not future.done()
        assert all(record.batch_future is future for record in records)
        assert all(record.source_tensor is payloads[record.spec.mm_hash] for record in records)
        assert manager.cancel_requests({"request"}) == []
        # Cache binding and normal dispatch must not replace or resend loaded payloads.
        manager.bind_source("first", torch.zeros_like(payloads["first"]), None)
        duplicate_executor = MagicMock()
        manager.submit_batches(duplicate_executor, worker._push_batch)
        duplicate_executor.submit.assert_not_called()
        for index, (reservation, payload) in enumerate(zip(reservations, payloads.values(), strict=True)):
            reservation.set_result([_make_writable_shard("peer", 1000 + index * 100, payload.nbytes)])
        future.result(timeout=3)

    worker._transfer.write.assert_called_once_with(
        "peer",
        [payload.data_ptr() for payload in payloads.values()],
        [1000, 1100],
        [payload.nbytes for payload in payloads.values()],
    )
    worker._producer_memory.stage_wait.assert_not_called()
    worker._producer_memory.stage_with_headers.assert_not_called()
    worker._notify_completions.assert_called_once()
    assert all(record.source_tensor is None for record in records)
    manager.poll()
    assert not manager.pending


def test_shutdown_keeps_direct_send_dependencies_alive_until_async_get_settles():
    worker = _make_lifecycle_worker()
    worker._retain_native_owners = MagicMock()
    worker._store_loader = MagicMock()
    worker._get_executor = MagicMock()
    order = []

    def finish_get():
        order.append("get")
        worker._control_executor.shutdown.assert_not_called()
        worker._get_executor.shutdown.assert_not_called()
        worker._control_client.close.assert_not_called()
        raise RuntimeError("fatal GET")

    worker._store_loader.shutdown.side_effect = finish_get
    worker._get_executor.shutdown.side_effect = lambda **kwargs: order.append("send")
    with pytest.raises(RuntimeError, match="fatal GET"):
        worker.close()
    assert order == ["get", "send"]
    worker._control_client.close.assert_called_once()
