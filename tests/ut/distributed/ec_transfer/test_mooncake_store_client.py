from contextlib import nullcontext
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.store_client import (
    EmbeddingStoreError,
    EmbeddingStoreOperationError,
)

from tests.ut.distributed.ec_transfer.test_mooncake_memory import _make_pool
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake import store_client as module
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.store_client import AscendMooncakeEmbeddingStoreClient


@pytest.fixture(autouse=True)
def mock_npu_control_calls():
    # These are CPU tensor tests, including when collected on an NPU host.
    with (
        patch.object(module.torch.npu, "set_device"),
        patch.object(module.torch.npu, "current_stream") as current_stream,
    ):
        yield current_stream


def _client(capacity=1024, **kwargs):
    pool = _make_pool(capacity)
    store = MagicMock()
    store.register_buffer.return_value = 0
    client = AscendMooncakeEmbeddingStoreClient(store, pool, **kwargs)
    client.bind_staging_buffer(pool.tensor)
    return client, pool, store


@pytest.mark.parametrize("occupied", [False, True])
def test_original_put_is_rejected_without_staging_or_native_io(occupied):
    client, pool, store = _client(256)
    lease = pool.reserve_bytes([256], torch.device("cpu")) if occupied else None
    free = list(pool._allocator._free)
    source = MagicMock()
    source.device.type = "npu"
    with (
        patch.object(pool, "stage_with_headers", side_effect=AssertionError("fallback must not stage")),
        pytest.raises(EmbeddingStoreOperationError, match="fallback is disabled"),
    ):
        client.put_tensor("key", source)
    assert pool._allocator._free == free and not client._poisoned
    store.batch_put_from_multi_buffers.assert_not_called()
    if lease is not None:
        pool.release(lease)


def test_registered_put_only_uses_fixed_pool_and_retains_unknown_completion():
    client, pool, store = _client(256)
    source = torch.ones((1, 8))
    lease = pool.stage_with_headers([source], [client.prepare_put_header(source)])
    store.batch_put_from_multi_buffers.return_value = [-1]
    with pytest.raises(EmbeddingStoreError):
        client.put_registered_tensors([("key", lease.tensors[0])])
    assert client._poisoned and pool._poisoned
    assert client._unsafe_owners and lease.regions
    store.unregister_buffer.assert_not_called()


def test_registered_put_batches_objects_in_one_native_call():
    client, pool, store = _client(512)
    sources = [torch.ones((1, 8)), torch.zeros((1, 8))]
    lease = pool.stage_with_headers(sources, [client.prepare_put_header(tensor) for tensor in sources])
    items = [(key, tensor) for key, tensor in zip(("first", "second"), lease.tensors, strict=True)]
    store.batch_put_from_multi_buffers.return_value = [0, -705]
    assert client.put_registered_tensors(items) == [0, -705]
    store.batch_put_from_multi_buffers.assert_called_once_with(
        [key for key, _ in items],
        [[header.data_ptr(), tensor.data_ptr()] for header, tensor in zip(lease.headers, lease.tensors, strict=True)],
        [[24, tensor.nbytes] for tensor in lease.tensors],
        client.replicate_config,
    )
    assert not client._poisoned
    pool.release(lease)


def test_npu_cache_copy_records_event_without_host_synchronization(mock_npu_control_calls):
    client, _, _ = _client(256)
    copy_stream = MagicMock()
    copy_event = MagicMock()
    target = MagicMock()
    target.device.type = "npu"
    payload = MagicMock()
    loaded = {"key": target}
    compute_stream = mock_npu_control_calls.return_value
    calls = MagicMock()
    calls.attach_mock(copy_stream.wait_stream, "wait_stream")
    calls.attach_mock(target.record_stream, "record_stream")
    calls.attach_mock(target.copy_, "copy")
    calls.attach_mock(copy_event.record, "record_event")
    with (
        patch.object(module.torch.npu, "Stream", return_value=copy_stream),
        patch.object(module.torch.npu, "stream", return_value=nullcontext()),
        patch.object(module.torch.npu, "Event", return_value=copy_event),
    ):
        result = client._copy_loaded_payloads(
            loaded,
            {"key": payload},
            torch.device("cpu"),
        )
    with (
        patch.object(module.MooncakeEmbeddingStoreClient, "load_tensors", return_value=loaded),
        patch.object(module.torch, "device", return_value=target.device),
    ):
        assert client.load_tensors({}, "npu:0") is loaded
    assert calls.mock_calls == [
        call.wait_stream(compute_stream),
        call.record_stream(copy_stream),
        call.copy(payload, non_blocking=True),
        call.record_event(copy_stream),
    ]
    compute_stream.synchronize.assert_not_called()
    assert result is copy_event
    compute_stream.wait_event.assert_called_once_with(copy_event)
    copy_stream.synchronize.assert_not_called()


def test_get_event_failure_poisons_and_retains_lease():
    client, pool, _ = _client(256)
    lease = pool.reserve_bytes([64], torch.device("cpu"))
    copy_event = MagicMock()
    copy_event.synchronize.side_effect = RuntimeError("copy completion unknown")
    client._defer_get_release(lease, copy_event, [], [], torch.device("cpu"))
    client._get_completion_executor.submit(lambda: None).result(timeout=3)
    client._get_completion_executor.shutdown(wait=True)
    assert client._poisoned
    assert pool._allocator._free == []
