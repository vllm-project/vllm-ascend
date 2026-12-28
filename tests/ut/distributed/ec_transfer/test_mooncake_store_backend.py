from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake import store_backend as module
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.store_backend import (
    AscendDeferredStoreBackend,
    PreparedStorePut,
)


def test_encoder_batch_uses_one_exists_and_at_most_one_put_call():
    client = MagicMock()
    client.batch_exists.return_value = [True, False]
    client.put_prepared_tensors.return_value = [0]
    backend = AscendDeferredStoreBackend(client, "namespace", max_pending_bytes=1024)
    backend.prepare_saves(dict.fromkeys(("first", "second")))
    first, second = torch.ones(1, 32), torch.zeros(1, 32)
    backend.save_output("first", first)
    backend.save_output("second", second)

    prepared = backend.claim_saves(["first", "second"])
    assert list(prepared) == ["first", "second"]
    client.batch_exists.assert_not_called()

    puts = [
        PreparedStorePut(prepared["first"], [10], [128], [first]),
        PreparedStorePut(prepared["second"], [20], [128], [second]),
    ]
    backend.submit_prepared_batch(puts).result(timeout=1)
    backend.reap()

    client.batch_exists.assert_called_once_with([prepared["first"].pool_key, prepared["second"].pool_key])
    put = puts[1]
    client.put_prepared_tensors.assert_called_once_with([(put.ticket.pool_key, put.addresses, put.sizes, put.owners)])
    assert backend._pending == {}
    assert backend._pending_bytes == 0
    backend.shutdown()


@pytest.mark.parametrize("mode,offload,expected", [("embedded", True, True), ("remote", True, False)])
def test_store_setup_passes_native_ssd_flag_only_to_embedded_owner(mode, offload, expected):
    config = MagicMock(mode=mode, enable_offload=offload, tenant_id=module.DEFAULT_TENANT_ID)
    store = MagicMock()
    store.setup.return_value = 0
    module._setup_store_engine(store, config, "host", "shared")
    assert store.setup.call_args.kwargs.get("enable_ssd_offload", False) is expected


def test_pending_item_limit_and_aligned_put_pool_budget_refund():
    client = MagicMock()
    client.batch_exists.return_value = [False]
    client.put_prepared_tensors.return_value = [0]
    backend = AscendDeferredStoreBackend(
        client, "ns", max_pending_bytes=4096, max_pending_items=1, max_put_pool_bytes=256
    )
    backend.prepare_saves(dict.fromkeys(("a", "b")))
    backend.save_output("a", torch.ones(8))
    backend.save_output("b", torch.ones(8))
    assert set(backend._pending) == {"a"}
    ticket = backend.claim_saves(["a"])["a"]
    assert not backend.reserve_put_pool(ticket, 512)
    assert backend.reserve_put_pool(ticket, 256)
    assert backend._put_pool_bytes == 256
    backend.abort_prepared(ticket)
    assert backend._pending_bytes == backend._put_pool_bytes == 0
    backend.save_output("b", torch.ones(8))
    ticket = backend.claim_saves(["b"])["b"]
    assert backend.reserve_put_pool(ticket, 256)
    backend.submit_prepared_batch([PreparedStorePut(ticket, [10], [32], [])]).result(timeout=3)
    backend.reap()
    assert backend._pending_bytes == backend._put_pool_bytes == 0
    from threading import Event

    started, release = Event(), Event()

    def put(key, tensor):
        started.set()
        assert release.wait(3)
        assert torch.equal(tensor, torch.ones(8))

    client.put_tensor.side_effect = put
    client.exists.return_value = False
    backend.save_output("b", torch.ones(8))
    ticket = backend.claim_saves(["b"])["b"]
    assert not backend.reserve_put_pool(ticket, 512)
    try:
        backend.submit_fallback(ticket)
        assert started.wait(3)
        assert backend._put_pool_bytes == 0 and backend._pending_bytes > 0
    finally:
        release.set()
        ticket.save.future.result(timeout=3)
    backend.reap()
    assert backend._pending_bytes == backend._put_pool_bytes == 0
    backend.shutdown()
