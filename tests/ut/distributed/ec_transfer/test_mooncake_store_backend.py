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
    backend = AscendDeferredStoreBackend(client, "namespace", max_pending_items=2, max_pending_bytes=1024)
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
