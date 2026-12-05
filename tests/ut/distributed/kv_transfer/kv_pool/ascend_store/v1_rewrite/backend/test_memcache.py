# SPDX-License-Identifier: Apache-2.0
from unittest import TestCase
from unittest.mock import Mock, call, patch

import torch

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.backend import memcache


class TestMemcache(TestCase):
    def setUp(self):
        self.sdk = Mock()
        self.backend = memcache.MemcacheBackend(self.sdk)

    def test_layer_store_copies_each_new_key_once_and_preserves_row_results(self):
        objects = (("new", 8), ("existing", 8), ("new", 8), ("failed", 8))
        self.sdk.batch_is_exist.return_value = [0, 1, 0]
        self.sdk.batch_alloc.return_value = [1000, 0]
        self.sdk.batch_copy.return_value = 0
        self.sdk.batch_write_finish.return_value = [0]

        transfer, finish = self.backend.open_store(objects)
        self.sdk.batch_alloc.assert_called_once_with(["new", "failed"], [8, 8], 1, 300_000)
        layer = {i: ((100 + i * 16, 4, 4),) for i in range(len(objects))}
        results = transfer(layer)
        self.assertEqual(results, (True, True, True, False))
        self.sdk.batch_copy.assert_called_once_with([1004], [100], [4], 0)
        self.assertEqual(finish(results), results)
        self.sdk.batch_write_finish.assert_called_once_with(["new"], [0])

    def test_read_uses_leased_address_and_releases_keys_that_disappeared(self):
        def info(address):
            return Mock(**{"size.return_value": 8, "gva_list.return_value": [address]})

        rows = (("present", 8), ("evicted", 8), ("present", 8))
        self.sdk.batch_get_key_info.side_effect = [[info(100), info(200)], [info(300), None]]
        self.sdk.batch_add_lease.return_value = [0, 0]
        self.sdk.batch_remove_lease.return_value = self.sdk.batch_copy.return_value = 0
        transfer, finish = self.backend.open_load(rows)
        self.sdk.batch_remove_lease.assert_called_once_with(["evicted"])
        results = transfer({0: ((16, 4, 4),), 1: ((32, 4, 4),), 2: ((48, 4, 4),)})
        self.assertEqual(results, (True, False, True))
        self.sdk.batch_copy.assert_called_once_with([304, 304], [16, 48], [4, 4], 1)
        self.assertEqual(finish(results), results)
        self.assertEqual(self.sdk.batch_remove_lease.call_args_list, [call(["evicted"]), call(["present"])])

    def test_ssd_load_rewarms_before_using_the_leased_address(self):
        cold = Mock(**{"size.return_value": 8, "gva_list.return_value": [], "type_list.return_value": [2]})
        warm = Mock(**{"size.return_value": 8, "gva_list.return_value": [512]})
        self.sdk.batch_get_key_info.side_effect = [[cold], [warm]]
        self.sdk.register_buffer.return_value = self.sdk.unregister_buffer.return_value = 0
        self.sdk.batch_get_into.return_value = self.sdk.batch_add_lease.return_value = [0]
        self.sdk.batch_copy.return_value = self.sdk.batch_remove_lease.return_value = 0
        scratch = torch.empty(8, dtype=torch.uint8)
        address = scratch.data_ptr()
        with patch.object(torch, "empty", return_value=scratch) as allocate:
            transfer, finish = self.backend.open_load((("cold", 8),))
        allocate.assert_called_once_with(8, dtype=torch.uint8, device="npu")
        self.sdk.assert_has_calls(
            [
                call.register_buffer(address, 8),
                call.batch_get_into(["cold"], [address], [8], 1),
                call.unregister_buffer(address, 8),
                call.batch_add_lease(["cold"], 300_000),
                call.batch_get_key_info(["cold"]),
            ]
        )
        self.assertEqual(finish(transfer({0: ((32, 4, 4),)})), (True,))
        self.sdk.batch_copy.assert_called_once_with([516], [32], [4], 1)
        self.backend.release_resources()
        self.sdk.unregister_buffer.assert_called_once_with(address, 8)

    def test_deferred_registration_uses_only_buffers_still_owned_at_ready(self):
        sdk_module = Mock()
        client = sdk_module.DistributedObjectStore.return_value
        client.init.return_value = client.register_buffer.return_value = client.close.return_value = 0
        with (
            patch.dict("sys.modules", memcache_hybrid=sdk_module),
            patch.object(memcache, "_protocols", return_value=["device_sdma"]),
            patch.object(memcache.MemcacheBackend, "set_device"),
            patch.object(memcache.time, "sleep"),
        ):
            backend = memcache.open_memcache(1, metadata_only=False, defer=True, qos=None)
            backend.register_buffer(32, 16, host=False)
            backend.register_buffer(64, 16, host=False)
            backend.unregister_buffer(32, 16)
            self.assertEqual(backend.lookup(["key"]), (False,))
            client.init.assert_not_called()
            backend.on_kv_cache_ready()
            backend.on_kv_cache_ready()
            client.init.assert_called_once_with(1, init_bm=True)
            client.register_buffer.assert_called_once_with(64, 16)
            backend.close_client()
            client.close.assert_called_once()
