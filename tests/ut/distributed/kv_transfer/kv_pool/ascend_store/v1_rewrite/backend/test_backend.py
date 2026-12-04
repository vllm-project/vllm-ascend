# SPDX-License-Identifier: Apache-2.0
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.backend import open_backend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.backend.memcache import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.backend.mooncake import MooncakeBackend


class TestBackendContracts(TestCase):
    def test_whole_objects_deduplicate_stores_and_scatter_load_results_in_request_order(self):
        view = ((16, 4, 0), (32, 4, 4))
        stored = (("hit", 8, view), ("hit", 8, view))
        loaded = (("hit", 8, view), ("miss", 8, ((48, 8, 0),)))
        for adapter, store_method, load_method, written, read, put_args, get_args in (
            (MemcacheBackend, "batch_put_from_layers", "batch_get_into_layers", 0, 0, (0,), (1,)),
            (MooncakeBackend, "batch_put_from_multi_buffers", "batch_get_into_multi_buffers", 8, 8, (), ()),
        ):
            with self.subTest(adapter=adapter.__name__):
                sdk = Mock()
                backend = adapter(sdk)
                put, get = getattr(sdk, store_method), getattr(sdk, load_method)
                put.return_value, get.return_value = [written], [read, -1]
                self.assertEqual(backend.store(stored), (True, True))
                put.assert_called_once_with(["hit"], [[16, 32]], [[4, 4]], *put_args)
                self.assertEqual(backend.load(loaded), (True, False))
                get.assert_called_once_with(["hit", "miss"], [[16, 32], [48]], [[4, 4], [8]], *get_args)

    def test_existing_and_unopened_layer_keys_return_per_row_without_copy(self):
        objects = (("existing", 8), ("cannot-open", 8))
        for adapter in (MemcacheBackend, MooncakeBackend):
            with self.subTest(adapter=adapter.__name__):
                sdk = Mock()
                sdk.batch_is_exist.return_value = [1, 0]
                sdk.batch_alloc.return_value = [0]
                sdk.batch_put_session_start.return_value = [-1]
                transfer, finish = adapter(sdk).open_store(objects)
                sdk.reset_mock()
                self.assertEqual(transfer({1: ((16, 8, 0),), 0: ((32, 8, 0),)}), (False, True))
                self.assertEqual(finish((True, False)), (True, False))
                self.assertEqual(sdk.mock_calls, [])

    def test_scheduler_lookup_opens_metadata_only_clients(self):
        config = Mock()
        config.parallel_config.assigned_physical_gpu_ids = None
        config.kv_transfer_config.kv_connector_extra_config = {}
        mooncake, memcache = Mock(), Mock()
        rpc = mooncake.MooncakeDistributedStore.return_value
        mmc = memcache.DistributedObjectStore.return_value
        rpc.setup.return_value = mmc.init.return_value = 0
        rpc.close.return_value = mmc.close.return_value = 0
        rpc.batch_is_exist.return_value = [1, 0]
        mmc.batch_get_key_info.return_value = [Mock(**{"size.return_value": 8, "gva_list.return_value": [512]}), None]
        with NamedTemporaryFile(mode="w") as file:
            file.write('{"metadata_server":"http://metadata","master_server_address":"master:50051"}')
            file.flush()
            with (
                patch.dict("os.environ", MOONCAKE_CONFIG_PATH=file.name, ASCEND_GLOBAL_RESOURCE_CONFIG=""),
                patch.dict("sys.modules", mooncake=SimpleNamespace(store=mooncake), memcache_hybrid=memcache),
                patch("vllm.utils.network_utils.get_ip", return_value="127.0.0.1"),
                patch("time.sleep"),
            ):
                for name in ("memcache", "mooncake"):
                    with self.subTest(backend=name):
                        backend = open_backend(config, Mock(), {"backend": name}, metadata_only=True)
                        self.addCleanup(backend.close_client)
                        self.assertEqual(backend.lookup(["hit", "miss"]), (True, False))
        mmc.init.assert_called_once_with(0, init_bm=False)
        options = rpc.setup.call_args.kwargs
        self.assertEqual(
            (options["protocol"], options["global_segment_size"], options["local_buffer_size"]), ("rpc_only", 0, 0)
        )
