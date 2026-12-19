#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import unittest
from unittest.mock import MagicMock, call, patch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from tests.ut.distributed.ascend_store.test_pool_worker import make_worker

# isort: split
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    LoadSpec,
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import (
    SYNC_LOAD_LEASE_TTL_MS,
)


def make_load_request(req_id: str = "r1") -> ReqMeta:
    load_spec = LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=32, can_load=True, token_len=32)
    return ReqMeta(
        req_id=req_id,
        token_len_chunk=32,
        block_ids_by_group=[[100, 101]],
        block_hashes=[b"h0", b"h1"],
        load_spec=load_spec,
    )


def make_metadata(request: ReqMeta) -> AscendConnectorMetadata:
    metadata = AscendConnectorMetadata(set())
    metadata.add_request(request)
    return metadata


def make_sync_bulk_worker(test: unittest.TestCase, backend: str = "memcache", sync_load_lease: bool = True):
    """Worker whose deterministic two-key plan flows through the synchronous bulk get."""
    worker = make_worker(
        test,
        kv_role="kv_consumer",
        extra_config={"backend": backend, "sync_load_lease": sync_load_lease},
    )
    worker.token_database = MagicMock()
    worker.token_database.project_group_ids.return_value = [0]
    worker.token_database.load_mask.return_value = []
    worker.token_database.process_token_key_strings_with_block_ids.return_value = [
        (0, 16, "k0", None, 100),
        (16, 32, "k1", None, 101),
    ]
    worker.token_database.prepare_value.return_value = (1000, 16, 100)
    worker.grouped_block_size = [16]
    worker.group_uses_align_state = [False]
    worker.m_store = MagicMock()
    worker.m_store.get.return_value = [0, 0]
    return worker


class TestSyncBulkLoadLease(unittest.TestCase):
    """The synchronous bulk load must pin pool blobs with a read lease.

    Without the pin the shared pool LRU can evict and reallocate a blob
    while the G2L DMA is in flight, and the DMA silently copies the foreign
    content while every per-key status still reports 0.
    """

    def test_lease_pins_keys_before_get_and_releases_after(self):
        worker = make_sync_bulk_worker(self)
        order = []

        def add_lease(keys, ttl):
            order.append("add_lease")
            return [0] * len(keys)

        def get(keys, addrs, sizes):
            order.append("get")
            return [0] * len(keys)

        def remove_lease(keys):
            order.append("remove_lease")
            return 0

        worker.m_store.batch_add_lease.side_effect = add_lease
        worker.m_store.get.side_effect = get
        worker.m_store.batch_remove_lease.side_effect = remove_lease
        request = make_load_request()

        worker.start_load_kv(make_metadata(request))

        self.assertEqual(order, ["add_lease", "get", "remove_lease"])
        self.assertEqual(worker.m_store.batch_add_lease.call_args, call(["k0", "k1"], SYNC_LOAD_LEASE_TTL_MS))
        self.assertEqual(worker.m_store.get.call_args, call(["k0", "k1"], [1000, 1000], [16, 16]))
        self.assertEqual(worker.m_store.batch_remove_lease.call_args, call(["k0", "k1"]))
        self.assertNotEqual(request.can_save, False)

    def test_partial_lease_failure_fails_request_and_releases_leased_keys(self):
        worker = make_sync_bulk_worker(self)

        def add_lease(keys, ttl):
            if keys == ["k0", "k1"]:
                return [0, 1]  # k1 was evicted from the pool before the lease
            return [1] * len(keys)

        worker.m_store.batch_add_lease.side_effect = add_lease
        request = make_load_request()

        worker.start_load_kv(make_metadata(request))

        # Fail closed exactly like an existing get failure.
        self.assertEqual(request.can_save, False)
        self.assertEqual(worker.get_block_ids_with_load_errors(), {100, 101})
        worker.m_store.get.assert_not_called()
        # The leased subset is released immediately instead of waiting for the TTL.
        self.assertEqual(worker.m_store.batch_remove_lease.call_args_list, [call(["k0"])])

    def test_incomplete_lease_response_fails_request(self):
        worker = make_sync_bulk_worker(self)
        worker.m_store.batch_add_lease.return_value = None
        request = make_load_request()

        worker.start_load_kv(make_metadata(request))

        self.assertEqual(request.can_save, False)
        worker.m_store.get.assert_not_called()
        worker.m_store.batch_remove_lease.assert_not_called()

    def test_lease_is_released_when_get_raises(self):
        worker = make_sync_bulk_worker(self)
        worker.m_store.batch_add_lease.return_value = [0, 0]
        worker.m_store.get.side_effect = RuntimeError("G2L DMA aborted")
        request = make_load_request()

        with self.assertRaises(RuntimeError):
            worker.start_load_kv(make_metadata(request))

        self.assertEqual(worker.m_store.batch_remove_lease.call_args, call(["k0", "k1"]))

    def test_lease_is_skipped_for_non_memcache_backend(self):
        worker = make_sync_bulk_worker(self, backend="mooncake")
        # MooncakeBackend inherits the base class stub that raises NotImplementedError.
        worker.m_store.batch_add_lease.side_effect = NotImplementedError("mooncake has no read leases")
        request = make_load_request()

        worker.start_load_kv(make_metadata(request))

        worker.m_store.batch_add_lease.assert_not_called()
        worker.m_store.batch_remove_lease.assert_not_called()
        worker.m_store.get.assert_called_once()
        self.assertNotEqual(request.can_save, False)


    def test_sync_load_lease_disabled_skips_lease(self):
        # sync_load_lease=false restores the previous unprotected behavior.
        worker = make_sync_bulk_worker(self, sync_load_lease=False)
        request = make_load_request()

        worker.start_load_kv(make_metadata(request))

        worker.m_store.batch_add_lease.assert_not_called()
        worker.m_store.batch_remove_lease.assert_not_called()
        worker.m_store.get.assert_called_once()
        self.assertNotEqual(request.can_save, False)


class TestTpMismatchLoadLease(unittest.TestCase):
    """The tp-mismatch strided load has the same in-flight DMA race."""

    def _make_strided_worker(self, backend: str = "memcache"):
        worker = make_worker(
            self,
            tp_size=2,
            kv_role="kv_consumer",
            extra_config={"backend": backend, "prefill_tp_size": 4},
            num_kv_heads=8,
            num_layers=36,
            num_hidden_layers=36,
        )
        worker.m_store = MagicMock()
        worker.m_store.get.return_value = [0, 0]
        worker._build_tp_mismatch_keys_and_addrs = MagicMock(return_value=(["a", "b"], [[0], [0]], [16, 16], [10, 11]))
        return worker

    def test_tp_mismatch_lease_pins_before_get_and_releases_after(self):
        worker = self._make_strided_worker()
        order = []

        def add_lease(keys, ttl):
            order.append("add_lease")
            return [0] * len(keys)

        def get(keys, addrs, sizes):
            order.append("get")
            return [0] * len(keys)

        def remove_lease(keys):
            order.append("remove_lease")
            return 0

        worker.m_store.batch_add_lease.side_effect = add_lease
        worker.m_store.get.side_effect = get
        worker.m_store.batch_remove_lease.side_effect = remove_lease

        result = worker._load_kv_tp_mismatch([b"h0", b"h1"], [10, 11], 8, 8, "r1")

        self.assertIsNone(result)
        self.assertEqual(order, ["add_lease", "get", "remove_lease"])
        self.assertEqual(worker.m_store.batch_add_lease.call_args, call(["a", "b"], SYNC_LOAD_LEASE_TTL_MS))
        self.assertEqual(worker.m_store.batch_remove_lease.call_args, call(["a", "b"]))

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker.SYNC_LOAD_LEASE_RETRY_COUNT", 1)
    def test_tp_mismatch_fails_closed_when_lease_unavailable(self, _retries):
        worker = self._make_strided_worker()
        worker.m_store.batch_add_lease.return_value = [1, 1]

        result = worker._load_kv_tp_mismatch([b"h0", b"h1"], [10, 11], 8, 8, "r1")

        self.assertFalse(result)
        worker.m_store.get.assert_not_called()
        worker.m_store.batch_remove_lease.assert_not_called()
