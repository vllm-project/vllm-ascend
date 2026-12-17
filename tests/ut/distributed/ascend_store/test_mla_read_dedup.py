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

import ctypes
import unittest
from unittest.mock import MagicMock, patch

import torch

from tests.ut.distributed.ascend_store.test_pool_worker import make_worker, start_patch
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import kv_transfer, pool_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import AscendConnectorMetadata, LoadSpec, ReqMeta


def _copy_ranges(src, dst, sizes, direction):
    assert direction == 2
    for source, dest, size in zip(src.tolist(), dst.tolist(), sizes.tolist(), strict=True):
        ctypes.memmove(dest, source, size)


class TestMLAReadDedup(unittest.TestCase):
    def setUp(self):
        self.packets: list[torch.Tensor] = []
        self.dist = start_patch(self, "torch.distributed")
        self.dist.get_global_rank.return_value = 4
        self.dist.broadcast.side_effect = self.broadcast
        start_patch(self, "torch.npu.current_device", return_value="cpu")
        start_patch(self, "torch.ops._C_ascend.swap_blocks_batch", _copy_ranges, create=True)
        start_patch(self, f"{kv_transfer.__name__}._MLA_BROADCAST_BYTES", 5)

    def broadcast(self, tensor, src, group):
        self.assertEqual(src, 4)  # The TP leader need not be global rank zero.
        if self.dist.get_rank() == 0:
            self.packets.append(tensor.clone())
        else:
            tensor.copy_(self.packets.pop(0))

    def test_replicated_load(self):
        for load_async in (False, True):
            for codes in ([0, 0], [0, -1], [-1, -1]):
                with self.subTest(load_async=load_async, codes=codes):
                    self.check_load(load_async, codes)

    def check_load(self, load_async, codes):
        expected = torch.zeros(4, 8, dtype=torch.uint8)
        for i, block in enumerate([3, 1]):
            if codes[i] == 0:
                expected[block, :3] = 10 + i
                expected[block, 5:7] = 20 + i

        for rank in (0, 1):
            self.dist.get_rank.return_value = rank
            worker = make_worker(
                self,
                use_mla=True,
                tp_size=2,
                tp_rank=rank,
                extra_config={"load_async": load_async, "mla_read_dedup": True},
            )
            worker.can_put = False
            cache = torch.zeros_like(expected)
            ptr = cache.data_ptr()
            worker.token_database.set_group_buffers({0: [ptr, ptr + 5]}, {0: [3, 2]}, {0: [8, 8]})

            def get(keys, addrs, sizes):
                if not load_async:
                    stream.return_value.synchronize.assert_called_once()
                self.assertEqual(len(keys), 2)
                for i, (first, second) in enumerate(addrs):
                    if codes[i] == 0:
                        ctypes.memset(first, 10 + i, 3)
                        ctypes.memset(second, 20 + i, 2)
                return codes

            worker.m_store.get.side_effect = get
            meta = AscendConnectorMetadata(set())
            meta.add_request(
                ReqMeta(
                    req_id="r",
                    token_len_chunk=32,
                    block_ids=[3, 1],
                    block_hashes=["a", "b"],
                    load_spec=LoadSpec(0, 32, True),
                )
            )
            with patch.object(pool_worker, "get_tp_group"), patch.object(torch.npu, "current_stream") as stream:
                worker._start_kv_transfer_threads()
                try:
                    worker.start_load_kv(meta)
                    if load_async:
                        worker.kv_recv_thread.drain()
                        self.assertEqual(worker.kv_recv_thread.get_and_clear_finished_requests(), {"r"})
                finally:
                    worker.shutdown()
            self.assertEqual(worker.m_store.get.call_count, int(rank == 0))
            self.assertEqual(worker.get_stats().data["load_get_keys"], 2 if rank == 0 else 0)
            self.assertEqual(worker.get_block_ids_with_load_errors(), {b for b, code in zip([3, 1], codes) if code})
            self.assertTrue(torch.equal(cache, expected))
        self.assertFalse(self.packets)
        self.assertEqual(self.dist.destroy_process_group.call_count, 2 if load_async else 0)
        self.dist.destroy_process_group.reset_mock()

    def test_different_local_strides_and_partial_pages(self):
        # The leader can merge adjacent ranges. Peers can have gaps at different offsets.
        src = torch.arange(1, 10, dtype=torch.uint8)
        dest = torch.zeros(12, dtype=torch.uint8)
        store = MagicMock()
        store.get.return_value = [0, 0, 0]
        for rank, cache, offsets in ((0, src, [0, 3, 5, 6]), (1, dest, [7, 0, 5, 2])):
            self.dist.get_rank.return_value = rank
            a, b, c, d = [cache.data_ptr() + offset for offset in offsets]
            ret = kv_transfer.get_mla_kv(
                store, ["a", "b", "c"], [[a], [b], [c, d]], [[3], [2], [1, 3]], self.dist.group
            )
            self.assertEqual(ret, [0, 0, 0])
        self.assertEqual(dest.tolist(), [4, 5, 7, 8, 9, 6, 0, 1, 2, 3, 0, 0])
        store.get.assert_called_once()

    def test_backend_failure_reaches_peers(self):
        buf = torch.zeros(5, dtype=torch.uint8)
        for result in (None, [0, 0], RuntimeError("GET")):
            store = MagicMock()
            store.get.side_effect = [result]
            for rank in (0, 1):
                self.dist.get_rank.return_value = rank
                self.assertEqual(kv_transfer.get_mla_kv(store, ["k"], [[buf.data_ptr()]], [[5]], self.dist.group), [1])
            store.get.assert_called_once()

    def test_fallback(self):
        for name, options, extra in (
            ("default", {}, {}),
            ("non-MLA", {"use_mla": False}, {"mla_read_dedup": True}),
            ("TP mismatch", {}, {"mla_read_dedup": True, "decode_tp_size": 4}),
            ("backend", {}, {"mla_read_dedup": True, "backend": "yuanrong"}),
            ("DCP", {"dcp_size": 2}, {"mla_read_dedup": True}),
            ("PCP", {"pcp_size": 2}, {"mla_read_dedup": True}),
        ):
            with self.subTest(name=name):
                worker = make_worker(self, **{"use_mla": True, "tp_size": 2, **options}, extra_config=extra)
                worker.can_put = False
                with patch.object(pool_worker, "get_tp_group") as tp:
                    worker._start_kv_transfer_threads()
                    tp.assert_not_called()
                self.assertIsNone(worker._mla_read_group)
