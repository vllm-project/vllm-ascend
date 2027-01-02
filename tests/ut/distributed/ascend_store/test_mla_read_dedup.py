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
        self.dist = start_patch(self, "torch.distributed")
        self.dist.get_world_size.return_value = 2
        start_patch(self, f"{kv_transfer.__name__}.torch.npu.current_device", return_value="cpu")
        self.swap_blocks = start_patch(
            self, "torch.ops._C_ascend.swap_blocks_batch", MagicMock(side_effect=_copy_ranges), create=True
        )
        # Force packets to split inside a page.
        start_patch(self, f"{kv_transfer.__name__}._MLA_EXCHANGE_BYTES", 6)

    def simulate_peers(self, rank, failed, payloads):
        self.dist.get_rank.return_value = rank
        offset = 0

        def reduce(status, op, group):
            self.assertEqual(op, self.dist.ReduceOp.MAX)
            self.assertEqual(status.tolist(), [error if i == rank else 0 for i, error in enumerate(failed)])
            status.copy_(torch.tensor(failed, device="cpu"))

        def gather(output, local, group):
            nonlocal offset
            width = local.numel()
            packets = [data[offset : offset + width].ljust(width, b"\x00") for data in payloads]
            self.assertEqual(bytes(local.tolist()), packets[rank])
            output.copy_(torch.tensor(list(b"".join(packets)), device="cpu"))
            offset += width

        self.dist.all_reduce.side_effect = reduce
        self.dist.all_gather_into_tensor.side_effect = gather

    def test_replicated_load(self):
        for load_async in (False, True):
            for codes in ([0, 0], [0, -1], [-1, -1]):
                with self.subTest(load_async=load_async, codes=codes):
                    self.check_load(load_async, codes)

    def check_load(self, load_async, codes):
        expected = torch.zeros(4, 8, dtype=torch.uint8, device="cpu")
        for i, block in enumerate([3, 1]):
            if codes[i] == 0:
                expected[block, :3] = 10 + i
                expected[block, 5:7] = 20 + i

        for rank in (0, 1):
            payloads = [bytes([10 + i] * 3 + [20 + i] * 2) if not code else b"" for i, code in enumerate(codes)]
            self.simulate_peers(rank, [int(c != 0) for c in codes], payloads)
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

            def get(keys, addrs, sizes, rank=rank):
                if not load_async:
                    stream.return_value.synchronize.assert_called_once()
                self.assertEqual(len(keys), 1)
                if not codes[rank]:
                    first, second = addrs[0]
                    ctypes.memset(first, 10 + rank, 3)
                    ctypes.memset(second, 20 + rank, 2)
                return [codes[rank]]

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
                    with patch.object(torch.npu, "Event") as event_cls:
                        worker.start_load_kv(meta)
                        if load_async:
                            recv_thread = worker.kv_recv_thread
                            recv_thread.mla_read_stream.wait_event.reset_mock()
                            recv_thread.drain()
                            self.assertEqual(recv_thread.get_and_clear_finished_requests(), {"r"})
                            event = event_cls.return_value
                            event_cls.assert_called_once()
                            event.record.assert_called_once()
                            recv_thread.mla_read_stream.wait_event.assert_called_once_with(event)
                        else:
                            event_cls.assert_not_called()
                finally:
                    worker.shutdown()
            worker.m_store.get.assert_called_once()
            self.assertEqual(worker.get_stats().data["load_get_keys"], 1)
            self.assertEqual(worker.get_block_ids_with_load_errors(), {b for b, code in zip([3, 1], codes) if code})
            self.assertTrue(torch.equal(cache, expected))
        self.assertEqual(self.dist.destroy_process_group.call_count, 2 if load_async else 0)
        self.dist.destroy_process_group.reset_mock()

    def test_different_local_strides_and_partial_pages(self):
        # Rank 0 can merge its adjacent pages. Rank 1 has gaps at different offsets.
        for rank, offsets in ((0, [0, 3, 5, 6]), (1, [7, 0, 5, 2])):
            self.simulate_peers(rank, [0, 0, 0], [bytes(range(1, 6)), bytes(range(6, 10))])
            cache = torch.zeros(12, dtype=torch.uint8, device="cpu")
            a, b, c, d = [cache.data_ptr() + offset for offset in offsets]
            store = MagicMock()
            if rank == 0:
                cache[:5] = torch.arange(1, 6, device="cpu")
                store.get.return_value = [0, 0]
            else:
                cache[5] = 6
                cache[2:5] = torch.arange(7, 10, device="cpu")
                store.get.return_value = [0]
            ret = kv_transfer.get_mla_kv(
                store, ["a", "b", "c"], [[a], [b], [c, d]], [[3], [2], [1, 3]], self.dist.group
            )
            self.assertEqual(ret, [0, 0, 0])
            self.assertEqual(store.get.call_args.args[0], ["a", "b"] if rank == 0 else ["c"])
            self.assertEqual(
                cache.tolist(), list(range(1, 10)) + [0] * 3 if rank == 0 else [4, 5, 7, 8, 9, 6, 0, 1, 2, 3, 0, 0]
            )

    def test_exchange_buffers_reuse_and_unpack_is_coalesced(self):
        store = MagicMock()
        cache = torch.zeros(12, dtype=torch.uint8, device="cpu")
        addrs = [[cache.data_ptr()], [cache.data_ptr() + 4, cache.data_ptr() + 8]]
        sizes = [[2], [2, 2]]
        buffers: dict[str, object] = {}

        def get(keys, ptrs, lengths):
            self.assertEqual(keys, ["local"])
            ctypes.memmove(ptrs[0][0], b"AB", lengths[0][0])
            return [0]

        store.get.side_effect = get
        profile: dict[str, float] = {}
        with patch.object(kv_transfer, "_MLA_EXCHANGE_BYTES", 64):
            self.simulate_peers(0, [0, 0], [b"AB", b"CDEF"])
            kv_transfer.get_mla_kv(store, ["local", "remote"], addrs, sizes, self.dist.group, buffers, profile)

        self.assertTrue(
            {
                "get",
                "status",
                "status_reduce",
                "status_d2h",
                "allocation",
                "pack",
                "all_gather",
                "unpack",
                "stream_wait",
            }.issubset(profile)
        )
        self.assertTrue(all(value >= 0 for value in profile.values()))

        # One pack call and one coalesced unpack call containing both remote ranges.
        self.assertEqual(self.swap_blocks.call_count, 2)
        self.assertEqual(self.swap_blocks.call_args_list[-1].args[2].tolist(), [2, 2])
        send, recv = buffers["send"], buffers["recv"]

        self.simulate_peers(0, [0, 0], [b"AB", b"CDEF"])
        empty = MagicMock(wraps=torch.empty)
        with patch.object(kv_transfer.torch, "empty", empty):
            kv_transfer.get_mla_kv(store, ["local", "remote"], addrs, sizes, self.dist.group, buffers)
        empty.assert_not_called()
        self.assertIs(buffers["send"], send)
        self.assertIs(buffers["recv"], recv)

    def test_backend_failure_reaches_peers(self):
        buf = torch.zeros(5, dtype=torch.uint8, device="cpu")
        for result in (None, [0, 0], RuntimeError("GET")):
            store = MagicMock()
            store.get.side_effect = [result]
            for rank in (0, 1):
                self.simulate_peers(rank, [1], [b"", b""])
                self.assertEqual(kv_transfer.get_mla_kv(store, ["k"], [[buf.data_ptr()]], [[5]], self.dist.group), [1])
            store.get.assert_called_once()
            self.dist.all_gather_into_tensor.assert_not_called()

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

    def test_excluded_modes_never_enable_dedup(self):
        layerwise = make_worker(
            self,
            use_mla=True,
            tp_size=2,
            use_layerwise=True,
            extra_config={"mla_read_dedup": True},
        )
        self.assertNotIsInstance(layerwise, pool_worker.KVPoolWorker)
        self.assertFalse(hasattr(layerwise, "_can_dedup_mla_reads"))

        for name, attribute in (("KVPP", "use_kvpp"), ("Mamba", "use_mamba")):
            with self.subTest(name=name):
                worker = make_worker(
                    self,
                    use_mla=True,
                    tp_size=2,
                    extra_config={"mla_read_dedup": True},
                )
                setattr(worker, attribute, True)
                self.assertFalse(worker._can_dedup_mla_reads())
