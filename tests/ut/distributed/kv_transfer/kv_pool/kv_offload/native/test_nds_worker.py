# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

pytest.importorskip("vllm.v1.kv_offload.fs.factory")
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.v1.kv_offload.base import DevicePointers, KVCacheAccess, make_offload_key
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.fs import worker as fs
from vllm.v1.kv_offload.fs.common import FSLoadStoreSpec
from vllm.v1.kv_offload.fs.factory import FSWorkerFactory

from vllm_ascend.distributed.kv_transfer import register_connector
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native import nds_worker as nds


class TestNDSWorker(unittest.TestCase):
    def test_registration_is_lazy_and_repeatable(self):
        with (
            patch.dict(FSWorkerFactory._registry),
            patch.dict(OffloadingSpecFactory._registry),
            patch.dict(KVConnectorFactory._registry),
        ):
            FSWorkerFactory._registry.pop("nds", None)
            register_connector()
            register_connector()
            cls = FSWorkerFactory.get_worker_cls({"fs_backend": "nds"})
            self.assertIs(cls, nds.NDSOffloadingWorker)
            self.assertIs(cls.kv_cache_access({}), KVCacheAccess.REGISTERS)

    def test_rejects_incompatible_driver_and_bad_layout(self):
        with (
            patch.dict("sys.modules", {"nds": Mock(NDS_API_VERSION=1)}),
            self.assertRaisesRegex(RuntimeError, "NDS_API_VERSION"),
        ):
            nds.NDSDriver()
        device = Mock(type="npu")
        tensor = Mock(device=device, dtype=nds.torch.int8, shape=(2, 8192))
        tensor.stride.side_effect = (8192, 1).__getitem__
        tensor.data_ptr.return_value = 4096
        ref = Mock(tensor_idx=0, page_size_bytes=4097)
        caches = Mock(tensors=[Mock(tensor=tensor)], group_data_refs=[[ref]])
        with (
            patch.object(nds, "get_current_hardware_profile"),
            patch.object(os, "O_DIRECT", 0, create=True),
            patch.object(nds, "NDSDriver") as driver,
        ):
            with self.assertRaisesRegex(ValueError, "divisible"):
                nds.NDSOffloadingWorker(Mock(), 1, device, caches, "/unused", {})
            driver.return_value.open.assert_not_called()

    def test_mixed_sizes_partial_chunks_and_empty_group(self):
        # Skip the first slot, then read two adjacent pages and a fragmented one.
        ptrs = DevicePointers(
            np.array([64, 72, 104, 128, 132, 152]),
            np.array([8, 8, 8, 4, 4, 4]),
            (0, 3),
            (1, 2),
            (0, 1),
        )
        chunks = list(nds._file_ops(ptrs, 3, 32))
        self.assertEqual(
            [[(op.file_offset, op.size_bytes, op.vectors) for op in chunk] for chunk in chunks],
            [[(8, 16, [(64, 16)]), (28, 8, [(128, 8)])], [(0, 8, [(104, 8)]), (24, 4, [(152, 4)])]],
        )
        # A larger file can include one complete, scattered group in a single I/O.
        ptrs.block_indices = (0, 0)
        runs = next(nds._file_ops(ptrs, 3, 2))
        self.assertEqual([op.file_offset for op in runs], [0, 24])
        self.assertEqual(runs[0].vectors, [(64, 16), (104, 8)])

    def test_rollback_on_registration_error(self):
        lib = Mock()
        lib.NDS_MEM_MAX_RANGES = 8192
        lib.init.return_value = lib.register_fs.return_value = 0
        lib.unregister_fs.return_value = lib.exit.return_value = 0
        lib.register_mem.return_value = -22
        lib.NDS_API_VERSION = 2
        with patch.dict("sys.modules", {"nds": lib}), tempfile.TemporaryDirectory() as root:
            driver = nds.NDSDriver()
            with self.assertRaisesRegex(RuntimeError, "register memory"):
                driver.open(root, [(4096, 8192)])
            self.assertEqual(
                [c[0] for c in lib.method_calls],
                ["init", "register_fs", "register_mem", "unregister_fs", "exit"],
            )
            lib.register_mem.return_value = lib.unregister_mem.return_value = 0
            driver.open(root, [(4096, 8192)])
            driver.close()
            lib.unregister_mem.assert_called_once()

    def test_failed_reap_drains_before_returning(self):
        lib = Mock(NDS_API_VERSION=2)
        lib.io_submit.return_value = 1
        lib.io_getevents.return_value = -5
        lib.io_destroy_ctx.return_value = 0
        with patch.dict("sys.modules", {"nds": lib}):
            driver = nds.NDSDriver()
            lib.io_new_ctx.return_value = object()
            with self.assertRaisesRegex(RuntimeError, "completion"):
                driver.transfer(1, [(4096, 4096)], 0, True)
            driver.close()
            lib.io_destroy_ctx.assert_called_once_with(lib.io_new_ctx.return_value)

    def test_store_partial_load_and_failed_completion(self):
        # Exercise upstream jobs, event fencing, temporary files and completion.
        memory = bytearray(range(64))
        event = MagicMock()
        lib = Mock(
            NDS_API_VERSION=2,
            NDS_IO_MAX_IOV=16,
            NDS_IO_OP_PWRITE=1,
            NDS_IO_OP_PREAD=0,
            NDS_IO_F_REGISTERED_MEM=1,
        )
        lib.io_destroy_ctx.return_value = 0
        lib.io_getevents.return_value = [(0, 0)]

        def submit(ctx, requests):
            (request,) = requests
            store, fd, offset, vectors, flags = request
            self.assertEqual(flags, lib.NDS_IO_F_REGISTERED_MEM)
            event.synchronize.assert_called()
            for addr, length in vectors:
                if store:
                    os.pwrite(fd, memory[addr : addr + length], offset)
                else:
                    memory[addr : addr + length] = os.pread(fd, length, offset)
                offset += length

            return 1

        lib.io_submit.side_effect = submit
        with patch.dict("sys.modules", {"nds": lib}):
            driver = nds.NDSDriver()
        with tempfile.TemporaryDirectory() as root:
            mapper = Mock()
            mapper.get_file_name.side_effect = lambda key: os.path.join(root, key.hex())
            worker = object.__new__(nds.NDSOffloadingWorker)
            worker._driver = driver
            worker._storages = {}
            fs.ThreadPoolFSWorker.__init__(worker, mapper, 2, max_io_threads=1)
            worker._driver_open = True
            self.addCleanup(worker.shutdown)
            keys = FSLoadStoreSpec([make_offload_key(b"test", 0)])
            with (
                patch.object(nds.torch, "Event", return_value=event),
                patch.object(fs, "open_direct", os.open),
            ):
                src = DevicePointers(np.array([0, 8, 16, 24]), np.array([8, 8, 4, 4]), (2,), (2,), (0,))
                worker.submit_store(1, src, keys)
                worker.wait({1})
                self.assertEqual(worker.get_finished()[0].transfer_size, 24)
                self.assertEqual(lib.io_submit.call_count, 1)
                self.assertEqual(next(Path(root).iterdir()).read_bytes(), bytes(range(20)) + bytes(range(24, 28)))
                dst = DevicePointers(np.array([32, 48]), np.array([8, 4]), (1,), (2,), (1,))
                worker.submit_load(2, keys, dst)
                worker.wait({2})
                self.assertTrue(worker.get_finished()[0].success)
                self.assertEqual(memory[32:40], memory[8:16])
                self.assertEqual(memory[48:52], memory[24:28])
                lib.io_getevents.return_value = [(0, -5)]
                worker.submit_store(3, src, FSLoadStoreSpec([make_offload_key(b"bad", 0)]))
                with self.assertRaisesRegex(RuntimeError, "write failed with status -5"):
                    worker.wait({3})
                self.assertFalse(worker.get_finished()[0].success)
                self.assertEqual(len(list(Path(root).iterdir())), 1)
