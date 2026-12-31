# SPDX-License-Identifier: Apache-2.0
"""CPU checks for physical O_DIRECT row reads in the packaged library."""

import gc
import importlib.util
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ENGINE = Path(__file__).resolve().parents[3] / "vllm_ascend/models/deepseek_v41/engram/ssd/engine.py"
spec = importlib.util.spec_from_file_location("engram_ssd_engine", ENGINE)
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)


class TestPhysicalReader(unittest.TestCase):
    def test_layer_dispatch_scatter_and_mixed_batches(self):
        for split in (False, True):
            for width in (264, 288):
                with self.subTest(split=split, width=width), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    # Byte 0 of split file 1 is global row 64; a combined file keeps the gap.
                    packed = np.random.default_rng(42).integers(256, size=(96, width), dtype=np.uint8)
                    pieces = (packed[:32], packed[64:]) if split else (packed,)
                    paths = []
                    for i, rows in enumerate(pieces):
                        path = root / f"table-{i}"
                        raw = rows.tobytes()
                        path.write_bytes(raw + bytes(-len(raw) % 4096))
                        paths.append(path)
                    codes = np.zeros((8, 256), np.uint8)
                    scales = np.zeros((8, width - 256), np.uint8)
                    with engine.SSDFillEngine(
                        paths, layer_rows=[32, 32], layer_bases=[0, 64], threads_per_disk=3, qd=2, row_bytes=width
                    ) as reader:
                        for path in paths:
                            fds = [int(p.name) for p in Path("/proc/self/fd").iterdir() if p.resolve() == path]
                            self.assertEqual(len(fds), 3)
                            for offset, fd in enumerate(fds, 1):
                                os.lseek(fd, offset, os.SEEK_SET)
                            self.assertEqual([os.lseek(fd, 0, os.SEEK_CUR) for fd in fds], [1, 2, 3])
                        for layer, row_ids in [
                            (1, [79, 64, 78, 95, 79]),
                            (0, [15, 0, 14, 31, 15]),
                            (None, [0, 95, 78, 14, 79]),
                        ]:
                            ids = np.array(row_ids, np.uint64)
                            slots = np.array([4, 7, 0, 3, 1], np.int32)
                            reader.fill(ids, slots, codes, scales, layer=layer)
                            np.testing.assert_array_equal(codes[slots], packed[ids, :256])
                            np.testing.assert_array_equal(scales[slots], packed[ids, 256:])
                            self.assertEqual(reader.stats()["ge_events"], len(ids))
                            self.assertEqual(reader.stats()["rows"], len(ids))
                        for layer, ids, slots in [
                            (1, [0], [0]),
                            (0, [64], [0]),
                            (0, [32], [0]),
                            (1, [95, 64], [0, -1]),
                            (1, [95], [8]),
                        ]:
                            with self.assertRaises(engine.SSDReadError):
                                reader.fill(
                                    np.array(ids, np.uint64), np.array(slots, np.int32), codes, scales, layer=layer
                                )

                    self.assertFalse(any(fd.resolve() in paths for fd in Path("/proc/self/fd").iterdir()))

    def test_concurrent_close_releases_reader_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "table"
            path.write_bytes(bytes(4096))
            reader = engine.SSDFillEngine([path], layer_bases=[0], layer_rows=[1], threads_per_disk=1, qd=2)
            native_close = reader._lib.ssdf_close
            closing, release, duplicate = threading.Event(), threading.Event(), threading.Event()
            calls = []

            def gated_close(handle):
                # Hold the first native call open; never pass a duplicate release to libc.
                calls.append(handle)
                if len(calls) == 1:
                    closing.set()
                    release.wait(5)
                    native_close(handle)
                else:
                    duplicate.set()

            reader._lib = SimpleNamespace(ssdf_close=gated_close)
            first, second = threading.Thread(target=reader.close), threading.Thread(target=reader.close)
            first.start()
            try:
                self.assertTrue(closing.wait(5))
                second.start()
                duplicate.wait(0.25)
            finally:
                release.set()
                first.join(5)
                if second.ident is not None:
                    second.join(5)
            self.assertFalse(first.is_alive() or second.is_alive())
            self.assertEqual(len(calls), 1)
            self.assertEqual(reader.stats(), {})

    def test_garbage_collection_closes_native_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "table"
            path.write_bytes(bytes(4096))
            reader = engine.SSDFillEngine([path], layer_rows=[1], layer_bases=[0], threads_per_disk=1, qd=2)
            fds = [fd for fd in Path("/proc/self/fd").iterdir() if fd.resolve() == path]
            self.assertEqual(len(fds), 1)
            del reader
            gc.collect()
            self.assertNotEqual(fds[0].resolve(), path)

    def test_first_split_file_keeps_packed_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("packed", "slice")]
            rows = np.repeat(np.arange(96, dtype=np.uint8)[:, None], 288, axis=1)
            for path, data in zip(paths, (rows, rows[64:])):
                raw = data.tobytes()
                path.write_bytes(raw + bytes(-len(raw) % 4096))
            codes = np.zeros((4, 256), np.uint8)
            scales = np.zeros((4, 32), np.uint8)
            with engine.SSDFillEngine(
                paths, layer_bases=[16, 64], layer_rows=[16, 32], threads_per_disk=1, qd=2
            ) as reader:
                ids = np.array([16, 64, 31, 95], np.uint64)
                reader.fill(ids, np.arange(4, dtype=np.int32), codes, scales)
                np.testing.assert_array_equal(codes[:, 0], [16, 64, 31, 95])
                np.testing.assert_array_equal(scales[:, 0], [16, 64, 31, 95])

    def test_short_read_drains_before_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "truncated"
            path.write_bytes(bytes([51]) * 4096)
            codes = np.full((4, 256), 17, np.uint8)
            scales = np.full((4, 32), 17, np.uint8)
            with engine.SSDFillEngine(
                [str(path)], layer_rows=[64], layer_bases=[0], threads_per_disk=2, qd=4
            ) as reader:
                with self.assertRaises(engine.SSDReadError):
                    reader.fill(
                        np.array([14, 0, 30, 63], np.uint64), np.arange(4, dtype=np.int32), codes, scales, layer=0
                    )
                self.assertGreater(reader.stats()["fails"], 0)
                self.assertTrue((codes[[0, 2, 3]] == 17).all())
                path.write_bytes(bytes([72]) * 20480)
                reader.fill(np.array([63], np.uint64), np.array([0], np.int32), codes, scales, layer=0)
                self.assertTrue((codes[0] == 72).all())
                self.assertTrue((scales[0] == 72).all())
                self.assertEqual(reader.stats()["fails"], 0)
                self.assertEqual(reader.stats()["ge_events"], 1)


if __name__ == "__main__":
    unittest.main()
