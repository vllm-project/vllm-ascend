# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import fcntl
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm_ascend.ops.catlass.compile_lock import ensure_catlass_compile_lock


class TestCatlassCompileLock(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "other").mkdir()
        self.options = SimpleNamespace(cache_dir=None)
        self.cache_key = Mock(side_effect=lambda entrypoint, **kwargs: entrypoint)
        self.install("2.3.0")
        npu = patch.object(torch, "npu", create=True)
        self.npu = npu.start()
        self.addCleanup(npu.stop)
        self.npu.is_current_stream_capturing.return_value = False

    def install(self, version):
        self.execution = SimpleNamespace(
            __version__=version,
            _default_cache_dir=Mock(return_value=self.root),
            _cache_key=self.cache_key,
            _drop_memory_cached_function=Mock(),
            _compile_kernel=self.compile,
        )
        with patch("vllm_ascend.ops.catlass.compile_lock.import_module", return_value=self.execution):
            ensure_catlass_compile_lock()
            ensure_catlass_compile_lock()

    def probe(self, directory):
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)

    def compile(self, name, *, fail=False):
        key = self.execution._cache_key(compile_option=self.options, entrypoint=name)
        directory = (self.options.cache_dir or self.root) / key
        with self.assertRaises(BlockingIOError):
            self.probe(directory)
        self.probe(self.root / "other")
        if fail:
            raise RuntimeError("compiler failed")
        return (directory / "manifest.json").exists()

    def test_locks_only_the_resolved_key_and_releases_on_failure(self):
        self.options.cache_dir = self.root / "custom"
        with self.assertRaisesRegex(RuntimeError, "compiler failed"):
            self.execution._compile_kernel("qsfa", fail=True)
        self.probe(self.options.cache_dir / "qsfa")
        self.assertFalse(self.execution._compile_kernel("qsfa"))
        self.probe(self.options.cache_dir / "qsfa")
        self.execution._default_cache_dir.assert_not_called()

    def test_rejects_capture_before_touching_the_cache(self):
        self.npu.is_current_stream_capturing.return_value = True
        with self.assertRaisesRegex(RuntimeError, "before ACL Graph capture"):
            self.execution._compile_kernel("gather")
        self.cache_key.assert_not_called()
        self.assertFalse((self.root / "gather").exists())

    def test_incomplete_entries_are_rebuilt_under_the_lock(self):
        directory = self.root / "qsfa"
        directory.mkdir()
        manifest = directory / "manifest.json"
        binary = directory / "kernel.o"
        metadata = json.dumps({"cache_key": "qsfa", "kernel_binary": "kernel.o", "lowered_mlir": "lowered.mlir"})
        mlir = directory / "lowered.mlir"
        elf32 = b"\x7fELF\x01".ljust(52, b"\0")
        elf64 = b"\x7fELF\x02".ljust(64, b"\0")
        incomplete = (
            ("{", None, "kernel"),
            (metadata, None, "kernel"),
            (metadata, b"\x7fELF", "kernel"),
            (metadata, bytes(64), "kernel"),
            (metadata, elf32[:-1], "kernel"),
            (metadata, elf64[:-1], "kernel"),
            (metadata, elf64, ""),
        )
        for data, obj, ir in incomplete:
            with self.subTest(data=data, obj=obj, ir=ir):
                manifest.write_text(data)
                mlir.write_text(ir)
                if obj is not None:
                    binary.write_bytes(obj)
                self.assertFalse(self.execution._compile_kernel("qsfa"))
        self.assertEqual(self.execution._drop_memory_cached_function.call_count, len(incomplete))

        mlir.write_text("kernel")
        manifest.write_text(metadata)
        for obj in (elf32, elf64):
            binary.write_bytes(obj)
            self.assertTrue(self.execution._compile_kernel("qsfa"))
            self.assertEqual(binary.read_bytes(), obj)

    def test_other_versions_lock_without_repairing_the_cache(self):
        self.install("2.4.0")
        directory = self.root / "qsfa"
        directory.mkdir()
        manifest = directory / "manifest.json"
        manifest.write_text("{")
        self.assertTrue(self.execution._compile_kernel("qsfa"))
        self.assertEqual(manifest.read_text(), "{")
        self.execution._drop_memory_cached_function.assert_not_called()

    def test_unknown_cache_layout_is_left_to_catlass(self):
        directory = self.root / "qsfa"
        directory.mkdir()
        manifest = directory / "manifest.json"
        data = json.dumps({"cache_key": "qsfa", "kernel_binary": "program.bin"})
        manifest.write_text(data)
        self.assertTrue(self.execution._compile_kernel("qsfa"))
        self.assertEqual(manifest.read_text(), data)
        self.execution._drop_memory_cached_function.assert_not_called()

    def test_stalled_writer_times_out_without_unlocking_its_peer(self):
        directory = self.root / "qsfa"
        directory.mkdir()
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX)
        with (
            patch("vllm_ascend.ops.catlass.compile_lock._LOCK_TIMEOUT_S", 0),
            self.assertRaisesRegex(TimeoutError, "qsfa"),
        ):
            self.execution._compile_kernel("qsfa")
        with self.assertRaises(BlockingIOError):
            self.probe(directory)
