# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from vllm_ascend.compilation.triton_capture import allow_triton_block_batching_during_capture as capture


class TestTritonCapture(unittest.TestCase):
    def setUp(self):
        self.backend = SimpleNamespace()
        ascend = SimpleNamespace(block_batching=self.backend)
        modules = {"triton.backends.ascend": ascend}
        backend_patch = patch.dict("sys.modules", modules)
        backend_patch.start()
        self.addCleanup(backend_patch.stop)

    def test_nested_and_exceptional_exit(self):
        for original in (True, False, lambda stream: True):
            with self.subTest(original=original):
                self.backend._capture_state = original
                with self.assertRaisesRegex(RuntimeError, "outer"), capture():
                    outer = self.backend._capture_state
                    with self.assertRaisesRegex(RuntimeError, "inner"), capture():
                        state = self.backend._capture_state
                        self.assertIs(state(stream=1) if callable(state) else state, False)
                        raise RuntimeError("inner")
                    self.assertIs(self.backend._capture_state, outer)
                    raise RuntimeError("outer")
                self.assertIs(self.backend._capture_state, original)

    def test_missing_query(self):
        with capture():
            self.assertFalse(hasattr(self.backend, "_capture_state"))

    def test_concurrent_capture_and_unrelated_query(self):
        original = lambda stream: stream == 1
        self.backend._capture_state = original
        started = Event()
        entered = Event()

        def second_capture():
            started.set()
            with capture():
                entered.set()
                self.assertIs(self.backend._capture_state(1), False)

        with ThreadPoolExecutor(max_workers=2) as workers:
            with capture():
                future = workers.submit(second_capture)
                self.assertTrue(started.wait(5))
                self.assertFalse(entered.wait(0.1))
                self.assertTrue(workers.submit(self.backend._capture_state, 1).result(timeout=5))
                self.assertIs(self.backend._capture_state(1), False)
            future.result(timeout=5)
        self.assertIs(self.backend._capture_state, original)
