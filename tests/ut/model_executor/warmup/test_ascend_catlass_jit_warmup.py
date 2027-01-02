# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import importlib
import unittest
from unittest.mock import Mock, patch

import torch

from tests.ut.model_executor.warmup.helpers import make_mock_worker
from vllm_ascend.ops.catlass.ascend_jit_warmup import AscendCatlassJitKernel

kw = importlib.import_module("vllm_ascend.model_executor.warmup.kernel_warmup")


class StubKernel(AscendCatlassJitKernel[int]):
    def __init__(self):
        super().__init__()
        self.compiler = Mock()

    def get_warmup_keys(self, sizes):
        return sizes

    def compile_kernel(self, compile_key):
        self.compiler(compile_key)


class TestCatlassJitWarmup(unittest.TestCase):
    def setUp(self):
        npu_patch = patch.object(torch, "npu", create=True)
        self.npu = npu_patch.start()
        self.addCleanup(npu_patch.stop)
        self.npu.current_device.return_value = 0
        self.npu.is_current_stream_capturing.return_value = False
        self.kernel = StubKernel()

    def test_worker_compiles_unique_keys_without_launching(self):
        worker = make_mock_worker()
        registry = worker.model_runner.jit_warmup_registry
        self.kernel.register_warmup([32])
        with registry.activate():
            self.kernel.register_warmup([64, 128])
            self.kernel.register_warmup([128])
        registry._registrations[object()] = [((), {})]
        self.kernel.compiler.assert_not_called()
        with patch.multiple(kw, HAS_CATLASS=True, HAS_TILELANG=False, HAS_TRITON=False):
            kw.kernel_warmup(worker)
        self.assertEqual(list(registry._registrations), [self.kernel])
        self.assertEqual([call.args for call in self.kernel.compiler.call_args_list], [(64,), (128,)])

    def test_missing_backend_or_disabled_warmup_skips_compiler(self):
        for enabled, installed in [(True, False), (False, True)]:
            with self.subTest(enabled=enabled, installed=installed):
                worker = make_mock_worker(enable_jit_warmup=enabled)
                registry = worker.model_runner.jit_warmup_registry
                with registry.activate():
                    self.kernel.register_warmup([64])
                with patch.multiple(kw, HAS_CATLASS=installed, HAS_TILELANG=False, HAS_TRITON=False):
                    kw.kernel_warmup(worker)
                self.kernel.compiler.assert_not_called()
                self.assertEqual(len(registry), int(not enabled))

    def test_rejects_capture_and_device_changes_before_compilation(self):
        self.kernel.compile(64)
        self.npu.is_current_stream_capturing.return_value = True
        with self.assertRaisesRegex(RuntimeError, "before ACL Graph capture"):
            self.kernel.compile(128)
        self.npu.is_current_stream_capturing.return_value = False
        self.npu.current_device.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "each NPU worker device"):
            self.kernel.compile(64)
        self.kernel.compiler.assert_called_once_with(64)
