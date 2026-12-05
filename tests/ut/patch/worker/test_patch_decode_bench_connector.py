# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Verify DecodeBenchConnectorWorker._fill_tensor uses zero_() for packed uint8 caches."""

import sys
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

PATCH_PATH = Path(__file__).resolve().parents[4] / "vllm_ascend/patch/worker/patch_decode_bench_connector.py"

_UINT8 = SimpleNamespace(is_floating_point=False, name="uint8")
_INT8 = SimpleNamespace(is_floating_point=False, name="int8")
_BF16 = SimpleNamespace(is_floating_point=True, name="bfloat16")


class _SpyTensor:
    def __init__(self, numel_val: int):
        self._numel = numel_val
        self.zero_called = False
        self.fill_called = False
        self.viewed_dtype = None

    def view(self, dtype):
        self.viewed_dtype = dtype
        return self

    def numel(self) -> int:
        return self._numel

    def zero_(self):
        self.zero_called = True
        return self

    def fill_(self, value):
        self.fill_called = True
        return self


class TestDecodeBenchConnectorPatch(unittest.TestCase):
    def _load_patch(self, has_fill_tensor: bool = True, *, reload_patch: bool = False):
        names = (
            "torch",
            "vllm",
            "vllm.logger",
            "vllm.distributed",
            "vllm.distributed.kv_transfer",
            "vllm.distributed.kv_transfer.kv_connector",
            "vllm.distributed.kv_transfer.kv_connector.v1",
            "vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector",
        )
        modules = {name: ModuleType(name) for name in names}
        for name, module in modules.items():
            if any(other.startswith(name + ".") for other in names):
                module.__path__ = []
            if "." in name:
                parent, attr = name.rsplit(".", 1)
                setattr(modules[parent], attr, module)

        fake_logger = Mock()
        modules["vllm.logger"].logger = fake_logger  # type: ignore[attr-defined]
        modules["torch"].uint8 = _UINT8  # type: ignore[attr-defined]
        original = Mock()

        class FakeWorker:
            pass

        if has_fill_tensor:

            def _orig(self, kv_cache, fill_mean, fill_std, fill_dtype):
                return original(self, kv_cache, fill_mean, fill_std, fill_dtype)

            FakeWorker._fill_tensor = _orig  # type: ignore[attr-defined]

        modules[
            "vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector"
        ].DecodeBenchConnectorWorker = FakeWorker  # type: ignore[attr-defined]
        with patch.dict(sys.modules, modules):
            spec = spec_from_file_location("_decode_bench_patch_under_test", PATCH_PATH)
            assert spec is not None and spec.loader is not None
            module = module_from_spec(spec)
            spec.loader.exec_module(module)
            if reload_patch:
                spec.loader.exec_module(module)
        return FakeWorker, original, fake_logger

    def test_uint8_uses_zero_inplace_not_fill(self):
        worker_cls, original, fake_logger = self._load_patch(has_fill_tensor=True)
        spy = _SpyTensor(32)

        worker_cls()._fill_tensor(spy, 0.015, 0.0, _UINT8)

        self.assertIs(spy.viewed_dtype, _UINT8)
        self.assertTrue(spy.zero_called)
        self.assertFalse(spy.fill_called)
        original.assert_not_called()
        fake_logger.warning_once.assert_called_once()

    def test_empty_uint8_is_noop(self):
        worker_cls, original, _ = self._load_patch(has_fill_tensor=True)
        spy = _SpyTensor(0)

        worker_cls()._fill_tensor(spy, 0.0, 0.0, _UINT8)

        self.assertFalse(spy.zero_called)
        self.assertFalse(spy.fill_called)
        original.assert_not_called()

    def test_floating_point_delegates_to_original(self):
        worker_cls, original, fake_logger = self._load_patch(has_fill_tensor=True)
        worker = worker_cls()
        tensor = _SpyTensor(32)

        worker._fill_tensor(tensor, 0.015, 0.0, _BF16)

        original.assert_called_once_with(worker, tensor, 0.015, 0.0, _BF16)
        fake_logger.warning_once.assert_not_called()

    def test_other_integer_dtype_delegates_to_original(self):
        worker_cls, original, _ = self._load_patch()
        worker = worker_cls()
        tensor = _SpyTensor(32)

        worker._fill_tensor(tensor, 0.015, 0.0, _INT8)

        original.assert_called_once_with(worker, tensor, 0.015, 0.0, _INT8)
        self.assertFalse(tensor.zero_called)

    def test_reapplying_patch_keeps_original_float_fill(self):
        worker_cls, original, _ = self._load_patch(reload_patch=True)
        worker = worker_cls()
        tensor = _SpyTensor(32)

        worker._fill_tensor(tensor, 0.015, 0.0, _BF16)

        original.assert_called_once_with(worker, tensor, 0.015, 0.0, _BF16)

    def test_missing_fill_tensor_is_skipped(self):
        worker_cls, _, _ = self._load_patch(has_fill_tensor=False)
        self.assertFalse(hasattr(worker_cls, "_fill_tensor"))


if __name__ == "__main__":
    unittest.main()
