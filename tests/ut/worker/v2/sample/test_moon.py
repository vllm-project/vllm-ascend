# SPDX-License-Identifier: Apache-2.0
"""Exercise the eager recovery contract on CPU without loading the NPU extension."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from vllm_ascend.worker.v2.sample.moon import moon_or_stock


class TestMoon(TestCase):
    def setUp(self):
        device = SimpleNamespace(type="npu")

        def tensor(shape, dtype):
            return SimpleNamespace(
                device=device,
                shape=shape,
                ndim=len(shape),
                dtype=dtype,
                requires_grad=False,
                is_contiguous=lambda: True,
                data_ptr=lambda: 32,
            )

        self.args = (tensor((2, 248320), torch.float32), tensor((2,), torch.int32), tensor((2,), torch.float32))
        self.npu = SimpleNamespace(device=lambda _: nullcontext(), is_current_stream_capturing=lambda: False)
        self.op = Mock()
        self.stock = Mock()
        self.ops = SimpleNamespace(_try_moon=self.op)
        for target, name, value in ((torch, "npu", self.npu), (torch.ops, "_C_ascend", self.ops)):
            patcher = patch.object(target, name, value, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_batch_status(self):
        for last in (0, -1, 32, 7, 31):
            with self.subTest(last=last):
                self.op.reset_mock()
                self.stock.reset_mock()
                candidate = object()
                # Row one succeeds. Row two can decline, disagree, or return an invalid count.
                flags = [1] * 8 + ([31] * 7 + [last] if last == 7 else [last] * 8)
                self.op.return_value = candidate, torch.tensor(flags + [0], dtype=torch.int32)
                result = moon_or_stock(*self.args, self.stock, batch_invariant=False)
                self.op.assert_called_once_with(*self.args)
                if last == 31:
                    self.stock.assert_not_called()
                    self.assertIs(result, candidate)
                else:
                    self.stock.assert_called_once_with(*self.args, mask_value=-torch.inf, has_topp_only_rows=True)
                    self.assertIs(result, self.stock.return_value)

    def check_bypass(self, *, invariant=False, mask=-torch.inf):
        result = moon_or_stock(
            *self.args, self.stock, batch_invariant=invariant, mask_value=mask, has_topp_only_rows=False
        )
        self.op.assert_not_called()
        self.stock.assert_called_once_with(*self.args, mask_value=mask, has_topp_only_rows=False)
        self.assertIs(result, self.stock.return_value)

    def test_batch_invariant(self):
        self.check_bypass(invariant=True)

    def test_custom_mask(self):
        self.check_bypass(mask=-123.0)

    def test_missing_op(self):
        del self.ops._try_moon
        self.check_bypass()

    def test_capture(self):
        self.npu.is_current_stream_capturing = lambda: True
        self.check_bypass()

    def test_compile(self):
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            self.check_bypass()

    def test_metadata(self):
        self.args[1].dtype = torch.int64
        self.check_bypass()
