# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from vllm_ascend.worker.v2.sample.moon import moon_or_stock
from vllm_ascend.worker.v2.sample.moon_dispatch import MoonRoute, try_moon_filter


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
        # make_fx may lazily import the real device interface during tracing.
        patches = ExitStack()
        self.addCleanup(patches.close)
        self.npu = getattr(torch, "npu", SimpleNamespace())
        if not hasattr(torch, "npu"):
            patches.enter_context(patch.object(torch, "npu", self.npu, create=True))
        patches.enter_context(patch.object(self.npu, "device", lambda _: nullcontext(), create=True))
        patches.enter_context(patch.object(self.npu, "is_current_stream_capturing", lambda: False, create=True))
        self.op = Mock()
        self.stock = Mock()
        self.ops = SimpleNamespace(_try_moon=self.op)
        patches.enter_context(patch.object(torch.ops, "_C_ascend", self.ops, create=True))

    def test_batch_status(self):
        cases = (
            ("declined", [0] * 8, False),
            ("negative", [-1] * 8, False),
            ("too large", [32] * 8, False),
            ("inconsistent", [31] * 7 + [7], False),
            ("maximum valid", [31] * 8, True),
        )
        for name, second_row, accepted in cases:
            with self.subTest(name=name):
                self.op.reset_mock()
                self.stock.reset_mock()
                candidate = object()
                flags = [1] * 8 + second_row
                self.op.return_value = candidate, torch.tensor(flags + [0], dtype=torch.int32)
                result = moon_or_stock(*self.args, self.stock, batch_invariant=False)
                self.op.assert_called_once_with(*self.args)
                if accepted:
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

    def check_traced_fallback(self, trace):
        logits, k, _ = self.args

        def route(values):
            def stock(*args, **kwargs):
                return values.clone()

            accepted = values < 32
            self.op.return_value = torch.where(accepted, values, -1), accepted.int().repeat_interleave(8)
            return moon_or_stock(logits, k, None, stock, batch_invariant=False)

        valid = torch.tensor([1, 1], dtype=torch.int32)
        mixed = torch.tensor([1, 32], dtype=torch.int32)
        graph = trace(route, valid)
        self.assertTrue(torch.equal(graph(mixed), mixed))
        self.op.assert_not_called()

    @skipUnless(hasattr(torch.jit, "trace"), "TorchScript tracer unavailable")
    def test_jit_trace_routes_to_stock(self):
        self.check_traced_fallback(lambda fn, values: torch.jit.trace(fn, values, check_trace=False))

    def test_make_fx_routes_to_stock(self):
        self.check_traced_fallback(lambda fn, values: make_fx(fn)(values))

    def test_metadata(self):
        self.args[1].dtype = torch.int64
        self.check_bypass()

    def test_device_route_uses_current_request_slots(self):
        x, k, p = self.args
        states = SimpleNamespace(
            top_k=SimpleNamespace(np=np.array([31, 32, 1], dtype=np.int32)),
            top_p=SimpleNamespace(np=np.array([0.95, 0.9, 1], dtype=np.float32)),
        )
        sampler = SimpleNamespace(sampling_states=states)
        batch = SimpleNamespace(idx_mapping_np=np.array([2, 0]), num_draft_tokens=0)
        with patch.object(self.npu, "current_stream", return_value=x, create=True):
            route = MoonRoute(x.device)
        self.ops._moon_device = Mock(return_value=(x, object()))
        self.assertIsNone(try_moon_filter(x, k, p))
        with self.assertRaisesRegex(RuntimeError, "interrupted"), route.scope(sampler, batch):
            self.assertIs(try_moon_filter(x, k, p), x)
            self.assertIsNone(try_moon_filter(x, None, p))
            batch.num_draft_tokens = 1
            with route.scope(sampler, batch):
                self.assertIsNone(try_moon_filter(x, k, p))
            batch.num_draft_tokens = 0
            self.assertIs(try_moon_filter(x, k, None), x)
            raise RuntimeError("interrupted")
        self.assertIsNone(try_moon_filter(x, k, p))
        for mapping in (None, [-1], np.array([0, 1]), np.array([-1, 0]), np.array([3, 0])):
            batch.idx_mapping_np = mapping
            with route.scope(sampler, batch):
                self.assertIsNone(try_moon_filter(x, k, p))
        batch.idx_mapping_np = np.array([0, 1])
        with route.scope(sampler, batch):
            self.assertIsNone(try_moon_filter(x, k, p))
        self.ops._moon_wide = Mock(return_value=(x, object()))
        for top_k in (32, 40, 128):
            states.top_k.np[1] = top_k
            with route.scope(sampler, batch):
                self.assertIs(try_moon_filter(x, k, p), x)
                self.assertIs(try_moon_filter(x, k, None), x)
        self.assertEqual(self.ops._moon_wide.call_count, 6)
        batch.idx_mapping_np = np.array([2, 2])
        for top_k, top_p in ((0, 1), (129, 1), (248320, 0.95), (20, 0), (20, np.nan)):
            states.top_k.np[2], states.top_p.np[2] = top_k, top_p
            with route.scope(sampler, batch):
                self.assertIsNone(try_moon_filter(x, k, p))
        self.assertEqual(self.ops._moon_device.call_count, 2)
