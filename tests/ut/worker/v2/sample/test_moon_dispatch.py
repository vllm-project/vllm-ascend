# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from contextvars import copy_context
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from vllm_ascend.worker.v2.sample.moon_dispatch import MoonRoute, select_k_limit, supports_moon_config, try_moon_filter


class TestMoonConfig(TestCase):
    def test_excludes_data_parallel_replicas(self):
        parallel = SimpleNamespace(world_size=1, world_size_across_dp=1)
        config = SimpleNamespace(
            parallel_config=parallel,
            speculative_config=None,
            model_config=SimpleNamespace(enforce_eager=False, get_vocab_size=lambda: 248320),
        )
        self.assertTrue(supports_moon_config(config))
        parallel.world_size_across_dp = 2
        self.assertFalse(supports_moon_config(config))


class TestMoonDispatch(TestCase):
    def setUp(self):
        self.x = torch.zeros((2, 248320), dtype=torch.float32)
        self.k = torch.tensor([1, 31], dtype=torch.int32)
        self.p = torch.tensor([1, 0.95], dtype=torch.float32)
        self.states = SimpleNamespace(
            top_k=SimpleNamespace(np=np.array([31, 32, 1], dtype=np.int32)),
            top_p=SimpleNamespace(np=np.array([0.95, 0.9, 1], dtype=np.float32)),
        )
        self.sampler = SimpleNamespace(sampling_states=self.states)
        self.batch = SimpleNamespace(idx_mapping_np=np.array([2, 0]), num_draft_tokens=0)
        patches = ExitStack()
        self.addCleanup(patches.close)
        npu = getattr(torch, "npu", SimpleNamespace())
        if not hasattr(torch, "npu"):
            patches.enter_context(patch.object(torch, "npu", npu, create=True))
        patches.enter_context(patch.object(npu, "is_current_stream_capturing", lambda: False, create=True))
        patches.enter_context(patch.object(npu, "current_device", return_value=self.x.device.index, create=True))
        with patch.object(npu, "current_stream", return_value=self.x, create=True):
            self.route = MoonRoute(self.x.device)
        self.ops = SimpleNamespace(_moon_device=Mock(return_value=(self.x, object())))
        patches.enter_context(patch.object(torch.ops, "_C_ascend", self.ops, create=True))

    def test_copied_context_cannot_reuse_batch(self):
        args = self.x, self.k, self.p
        with self.route.scope(self.sampler, self.batch):
            context = copy_context()
            with ThreadPoolExecutor(max_workers=1) as pool:
                self.assertIsNone(pool.submit(context.run, try_moon_filter, *args).result())
            self.assertIs(try_moon_filter(*args), self.x)
        with self.route.scope(self.sampler, self.batch):
            self.assertIsNone(context.run(try_moon_filter, *args))

    def test_capture_device_and_missing_small_op(self):
        with self.route.scope(self.sampler, self.batch):
            with patch.object(torch.npu, "current_device", return_value=1):
                self.assertIsNone(try_moon_filter(self.x, self.k, self.p))
            with patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
                self.assertIsNone(try_moon_filter(self.x, self.k, self.p))
            del self.ops._moon_device
            self.assertIsNone(try_moon_filter(self.x, self.k, self.p))

    def test_fx_bypasses_active_route(self):
        def filter_or_stock(x):
            result = try_moon_filter(x, self.k, self.p)
            return x.clone() if result is None else result

        other = torch.ones_like(self.x)
        with self.route.scope(self.sampler, self.batch):
            for trace in (lambda fn: make_fx(fn)(self.x), torch.fx.symbolic_trace):
                with self.subTest(trace=trace):
                    self.ops._moon_device.reset_mock()
                    graph = trace(filter_or_stock)
                    self.ops._moon_device.assert_not_called()
                    self.assertTrue(torch.equal(graph(other), other))
            self.assertIs(filter_or_stock(self.x), self.x)

    def test_nested_scope_and_exception_restore_route(self):
        x, k, p = self.x, self.k, self.p
        self.assertIsNone(try_moon_filter(x, k, p))
        with self.assertRaisesRegex(RuntimeError, "interrupted"), self.route.scope(self.sampler, self.batch):
            self.assertIs(try_moon_filter(x, k, p), x)
            self.assertIsNone(try_moon_filter(x, None, p))
            self.batch.num_draft_tokens = 1
            with self.route.scope(self.sampler, self.batch):
                self.assertIsNone(try_moon_filter(x, k, p))
            self.assertIs(try_moon_filter(x, k, None), x)
            raise RuntimeError("interrupted")
        self.assertIsNone(try_moon_filter(x, k, p))

    def test_single_request_rereads_selected_slot(self):
        mapping = np.array([1], dtype=np.int32)
        for k, p, expected in (
            (31, 1, 31),
            (32, 0.95, 128),
            (128, 1, 128),
            (129, 1, None),
            (0, 1, None),
            (20, 0, None),
            (20, 1.1, None),
            (20, np.nan, None),
        ):
            with self.subTest(k=k, p=p):
                self.states.top_k.np[1], self.states.top_p.np[1] = k, p
                self.assertEqual(select_k_limit(self.states, mapping), expected)
        self.assertIsNone(select_k_limit(self.states, np.array([-1])))
        self.states.top_p.np = self.states.top_p.np[:2]
        self.assertIsNone(select_k_limit(self.states, np.array([2])))

    def test_device_route_uses_current_request_slots(self):
        x, k, p = self.x, self.k, self.p
        for mapping in (None, [-1], np.array([-1, 0]), np.array([3, 0])):
            self.batch.idx_mapping_np = mapping
            with self.route.scope(self.sampler, self.batch):
                self.assertIsNone(try_moon_filter(x, k, p))
        self.batch.idx_mapping_np = np.array([0, 1])
        with self.route.scope(self.sampler, self.batch):
            self.assertIsNone(try_moon_filter(x, k, p))
        wide = torch.empty_like(x)
        self.ops._moon_wide = Mock(return_value=(wide, object()))
        for top_k in (32, 40, 128):
            self.states.top_k.np[1] = top_k
            with self.route.scope(self.sampler, self.batch):
                self.assertIs(try_moon_filter(x, k, p), wide)
                self.assertIs(try_moon_filter(x, k, None), wide)
        self.batch.idx_mapping_np = np.array([2, 2])
        for top_k, top_p in ((0, 1), (129, 1), (248320, 0.95), (20, 0), (20, np.nan)):
            self.states.top_k.np[2], self.states.top_p.np[2] = top_k, top_p
            with self.route.scope(self.sampler, self.batch):
                self.assertIsNone(try_moon_filter(x, k, p))
