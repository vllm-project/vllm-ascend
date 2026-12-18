# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NOVA-KV worker memory reservation and TileLang compile descriptors."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.ops.tilelang import nova_kv_decode as decode


class _Workspace:
    def __init__(self):
        self.buffers = {}

    def get_persistent_resource(self, key, factory):
        if key not in self.buffers:
            self.buffers[key] = factory()
        return self.buffers[key]


class TestNovaKVDecode(unittest.TestCase):
    def setUp(self):
        self.workspace = _Workspace()
        compiler = SimpleNamespace(simd=object())
        for context in (
            patch.object(decode, "current_workspace_manager", return_value=self.workspace),
            patch.object(decode, "HAS_TILELANG", True),
            patch.dict(sys.modules, {"tilelang.ascend.language": compiler}),
        ):
            context.start()
            self.addCleanup(context.stop)
        self.device = torch.device("cpu")
        self.views = (
            torch.empty_strided((2, 2, 64, 128), (16896, 8192, 128, 1), dtype=torch.uint8),
            torch.empty_strided((2, 2, 64, 128), (16896, 8192, 128, 1), dtype=torch.uint8),
            torch.empty_strided((2, 2, 3, 128), (832, 384, 128, 1), dtype=torch.bfloat16),
        )
        self.books = torch.empty((4, 64, 256, 4), dtype=torch.float16)

    def test_warmup_matches_runtime_and_reuses_fp32_storage(self):
        # A smaller batch can require more partials than the largest bucket
        # because the long-context split width changes from 1024 to 4096.
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.bfloat16)
        work = decode.NovaKVDecode(65536, 4, 2, 6, self.device, 1 / 16)
        launch_keys = []
        jit = work.jit

        def record(key, args):
            launch_keys.append(key)
            expected = jit.warmup_inputs(key)["args"]
            for tensor, description in zip(args, expected, strict=True):
                self.assertEqual(
                    (tensor.dtype, tensor.shape, tensor.stride()),
                    (description.dtype, description.shape, description.stride()),
                )

        with patch.object(jit, "register_warmup") as register:
            work.register_warmup(self.views, (3, 4))
            warmup_keys = register.call_args.args[0]
        addresses = set()
        with patch.object(work, "jit", record):
            for batch in (3, 4):
                query = torch.empty((batch, 2, 6, 256), dtype=torch.float32)
                mean = torch.empty((batch, 2, 6), dtype=torch.float32)
                table = torch.zeros((batch, 513), dtype=torch.int32)[:, :512]
                bounds = torch.zeros(batch, dtype=torch.int32)
                out, lse = work(query, mean, self.views, self.books, table, bounds, bounds)
                self.assertEqual(out.dtype, torch.float32)
                self.assertEqual(lse.dtype, torch.float32)
                addresses.add((out.data_ptr(), lse.data_ptr()))
        self.assertEqual(len(addresses), 1)
        self.assertEqual(tuple(launch_keys), warmup_keys)
        self.assertEqual([k.split_tokens for k in launch_keys if isinstance(k, decode._AttentionKey)], [1024, 4096])

    def test_invalid_view_and_table_rejected_before_launch(self):
        work = decode.NovaKVDecode(256, 1, 2, 6, self.device, 1 / 16)
        q = torch.empty(1, 2, 6, 256)
        mean = torch.empty(1, 2, 6)
        bounds = torch.zeros(1, dtype=torch.int32)
        for table in (torch.zeros(1, 2, dtype=torch.int64), torch.zeros(1, 1, dtype=torch.int32)):
            with self.subTest(table=table), self.assertRaisesRegex(ValueError, "block table"):
                work(q, mean, self.views, self.books, table, bounds, bounds)
        overlapping = torch.empty_strided((2, 2, 3, 128), (64, 384, 128, 1), dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "contiguous planes"):
            work.register_warmup((*self.views[:2], overlapping), (1,))
