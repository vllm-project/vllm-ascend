# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NOVA-KV worker memory reservation and TileLang compile descriptors."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm_ascend.ops.tilelang.nova_kv import _jit, decode, decode_prepare, schedule, transform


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
            torch.empty_strided((2, 2, 2, 128), (576, 256, 128, 1), dtype=torch.bfloat16),
        )
        self.books = torch.empty((4, 64, 256, 4), dtype=torch.float16)

    def test_resident_lanes_require_supported_geometry(self):
        device = SimpleNamespace(type="npu", index=3)
        with patch.object(decode.torch, "npu", create=True) as npu:
            for heads, groups, invariant in ((4, 4, False), (4, 6, True), (1, 3, True)):
                self.assertEqual(schedule.resident_lanes(device, heads, groups, invariant), 0)
            npu.get_device_properties.assert_not_called()
            for heads, groups, cubes, vectors, expected in (
                (4, 6, 28, 56, 7),
                (2, 6, 28, 56, 14),
                (1, 6, 28, 56, 28),
                (1, 3, 28, 56, 28),
                (4, 6, 30, None, 7),
                (2, 6, 28, 48, 12),
                (4, 6, 0, 0, 0),
                (4, 6, None, None, 0),
            ):
                with self.subTest(heads=heads, groups=groups, cubes=cubes, vectors=vectors):
                    npu.get_device_properties.return_value = SimpleNamespace(
                        cube_core_num=cubes, vector_core_num=vectors
                    )
                    self.assertEqual(schedule.resident_lanes(device, heads, groups, False), expected)
                    npu.get_device_properties.assert_called_with(device)

    def test_projection_sharing_keeps_rank_local_workers_busy(self):
        with patch.object(schedule, "_vector_cores", return_value=56):
            # Each projection task covers 32 channels. Smaller ranks need
            # more independent tasks before sharing all query rows.
            for batch, heads, groups, expected in ((2, 4, 6, 6), (2, 2, 6, 3), (2, 1, 6, 1), (8, 1, 3, 3)):
                with self.subTest(batch=batch, heads=heads, groups=groups):
                    self.assertEqual(schedule.projection_rows(batch, heads, groups, 256, self.device), expected)

    def test_paired_dispatch_reuses_warmed_key(self):
        # The first size fits one wave. Only the second can reuse codebooks.
        views = (
            torch.empty((2, 4, 64, 128), dtype=torch.uint8),
            torch.empty((2, 4, 64, 128), dtype=torch.uint8),
            torch.empty((2, 4, 2, 128), dtype=torch.bfloat16),
        )
        with patch.object(decode, "resident_lanes", return_value=7):
            work = decode.NovaKVDecode(1024, 8, 4, 6, self.device, 1 / 16)
        with patch.object(work.jit, "register_warmup") as register:
            work.register_warmup(views, (7, 8), pipelined=True)
        keys = register.call_args.args[0]
        attention = [k for k in keys if isinstance(k, decode._AttentionKey)]
        self.assertEqual([k.lanes_per_head for k in attention], [0, 7])
        single, paired = Mock(), Mock()
        modules = {
            f"{decode.__package__}.kernels.decode_standard": SimpleNamespace(
                build_prepare=Mock(), build_attention=Mock(), build_merge=Mock()
            ),
            f"{decode.__package__}.kernels.decode_pipelined": SimpleNamespace(build_pipelined_decode=single),
            f"{decode.__package__}.kernels.decode_paired": SimpleNamespace(build_paired_decode=paired),
        }
        with patch.dict(sys.modules, modules):
            for key, builder in zip(attention, (single, paired), strict=True):
                self.assertIs(work.jit.kernel(key), builder.return_value)
            for batch, key in zip((7, 8), attention, strict=True):
                _, _, runtime_key, _ = next(work._launches(batch, 6, work._layout(views), pipelined=True))
                self.assertEqual(runtime_key, key)
                self.assertIs(work.jit.kernel(runtime_key), work.jit.kernel(key))
        single.assert_called_once()
        paired.assert_called_once()
        self.assertEqual(single.call_args.args, (7, 4, 6, 2, 128, 32768, 1024, 8, 1, 1024, 1 / 16))
        self.assertEqual(paired.call_args.args, (8, *single.call_args.args[1:], 7))
        self.assertEqual(next(work._launches(8, 6, work._layout(views), width=2))[2].lanes_per_head, 0)

    def test_warmup_matches_runtime_and_reuses_fp32_storage(self):
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.bfloat16)
        for heads, groups, pipelined in ((2, 6, False), (2, 6, True), (1, 6, True), (1, 3, True)):
            with self.subTest(heads=heads, groups=groups, pipelined=pipelined):
                self._check_warmup(heads, groups, pipelined)

    def _check_warmup(self, heads, groups, pipelined):
        # A smaller batch can require more partials than the largest bucket
        # because the long-context split width changes from 1024 to 4096.
        with patch.object(decode, "resident_lanes", return_value=28 // heads):
            work = decode.NovaKVDecode(65536, 4, heads, groups, self.device, 1 / 16)
        views = tuple(view[:, :heads] for view in self.views)
        books = self.books[: 2 * heads]
        planes = torch.empty(2, heads, 64, 4, 2, 128, dtype=torch.float16) if pipelined else None
        launch_keys = []
        jit = work.jit

        def record(key, args):
            if isinstance(key, decode._AttentionKey):
                self.assertEqual(key.pipelined, pipelined)
                self.assertEqual(key.lanes_per_head, 28 // heads if pipelined else 0)
                self.assertEqual(args[5].data_ptr(), (planes if pipelined else books).data_ptr())
            launch_keys.append(key)
            expected = jit.warmup_inputs(key)["args"]
            for tensor, description in zip(args, expected, strict=True):
                self.assertEqual(
                    (tensor.dtype, tensor.shape, tensor.stride()),
                    (description.dtype, description.shape, description.stride()),
                )

        with patch.object(jit, "register_warmup") as register:
            work.register_warmup(views, (3, 4), pipelined=pipelined)
            warmup_keys = register.call_args.args[0]
        addresses = set()
        with patch.object(work, "jit", record):
            for batch in (3, 4):
                query = torch.empty((batch, heads, groups, 256), dtype=torch.float32)
                mean = torch.empty((batch, heads, groups), dtype=torch.float32)
                table = torch.zeros((batch, 513), dtype=torch.int32)[:, :512]
                bounds = torch.zeros(batch, dtype=torch.int32)
                out, lse = work(query, mean, views, books, table, bounds, bounds, planes=planes)
                self.assertEqual(out.dtype, torch.float32)
                self.assertEqual(lse.dtype, torch.float32)
                addresses.add((out.data_ptr(), lse.data_ptr()))
        self.assertEqual(len(addresses), 1)
        self.assertEqual(tuple(launch_keys), warmup_keys)
        self.assertEqual(any(isinstance(k, decode._PrepareKey) for k in launch_keys), not pipelined)
        self.assertEqual([k.split_tokens for k in launch_keys if isinstance(k, decode._AttentionKey)], [1024, 4096])

    def test_mixed_decode_reuses_only_matching_split_width(self):
        work = decode.NovaKVDecode(65536, 8, 2, 6, self.device, 1 / 16)
        planes = torch.empty(2, 2, 64, 4, 2, 128, dtype=torch.float16)
        with patch.object(work.jit, "register_warmup"):
            work.register_warmup(self.views, (4, 8), pipelined=True)
        calls = []

        def record(key, args):
            if isinstance(key, decode._AttentionKey):
                calls.append((key.batch, key.split_tokens))
                ends = args[8]
                self.assertTrue(torch.all(ends[:batch] == 1))
                self.assertFalse(torch.any(ends[batch:]))

        with patch.object(work, "jit", record):
            for batch in (3, 5, 8):
                q = torch.ones((batch, 2, 6, 256), dtype=torch.float32)
                mean = torch.zeros_like(q[..., 0]).contiguous()
                table = torch.zeros((batch, 513), dtype=torch.int32)
                lengths = torch.ones(batch, dtype=torch.int32)
                out, lse = work(q, mean, self.views, self.books, table, lengths - 1, lengths, planes=planes)
                self.assertEqual(out.shape, q.shape)
                self.assertEqual(lse.shape, mean.shape)
        self.assertEqual(calls, [(3, 1024), (8, 4096), (8, 4096)])

    def test_invalid_view_and_table_rejected_before_launch(self):
        work = decode.NovaKVDecode(256, 1, 2, 6, self.device, 1 / 16)
        q = torch.empty(1, 2, 6, 256)
        mean = torch.empty(1, 2, 6)
        bounds = torch.zeros(1, dtype=torch.int32)
        for table in (torch.zeros(1, 2, dtype=torch.int64), torch.zeros(1, 1, dtype=torch.int32)):
            with self.subTest(table=table), self.assertRaisesRegex(ValueError, "block table"):
                work(q, mean, self.views, self.books, table, bounds, bounds)
        with self.assertRaisesRegex(ValueError, "block table"):
            work(q, mean, self.views, self.books, torch.zeros(1, 2, dtype=torch.int32), bounds, bounds, width=2)
        for width in (0, 2):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "verification width"):
                work.register_warmup(self.views, (1,), width=width)
        with self.assertRaisesRegex(ValueError, "byte planes"):
            work(
                q, mean, self.views, self.books, torch.zeros(1, 2, dtype=torch.int32), bounds, bounds, planes=self.books
            )
        for groups, width, invariant in ((6, 3, False), (4, 1, False), (6, 1, True), (3, 1, True), (3, 2, False)):
            with self.subTest(groups=groups, width=width, invariant=invariant):
                decoder = decode.NovaKVDecode(256, width, 2, groups, self.device, 1 / 16, batch_invariant=invariant)
                with self.assertRaisesRegex(ValueError, "single-token GQA3 or GQA6"):
                    decoder.register_warmup(self.views, (width,), width=width, pipelined=True)
        legacy = torch.empty((2, 2, 3, 128), dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "scale"):
            work.register_warmup((*self.views[:2], legacy), (1,))
        overlapping = torch.empty_strided((2, 2, 2, 128), (64, 256, 128, 1), dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "contiguous planes"):
            work.register_warmup((*self.views[:2], overlapping), (1,))

    def test_large_batch_reuses_warmed_launches_and_keeps_each_result(self):
        # Width three crosses request boundaries in both 32-row slices.
        for requests, width, pipelined in ((65, 1, False), (65, 1, True), (22, 3, False), (17, 4, False)):
            with self.subTest(requests=requests, width=width, pipelined=pipelined):
                self._check_slices(requests, width, pipelined)

    def _check_slices(self, requests, width, pipelined):
        batch, heads, groups = requests * width, 2, 6
        work = decode.NovaKVDecode(65536, batch, heads, groups, self.device, 1 / 16)
        jit = work.jit
        with patch.object(work.jit, "register_warmup") as register:
            work.register_warmup(self.views, (width, batch), width=width, pipelined=pipelined)
            warmed = register.call_args.args[0]

        ids = torch.arange(batch, dtype=torch.int32)
        query = ids.float().view(batch, 1, 1, 1).expand(batch, heads, groups, 256).contiguous()
        mean = query[..., 0].contiguous()
        columns = 512 if width == 3 else 513
        table = torch.arange(requests, dtype=torch.int32)[:, None].expand(-1, columns).contiguous()[:, :512]
        launches = []

        def run(key, args):
            self.assertIn(key, warmed)
            if isinstance(key, decode._PrepareKey):
                q, _, padded, _ = args
                padded[:, :groups].copy_(q)
            elif isinstance(key, decode._AttentionKey):
                q, _, _, _, _, _, pages, starts, ends, partial, _ = args
                self.assertTrue(pages.is_contiguous())
                self.assertEqual(pages.shape, jit.warmup_inputs(key)["args"][6].shape)
                if table.is_contiguous():
                    self.assertEqual(pages.data_ptr(), table[int(starts[0]) // width].data_ptr())
                page_ids = pages[:, 0].repeat_interleave(key.width)
                self.assertTrue(torch.equal(page_ids[key.row_offset : key.row_offset + key.batch], starts // width))
                self.assertTrue(torch.equal(ends, starts + 1))
                self.assertTrue(torch.equal(q[::heads, 0, 0].int(), starts))
                partial[:, 0, :groups].copy_(q[:, :groups])
                launches.append((key.batch, key.split_tokens, partial.data_ptr()))
            else:
                partial, _, out, lse, *bounds = args
                if pipelined:
                    # The merge must read the same live request interval as the attention launch.
                    starts, ends = bounds
                    self.assertTrue(torch.equal(starts, partial[::heads, 0, 0, 0].int()))
                    self.assertTrue(torch.equal(ends, starts + 1))
                out.copy_(partial[:, 0, :groups])
                lse.copy_(out[..., 0])

        planes = torch.empty(2, heads, 64, 4, 2, 128, dtype=torch.float16) if pipelined else None
        with patch.object(work, "jit", run):
            output, lse = work(query, mean, self.views, self.books, table, ids, ids + 1, width=width, planes=planes)
        self.assertTrue(torch.equal(output, query))
        self.assertTrue(torch.equal(lse, mean))
        self.assertEqual([(n, split) for n, split, _ in launches], [(32, 4096), (32, 4096), (batch - 64, 4096)])
        self.assertEqual(len({address for _, _, address in launches}), 1)

    def test_long_context_limits_merge_storage_and_checks_token_index_width(self):
        work = decode.NovaKVDecode(2**20 + 1, 1, 2, 6, self.device, 1 / 16)
        layout = work._layout(self.views)
        _, _, attention, _ = next(work._launches(1, 6, layout))
        self.assertLessEqual(attention.splits, 256)
        self.assertEqual(attention.split_tokens % 128, 0)
        self.assertGreaterEqual(attention.split_tokens * attention.splits, work.max_tokens)
        with self.assertRaisesRegex(ValueError, "context length"):
            decode.NovaKVDecode(2**31, 1, 2, 6, self.device, 1 / 16)

    def test_codec_registration_uses_local_heads_and_actual_cache_strides(self):
        # Shape-only registration must never execute kernels or allocate device buffers.
        for heads, groups in ((4, 6), (2, 6), (1, 6), (1, 3)):
            stride = heads * 132 * 128 + 32
            codes = torch.empty_strided((8, heads, 64, 128), (stride, 8192, 128, 1), dtype=torch.uint8, device="meta")
            scales = torch.empty_strided(
                (8, heads, 2, 128), (stride // 2, 256, 128, 1), dtype=torch.bfloat16, device="meta"
            )
            with self.subTest(heads=heads, groups=groups), patch.object(_jit, "_worker") as worker:
                decode_prepare.register_codec((codes, codes, scales), (1, 2, 32, 33, 64, 65), 1, groups, True)
                (keys,) = worker.return_value.register_warmup.call_args.args
                writes = [k for k in keys if k.builder == "build_joint_write"]
                self.assertEqual({k.specs[0][1][0] for k in writes}, {1, 2, 32, 33, 64})
                self.assertTrue(all(k.specs[0][1][1] == 2 * heads for k in writes))
                for key in writes:
                    self.assertEqual(key.specs[4][2], codes.stride())
                    self.assertEqual(key.specs[6][2], scales.stride())
                self.assertIn("build_write", {k.builder for k in keys})
                self.assertEqual(len(keys), len(set(keys)))
                worker.return_value.kernel.assert_not_called()
                self.assertIsNone(_jit._plan.get())

    def test_codec_reuses_lazy_kernel_after_warmup(self):
        # The runtime key omits warmup tensor specs but must reuse the same factory result.
        with patch.object(_jit, "_worker") as worker:
            decode_prepare.register_codec(self.views, (4,), 4, 6, False)
            (keys,) = worker.return_value.register_warmup.call_args.args
        key = next(k for k in keys if k.builder == "build_bounds")
        factory = Mock()
        module = f"{_jit.__package__}.kernels.causal_bounds"
        with patch.dict(sys.modules, {module: SimpleNamespace(build_bounds=factory)}):
            jit = _jit._CodecJit()
            self.assertIs(jit.kernel(key), factory.return_value)
            runtime_key = _jit._Key(key.module, key.builder, key.options)
            self.assertIs(jit.kernel(runtime_key), factory.return_value)
        factory.assert_called_once_with(*key.options)

    def test_invariant_projection_keeps_the_same_reduction_tree(self):
        weight = torch.empty((1, 256, 256), device="meta")
        with (
            patch.object(transform, "envs", SimpleNamespace(VLLM_BATCH_INVARIANT=True)),
            patch.object(transform, "launch") as launch,
        ):
            for rows in (127, 128, 129):
                transform.transform(torch.empty((rows, 1, 256), device="meta"), weight)
            self.assertEqual([c.args[1] for c in launch.call_args_list], ["build_kv"] * 3)

    def test_capture_codec_and_worker_scratch_are_isolated(self):
        with patch.object(_jit, "current_workspace_manager", return_value=self.workspace):
            decode_prepare.reserve_codec(self.device, 2, 65)
            buffers = _jit._scratch(self.device)
            self.assertEqual(buffers["pair_codes", torch.uint8].numel(), 64 * 4 * 64)
            self.assertEqual(buffers["pair_rms", torch.float32].numel(), 64 * 4)
            self.assertEqual(buffers["pair_projection", torch.float32].numel(), 64 * 4 * 256)
        with patch.object(_jit, "_worker") as worker:
            decode_prepare.register_codec(self.views, (4, 12), 4, 6, False)
            (keys,) = worker.return_value.register_warmup.call_args.args
            self.assertNotIn("build_joint_write", {k.builder for k in keys})
            bounds = [k for k in keys if k.builder == "build_bounds"]
            self.assertEqual({(k.specs[1][1][0], k.options[0]) for k in bounds}, {(4, 4), (12, 4)})
            self.assertEqual({k.specs[0][0] for k in bounds}, {torch.int32, torch.int64})
