# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU comparisons of the AICPU kernel and checks of stream ordering."""

import ctypes
import shutil
import subprocess
import tempfile
import unittest
from contextlib import nullcontext
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from tests.ut.hisparse.test_fused_ops_plan import (
    _draft_copy,
    _draft_ops,
    _KernelStub,
    _make_c8_indexer,
    _make_handles,
    _make_metadata,
    _make_ops,
    _use_c8_caches,
)
from vllm_ascend.hisparse.plan_pipeline import AicpuPlanPipeline


def _make_group():
    _, leader = _make_handles()
    leader.runtime.request_state_indices[0] = 0
    leader.block_table[0, 0] = 0
    leader.index_group_caches = [leader]
    for _ in range(3):
        follower = copy(leader)
        follower.runtime = copy(leader.runtime)
        follower.runtime.is_group_leader = False
        follower.block_table = leader.block_table.view_as(leader.block_table)
        leader.index_group_caches.append(follower)
    return leader.index_group_caches


def _cpu_kernel(directory):
    compiler = shutil.which("c++")
    if not compiler:
        raise unittest.SkipTest("Host C++ compiler unavailable")
    source = Path(__file__).with_name("plan_cpu.cpp")
    include = source.parents[3] / "csrc/attention/hisparse_prepare_plan/op_kernel_aicpu"
    lib = Path(directory) / "plan.so"
    subprocess.run(
        [compiler, "-std=c++17", "-shared", "-fPIC", "-I", str(include), str(source), "-o", str(lib)], check=True
    )
    run = ctypes.CDLL(str(lib)).run_plan
    run.restype = ctypes.c_bool
    run.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_int32]

    def launch(*args):
        tensors, scale = args[:-1], args[-1]
        dims = [tensors[i].numel() for i in (2, 3, 1)] + [tensors[10].shape[2]]
        for table in tensors[4:7]:
            dims.extend([table.shape[1], table.stride(0)])
        pointers = (ctypes.c_void_p * 17)(*(t.data_ptr() for t in tensors))
        if not run(pointers, (ctypes.c_int64 * 10)(*dims), scale):
            raise ValueError("Invalid prepare-plan inputs")

    return launch


class TestPreparePlan(unittest.TestCase):
    def test_device_algorithm_matches_torch_through_turnover(self):
        with tempfile.TemporaryDirectory() as tmp:
            prepare = _cpu_kernel(tmp)
            for scale, width in ((1, 64), (5, 64), (1, 300)):
                with self.subTest(scale=scale, width=width):
                    cache, _ = _make_handles(resident_pages=512, hot_width=width, page_stride=scale)
                    cache.block_table = torch.ones(8, 520, dtype=torch.int32)[:, 2:514]
                    cache.source_block_table = torch.arange(8 * 1044, dtype=torch.int32).view(8, -1)[:, 1:1041]
                    cache.runtime.request_state_indices[:3] = torch.tensor([3, 1, -1])
                    p1, p2 = _make_ops(), _make_ops()
                    p2.bind_block_tables(512, 1040, width)
                    p2._native = SimpleNamespace(hisparse_prepare_plan=prepare)
                    for step, missing in enumerate((0, 1, 2, 63, 64, 65, 3, 3, 3, 4, 254, 255, 256)):
                        cache.block_table[3].fill_(42)
                        cache.block_table[3, :missing] = 0
                        if step == 7:
                            cache.runtime.hot_block_table[0, 3] += 10
                        if step == 9:
                            for ops in (p1, p2):
                                ops.invalidate_request_rows(torch.tensor([3]))
                        length = 65000 if step == 8 else 65536
                        meta = _make_metadata([4, 4, 4, 0], [length, 128, 128, 0], num_padded_tokens=4)
                        if step == 10:
                            # The last zero-length row must not alias state 1.
                            meta = _make_metadata([4, 4, 0], [length, 128, 0])
                        expected = p1.plan_for_batch(cache, cache, meta)
                        actual = p2.plan_for_batch(cache, cache, meta, pipeline=Mock())
                        self.assertEqual(actual.num_valid_rows.tolist(), [2])
                        self.assertEqual(actual.query_ends[-1].tolist(), 8)
                        for name, value in vars(expected).items():
                            if isinstance(value, torch.Tensor):
                                torch.testing.assert_close(getattr(actual, name), value, msg=f"{step=} {name}")
                        for name in ("_last_hot_pages", "_last_seq", "_last_offload_pages"):
                            torch.testing.assert_close(getattr(p2, name), getattr(p1, name), msg=f"{step=} {name}")


class TestPlanPipeline(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.layers = {}
        self.metadata = {}
        self.leaders = []
        for group in (_make_group(), _make_group()[:1]):
            ops = _make_ops()
            ops.configure_payload(num_heads=8, kv_lora_rank=512, qk_rope_head_dim=64)
            meta = _make_metadata([4], [256 + len(self.layers)])
            self.leaders.append(ops)
            ops._native = _KernelStub()
            ops._native.hisparse_prepare_plan = lambda *args: self.log.append(("prepare", args[2].tolist()))
            ops._native.hisparse_fused_quant_lightning_indexer_manage = lambda **kw: self.log.append("lim")
            ops._native.hisparse_fused_scatter_copy_quant_sparse_flash_attention = lambda **kw: self.log.append("copy")
            for i, cache in enumerate(group):
                _use_c8_caches(cache)
                cache.runtime.cache_ops.fused = ops
                cache.index_group_caches = group
                name = f"model.layers.{len(self.layers)}.self_attn.attn"
                impl = SimpleNamespace(hisparse_cache=cache, index_group_index=i, skip_topk=i != 0)
                self.layers[name] = SimpleNamespace(impl=impl)
                self.metadata[name] = meta
        self.ctx = SimpleNamespace(attn_metadata=self.metadata)
        self.main, side = Mock(), Mock()
        self.main.wait_event.side_effect = lambda event: self.log.append("join")
        side.wait_event.side_effect = lambda event: self.log.append("fork")
        npu = SimpleNamespace(
            Event=Mock,
            Stream=lambda: side,
            stream=lambda s: nullcontext(),
            current_stream=lambda: self.main,
            is_current_stream_capturing=lambda: False,
        )
        mocked_npu = patch.object(torch, "npu", npu, create=True)
        mocked_npu.start()
        self.addCleanup(mocked_npu.stop)
        self.pipe = AicpuPlanPipeline(dict(reversed(self.layers.items())), set())

    def test_tail_submits_next_group_before_its_prolog(self):
        next_cache = list(self.layers.values())[-1].impl.hisparse_cache
        next_cache.dummy_batch = True
        next_cache.runtime._swap_step = 2
        for name, layer in self.layers.items():
            impl = layer.impl
            cache = impl.hisparse_cache
            ops = cache.runtime.cache_ops.fused
            cache.dummy_batch = False
            cache.runtime._swap_step = 0
            self.log.append("enter")
            with self.pipe.layer(self.ctx, name, cache, self.metadata[name]) as plan:
                self.log.append("prolog")
                if not impl.skip_topk:
                    ops.lim_select(
                        plan,
                        cache,
                        torch.zeros(4, 32, 128, dtype=torch.int8),
                        torch.zeros(4, 32),
                        _make_c8_indexer(32),
                        SimpleNamespace(block_table=torch.zeros(1, 16, dtype=torch.int32)),
                        torch.ones(4, 32),
                    )
                ops.copy_sfa(plan, cache, torch.zeros(4, 8, 512), torch.zeros(4, 8, 64), 0.125)
        self.pipe.finish(failed=False)
        self.assertEqual(
            self.log,
            ["enter", "fork", ("prepare", [256]), "prolog", "join", "lim", "copy"]
            + ["enter", "prolog", "copy"] * 3
            + ["fork", ("prepare", [260]), "enter", "prolog", "join", "lim", "copy"],
        )

    def test_draft_forks_once_per_graph_and_reuses_step_zero_tables(self):
        last = torch.tensor([1, 6], dtype=torch.int32)
        ops, cache = _draft_ops(last)
        cache.runtime.cache_ops.fused = ops
        name = "model.layers.78.self_attn.attn"
        impl = SimpleNamespace(hisparse_cache=cache, index_group_index=0, skip_topk=False, _mtp_last_token_indices=last)
        self.layers[name] = SimpleNamespace(impl=impl)
        meta = _make_metadata([4, 4], [256, 512])
        ctx = SimpleNamespace(attn_metadata={name: meta})
        with tempfile.TemporaryDirectory() as tmp:
            prepare = Mock(wraps=_cpu_kernel(tmp))
            ops._native.hisparse_prepare_plan = prepare
            pipe = AicpuPlanPipeline(self.layers, {name})
            draft = impl._plan_pipeline
            self.assertIsNot(draft, pipe)
            ops.prepare_host_view(cache)
            torch.npu.is_current_stream_capturing = lambda: True
            for length in (256, 260):
                meta.seq_lens[0] = length
                with draft.layer(ctx, name, cache, meta) as plan:
                    self.log.append("qkv")
                    plan.pipeline.wait_for_lim(plan)
                    self.assertEqual(plan.seq_lens.tolist(), [length, 512])
                    ops.topk_dst[:8, 0, 0] = torch.arange(8) + 20
                    ops.topk_src[:8, 0, 0] = torch.arange(8)
                    ops.miss_counts.zero_()
                    ops.prepare_mtp_reuse(cache, meta, ops.topk_src[:8, 0], plan)
                    ops.copy_sfa(
                        plan, cache, torch.zeros(8, 8, 512, dtype=torch.bfloat16), torch.zeros(8, 8, 64), 0.125
                    )
                self.assertFalse(draft.active or pipe.active)
                for step in (1, 2):
                    reused = _draft_copy(
                        ops, cache, _make_metadata([1, 1], [length + step, 512 + step]), ops.topk_src[last.long(), 0]
                    )
                    self.assertEqual(reused["topk_dst_slots"][:, 0, 0].tolist(), [21, 26])
                    self.assertEqual(reused["resident_block_table"].data_ptr(), plan.resident_table.data_ptr())
                self.assertEqual(ops._last_seq[3], length)
            self.assertEqual(prepare.call_count, 2)
            self.assertEqual(self.log, ["fork", "qkv", "join"] * 2)
            events = self.main.wait_event.call_args_list
            self.assertIsNot(events[0].args[0], events[1].args[0])

    def test_mismatched_follower_is_rejected_before_history_is_written(self):
        first, second, *_ = self.layers
        self.metadata[second] = _make_metadata([4], [255])
        cache = self.layers[first].impl.hisparse_cache
        with (
            self.assertRaisesRegex(RuntimeError, "Incompatible HiSparse AICPU group member"),
            self.pipe.layer(self.ctx, first, cache, self.metadata[first]),
        ):
            self.fail("An incompatible group must not reach LIM")
        self.assertEqual(self.log, [])

    def test_failed_forward_drains_unconsumed_work_and_invalidates_history(self):
        first = next(iter(self.layers))
        cache = self.layers[first].impl.hisparse_cache
        self.leaders[0]._last_offload_pages.fill_(73)
        with (
            self.assertRaisesRegex(RuntimeError, "interrupted"),
            self.pipe.layer(self.ctx, first, cache, self.metadata[first]),
        ):
            raise RuntimeError("interrupted")
        self.main.wait_stream.assert_called_once_with(self.pipe.stream)
        self.assertEqual(self.leaders[0]._last_offload_pages.tolist(), [-1] * 9)
        self.pipe.finish(failed=False)
