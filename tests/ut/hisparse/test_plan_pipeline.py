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
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.hisparse.plan_pipeline import AicpuPlanPipeline
from vllm_ascend.hisparse.qlih_fe import bind_qlih_fe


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
    def test_pool_epochs_survive_reorder_and_reject_stale_fe_commits(self):
        compiler = shutil.which("c++")
        if not compiler:
            self.skipTest("Host C++ compiler unavailable")
        source = Path(__file__).with_name("qlih_cpu.cpp")
        include = source.parents[3] / "csrc/attention"
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / "qlih_cpu"
            subprocess.run([compiler, "-std=c++17", "-I", include, source, "-o", executable], check=True)
            subprocess.run([executable], check=True)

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
        profile = patch("vllm_ascend.hisparse.qlih_fe.get_current_hardware_profile")
        self.qlih_profile = profile.start()
        self.addCleanup(profile.stop)
        self.qlih_profile.return_value = get_hardware_profile(AscendDeviceType.A5)
        self.log = []
        self.layers = {}
        self.metadata = {}
        self.leaders = []
        request_state_indices = torch.full((8,), -1, dtype=torch.int32)
        for group in (_make_group(), _make_group()[:1]):
            ops = _make_ops()
            ops.configure_payload(num_heads=8, kv_lora_rank=512, qk_rope_head_dim=64)
            meta = _make_metadata([4], [256 + len(self.layers)])
            self.leaders.append(ops)
            ops._native = _KernelStub()
            ops._native.hisparse_prepare_plan = lambda *args: self.log.append(("prepare", args[2].tolist()))
            ops._native.hisparse_fused_scatter_copy_quant_sparse_flash_attention = lambda **kw: self.log.append("copy")
            for i, cache in enumerate(group):
                _use_c8_caches(cache)
                cache.runtime.cache_ops.fused = ops
                cache.runtime.request_state_indices = request_state_indices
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

    def test_idle_rank_replay_unbinds_last_real_request(self):
        name = next(iter(self.layers))
        layer = self.layers[name]
        cache = layer.impl.hisparse_cache
        ops = cache.runtime.cache_ops.fused
        ops._native.hisparse_fused_quant_lightning_indexer_hit = Mock()
        ops._native.hisparse_find_evict = Mock()
        worker = bind_qlih_fe({name: layer})
        worker.admit(torch.tensor([3]))
        rows = cache.runtime.request_state_indices
        rows[0] = 3
        cache.block_table[3].zero_()
        with tempfile.TemporaryDirectory() as tmp:
            ops._native.hisparse_prepare_plan = _cpu_kernel(tmp)
            dummy = _make_metadata([4], [4])
            worker.prepare_dummy()
            plan = ops.plan_for_batch(cache, cache, dummy, pipeline=Mock())
            self.assertEqual(plan.pool_entries.tolist(), [ops.max_num_reqs])
            self.assertFalse(plan.hot_table.any())
            self.assertEqual(worker.epochs[3].item(), 1)
            rows[0] = 3
            plan = ops.plan_for_batch(cache, cache, self.metadata[name], pipeline=Mock())
            self.assertEqual(plan.pool_entries.tolist(), [3])
            self.assertEqual(plan.is_first_fill.tolist(), [1])

    def test_tail_submits_next_group_before_its_prolog(self):
        for ops in self.leaders:
            ops.qlih_fe = SimpleNamespace(
                worker=Mock(index_dtype=torch.int8), select=lambda native, args: self.log.append("qlih")
            )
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
            ["enter", "fork", ("prepare", [256]), "prolog", "join", "qlih", "copy"]
            + ["enter", "prolog", "copy"] * 3
            + ["fork", ("prepare", [260]), "enter", "prolog", "join", "qlih", "copy"],
        )

    def test_split_selector_joins_on_score_reuse_and_graph_exit(self):
        hits, commits = [], []

        def hit(**kw):
            self.log.append("hit")
            hits.append(kw)
            kw["topk_src_ids"].fill_(len(hits))
            kw["miss_counts"].fill_(1)

        def commit(*args):
            self.log.append("fe")
            commits.append(args)
            args[8][0, 1] = 1

        def copy(**kw):
            self.log.append(("copy", int(kw["topk_src_ids"][0, 0, 0])))
            self.assertEqual(kw["copy_src_ids"].data_ptr(), hits[-1]["miss_src_ids"].data_ptr())

        for ops in self.leaders:
            ops._native.hisparse_fused_quant_lightning_indexer_hit = hit
            ops._native.hisparse_find_evict = commit
            ops._native.hisparse_fused_scatter_copy_quant_sparse_flash_attention = copy
        side = Mock()
        side.wait_event.side_effect = lambda event: self.log.append("fe_fork")
        torch.npu.Stream = lambda: side
        worker = bind_qlih_fe(self.layers)
        worker.admit(torch.tensor([3, 0]))
        for layer in self.layers.values():
            cache = layer.impl.hisparse_cache
            cache.runtime.cache_ops.fused.prepare_host_view(cache)
        torch.npu.is_current_stream_capturing = lambda: True
        for name, layer in self.layers.items():
            impl = layer.impl
            cache = impl.hisparse_cache
            ops = cache.runtime.cache_ops.fused
            with self.pipe.layer(self.ctx, name, cache, self.metadata[name]) as plan:
                if not impl.skip_topk:
                    self._select_qlih(ops, cache, plan)
                ops.copy_sfa(plan, cache, torch.zeros(4, 8, 512), torch.zeros(4, 8, 64), 0.125)
        self.assertEqual(
            self.log,
            ["fork", ("prepare", [256]), "join", "hit", "fe_fork", "fe"]
            + [("copy", 1)] * 4
            + ["fork", ("prepare", [260]), "join", "join", "hit", "fe_fork", "fe", ("copy", 2), "join"],
        )
        self.assertIsNone(worker.pending)
        self.assertEqual(hits[0]["score_keys"].shape, (1, 4, 16 * 128))
        self.assertEqual(hits[0]["score_keys"].data_ptr(), hits[1]["score_keys"].data_ptr())
        self.assertNotEqual(hits[0]["row_state"].data_ptr(), hits[1]["row_state"].data_ptr())
        for args, selected in zip(commits, hits, strict=True):
            for i, key in enumerate(
                (
                    "snapshot",
                    "score_keys",
                    "used_slot_bitmap",
                    "miss_src_ids",
                    "miss_dst_slots",
                    "miss_counts",
                    "cache_slots_pool",
                    "slot_src_pool",
                    "row_state",
                    "evict_slots",
                    "evict_counts",
                )
            ):
                self.assertEqual(args[i].data_ptr(), selected[key].data_ptr(), key)
            self.assertEqual(selected["slot_src_pool"].shape, (9, 6 * 128))
            self.assertEqual(selected["req_epochs"].tolist(), [1, 0, 0, 1, 0, 0, 0, 0, -1])
        worker.admit(torch.tensor([0]))
        self.assertEqual(worker.epochs.tolist(), [2, 0, 0, 1, 0, 0, 0, 0, -1])

    @staticmethod
    def _select_qlih(ops, cache, plan, dtype=torch.float8_e4m3fn):
        tokens = plan.num_decode_tokens
        return ops.lim_select(
            plan,
            cache,
            torch.zeros(tokens, 32, 128, dtype=torch.uint8).view(dtype),
            torch.zeros(tokens, 32, dtype=torch.bfloat16),
            _make_c8_indexer(32, dtype),
            SimpleNamespace(block_table=torch.zeros(plan.num_decodes, 16, dtype=torch.int32)),
            torch.ones(tokens, 32),
        )

    def test_int8_split_selector_checks_bound_caches_and_dispatches_all_query_lengths(self):
        self.qlih_profile.return_value = get_hardware_profile(AscendDeviceType.A3)
        first = next(iter(self.layers))
        cache = self.layers[first].impl.hisparse_cache
        ops = self.leaders[0]
        native = ops._native

        def select(**args):
            self.assertEqual(args["query"].dtype, torch.int8)
            self.assertEqual(args["index_key_cache"].dtype, torch.int8)
            self.assertEqual(args["query_dequant_scale"].dtype, torch.float16)
            self.assertEqual(args["index_key_dequant_scale"].dtype, torch.float16)
            self.assertEqual(args["score_keys"].dtype, torch.uint16)
            args["topk_src_ids"].fill_(42)
            args["miss_counts"].fill_(1)

        native.hisparse_fused_quant_lightning_indexer_hit = select
        cache.runtime.kv_dtype = torch.float8_e4m3fn
        with self.assertRaisesRegex(ValueError, "INT8 KV cache"):
            bind_qlih_fe({first: self.layers[first]})
        cache.runtime.kv_dtype = torch.int8
        with self.assertRaisesRegex(RuntimeError, "Missing hisparse_find_evict"):
            bind_qlih_fe({first: self.layers[first]})
        plan = ops.plan_for_batch(cache, cache, self.metadata[first])
        with self.assertRaisesRegex(RuntimeError, "bound eviction stream"):
            self._select_qlih(ops, cache, plan, torch.int8)
        native.hisparse_find_evict = Mock()
        worker = bind_qlih_fe({first: self.layers[first]})
        with self.assertRaisesRegex(ValueError, "torch.int8 indexer"):
            self._select_qlih(ops, cache, plan)
        for q in range(1, 5):
            with self.subTest(q=q):
                plan = ops.plan_for_batch(cache, cache, _make_metadata([q], [256 + q]))
                result = self._select_qlih(ops, cache, plan, torch.int8)
                self.assertEqual(result[:, 0, 0].tolist(), [42] * q)
                self.assertEqual(native.hisparse_find_evict.call_args.args[5].tolist(), [1])
                worker.join()
        self.assertEqual(native.hisparse_find_evict.call_count, 4)

    def test_split_selector_rejects_missing_ops_and_drains_failed_commit(self):
        with self.assertRaisesRegex(RuntimeError, "Missing hisparse_fused_quant_lightning_indexer_hit"):
            bind_qlih_fe(self.layers)
        for ops in self.leaders:
            ops._native.hisparse_fused_quant_lightning_indexer_hit = Mock()
            ops._native.hisparse_find_evict = Mock(side_effect=RuntimeError("FE failed"))
        worker = bind_qlih_fe(self.layers)
        first = next(iter(self.layers))
        cache = self.layers[first].impl.hisparse_cache
        with (
            self.assertRaisesRegex(RuntimeError, "FE failed"),
            self.pipe.layer(self.ctx, first, cache, self.metadata[first]) as plan,
        ):
            self._select_qlih(self.leaders[0], cache, plan)
        self.assertFalse(self.pipe.active)
        self.assertIsNone(worker.pending)
        self.assertEqual(self.log, ["fork", ("prepare", [256]), "join", "fork", "join"])
        self.assertEqual(self.leaders[0]._last_offload_pages.tolist(), [-1] * 9)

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

    def test_split_draft_reuses_accepted_rows_without_resubmitting_fe(self):
        for device, dtype in ((AscendDeviceType.A5, torch.float8_e4m3fn), (AscendDeviceType.A3, torch.int8)):
            with self.subTest(device=device):
                self.qlih_profile.return_value = get_hardware_profile(device)
                self._check_split_draft_reuse(dtype)

    def _check_split_draft_reuse(self, dtype):
        torch.npu.is_current_stream_capturing = lambda: False
        last = torch.tensor([1, 6], dtype=torch.int32)
        ops, cache = _draft_ops(last)
        cache.runtime.cache_ops.fused = ops
        name = "model.layers.78.self_attn.attn"
        impl = SimpleNamespace(hisparse_cache=cache, index_group_index=0, skip_topk=False, _mtp_last_token_indices=last)
        self.layers[name] = SimpleNamespace(impl=impl)
        meta = _make_metadata([4, 4], [256, 512])
        ctx = SimpleNamespace(attn_metadata={name: meta})
        native = ops._native
        cache.runtime.kv_dtype = dtype

        def select(**kw):
            kw["topk_src_ids"][:, 0, 0] = torch.arange(8)
            kw["topk_dst_slots"][:, 0, 0] = torch.arange(8) + 20
            kw["miss_counts"].fill_(2)

        native.hisparse_prepare_plan = Mock()
        native.hisparse_fused_quant_lightning_indexer_hit = select
        native.hisparse_find_evict = Mock()
        worker = bind_qlih_fe({name: self.layers[name]})
        draft = AicpuPlanPipeline(self.layers, {name}).draft
        ops.prepare_host_view(cache)
        torch.npu.is_current_stream_capturing = lambda: True
        for captures, accepted in enumerate(([1, 6], [3, 4]), start=1):
            last.copy_(torch.tensor(accepted))
            with draft.layer(ctx, name, cache, meta) as plan:
                selected = self._select_qlih(ops, cache, plan, dtype)[:, 0]
                ops.prepare_mtp_reuse(cache, meta, selected, plan)
                ops.copy_sfa(plan, cache, torch.zeros(8, 8, 512, dtype=torch.bfloat16), torch.zeros(8, 8, 64), 0.125)
            self.assertIsNone(worker.pending)
            for step in (1, 2):
                compact = selected[last.long()]
                reused = _draft_copy(ops, cache, _make_metadata([1, 1], [256 + step, 512 + step]), compact)
                self.assertEqual(reused["topk_src_ids"][:, 0, 0].tolist(), accepted)
                self.assertEqual(reused["topk_dst_slots"][:, 0, 0].tolist(), [x + 20 for x in accepted])
                self.assertEqual(native.consumed_counts.tolist(), [0, 0])
            self.assertEqual(native.hisparse_find_evict.call_count, captures)
        events = ops.qlih_fe.capture_events
        self.assertIsNot(events[0][1], events[1][1])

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
