# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU cache/metadata contracts; native attention is validated on A5 separately."""

import ast
import runpy
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.nn.functional import pad

from tests.ut.attention.test_flashmla_dcp import runtime

ROOT = Path(__file__).resolve().parents[3]


def _module(monkeypatch, name, **attrs):
    module = ModuleType(name)
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _top_level_function(path, name, scope):
    tree = ast.parse((ROOT / path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), path, "exec"), scope)
    return scope[name]


def _class_methods(path, name, base, methods, scope):
    tree = ast.parse((ROOT / path).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
    cls.decorator_list = []
    scope = {"Base": base, **scope}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), path, "exec"), scope)
    return scope[name]


def _dense_attention(q, cache, **kw):
    """Stand in for the NPU ABI, including BAND, sinks and nonidentity pages."""
    heads, tokens = q.shape[1], q.shape[0]
    output = torch.zeros((heads, tokens, 512), dtype=q.dtype)
    for request, length in enumerate(kw["cache_seqlens"].tolist()):
        count = int(kw["seqused_q"][request])
        for row in range(count):
            token = int(kw["cu_seqlens_q"][request]) + row
            end = length - count + row + 1
            ids = torch.arange(max(0, end - kw["win_left"] - 1), end)
            blocks = kw["block_table"][request, ids // cache.shape[1]].long()
            kv = cache[blocks, ids % cache.shape[1], 0].float()
            scores = q[token].float() @ kv.T * kw["softmax_scale"]
            probabilities = torch.cat((scores, kw["sinks"][:, None]), -1).softmax(-1)[:, :-1]
            output[:, token] = (probabilities @ kv[:, :512]).to(q.dtype)
    return output, torch.empty(0)


class TestHY4FlashMLA(unittest.TestCase):
    def setUp(self):
        self.patch = pytest.MonkeyPatch()
        self.addCleanup(self.patch.undo)
        self.public = runtime.__wrapped__(self.patch)
        self.public.attention_op.side_effect = _dense_attention
        self.forward = SimpleNamespace(additional_kwargs={})
        self.patch.setattr(sys.modules["vllm.forward_context"], "get_forward_context", lambda: self.forward)
        self.patch.setattr(torch.npu, "current_stream", lambda *_: SimpleNamespace(npu_stream=7))
        self.patch.setattr(torch.npu, "is_current_stream_capturing", lambda: True, raising=False)
        _module(self.patch, "torch_npu")
        _module(self.patch, "vllm_ascend.device.device_config", is_950=lambda: False)
        geometry = runpy.run_path(str(ROOT / "vllm_ascend/ops/triton/hy_v4_flash/attention_geometry.py"))
        _module(self.patch, "vllm_ascend.ops.triton.hy_v4_flash.attention_geometry", **geometry)
        name = "vllm_ascend.ops.triton.hy_v4_flash.mla_utils"
        numeric = runpy.run_path(str(ROOT / "vllm_ascend/ops/triton/hy_v4_flash/mla_utils.py"))
        self.numeric = _module(self.patch, name, **numeric)

        def compact(cache, table, page, positions, **kwargs):
            physical = self.numeric.cache_slots(table, page, positions.clamp_min(0))
            rows = self.numeric.dequantize_c8_rows(cache[physical, :656].contiguous()).bfloat16()
            return rows.masked_fill(positions[..., None] < 0, 0), positions < 0

        self.compact = Mock(side_effect=compact)

        def copy_rows(cache, table, page, positions, slots, output):
            rows, _ = compact(cache, table, page, positions)
            valid = (positions.flatten() >= 0) & (slots.flatten() >= 0)
            output[slots.flatten()[valid]] = rows.flatten(0, 1)[valid]

        _module(
            self.patch,
            "vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention",
            gather_compact_c8_packed_rows=self.compact,
            copy_c8_rows_to_bf16=copy_rows,
        )
        writer_scope = {"torch": torch, "pad": pad}
        writer = _top_level_function(
            "vllm_ascend/ops/triton/hy_v4_flash/write_c8_rows.py", "write_packed_cache_rows", writer_scope
        )
        _module(self.patch, "vllm_ascend.ops.triton.hy_v4_flash.write_c8_rows", write_packed_cache_rows=writer)
        self.mask = torch.ones((2048, 2048), dtype=torch.int8).triu_(1)
        _module(
            self.patch,
            "vllm_ascend.attention.attention_mask",
            AttentionMaskBuilder=lambda _: SimpleNamespace(get_splitfuse_attn_mask=lambda: self.mask),
        )
        name = "vllm_ascend.models.hy_v4_flash.flashmla"
        self.api = _module(self.patch, name)
        self.api.__dict__.update(
            runpy.run_path(str(ROOT / "vllm_ascend/models/hy_v4_flash/flashmla.py"), run_name=name)
        )

    def layer(self, cache, capacity=3):
        layer = SimpleNamespace(
            kv_cache=cache,
            use_flashmla_window=True,
            local_heads=64,
            window=512,
            scale=0.125,
            learnable_sink_param=torch.linspace(-2, 2, 64),
            flashmla_cache=None,
        )
        self.api.initialize_cache(layer, capacity, cache.device)
        return layer

    def metadata(self, lengths, queries, requests, live=None):
        batch = len(lengths)
        if live is None:
            live = torch.ones(batch, queries, dtype=torch.bool)
        return SimpleNamespace(
            query_start_loc=tuple(range(0, batch * queries + 1, queries)),
            seq_lens=tuple(lengths),
            decode_seq_lens=torch.tensor(lengths, dtype=torch.int32),
            slot_mapping=torch.where(live.flatten(), 1, -1),
            block_table=torch.zeros(batch, 1, dtype=torch.int32),
            flashmla_request_slots=torch.tensor(requests, dtype=torch.int32),
            flashmla_request_slots_cpu=tuple(requests),
            prefill_reqs=(),
            flashmla_seq_lens=torch.tensor(lengths, dtype=torch.int32),
        )

    def test_request_rings_are_bounded_independent_and_keep_capture_addresses(self):
        for page in (64, 128):
            pages = 6
            with self.subTest(page=page):
                raw = torch.zeros(3, 1, page, 1000, dtype=torch.uint8)
                a, b = self.layer(raw), self.layer(raw.view_as(raw))
                c = self.layer(torch.zeros(30, 1, page, 1000, dtype=torch.uint8))
                self.assertIsNot(a.flashmla_cache, b.flashmla_cache)
                self.assertEqual(a.flashmla_cache.shape, (1 + 3 * pages, 128, 1, 576))
                self.assertEqual(a.flashmla_cache.nbytes, c.flashmla_cache.nbytes)
                self.assertEqual(a.flashmla_cache.nbytes, (1 + 3 * pages) * 128 * 576 * 2)
                old = a.flashmla_cache
                self.api.initialize_cache(a, 3, raw.device)
                self.assertIs(old, a.flashmla_cache)
                self.assertEqual(a.flashmla_cache.count_nonzero(), 0)

    def test_writes_preserve_c8_values_and_seed_reused_request_slots(self):
        torch.manual_seed(37)
        layer = self.layer(torch.zeros(12, 1, 64, 1000, dtype=torch.uint8))
        payload = torch.randn(700, 1, 512).to(torch.float8_e4m3fn)
        rope = torch.randn(700, 64).bfloat16()
        scales = torch.rand(700, 1, 4) + 0.17
        packed = torch.cat(
            (
                payload.view(torch.uint8).reshape(700, 512),
                rope.view(torch.uint8),
                scales.view(torch.uint8).reshape(700, 16),
            ),
            -1,
        )
        expected = self.numeric.dequantize_c8_rows(packed).bfloat16()
        meta = self.metadata([1406], 6, [2], torch.tensor([[True] * 5 + [False]]))
        page = layer.kv_cache.shape[2]
        meta.block_table = torch.zeros(1, (1406 + page - 1) // page, dtype=torch.int32)
        layer.kv_cache.view(-1, 1000)[torch.arange(1400, 1406) % page, :656] = packed[:6]
        plan = self.api.window_plan(layer, meta, 6, payload.device)
        self.api.write_cache(layer, meta, plan)
        slots = (1 + 2 * 6) * 128 + torch.arange(1400, 1405) % 768
        torch.testing.assert_close(layer.flashmla_cache.view(-1, 576)[slots], expected[:5], rtol=0, atol=0)
        self.assertEqual(layer.flashmla_cache[0].count_nonzero(), 0)
        before = layer.flashmla_cache.clone()
        self.api.write_packed(layer, meta, packed[:6])
        torch.testing.assert_close(layer.flashmla_cache, before, rtol=0, atol=0)

        raw = layer.kv_cache.view(-1, 1000)
        raw[1:701, :656] = packed
        table = torch.tensor([[0, 7, 4, 3, 9, 2, 5, 1, 8, 6, 10]], dtype=torch.int32)
        admission = SimpleNamespace(
            seq_lens=(660,),
            query_start_loc=(0, 1),
            block_table=table,
            flashmla_request_slots_cpu=(2,),
            flashmla_seq_lens=torch.tensor([650], dtype=torch.int32),
            slot_mapping=torch.ones(1, dtype=torch.int64),
        )
        self.api.seed_cache(layer, raw, admission, 64)
        positions = self.compact.call_args.args[3]
        self.assertEqual(positions.numel(), 512)
        self.assertEqual((int(positions[0, 0]), int(positions[0, -1])), (138, 649))
        ring_slots = (1 + 2 * 6) * 128 + positions[0] % 768
        torch.testing.assert_close(
            layer.flashmla_cache.view(-1, 576)[ring_slots],
            self.compact.side_effect(raw, table, 64, positions)[0][0],
            rtol=0,
            atol=0,
        )

        # Read across a 64-token C8 page boundary when restoring history
        # into the BF16 ring, which uses 128-token pages.
        positions = torch.tensor([[63, 64]])
        slots = (1 + 2 * 6) * 128 + positions
        plan = SimpleNamespace(seed_positions=positions, seed_slots=slots)
        self.api.seed_decode_cache(layer, admission, plan)
        torch.testing.assert_close(
            layer.flashmla_cache.view(-1, 576)[slots[0]],
            expected[[62, 7 * 64 - 1]],
            rtol=0,
            atol=0,
        )

        # A different short request reuses state slot 2 and the same C8 pages.
        raw[:, :512] = 0
        admission.seq_lens = (30,)  # CPU async upper bound exceeds the exact device length.
        admission.flashmla_seq_lens.fill_(20)
        self.api.seed_cache(layer, raw, admission, 64)
        new_slots = (1 + 2 * 6) * 128 + torch.arange(20)
        self.assertEqual(layer.flashmla_cache.view(-1, 576)[new_slots, :512].count_nonzero(), 0)
        new_meta = self.metadata([20], 1, [2])
        q = torch.zeros(1, 64, 576, dtype=torch.bfloat16)
        self.forward.additional_kwargs = {}
        self.assertEqual(self.api.attend_window(layer, new_meta, q).count_nonzero(), 0)
        self.assertEqual(layer.flashmla_cache[0].count_nonzero(), 0)

    def test_band_plan_shares_schedule_and_keeps_long_q6_positions(self):
        torch.manual_seed(15)
        raw = torch.zeros(32, 1, 64, 1000, dtype=torch.uint8)
        layers = [self.layer(raw), self.layer(raw)]
        q = (torch.randn(18, 64, 576) * 0.1).bfloat16()
        live = torch.tensor([[True] * 6, [True] * 3 + [False] * 3, [False] * 6])
        meta = self.metadata([262100, 620, 0], 6, [2, 0, -1], live)
        for index, layer in enumerate(layers):
            layer.flashmla_cache.normal_(std=0.2)
            layer.learnable_sink_param.add_(index * 2)
            actual = self.api.attend_window(layer, meta, q)
            for request, used in enumerate((6, 3, 0)):
                for row in range(used):
                    token = request * 6 + row
                    end = meta.seq_lens[request] - 6 + row + 1
                    positions = torch.arange(max(0, end - 512), end)
                    pages = 1 + int(meta.flashmla_request_slots[request]) * 6 + (positions // 128) % 6
                    kv = layer.flashmla_cache[pages, positions % 128, 0].float()
                    scores = q[token].float() @ kv.T * layer.scale
                    probabilities = torch.cat((scores, layer.learnable_sink_param[:, None]), -1).softmax(-1)[:, :-1]
                    expected = (probabilities @ kv[:, :512]).bfloat16()
                    torch.testing.assert_close(actual[:, token], expected, rtol=0, atol=0)
        self.assertEqual(self.public.metadata_op.call_count, 1)
        plan = next(iter(layers[0].flashmla_plans.values()))
        self.assertIs(plan, next(iter(layers[1].flashmla_plans.values())))
        self.assertEqual(plan.cache_lens.tolist(), [596, 617, 0])
        self.assertEqual(plan.used_q.tolist(), [6, 3, 0])
        self.assertEqual(plan.block_table.shape, (3, 6))
        self.assertEqual(plan.block_table[2].count_nonzero(), 0)
        self.forward.additional_kwargs = {}
        meta.decode_seq_lens.add_(1)
        self.api.attend_window(layers[0], meta, q)
        self.assertEqual(self.public.metadata_op.call_count, 2)

    def test_mixed_eager_refresh_keeps_warm_history_and_shares_geometry(self):
        raw = torch.zeros(24, 1, 64, 1000, dtype=torch.uint8)
        payload = torch.arange(24 * 64).remainder(17).float().to(torch.float8_e4m3fn)
        packed = torch.cat(
            (
                payload[:, None].expand(-1, 512).contiguous().view(torch.uint8),
                torch.zeros(24 * 64, 64, dtype=torch.bfloat16).view(torch.uint8),
                torch.ones(24 * 64, 4).view(torch.uint8),
            ),
            -1,
        )
        raw.view(-1, 1000)[:, :656] = packed
        layers = [self.layer(raw), self.layer(raw.clone())]
        meta = SimpleNamespace(
            seq_lens=(700, 600, 0),
            query_start_loc=(0, 6, 7, 7),
            block_table=torch.stack((torch.arange(12), torch.arange(12, 24), torch.zeros(12))).int(),
            flashmla_request_slots_cpu=(2, 0, -1),
            flashmla_seed_reqs=(False, True, False),
            flashmla_seq_lens=torch.tensor([700, 600, 0]),
            slot_mapping=torch.tensor([1, 1, 1, -1, -1, -1, 1]),
        )
        for layer in layers:
            layer.flashmla_cache.fill_(42)
            layer.flashmla_cache[0].zero_()
            self.api.seed_cache(layer, layer.kv_cache.view(-1, 1000), meta, 64)
            positions = self.compact.call_args.args[3]
            self.assertEqual((positions >= 0).sum(1).tolist(), [6, 512, 0])
            self.assertEqual(positions[0, :6].tolist(), list(range(691, 697)))
            expected, _ = self.compact.side_effect(layer.kv_cache.view(-1, 1000), meta.block_table, 64, positions)
            for row, owner in enumerate((2, 0)):
                valid = positions[row] >= 0
                slots = (1 + owner * 6) * 128 + positions[row, valid] % 768
                torch.testing.assert_close(
                    layer.flashmla_cache.view(-1, 576)[slots], expected[row, valid], rtol=0, atol=0
                )
            self.assertEqual(layer.flashmla_cache.view(-1, 576)[(1 + 2 * 6) * 128 + 690 % 768, 0], 42)
            self.assertEqual(layer.flashmla_cache[0].count_nonzero(), 0)
        self.assertEqual(len(self.forward.additional_kwargs["hy4_flashmla_seed"]), 1)

    def test_batch_reorder_uses_request_slots_and_stable_capture_storage(self):
        layer = self.layer(torch.zeros(1, 1, 64, 1000, dtype=torch.uint8))
        buffer = torch.full((3,), -1, dtype=torch.int32)
        seed_flags = torch.zeros(3, dtype=torch.bool)
        meta = self.metadata([900, 900, 0], 1, [0, 0, 0], torch.tensor([[True], [True], [False]]))
        original_ptr = buffer.data_ptr()
        # Rows 0 and 1 exchange requests; padding and completely idle ranks
        # must never inherit a valid request slot from the previous step.
        for mapping in ([2, 0], [0, 2], [1], []):
            with self.subTest(mapping=mapping):
                batch = SimpleNamespace(
                    num_reqs=len(mapping),
                    idx_mapping=torch.tensor(mapping, dtype=torch.int32),
                    idx_mapping_np=mapping,
                    req_ids=[str(slot) for slot in mapping],
                )
                expected_flags = [slot != 2 for slot in mapping] + [False] * (3 - len(mapping))
                seed_flags.copy_(torch.tensor(expected_flags))
                self.api.prepare_request_slots(
                    {"a": meta, "b": meta}, batch, buffer, seeded_requests=("2",), seed_flags=seed_flags
                )
                self.assertEqual(meta.flashmla_seed_flags.tolist(), expected_flags)
                self.assertEqual(meta.flashmla_request_slots.data_ptr(), original_ptr)
                self.assertEqual(meta.flashmla_request_slots_cpu, tuple(mapping) + (-1,) * (3 - len(mapping)))
                self.forward.additional_kwargs = {}
                plan = self.api.window_plan(layer, meta, 3, torch.device("cpu"))
                slots = plan.write_slots.tolist()
                for row, request in enumerate(mapping):
                    self.assertEqual(slots[row], (1 + request * 6) * 128 + 899 % 768)
                self.assertEqual(slots[len(mapping) :], [-1] * (3 - len(mapping)))
                self.assertEqual(plan.used_q.tolist()[len(mapping) :], [0] * (3 - len(mapping)))

    def test_current_writes_preserve_every_visible_row_across_two_ring_wraps(self):
        for page in (64, 128):
            with self.subTest(page=page):
                layer = self.layer(torch.zeros(40, 1, page, 1000, dtype=torch.uint8))
                ring_page = 128
                ring_tokens = layer.flashmla_ring_pages * ring_page
                total = 3 * ring_tokens + 6
                position = torch.arange(total)
                payload = ((position % 31) - 15).reshape(-1, 1, 1).expand(-1, 1, 512).to(torch.float8_e4m3fn)
                scales = torch.ones(total, 1, 4)
                rope = (position % 37).reshape(-1, 1).expand(-1, 64).bfloat16()
                expected = torch.cat((payload.float().flatten(1).bfloat16(), rope), -1)
                packed = torch.cat(
                    (payload.view(torch.uint8).flatten(1), rope.view(torch.uint8), scales.view(torch.uint8).flatten(1)),
                    -1,
                )
                layer.kv_cache.view(-1, 1000)[:total, :656] = packed
                admission = SimpleNamespace(
                    seq_lens=(ring_tokens,),
                    query_start_loc=(0, 1),
                    block_table=torch.arange(40, dtype=torch.int32)[None],
                    flashmla_request_slots_cpu=(1,),
                    flashmla_seq_lens=torch.tensor([ring_tokens], dtype=torch.int32),
                    slot_mapping=torch.ones(1, dtype=torch.int64),
                )
                self.api.seed_cache(layer, layer.kv_cache.view(-1, 1000), admission, page)
                meta = self.metadata([ring_tokens + 6], 6, [1])
                meta.block_table = admission.block_table
                for start in range(ring_tokens, 3 * ring_tokens, 6):
                    self.forward.additional_kwargs = {}
                    meta.decode_seq_lens.fill_(start + 6)
                    plan = self.api.window_plan(layer, meta, 6, payload.device)
                    self.api.write_cache(layer, meta, plan)
                    # The union of all Q6 windows must survive current-token
                    # writes, including the partial leading/trailing pages.
                    positions = torch.arange(start - 511, start + 6)
                    slots = (1 + layer.flashmla_ring_pages) * ring_page + positions % ring_tokens
                    torch.testing.assert_close(
                        layer.flashmla_cache.view(-1, 576)[slots], expected[positions], rtol=0, atol=0
                    )
                self.assertEqual(layer.flashmla_cache[0].count_nonzero(), 0)

    def test_cold_flags_follow_admission_and_preemption_without_forcing_eager(self):
        meta = self.metadata([900], 6, [2])

        class ModelBase:
            def prepare_attn(self, *args, **kwargs):
                return {"layer": meta}

        mode = SimpleNamespace(FULL=1, NONE=0)
        model_cls = _class_methods(
            "vllm_ascend/models/hy_v4_flash/engram.py",
            "FlashModelState",
            ModelBase,
            {"prepare_attn"},
            {
                "torch": torch,
                "CUDAGraphMode": mode,
                "flash_metadata_batch": nullcontext,
                "__name__": "vllm_ascend.models.hy_v4_flash.flashmla",
                "__package__": "vllm_ascend.models.hy_v4_flash",
            },
        )
        model = model_cls()
        model._decode_optimizations = True
        model._flashmla_request_slots = torch.full((3,), -1, dtype=torch.int32)
        model._pool_refresh = torch.zeros(3, dtype=torch.int32)
        model._pool_requests = set()
        batch = SimpleNamespace(
            num_reqs=1,
            idx_mapping=torch.tensor([2], dtype=torch.int32),
            idx_mapping_np=[2],
            req_ids=["request"],
            has_prefill=False,
            is_dummy=False,
            seq_lens=torch.tensor([890], dtype=torch.int32),
        )
        address = model._pool_refresh.data_ptr()
        for cold in (True, False):
            model.prepare_attn(batch, mode.FULL)
            self.assertEqual(meta.flashmla_seed_flags.tolist(), [cold])
            self.assertEqual(meta.flashmla_seed_flags.data_ptr(), address)
            self.assertEqual(meta.seq_lens, (900,))  # Graph path never synchronizes GPU lengths to CPU.
        gap = SimpleNamespace(**vars(batch))
        gap.num_reqs, gap.req_ids, gap.idx_mapping_np = 0, [], []
        gap.idx_mapping = torch.empty(0, dtype=torch.int32)
        model.prepare_attn(gap, mode.FULL)
        model.prepare_attn(batch, mode.FULL)
        self.assertEqual(meta.flashmla_seed_flags.tolist(), [True])
        # Naturally eager mixed/Prefill batches still receive exact CPU lengths.
        meta.prefill_reqs = (True,)
        model.prepare_attn(batch, mode.NONE)
        self.assertEqual(meta.seq_lens, (890,))
        self.assertEqual(meta.flashmla_seed_reqs, (True,))
        self.assertEqual(model._pool_refresh.tolist(), [0, 0, 0])

    def test_model_adapter_validates_sink_and_reuses_public_default_contract(self):
        layer = self.layer(torch.zeros(12, 1, 64, 1000, dtype=torch.uint8))
        q = torch.zeros(1, 64, 576, dtype=torch.bfloat16)
        args = dict(
            block_table=torch.ones(1, 1, dtype=torch.int32),
            cache_seqlens=torch.ones(1, dtype=torch.int32),
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
            seqused_q=torch.ones(1, dtype=torch.int32),
            metadata=torch.zeros(4, dtype=torch.int32),
            attn_mask=self.mask,
        )
        for sink in (torch.zeros(32), torch.zeros(64, dtype=torch.bfloat16)):
            with self.subTest(shape=tuple(sink.shape), dtype=sink.dtype), self.assertRaisesRegex(ValueError, "sinks"):
                layer.learnable_sink_param = sink
                layer.flashmla_adapter.attention(q, layer.flashmla_cache, **args)
        self.public.attention_op.assert_not_called()

    def test_decode_dispatch_skips_compact_gathers_and_zeros_padding(self):
        layer = self.layer(torch.zeros(24, 1, 64, 1000, dtype=torch.uint8))
        layer.flashmla_cache.normal_(std=0.1)
        layer.use_pd_decode = True
        layer.share_swa_c8_reads = True
        layer.indexer = None
        layer.topk_snapshot = None
        layer.max_model_len = 262144
        query = torch.zeros(12, 64, 576, dtype=torch.bfloat16)
        live = torch.tensor([[True] * 6, [False] * 6])
        meta = self.metadata([615, 0], 6, [0, -1], live)

        def project(heads, weight, *, perm_x1, perm_y):
            self.assertEqual(heads.shape, (64, 12, 512))
            self.assertTrue(heads.is_contiguous())
            self.assertEqual(perm_x1, (0, 1, 2))
            self.assertEqual(perm_y, (1, 0, 2))
            return torch.bmm(heads, weight).transpose(0, 1).contiguous()

        scope = {
            "torch": torch,
            "torch_npu": SimpleNamespace(npu_transpose_batchmatmul=project),
            "get_forward_context": lambda: self.forward,
            "BATCH_VERIFY_MAX_QUERIES": 8,
            "__package__": "vllm_ascend.models.hy_v4_flash",
            "logger": Mock(),
        }
        forward = _top_level_function(
            "vllm_ascend/models/hy_v4_flash/attention_backend.py", "_forward_decode_graph", scope
        )
        weights = torch.ones(64, 512, 1, dtype=torch.bfloat16)
        output = torch.full((12, 64), float("nan"), dtype=torch.bfloat16)
        result = forward(layer, meta, layer.kv_cache, 64, None, None, None, query, weights, output)
        self.assertTrue(torch.isnan(output).all())
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(result[6:].count_nonzero(), 0)
        self.assertEqual(self.public.attention_op.call_count, 1)
        self.assertNotIn("hy4_decode_geometry", self.forward.additional_kwargs)

        padded = torch.full((16, 64), float("nan"), dtype=output.dtype)
        self.assertIs(forward(layer, meta, layer.kv_cache, 64, None, None, None, query, weights, padded), padded)
        self.assertTrue(torch.equal(padded[:12], result))
        self.assertEqual(padded[12:].count_nonzero(), 0)

    def test_split_query_projects_only_non_rotary_channels(self):
        mixin = _class_methods(
            "vllm_ascend/models/hy_v4_flash/attention_utils.py",
            "HY4MLACacheMixin",
            object,
            {"_absorb_query"},
            {"torch": torch, "head_bmm": self.numeric.head_bmm},
        )
        layer = mixin()
        layer._decode_key_projection = torch.randn(2, 192, 512)
        layer._decode_value_projection = torch.randn(2, 512, 4)
        plain, rotary = torch.randn(3, 2, 192), torch.randn(3, 2, 64)
        query, weight = layer._absorb_query(plain, rotary)
        expected = torch.bmm(plain.transpose(0, 1).contiguous(), layer._decode_key_projection).transpose(0, 1)
        self.assertTrue(torch.equal(query, torch.cat((expected, rotary), dim=-1)))
        self.assertIs(weight, layer._decode_value_projection)

    def test_quant_swa_does_not_absorb_query_twice(self):
        decode = Mock(return_value=torch.randn(6, 8))
        backend = _class_methods(
            "vllm_ascend/models/hy_v4_flash/attention_backend.py",
            "FlashAttentionImpl",
            object,
            {"forward_paged"},
            {"_forward_decode_graph": decode},
        )
        layer = SimpleNamespace(
            kv_cache=torch.empty(1, 1, 64, 656),
            cache_width=656,
            topk_snapshot=None,
            latent_dim=512,
            _decode_value_projection=torch.randn(2, 512, 4),
            _write_cache_rows=Mock(),
        )
        meta = self.metadata([610], 6, [0])
        query = torch.randn(6, 2, 576)
        kv = torch.randn(6, 576)
        original_q, original_kv = query.clone(), kv.clone()
        path = "vllm_ascend/models/hy_v4_flash/quant_mla_prolog.py"
        hidden = torch.randn(6, 64)
        activation, scales = torch.randn_like(hidden), torch.ones(6, 2, dtype=torch.uint8)
        quant = Mock(return_value=(activation, scales))
        project = _top_level_function(
            path, "project", {"torch": torch, "torch_npu": SimpleNamespace(npu_dynamic_mx_quant=quant)}
        )
        layer._mrope_channel_bits = (2, 4)
        layer._decode_key_projection = torch.empty(2, 192, 512)
        layer._hy4_quant_prolog = dict(
            op=Mock(return_value=(query, None, None, None)),
            weights=(),
            scales=(),
            gamma=None,
            gamma_k=None,
            cache=kv,
            slots=torch.arange(6),
            eps=1e-6,
        )
        layer.rope_dim, layer.kv_width = 64, 576
        cache = torch.randn(32, 64)
        layer.rotary_emb = SimpleNamespace(_match_cos_sin_cache_dtype=lambda _: cache)
        positions = torch.arange(6).expand(3, -1)
        factors = torch.arange(1, 7).view(1, 6, 1, 1).expand(1, 6, 1, 64).contiguous().float()
        gather = Mock(return_value=(factors, -factors))
        _module(self.patch, "vllm_ascend.ops.triton.hy_v4_flash.mrope_factors", gather_mrope_factors=gather)

        def apply(value, cos, sin, *, start, end):
            self.assertEqual(cos.shape, (6, 1, 1, 64))
            self.assertTrue(torch.equal(sin, -cos))
            value[..., start:end].add_(cos.view_as(value[..., start:end]) if value.ndim == 2 else cos[:, 0])

        adaptor = SimpleNamespace(apply_partial_rotary_inplace=apply)
        _module(self.patch, "vllm_ascend.device.device_op", DeviceOperator=adaptor)
        q, rotated_kv, gate_x, gate_scale = project(layer, hidden, positions)
        quant.assert_called_once_with(hidden, dst_type=torch.float8_e4m3fn, scale_alg=0)
        self.assertIs(gate_x, activation)
        self.assertIs(gate_scale, scales)
        self.assertIs(q, query)
        self.assertEqual(rotated_kv.data_ptr(), kv.data_ptr())
        gather.assert_called_once_with(cache, positions, (2, 4))
        expected = original_q.clone()
        expected[..., 512:] += factors[0]
        original_kv[..., 512:] += factors[0, :, 0]
        self.assertTrue(torch.equal(kv, original_kv))
        out = backend.forward_paged(
            layer,
            meta,
            None,
            None,
            q,
            None,
            kv[..., :512],
            kv[..., 512:],
            positions,
            torch.empty(6, 8),
        )
        self.assertIs(out, decode.return_value)
        used = decode.call_args.args[7]
        self.assertEqual(used.data_ptr(), query.data_ptr())
        self.assertTrue(torch.equal(used, expected))
        self.assertIs(decode.call_args.args[8], layer._decode_value_projection)
