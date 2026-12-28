# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU cache/metadata contracts; native attention is validated on A5 separately."""

import ast
import runpy
import sys
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch.nn.functional import pad
from torch.utils._python_dispatch import TorchDispatchMode

from tests.ut.attention.test_flashmla_dcp import runtime

ROOT = Path(__file__).resolve().parents[3]


class _NoScalarReads(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        # Includes Python if, min/max and integer indexing with a device scalar.
        if func is torch.ops.aten._local_scalar_dense.default:
            raise AssertionError("unexpected scalar read")
        return func(*args, **(kwargs or {}))


@contextmanager
def _no_host_reads():
    with pytest.MonkeyPatch.context() as patch, _NoScalarReads():
        for name in ("cpu", "numpy", "tolist"):
            patch.setattr(torch.Tensor, name, Mock(side_effect=AssertionError(f"unexpected {name}")))
        yield


def _module(monkeypatch, name, **attrs):
    module = ModuleType(name)
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _top_level_function(path, name, scope):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), path, "exec"), scope)
    return scope[name]


def _class_methods(path, name, base, methods, scope):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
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
            device_seq_lens=torch.tensor(lengths, dtype=torch.int32),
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
        self.api.write_cache(layer, meta, payload[:6], rope[:6], scales[:6])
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
            flashmla_request_slots=torch.tensor((2,), dtype=torch.int32),
            flashmla_request_slots_cpu=(2,),
            device_seq_lens=torch.tensor([650], dtype=torch.int32),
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
        admission.device_seq_lens.fill_(20)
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
                    torch.testing.assert_close(actual[token], expected, rtol=0, atol=0)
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
            flashmla_request_slots=torch.tensor((2, 0, -1), dtype=torch.int32),
            flashmla_request_slots_cpu=(2, 0, -1),
            seed_history_reqs=(False, True, False),
            device_seq_lens=torch.tensor([700, 600, 0]),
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
                self.api.prepare_request_slots({"a": meta, "b": meta}, batch, buffer, seed_flags=seed_flags)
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
                    flashmla_request_slots=torch.tensor((1,), dtype=torch.int32),
                    flashmla_request_slots_cpu=(1,),
                    device_seq_lens=torch.tensor([ring_tokens], dtype=torch.int32),
                    slot_mapping=torch.ones(1, dtype=torch.int64),
                )
                self.api.seed_cache(layer, layer.kv_cache.view(-1, 1000), admission, page)
                meta = self.metadata([ring_tokens + 6], 6, [1])
                for start in range(ring_tokens, 3 * ring_tokens, 6):
                    self.forward.additional_kwargs = {}
                    meta.decode_seq_lens.fill_(start + 6)
                    self.api.write_cache(
                        layer, meta, payload[start : start + 6], rope[start : start + 6], scales[start : start + 6]
                    )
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

            def remove_request(self, req_id):
                pass

        mode = SimpleNamespace(FULL=1, NONE=0)
        model_cls = _class_methods(
            "vllm_ascend/models/hy_v4_flash/engram.py",
            "FlashModelState",
            ModelBase,
            {"prepare_attn", "remove_request", "can_skip_spec_cpu_length_sync"},
            {
                "torch": torch,
                "CUDAGraphMode": mode,
                "flash_metadata_batch": nullcontext,
                "prepare_eager_lengths": _top_level_function(
                    "vllm_ascend/models/hy_v4_flash/attention_backend.py", "prepare_eager_lengths", {"torch": torch}
                ),
                "__name__": "vllm_ascend.models.hy_v4_flash.flashmla",
                "__package__": "vllm_ascend.models.hy_v4_flash",
            },
        )
        model = model_cls()
        model._decode_optimizations = True
        model._flash_model = SimpleNamespace(uses_dfly=True)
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
        # A prompt chunk ends at the completed prefix plus the query width.
        meta.prefill_reqs = (True,)
        batch.num_computed_prefill_tokens_np = [884]
        with _no_host_reads():
            model.prepare_attn(batch, mode.NONE)
        self.assertEqual(meta.seq_lens, (890,))
        self.assertEqual(meta.seed_history_reqs, (True,))
        self.assertEqual(model._pool_refresh.tolist(), [0, 0, 0])
        meta.prefill_reqs = (False,)
        for req, slot, cold in (("request", 2, False), ("other", 2, True), ("other", 2, False), ("other", 0, True)):
            batch.req_ids, batch.idx_mapping_np = [req], [slot]
            batch.idx_mapping.fill_(slot)
            model.prepare_attn(batch, mode.NONE)
            self.assertEqual(meta.seed_history_reqs, (cold,))
        model.remove_request("other")
        model.prepare_attn(batch, mode.NONE)
        self.assertEqual(meta.seed_history_reqs, (True,))
        model.prepare_attn(batch, mode.FULL)
        self.assertEqual(meta.flashmla_seed_flags.tolist(), [True])
        model.prepare_attn(batch, mode.NONE)
        self.assertEqual(meta.seed_history_reqs, (True,))

    def test_mixed_eager_lengths_without_flashmla_slots(self):
        meta = SimpleNamespace(
            device_seq_lens=torch.tensor([107, 21], dtype=torch.int32),
            seq_lens=(112, 28),
            prefill_reqs=(False, True),
            query_start_loc=(0, 6, 10),
            flashmla_request_slots=None,
        )

        class ModelBase:
            def prepare_attn(self, *args, **kwargs):
                return {"swa": meta, "index": meta}

        mode = SimpleNamespace(FULL=1, NONE=0)
        model_cls = _class_methods(
            "vllm_ascend/models/hy_v4_flash/engram.py",
            "FlashModelState",
            ModelBase,
            {"prepare_attn", "can_skip_spec_cpu_length_sync"},
            {
                "torch": torch,
                "CUDAGraphMode": mode,
                "flash_metadata_batch": nullcontext,
                "prepare_eager_lengths": _top_level_function(
                    "vllm_ascend/models/hy_v4_flash/attention_backend.py", "prepare_eager_lengths", {"torch": torch}
                ),
            },
        )
        model = model_cls()
        model._decode_optimizations = True
        model._flash_model = SimpleNamespace(uses_dfly=True)
        model._flashmla_request_slots = None
        batch = SimpleNamespace(
            num_reqs=2,
            req_ids=["decode", "prompt"],
            is_dummy=False,
            has_prefill=True,
            num_computed_prefill_tokens_np=[100, 17],
        )
        with _no_host_reads():
            assert model.can_skip_spec_cpu_length_sync()
            model.prepare_attn(batch, mode.NONE)
        assert meta.seq_lens == (112, 21)
        assert meta.eager_prompt_tokens_cpu == (100, 17)
        assert meta.flashmla_request_slots is None
        assert not hasattr(model, "_eager_request_slots")
        # A derived IndexPool still needs request ownership without SWA rings.
        model._pool_refresh = torch.zeros(2, dtype=torch.int32)
        batch.idx_mapping_np = [1, 0]
        for expected in [(True, True), (False, True)]:
            with _no_host_reads():
                model.prepare_attn(batch, mode.NONE)
            assert meta.seed_history_reqs == expected

    def test_uniform_eager_geometry_masks_rejected_slots_and_batches_layer_reads(self):
        read = Mock(return_value=(torch.empty(4, 3, 8), torch.empty(4, 3, dtype=torch.bool)))
        update = Mock()
        scope = {
            "torch": torch,
            "BATCH_VERIFY_MAX_QUERIES": 6,
            "_EagerDecodePlan": lambda *args: args,
            "_can_gather_decode_rows": lambda *_: True,
            "gather_compact_c8_packed_rows": read,
            "_update_decode_pool_batched": update,
        }
        _top_level_function("vllm_ascend/ops/triton/hy_v4_flash/attention_ops.py", "window_candidates", scope)
        prepare = _top_level_function("vllm_ascend/models/hy_v4_flash/attention_backend.py", "_eager_geometry", scope)
        meta = SimpleNamespace(
            seq_lens=(14, 12),
            query_start_loc=(0, 2, 4),
            device_seq_lens=torch.tensor([10, 8]),
            slot_mapping=torch.tensor([8, 9, 6, -1]),
            block_table=torch.tensor([[0], [1]]),
            eager_geometry=None,
            eager_window=None,
        )
        layer = SimpleNamespace(indexer=None, window=3, max_model_len=32)
        cache = torch.empty(2, 16, 8)
        with _no_host_reads():
            visible, ends, window, rows = prepare(layer, meta, cache, 16, 1, torch.bfloat16)
            again = prepare(layer, meta, cache, 16, 1, torch.bfloat16)
            layer.indexer = object()
            layer.decode_index_pages = None
            prepare(layer, meta, cache, 16, 1, torch.bfloat16)
            meta.query_start_loc = (0, 1, 4)
            assert prepare(layer, meta, cache, 16, 1, torch.bfloat16) is None
        assert torch.equal(visible, torch.tensor([[8, 9], [6, -1]]))
        assert torch.equal(ends, torch.tensor([10, 7]))
        assert torch.equal(update.call_args.kwargs["history_len"], torch.tensor([8, 6]))
        assert update.call_count == 1
        assert again[2] is window
        assert rows is read.return_value
        assert read.call_count == 2
        assert read.call_args.kwargs["queries_per_request"] == 2
        assert torch.equal(read.call_args.args[3], window.flatten(0, 1))

    def test_eager_decode_uses_device_ends_after_rejection_and_redistribution(self):
        ops = "vllm_ascend/ops/triton/hy_v4_flash/attention_ops.py"
        backend = "vllm_ascend/models/hy_v4_flash/attention_backend.py"
        scope = {
            "torch": torch,
            "PackedC8KV": type("PackedC8KV", (), {}),
            "_can_gather_decode_rows": lambda *_: False,
            "_head_bmm": lambda x, _: x,
        }
        for name in ("mla_context", "window_candidates"):
            _top_level_function(ops, name, scope)
        prepare_lengths = _top_level_function(backend, "prepare_eager_lengths", scope)
        attend = _top_level_function(backend, "_attend_decode_request", scope)
        torch.manual_seed(51)
        cache = torch.randn(3, 32, 576).bfloat16()
        query = torch.randn(16, 2, 576).bfloat16()
        layer = SimpleNamespace(
            max_model_len=64,
            window=4,
            indexer=None,
            scale=0.125,
            learnable_sink_param=torch.zeros(2),
            _gather_attention_rows=lambda kv, table, page, ids, **kw: kv.index_select(0, table.long())[
                0, ids.clamp_min(0)
            ],
        )
        # An interleaved prompt, then a partial budget for which the CPU
        # predicts Q4/Q3/Q3 while the accelerator actually admits Q1/Q3/Q6.
        for cpu, actual, prefill, adaptive in (
            ((0, 6, 9, 10), (0, 6, 9, 10), (False, True, False), False),
            ((0, 4, 7, 10), (0, 1, 4, 10), (False, False, False), True),
            ((0, 7, 9, 10), (0, 7, 9, 10), (False, False, False), False),
        ):
            with self.subTest(cpu=cpu):
                meta = self.metadata([28, 23, 21], 6, [2, 0, 1])
                meta.query_start_loc, meta.prefill_reqs, meta.decode_seq_lens = cpu, prefill, None
                meta.block_table = torch.tensor([[2], [0], [1]], dtype=torch.int32)
                batch = SimpleNamespace(
                    num_reqs=3,
                    num_tokens=10,
                    idx_mapping_np=[2, 0, 1],
                    idx_mapping=torch.tensor([2, 0, 1]),
                    req_ids=["a", "b", "c"],
                    seq_lens=torch.tensor([23, 18, 16, 0], dtype=torch.int32),
                    num_computed_prefill_tokens_np=[0, 15, 0],
                    query_start_loc=torch.tensor(actual),
                    num_scheduled_tokens=np.array([6, 6, 6]),
                    num_draft_tokens_per_req=np.array([5, 5, 5]) if adaptive else None,
                    num_draft_tokens=7,
                )
                layer.topk_snapshot = torch.full((16, 8), -1, dtype=torch.int32)
                out = torch.full((16, 1024), -2.0, dtype=query.dtype)
                # FlashMetadataBuilder already supplies both NPU views.
                meta.device_seq_lens = batch.seq_lens
                meta.query_start_loc_device = batch.query_start_loc
                with _no_host_reads():
                    prepare_lengths({"a": meta, "b": meta}, batch, set())
                    for i, bound in enumerate(meta.seq_lens):
                        if not prefill[i]:
                            attend(layer, meta, i, bound, cache, 64, query, None, out, None, None, 1)
                self.assertIsNone(meta.decode_seq_lens)
                self.assertIs(meta.device_seq_lens, batch.seq_lens)
                expected = torch.full_like(out, -2.0)
                snapshot = torch.full_like(layer.topk_snapshot, -1)
                for i, (lo, hi) in enumerate(zip(actual, actual[1:])):
                    if prefill[i]:
                        self.assertEqual(meta.seq_lens[i], 18)
                        continue
                    end = batch.seq_lens[i].item()
                    ids = torch.arange(end - hi + lo, end)[:, None] + torch.arange(-3, 1)
                    snapshot[lo:hi, :4] = ids
                    context = scope["mla_context"](
                        query[lo:hi], ids, cache[meta.block_table[i, 0], ids], layer.learnable_sink_param, layer.scale
                    )
                    expected[lo:hi] = context.flatten(1)
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
                torch.testing.assert_close(layer.topk_snapshot, snapshot)

    def test_q1_compact_result_follows_device_length_at_2048(self):
        backend = "vllm_ascend/models/hy_v4_flash/attention_backend.py"
        q = torch.zeros(1, 32, 576, dtype=torch.bfloat16)
        out = torch.empty(1, 32, 512, dtype=q.dtype)
        compact = Mock(return_value=torch.full_like(out, 2))
        dense = Mock(return_value=torch.full_like(out, 1))
        scope = {
            "torch": torch,
            "_can_gather_decode_rows": lambda *_: False,
            "_compact_c8_context": compact,
            "mla_context": dense,
            "_head_bmm": lambda x, _: x,
        }
        for name in ("_attend_decode_request", "_can_use_single_query_compact_c8", "_dense_decode_candidates"):
            _top_level_function(backend, name, scope)
        layer = SimpleNamespace(
            use_pd_decode=True,
            native_decode_attention=True,
            use_fp8_cache=True,
            max_model_len=4096,
            indexer=SimpleNamespace(ratio=4, budget=511),
            incremental_index_pool=False,
            decode_index_scales=None,
            learnable_sink_param=torch.zeros(32),
            scale=1,
            _gather_attention_rows=Mock(),
            topk_snapshot=torch.empty(1, 2048, dtype=torch.long),
        )
        meta = self.metadata([2048], 1, [0])
        meta.precise_decode_reqs = (True,)
        for bound, end, prefix in ((2047, 2047, 100), (2048, 2043, 100), (2048, 2048, 100), (2048, 2048, 2047)):
            with self.subTest(bound=bound, end=end, prefix=prefix):
                meta.eager_prompt_tokens_cpu = (prefix,)
                meta.device_seq_lens.fill_(end)
                layer.topk_snapshot.fill_(-1)
                with _no_host_reads():
                    scope["_attend_decode_request"](layer, meta, 0, bound, None, 64, q, None, out, None, None, 1)
                self.assertTrue(torch.all(out == (2 if end >= 2048 else 1)))
                self.assertEqual(layer.topk_snapshot.max().item(), end - 1)
        self.assertEqual(dense.call_count, 3)
        self.assertEqual(compact.call_count, 3)

    def test_device_lengths_bound_both_indexpool_reads_and_writes(self):
        backend = "vllm_ascend/models/hy_v4_flash/attention_backend.py"
        scope = {"torch": torch, "INDEX_DIM": 128}
        for name in ("_update_decode_pool", "_write_decode_pool", "_read_decode_pool"):
            _top_level_function(backend, name, scope)
        cache = torch.empty(1)
        table = torch.tensor([0])
        copy = Mock()
        layer = SimpleNamespace(
            decode_index_pages=None,
            decode_index_scales=None,
            incremental_index_pool=True,
            indexer=SimpleNamespace(ratio=4, encode_keys=Mock(return_value=torch.ones(2, 128))),
            _read_index_rows=Mock(return_value=(torch.empty(8, 128), torch.arange(8))),
            ops=SimpleNamespace(copy_pool_keys=copy),
        )
        # The scheduled upper bound would allow four groups. Only two are valid.
        end = torch.tensor([11])
        with _no_host_reads():
            scope["_update_decode_pool"](layer, cache, table, 64, end, 6, 1, history_len=end - 6)
            pool = scope["_read_decode_pool"](layer, cache, table, 64, 16, 1, full_graph=False, device_end=end)
        self.assertEqual(pool.shape, (4, 128))
        write, read = copy.call_args_list
        self.assertEqual(write.args[3].item(), 1)
        self.assertTrue(write.kwargs["write"])
        self.assertFalse(read.kwargs["write"])
        self.assertEqual([c.kwargs["end_group"].item() for c in (write, read)], [2, 2])
        self.assertEqual(layer._read_index_rows.call_args.args[3].tolist(), [4, 5, 6, 7, 0, 0, 0, 0])

    def test_cold_eager_c8_uses_only_completed_history_and_live_queries(self):
        backend = "vllm_ascend/models/hy_v4_flash/attention_backend.py"
        seed, copy, select = Mock(), Mock(), Mock()
        _module(self.patch, "vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache", seed_history=seed)
        _module(self.patch, "vllm_ascend.ops.triton.hy_v4_flash.select_indexpool", select_pages=select)
        scope = {
            "torch": torch,
            "logger": Mock(),
            "PAGED_C8_MAX_QUERIES": 7,
            "_can_gather_decode_rows": lambda *_: False,
            "mla_context": lambda q, *_: q,
            "_head_bmm": lambda x, _: x,
        }
        for name in ("_attend_decode_request", "_update_decode_pool", "_write_decode_pool"):
            _top_level_function(backend, name, scope)
        pages, scales = torch.empty(1, 16, 1, 128), torch.ones(1, 16, 1)
        layer = SimpleNamespace(
            indexer=SimpleNamespace(ratio=4, budget=1, encode_keys=Mock(return_value=torch.ones(2, 128))),
            incremental_index_pool=True,
            decode_index_pages=pages,
            decode_index_scales=scales,
            max_model_len=64,
            topk_snapshot=torch.full((6, 8), -1),
            ops=SimpleNamespace(copy_pool_keys=copy),
            _read_index_rows=Mock(return_value=(torch.empty(8, 128), torch.arange(8))),
            _gather_attention_rows=Mock(),
            learnable_sink_param=None,
            scale=1,
        )
        meta = self.metadata([17], 6, [0])
        meta.eager_prompt_tokens_cpu = (6,)
        meta.device_seq_lens = torch.tensor([12])
        meta.slot_mapping[-1] = -1
        q = torch.randn(6, 8)
        select.return_value = torch.arange(48).view(1, 6, 8)
        for cold in (True, False):
            meta.seed_history_reqs = (cold,)
            with _no_host_reads():
                scope["_attend_decode_request"](layer, meta, 0, 17, torch.empty(1), 64, q, None, q.clone(), q, q, 1)
        seed.assert_called_once()
        self.assertEqual(seed.call_args.args[3].tolist(), [6])
        self.assertIs(seed.call_args.kwargs["scales"], scales)
        self.assertEqual(copy.call_args.args[3].tolist(), [1])
        self.assertEqual(copy.call_args.kwargs["end_group"].tolist(), [2])
        self.assertIs(copy.call_args.kwargs["c8_pages"][1], scales)
        self.assertEqual(select.call_args.args[4].tolist(), [[6, 7, 8, 9, 10, -1]])
        self.assertIs(select.call_args.kwargs["scales"], scales)
        torch.testing.assert_close(layer.topk_snapshot, select.return_value[0])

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
        scope = {
            "torch": torch,
            "get_forward_context": lambda: self.forward,
            "_head_bmm": self.numeric.head_bmm,
            "BATCH_VERIFY_MAX_QUERIES": 6,
            "__package__": "vllm_ascend.models.hy_v4_flash",
            "logger": Mock(),
        }
        forward = _top_level_function(
            "vllm_ascend/models/hy_v4_flash/attention_backend.py", "_forward_decode_graph", scope
        )
        weights = torch.ones(64, 512, 1, dtype=torch.bfloat16)
        output = torch.full((12, 64), float("nan"), dtype=torch.bfloat16)
        forward(layer, meta, layer.kv_cache, 64, None, None, None, query, weights, output)
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(output[6:].count_nonzero(), 0)
        self.assertEqual(self.public.attention_op.call_count, 1)
        self.assertNotIn("hy4_decode_geometry", self.forward.additional_kwargs)
