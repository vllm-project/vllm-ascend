# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU regressions for the chunked prefill loop and FP32 merge state."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.attention import mla_v1
from vllm_ascend.attention import utils as attention_utils
from vllm_ascend.attention.mla_v1 import AscendMLAImpl

GROUP_COUNTS = (1, 2, 15, 16, 17, 30, 31, 32, 33, 46, 64, 65)
TOLERANCES = {torch.float32: (2e-5, 1e-4), torch.float16: (2e-3, 2e-3), torch.bfloat16: (2e-2, 2e-2)}


def _reference(outputs, lses):
    # Independent FP64 reference over all original pairs, never staged.
    values = torch.stack(outputs).double()
    scores = torch.stack(lses).double()
    # CANN masks +/-inf LSEs, propagates NaN LSEs, and multiplies outputs
    # by zero weights without masking NaN/Inf outputs.
    weights = torch.softmax(scores.masked_fill(torch.isinf(scores), -torch.inf), dim=0)
    return (values * weights[..., None]).sum(dim=0)


def _cpu_update(lses, outputs, update_type):
    # Model the native infinity masking and FP32 intermediate LSE rounding.
    scores = torch.stack(lses)
    scores = scores.masked_fill(torch.isinf(scores), -torch.inf)
    maximum = scores.amax(dim=0)
    weights = (scores - maximum).exp()
    total = weights.sum(dim=0)
    output = torch.zeros_like(outputs[0])
    for value, weight in zip(outputs, weights):
        output += value * weight[:, None]
    output /= total[:, None]
    lse = (maximum + total.log()) if update_type else None
    return output, lse


def _prepare_update(lses, previous_anchor):
    # CPU mock of the fused device operation, not the numerical oracle.
    candidates = list(lses)
    if previous_anchor is not None:
        candidates[0] = previous_anchor
    scores = torch.stack(candidates)
    anchor = scores.masked_fill(~torch.isfinite(scores), -torch.inf).amax(0)
    relative = [lse - anchor for lse in lses]
    if previous_anchor is not None:
        relative[0] = lses[0] + (previous_anchor - anchor)
    return tuple(relative), anchor


class TestMLAPrefillMerge(unittest.TestCase):
    def _run(
        self,
        outputs,
        lses,
        heads,
        *,
        layout="HT",
        skip_empty=False,
        no_context=False,
        query_ends=None,
        kv_ends=None,
        rope_dim=2,
    ):
        tokens, _, width = outputs[0].shape
        impl = AscendMLAImpl.__new__(AscendMLAImpl)
        impl.num_heads = heads
        impl.v_head_dim = width
        impl.qk_nope_head_dim = 4
        impl.qk_rope_head_dim = rope_dim
        impl.head_padding = int(heads == 3)
        impl.scale = 1.0
        impl.fa_quant_layer = False
        impl.use_quant_flashmla = False
        impl.get_context_block_table = lambda meta: torch.zeros(1, 1, dtype=torch.int32)
        impl.get_context_seq_len_npu = lambda index, meta: torch.tensor([2], dtype=torch.int32)
        impl.kv_b_proj = lambda x: (torch.zeros(x.shape[0], heads * (4 + width)),)
        # Include both zero-sized gathers and chunks emptied by reorganization.
        sizes = [2] * (len(outputs) - 1)
        if skip_empty:
            sizes = [0, 2, *sizes, 0]
        impl._reorg_kvcache = lambda key, value, **kw: (
            (key[:0], value[:0]) if skip_empty and kw["chunk_idx"] == 1 else (key, value)
        )
        chunked = SimpleNamespace(
            seq_tot=sizes,
            starts=[torch.zeros(1, dtype=torch.int32)] * len(sizes),
            chunk_actual_seq_lengths_kv_list=kv_ends if kv_ends is not None else [[2]] * len(sizes),
        )
        metadata = SimpleNamespace(
            prefill=SimpleNamespace(
                chunked_context=None if no_context else chunked,
                actual_seq_lengths_q=query_ends if query_ends is not None else [tokens],
                flash_attn_plans=None,
            )
        )
        cache = (torch.zeros(2, 2, 1, 8), torch.zeros(2, 2, 1, rope_dim))

        def lse_layout(lse):
            return lse.T.contiguous() if layout == "HT" else lse[..., None]

        pairs = iter(zip(outputs[1:], lses[1:]))

        def attention(*args, **kwargs):
            value, lse = next(pairs)
            return value, lse_layout(lse)

        calls = []

        def update(lses, values, mode):
            self.assertLessEqual(len(values), 16)
            self.assertEqual(len(lses), len(values))
            self.assertTrue(all(x.dtype == torch.float32 for x in (*lses, *values)))
            calls.append((len(values), mode))
            return _cpu_update(lses, values, mode)

        prefix_lse = lse_layout(lses[0])
        with (
            patch.object(mla_v1, "torch_npu", SimpleNamespace(npu_fused_infer_attention_score=attention)),
            patch.object(attention_utils, "torch_npu", SimpleNamespace(npu_attention_update=update)),
            patch.object(attention_utils, "prepare_attention_update", _prepare_update),
            patch.object(mla_v1.DeviceOperator, "kv_cache_load"),
        ):
            result, result_lse = impl._compute_prefill_context(
                torch.zeros(tokens, heads, 4),
                torch.zeros(tokens, heads, rope_dim),
                cache,
                rope_dim,
                metadata,
                outputs[0],
                prefix_lse,
            )
        if len(outputs) == 1 or no_context:
            self.assertIs(result, outputs[0])
            self.assertIs(result_lse, prefix_lse)
            self.assertEqual(calls, [])
        else:
            self.assertIsNone(result_lse)
            self.assertEqual(result.shape, outputs[0].shape)
            self.assertEqual(result.dtype, torch.float32)
            self.assertEqual(result.device, outputs[0].device)
            self.assertEqual(sum(mode == 1 for _, mode in calls), (len(outputs) - 1) // 15)
            remaining = (len(outputs) - 1) % 15 + 1
            self.assertEqual(calls[-1], (16, 1) if remaining == 1 else (remaining, 0))
        return result

    def test_empty_history_in_mixed_prefill(self):
        # Each context chunk covers a different subset of requests. FIA may
        # leave a stale finite value or NaN in the LSE for an empty KV range.
        query_ends = [2, 3, 5, 6, 8]
        kv_ends = [[0, 1, 1, 1, 2], [1, 1, 2, 2, 2]]
        for layout in ("HT", "TH1"):
            with self.subTest(layout=layout):
                prefix = torch.ones(8, 3, 8)
                outputs = [prefix, torch.zeros_like(prefix), torch.zeros_like(prefix)]
                lses = [torch.zeros(8, 3), torch.full((8, 3), torch.nan), torch.full((8, 3), 1000.0)]
                for index, rows in enumerate(([2, 6, 7], [0, 1, 3, 4]), start=1):
                    outputs[index][rows] = 3.0
                    lses[index][rows] = 0.0
                result = self._run(outputs, lses, 3, layout=layout, query_ends=query_ends, kv_ends=kv_ends)
                expected = torch.full_like(prefix, 2.0)
                expected[5] = prefix[5]  # No history in either chunk.
                torch.testing.assert_close(result, expected)

    def test_empty_history_without_rope_across_merge_boundary(self):
        # The second request only has history in the first chunk. Stale LSEs
        # must be ignored both before and after the first intermediate merge.
        chunks = mla_v1.ATTENTION_UPDATE_MAX_INPUTS
        heads = 2
        prefix = torch.ones(3, heads, 8)
        outputs = [prefix] + [torch.full_like(prefix, 3.0) for _ in range(chunks)]
        lses = [torch.zeros(3, heads) for _ in outputs]
        for output, lse in zip(outputs[2:], lses[2:]):
            output[1:] = 0
            lse[1:] = torch.nan
        result = self._run(
            outputs,
            lses,
            heads,
            rope_dim=0,
            query_ends=[1, 3],
            kv_ends=[[1, 2]] + [[2, 2]] * (chunks - 1),
        )
        expected = torch.full_like(prefix, 2.0)
        expected[0] = (1.0 + 3.0 * chunks) / (1 + chunks)
        torch.testing.assert_close(result, expected)

    @staticmethod
    def _ragged_prefill_inputs():
        # The first request has no history in chunk 0, the second has none in the last chunk.
        chunks = SimpleNamespace(
            seq_tot=[2, 1, 1],
            max_seq_lens=[2, 0, 1],
            starts=torch.zeros(3, 2, dtype=torch.int32),
            cu_seq_lens=torch.tensor([[0, 0, 2], [0, 0, 0], [0, 1, 1]], dtype=torch.int32),
            chunk_seq_lens_npu=torch.tensor([[0, 2], [0, 1], [1, 0]], dtype=torch.int32),
        )
        mask = torch.empty(2048, 2048, dtype=torch.int8)
        builder_cls = mla_v1.AscendMLAMetadataBuilder
        builder = builder_cls.__new__(builder_cls)
        builder.__dict__.update(
            num_decodes=1,
            num_decode_tokens=1,
            num_prefills=2,
            query_lens=torch.tensor([1, 2, 1]),
            seq_lens=torch.tensor([5, 3, 3]),
            block_table=torch.zeros(3, 1, dtype=torch.int32),
            use_mla_rope=False,
            build_chunked_metadata=lambda *_: chunks,
            attn_mask_builder=SimpleNamespace(get_splitfuse_attn_mask=lambda: mask),
        )
        common = SimpleNamespace(positions=torch.arange(4), query_start_loc=torch.tensor([0, 1, 3, 4, 99]))
        return builder, common, mask

    def test_flash_attn_current_and_ragged_history(self):
        for fp8_cache in (False, True):
            with self.subTest(fp8_cache=fp8_cache):
                self._check_flash_attn_current_and_ragged_history(fp8_cache)

    def _check_flash_attn_current_and_ragged_history(self, fp8_cache):
        impl = AscendMLAImpl.__new__(AscendMLAImpl)
        impl.num_heads = 12
        impl.head_padding = 4
        impl.qk_nope_head_dim, impl.qk_rope_head_dim = 128, 64
        impl.qk_head_dim, impl.v_head_dim = 192, 128
        impl.fa_quant_layer = impl.use_quant_flashmla = impl.support_fp8_attention = fp8_cache
        impl.fak_descale_float = torch.tensor([0.5])
        impl.scale = 192**-0.5

        def project(latent):
            self.assertEqual(latent.dtype, torch.bfloat16)
            if fp8_cache:
                self.assertTrue((latent == 0.5).all())
            return (latent.new_zeros(len(latent), impl.num_heads * 256),)

        def load_fp8(latent, rope, table, lengths, starts, tokens):
            self.assertEqual((latent.dtype, rope.dtype), (torch.int8, torch.int8))
            return torch.ones(tokens, 576).to(torch.float8_e4m3fn).view(torch.int8)

        gathered = []

        def reorg(key, pe, *, chunk_idx, **kwargs):
            gathered.append(chunk_idx)
            # A padded DCP send can produce no local history after the all-gather.
            return (key[:0], pe[:0]) if chunk_idx == 1 else (key, pe)

        impl.kv_b_proj = project
        impl._reorg_kvcache = reorg
        builder, common, mask = self._ragged_prefill_inputs()
        plans = []
        calls = []

        def schedule(heads, kv_heads, dim, *, head_dim_v, **attrs):
            self.assertEqual((heads, kv_heads, dim, head_dim_v), (12, 12, 192, 128))
            self.assertEqual(attrs["cu_seqlens_q"].tolist(), [0, 2, 3])
            self.assertEqual(attrs["cu_seqlens_q"].dtype, torch.int32)
            self.assertEqual(attrs["cu_seqlens_kv"].tolist(), [[0, 2, 3], [0, 0, 2], [0, 1, 1]][len(plans)])
            self.assertEqual(attrs["mask_mode"], 3 if not plans else 0)
            self.assertEqual(attrs["max_seqlen_kv"], [2, 2, 1][len(plans)])
            plans.append(attrs)
            return len(plans) - 1

        def attention(q, k, v, *, metadata, attn_mask, softmax_scale, return_softmax_lse, **attrs):
            calls.append(metadata)
            self.assertEqual(attrs, plans[metadata])
            self.assertIs(attn_mask, mask if metadata == 0 else None)
            self.assertTrue(return_softmax_lse)
            self.assertEqual(softmax_scale, impl.scale)
            self.assertEqual(q.shape, (3, 12, 192))
            self.assertTrue(q.dtype == k.dtype == v.dtype == torch.bfloat16)
            if fp8_cache and metadata:
                self.assertTrue((k[..., 128:] == 1).all())
            self.assertEqual(k.shape, ([3, 2, 1][metadata], 12, 192))
            self.assertEqual(v.shape, (*k.shape[:-1], 128))
            self.assertTrue(v.is_contiguous())
            lse = torch.zeros(12, 3)
            if metadata == 1:
                lse[:, :2] = torch.inf
            elif metadata == 2:
                lse[:, 2:] = torch.inf
            return q.new_full((3, 12, 128), metadata * 2), lse

        builder.prefill_flash_attn = mla_v1.MLAPrefillFlashAttn(attention, schedule, 12, 192, 128)
        prefill = builder.build_prefill_metadata(0, common)
        self.assertIsNone(prefill.actual_seq_lengths_q)
        self.assertEqual(len(plans), 3)
        self.assertIsNone(prefill.flash_attn_plans.history[1])
        q = torch.zeros(3, 12, 128, dtype=torch.bfloat16)
        pe = q[..., :64]
        cache_dtype = torch.float8_e4m3fn if fp8_cache else q.dtype
        cache = torch.empty(1, 128, 1, 576, dtype=cache_dtype).split((512, 64), dim=-1)
        with (
            patch.object(mla_v1.DeviceOperator, "kv_cache_load"),
            patch.object(mla_v1, "load_mla_cache_context_rows", load_fp8),
            patch.object(attention_utils, "torch_npu", SimpleNamespace(npu_attention_update=_cpu_update)),
        ):
            for _ in range(2):  # Two layers share the same batch but only three schedules.
                out = impl._forward_prefill(q, pe, q, pe, q, cache, SimpleNamespace(prefill=prefill))
                self.assertEqual(out.shape, (3, 12 * 128))
                self.assertEqual(out[:, 0].tolist(), [2.0, 2.0, 1.0])
        self.assertEqual(len(plans), 3)
        self.assertEqual(calls, [0, 1, 2] * 2)
        self.assertEqual(gathered, [0, 1, 2] * 2)

    def test_flash_attn_selection_is_independent_of_decode(self):
        select = mla_v1.MLAPrefillFlashAttn.select
        impl = SimpleNamespace(
            num_heads=12,
            qk_head_dim=192,
            v_head_dim=128,
            dtype=torch.bfloat16,
            sliding_window=None,
            fa_quant_layer=False,
        )
        ops = (lambda: None, lambda *, head_dim_v: None)
        with (
            patch.object(mla_v1, "get_current_hardware_profile") as profile,
            patch.object(mla_v1.envs_vllm, "VLLM_BATCH_INVARIANT", False),
            patch.object(attention_utils, "_get_cann_attention_ops", return_value=ops) as get_ops,
        ):
            profile.return_value.supports.return_value = True
            expected = mla_v1.MLAPrefillFlashAttn(*ops, 12, 192, 128)
            for use_flashmla in (False, True):
                impl.use_flashmla = use_flashmla
                self.assertEqual(select([impl], torch.bfloat16), expected)
                with patch.object(mla_v1.envs_vllm, "VLLM_BATCH_INVARIANT", True):
                    self.assertIsNone(select([impl], torch.bfloat16))
                impl.sliding_window = 1024
                self.assertEqual(select([impl], torch.float16), expected)
                impl.sliding_window = None
            impl.fa_quant_layer = impl.use_quant_flashmla = True
            impl.dtype = torch.float8_e4m3fn
            self.assertEqual(select([impl], torch.bfloat16), expected)
            for change in (dict(num_heads=8), dict(qk_head_dim=128), dict(v_head_dim=192)):
                with self.subTest(change=change):
                    other = SimpleNamespace(**(vars(impl) | change))
                    self.assertIsNone(select([impl, other], torch.bfloat16))
            self.assertIsNone(select([impl], torch.float32))
            self.assertIsNone(select([impl], torch.float8_e4m3fn))
            self.assertIsNone(select([SimpleNamespace(qk_head_dim=96, v_head_dim=64)], torch.float16))
            profile.return_value.supports.return_value = False
            self.assertIsNone(select([impl], torch.bfloat16))
            profile.return_value.supports.return_value = True
            get_ops.return_value = None
            self.assertIsNone(select([impl], torch.bfloat16))

            def equal_width_metadata(heads, kv_heads, dim, **attrs):
                self.assertNotIn("head_dim_v", attrs)
                return torch.tensor([heads, kv_heads, dim])

            get_ops.return_value = (ops[0], equal_width_metadata)
            self.assertIsNone(select([impl], torch.bfloat16))
            cu = torch.tensor([0, 3], dtype=torch.int32)
            for dim in (64, 72, 128, 256):
                other = SimpleNamespace(num_heads=8, qk_head_dim=dim, v_head_dim=dim)
                flash = select([other], torch.bfloat16)
                assert flash is not None
                plan, _ = flash.plan(cu, cu, 3, 3, mask_mode=3)
                self.assertEqual(plan.tolist(), [8, 8, dim])

    def test_prefill_rebuilds_plan_for_new_boundaries(self):
        calls = []

        def schedule(*args, **kwargs):
            calls.append(kwargs["cu_seqlens_q"].tolist())
            return torch.tensor([len(calls)])

        builder_cls = mla_v1.AscendMLAMetadataBuilder
        builder = builder_cls.__new__(builder_cls)
        builder.prefill_flash_attn = mla_v1.MLAPrefillFlashAttn(lambda: None, schedule, 12, 192, 128)
        for i, offsets in enumerate(([0, 1, 3], [0, 2, 3]), start=1):
            plans = builder._build_prefill_plans(torch.tensor(offsets, dtype=torch.int32), 2, None)
            self.assertEqual(plans.history, [])
            self.assertEqual(plans.current[0].item(), i)
            self.assertIs(plans.current[1]["cu_seqlens_q"], plans.current[1]["cu_seqlens_kv"])
        # An idle PCP rank has a placeholder row but no Q tokens to schedule.
        idle, common, _ = self._ragged_prefill_inputs()
        idle.prefill_flash_attn = builder.prefill_flash_attn
        idle.query_lens.zero_()
        idle.seq_lens.zero_()
        idle.num_decodes = idle.num_decode_tokens = 0
        idle.num_prefills = 3
        idle.build_chunked_metadata = lambda *_: None
        common.query_start_loc = torch.zeros(4, dtype=torch.int32)
        self.assertIsNone(idle.build_prefill_metadata(0, common).flash_attn_plans)

        # A rank with only replicated decodes still joins the global prefill gathers.
        idle.num_decodes = idle.num_decode_tokens = 3
        idle.num_prefills = 0
        idle.query_lens.fill_(1)
        idle.seq_lens.fill_(1)
        common.query_start_loc = torch.arange(4, dtype=torch.int32)
        metadata = idle.build_prefill_metadata(0, common)
        self.assertEqual(metadata.query_start_loc.tolist(), [0])
        self.assertIsNone(metadata.flash_attn_plans)
        self.assertEqual(calls, [[0, 1, 3], [0, 2, 3]])

    def test_group_dtype_layout_matrix(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        for dtype in TOLERANCES:
            for heads, layout in ((1, "HT"), (3, "TH1")):
                for offset in (0, 1000):
                    for count in GROUP_COUNTS:
                        with self.subTest(dtype=dtype, heads=heads, offset=offset, groups=count):
                            generator = torch.Generator().manual_seed(42 + count)
                            outputs = [torch.randn(5, heads, 8, generator=generator).to(dtype) for _ in range(count)]
                            lses = [torch.randn(5, heads, generator=generator) * 5 + offset for _ in range(count)]
                            result = self._run(outputs, lses, heads, layout=layout, skip_empty=True)
                            atol, rtol = TOLERANCES[dtype]
                            torch.testing.assert_close(result.double(), _reference(outputs, lses), atol=atol, rtol=rtol)

    def test_extreme_and_history_sentinel_rows(self):
        for case in ("equal", "dominant", "late_anchor", "history_sentinels", "nan_history"):
            for count in (16, 17, 31, 46, 65):
                with self.subTest(case=case, groups=count):
                    generator = torch.Generator().manual_seed(count)
                    outputs = [torch.randn(5, 3, 8, generator=generator) for _ in range(count)]
                    lses = [torch.full((5, 3), 1000.0) for _ in range(count)]
                    if case == "dominant":
                        for lse in lses[1:]:
                            lse.fill_(-1000)
                    elif case == "late_anchor":
                        for index, lse in enumerate(lses):
                            lse.fill_(-10000 + index * 1000)
                    elif case in ("history_sentinels", "nan_history"):
                        # Production always starts with finite current-chunk LSE.
                        for index, (output, lse) in enumerate(zip(outputs[1:], lses[1:]), 1):
                            lse[0] = -torch.inf
                            lse[1] = torch.inf
                            output[:2] = 0
                            lse[2] = -torch.inf if index < 16 else 1000.25
                            output[2] = 0 if index < 16 else output[2]
                            if case == "nan_history":
                                lse[3] = torch.nan
                                output[4] = torch.nan
                    result = self._run(outputs, lses, 3)
                    torch.testing.assert_close(
                        result.double(), _reference(outputs, lses), atol=2e-5, rtol=1e-4, equal_nan=True
                    )

    def test_signed_infinity_and_nan_masks(self):
        for count in (2, 15, 16, 17, 31, 46, 65):
            for layout in ("HT", "TH1"):
                with self.subTest(groups=count, layout=layout):
                    outputs = [torch.ones(5, 3, 8) for _ in range(count)]
                    lses = [torch.full((5, 3), 1000.0) for _ in range(count)]
                    outputs[0][0] = torch.inf
                    outputs[0][1] = -torch.inf
                    outputs[0][2] = torch.inf
                    outputs[1][2] = -torch.inf
                    outputs[1][3] = torch.inf
                    lses[1][3] = -torch.inf
                    lses[1][4] = torch.nan
                    result = self._run(outputs, lses, 3, layout=layout)
                    expected = _reference(outputs, lses)
                    self.assertTrue(torch.isposinf(expected[0]).all())
                    self.assertTrue(torch.isneginf(expected[1]).all())
                    torch.testing.assert_close(result.double(), expected, atol=2e-5, rtol=1e-4, equal_nan=True)

    def test_empty_and_no_context_preserve_objects(self):
        outputs = [torch.ones(5, 1, 8, dtype=torch.bfloat16)]
        lses = [torch.zeros(5, 1)]
        self._run(outputs, lses, 1)
        self._run(outputs, lses, 1, skip_empty=True)
        self._run(outputs, lses, 1, no_context=True)

    def test_zero_query_tokens(self):
        for count in (2, 16, 17, 31):
            self._run([torch.empty(0, 1, 8)] * count, [torch.empty(0, 1)] * count, 1)

    def test_naive_absolute_intermediate_lse_loses_precision(self):
        generator = torch.Generator().manual_seed(91)
        outputs = [torch.randn(15, 8, generator=generator) * 10 for _ in range(65)]
        lses = [1000 + torch.randn(15, generator=generator) for _ in outputs]
        pending_outputs, pending_lses = [], []
        for output, lse in zip(outputs, lses):
            pending_outputs.append(output)
            pending_lses.append(lse)
            if len(pending_outputs) == 16:
                output, lse = _cpu_update(pending_lses, pending_outputs, 1)
                pending_outputs, pending_lses = [output], [lse]
        naive, _ = _cpu_update(pending_lses, pending_outputs, 0)
        expected = _reference(outputs, lses)
        self.assertFalse(torch.allclose(naive.double(), expected, atol=2e-5, rtol=1e-4))
        actual = self._run([x.reshape(5, 3, 8) for x in outputs], [x.reshape(5, 3) for x in lses], 3)
        torch.testing.assert_close(actual.double().reshape(15, 8), expected, atol=2e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
