# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU contract tests from V4.1 selection to the FlashInfer function boundary."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from vllm_ascend.attention import dsa_v41
from vllm_ascend.models.deepseek_v41.flashinfer import indexer as fi
from vllm_ascend.models.deepseek_v41.flashinfer.mla import FlashInferPackedCacheOps
from vllm_ascend.models.deepseek_v41.indexer import DeepseekV41Indexer


class TestIndexerJitGuard(TestCase):
    def setUp(self):
        fi._guard_indexer_kernels.cache_clear()
        self.addCleanup(fi._guard_indexer_kernels.cache_clear)
        self.jit = type("Jit", (), {})
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict("sys.modules", {"catlass.dsl": SimpleNamespace(TlaJitFunction=self.jit)}))
        self.guard = self.stack.enter_context(patch.object(fi, "_guard_tla_kernels"))
        self.version = self.stack.enter_context(patch.object(fi, "version", return_value="2.3.0"))
        self.load = self.stack.enter_context(patch.object(fi, "import_module", side_effect=lambda name: name))

    def test_protects_lazy_kernels_once_per_operator(self):
        prefix = "flashinfer.catlass_dsl.models.deepseek_v4_1"
        for sparse, operator, modules in (
            (False, "quant_lightning_indexer", ("_pack", "_score", "_select")),
            (
                True,
                "quant_sparse_lightning_indexer",
                ("_reference_sparse_metadata_tla", "kernels", "_deepselect_reference_tla", "_restore_tla"),
            ),
        ):
            self.guard.reset_mock()
            self.assertTrue(fi._guard_indexer_kernels(sparse))
            self.assertTrue(fi._guard_indexer_kernels(sparse))
            self.assertEqual(
                [call.args for call in self.guard.call_args_list],
                [(f"{prefix}.{operator}.{name}", self.jit) for name in modules],
            )

    def test_missing_kernel_does_not_install_partial_guard(self):
        self.load.side_effect = [object(), ImportError("missing score kernel")]
        self.assertFalse(fi._guard_indexer_kernels(False))
        self.guard.assert_not_called()

    def test_unverified_catlass_version_does_not_load_kernels(self):
        self.version.return_value = "2.4.0"
        self.assertFalse(fi._guard_indexer_kernels(True))
        self.load.assert_not_called()
        self.guard.assert_not_called()

    def test_guard_tla_kernels_wraps_only_local_kernels(self):
        self.stack.close()

        class FakeJit:
            def __init__(self, module_name):
                self.fn = SimpleNamespace(__module__=module_name)
                self.compile = Mock()

        local_kernel = FakeJit("target.mod")
        imported_kernel = FakeJit("other.mod")
        original_imported = imported_kernel.compile
        mod = SimpleNamespace(__name__="target.mod", local=local_kernel, foreign=imported_kernel, value=1)
        fi._guard_tla_kernels(mod, FakeJit)
        self.assertIs(local_kernel.compile.func, fi._compile_indexer)
        self.assertEqual(local_kernel.compile.args, (local_kernel,))
        self.assertIs(imported_kernel.compile, original_imported)
        with self.assertRaisesRegex(RuntimeError, "CATLASS JIT kernels"):
            fi._guard_tla_kernels(SimpleNamespace(__name__="empty.mod", foreign=imported_kernel), FakeJit)


class TestFlashInferIndexer(TestCase):
    def setUp(self):
        self.meta = SimpleNamespace(
            storage_block_size=128,
            compress_ratio=1,
            causal=True,
            qli_metadata=object(),
            cache_seq_lens=torch.tensor([11, 16387], dtype=torch.int32),
            max_cache_seq_len=16387,
            block_table=torch.arange(258, dtype=torch.int32).view(2, 129),
            num_reqs=2,
            num_actual_reqs=2,
            num_actual_tokens=2,
            num_input_tokens=2,
            query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
            num_prefills=0,
            num_decodes=2,
            indexer_compact_lens=None,
        )
        self.raw = torch.zeros(258, 128 * 68 + 16, dtype=torch.uint8)
        self.source = SimpleNamespace(
            kv_cache=(
                self.raw[:, : 128 * 64].view(258, 128, 1, 64),
                self.raw[:, 128 * 64 : 128 * 68].view(258, 128, 1, 4),
            )
        )
        self.folded = object()
        self.context = SimpleNamespace(
            no_compile_layers={"index": self.source, "index_folded": SimpleNamespace(kv_cache=self.folded)}
        )
        self.impl = dsa_v41.AscendDSAV41Impl.__new__(dsa_v41.AscendDSAV41Impl)
        self.impl.index_k_source_prefix = "index"
        self.impl.use_deepselect_indexer = False
        self.impl.topology = SimpleNamespace(candidate_topk_blocks=2048, candidate_block_size=8)
        self.shared = SimpleNamespace(
            candidates=torch.full((2, 1, 2048), -2, dtype=torch.int32),
            candidate_lengths=torch.full((2, 1), -2, dtype=torch.int32),
            topk_indices=torch.full((2, 512), -2, dtype=torch.int32),
            topk_lengths=torch.full((2, 1), -2, dtype=torch.int32),
        )
        self.fallback = Mock(return_value=(self.shared.topk_indices, self.shared.candidates))
        idx = DeepseekV41Indexer.__new__(DeepseekV41Indexer)
        idx.index_topk = 512
        idx.compress_ratio = 1
        idx.packed_cache_ops = SimpleNamespace(run_a5_indexer=self.fallback)
        self.attn = SimpleNamespace(
            shared_state=self.shared,
            indexer=idx,
            packed_cache_ops=FlashInferPackedCacheOps(SimpleNamespace()),
            uses_a5_packed_cache=True,
        )
        q = torch.arange(4096).to(torch.uint8).view(2, 32, 64)
        self.prepared = SimpleNamespace(
            query=q,
            quantized_query=q,
            quantize_done=None,
            query_scale=q[:, :, :4].contiguous().view(2, 32, 2, 2),
            weights=torch.randn(2, 64)[:, ::2],
        )
        self.positions = torch.tensor([10, 16386])
        indices = torch.full((2, 512), -1, dtype=torch.int32)
        indices[:, :4] = torch.tensor([[1, 2147483647, 4, 11], [0, 7, -1, 16386]])
        self.blocks = torch.full((2, 2048), -1, dtype=torch.int32)
        self.blocks[0, :2] = torch.tensor([0, 1])
        self.blocks[1] = torch.arange(2048)
        self.blocks[1, -1] = 2048
        self.ops = Mock()
        self.ops.quant_lightning_indexer.return_value = (
            indices,
            None,
            self.blocks,
            torch.tensor([11, 16379], dtype=torch.int32),
        )
        self.ops.quant_sparse_lightning_indexer.return_value = indices.clone()
        fi._load_ops.cache_clear()
        self.addCleanup(fi._load_ops.cache_clear)

    def select(self, layer):
        self.impl.role = SimpleNamespace(
            has_long_context=True,
            is_index_source=layer != 26,
            is_candidate_source=layer == 20,
            uses_candidate_filter=layer > 20,
        )
        with (
            patch.object(dsa_v41, "get_forward_context", return_value=self.context),
            patch.object(fi, "import_module", return_value=self.ops),
        ):
            return self.impl._select_sparse_indices(
                self.attn,
                self.positions,
                SimpleNamespace(indexer=SimpleNamespace(cache=self.meta)),
                prepared_indexer=self.prepared,
            )

    def test_original_backend_skips_flashinfer(self):
        self.attn.packed_cache_ops = self.attn.indexer.packed_cache_ops
        with patch.object(fi, "_load_ops", side_effect=AssertionError("unexpected FlashInfer import")):
            self.select(20)
            self.select(24)
        source, sparse = self.fallback.call_args_list
        self.assertTrue(source.kwargs["is_candidate_source"])
        self.assertTrue(sparse.kwargs["uses_candidate_filter"])
        self.assertIs(sparse.args[3][2], self.folded)
        for call in (source, sparse):
            self.assertEqual(call.kwargs["indices_output"].data_ptr(), self.shared.topk_indices.data_ptr())
            self.assertIs(call.kwargs["quantized_query"], self.prepared.quantized_query)
            self.assertIs(call.kwargs["query_scale"], self.prepared.query_scale)

    def test_flashinfer_without_cann_metadata(self):
        self.meta.qli_metadata = None
        with patch.object(fi, "wait_for_device_metadata") as wait:
            self.select(20)
            out = self.select(24)
        wait.assert_not_called()
        self.assertEqual(out[:, :4].tolist(), [[1, 4, -1, -1], [0, 7, 16386, -1]])
        self.ops.quant_sparse_lightning_indexer.assert_called_once()
        self.fallback.assert_not_called()

    def test_source_sparse_reuse_and_second_sparse(self):
        out = self.select(20)
        self.assertEqual(out.data_ptr(), self.shared.topk_indices.data_ptr())
        self.assertEqual(out[:, :4].tolist(), [[1, 4, -1, -1], [0, 7, 16386, -1]])
        self.assertEqual(self.shared.topk_lengths.tolist(), [[2], [3]])
        self.assertEqual(self.shared.candidate_lengths.tolist(), [[2], [2048]])
        self.assertEqual(self.meta.indexer_compact_lens.tolist(), [11, 16379])
        visible, table, ids, page, dtype, capacity = self.ops.quant_lightning_indexer_metadata.call_args.args
        self.assertEqual((visible.tolist(), ids.tolist()), ([11, 16387], [0, 1]))
        self.assertEqual((page, dtype, capacity, table.shape), (128, torch.int8, 32768, (2, 256)))
        self.assertTrue((table[:, 129:] == 0).all())
        (q, sf), kv, w, _ = self.ops.quant_lightning_indexer.call_args.args
        self.assertEqual((q.dtype, q.shape), (torch.int8, (2, 1, 32, 64)))
        self.assertEqual((sf.dtype, sf.shape), (torch.int16, (2, 1, 32, 2)))
        torch.testing.assert_close(q.view(torch.uint8)[:, 0], self.prepared.query)
        torch.testing.assert_close(sf.view(torch.uint8)[:, 0], self.prepared.query_scale.flatten(-2))
        self.assertEqual((kv.data_ptr(), kv.stride(0)), (self.raw.data_ptr(), 128 * 68 + 16))
        self.assertTrue(w.is_contiguous())
        torch.testing.assert_close(w, self.prepared.weights.bfloat16())

        original = self.shared.candidates.clone()
        for layer, first in ((24, 2), (28, 3)):
            self.ops.quant_sparse_lightning_indexer.return_value[0, :4] = torch.tensor([first, 9, -1, -1])
            self.assertEqual(self.select(layer)[0, :3].tolist(), [first, 9, -1])
            plan = self.ops.quant_sparse_lightning_indexer_metadata.call_args
            self.assertEqual(plan.kwargs["compact_lens"].tolist(), [11, 16379])
            torch.testing.assert_close(plan.args[4], original[:, 0])
            torch.testing.assert_close(self.shared.candidates, original)
            if layer == 24:
                self.assertEqual(self.select(26).data_ptr(), out.data_ptr())
        self.assertEqual(self.ops.quant_sparse_lightning_indexer_metadata.call_count, 2)
        self.fallback.assert_not_called()

    def test_prefill_candidate_source_and_sparse_apply_per_query_causality(self):
        self.meta.num_reqs = self.meta.num_actual_reqs = self.meta.num_prefills = 1
        self.meta.num_decodes = 0
        self.meta.query_start_loc = torch.tensor([0, 2], dtype=torch.int32)
        self.meta.max_cache_seq_len = 9
        self.meta.cache_seq_lens = torch.tensor([9], dtype=torch.int32)
        self.positions = torch.tensor([7, 8])
        self.blocks.fill_(-1)
        self.blocks[:, :2] = torch.tensor([[0, -1], [0, 1]])
        indices = torch.full((2, 512), -1, dtype=torch.int32)
        indices[:, :3] = torch.tensor([[2, 7, 8], [3, 8, 9]])
        self.ops.quant_lightning_indexer.return_value = (
            indices,
            None,
            self.blocks,
            torch.tensor([8, 9], dtype=torch.int32),
        )
        self.ops.quant_sparse_lightning_indexer.return_value = indices.clone()
        self.ops.quant_sparse_lightning_indexer.return_value[:, 0] = 1

        self.assertEqual(self.select(20)[:, :3].tolist(), [[2, 7, -1], [3, 8, -1]])
        self.assertEqual(self.shared.candidate_lengths.tolist(), [[1], [2]])
        self.assertEqual(self.select(24)[:, :3].tolist(), [[1, 7, -1], [1, 8, -1]])
        self.assertEqual(self.shared.topk_lengths.tolist(), [[2], [2]])
        for op in (self.ops.quant_lightning_indexer_metadata, self.ops.quant_sparse_lightning_indexer_metadata):
            visible, table, owners = op.call_args.args[:3]
            self.assertEqual((visible.tolist(), owners.tolist()), ([8, 9], [0, 0]))
            torch.testing.assert_close(table[0], table[1])
        sparse = self.ops.quant_sparse_lightning_indexer_metadata.call_args
        self.assertEqual(sparse.kwargs["compact_lens"].tolist(), [8, 9])
        torch.testing.assert_close(sparse.args[4], self.blocks)
        self.fallback.assert_not_called()

    def test_eager_padding_only_live_requests_contribute_rows(self):
        self.meta.num_input_tokens = 4
        self.meta.num_reqs = 3
        self.meta.query_start_loc = torch.tensor([0, 1, 2, 4], dtype=torch.int32)
        self.meta.block_table = torch.cat([self.meta.block_table, torch.full_like(self.meta.block_table[:1], -1)])
        self.meta.cache_seq_lens = torch.tensor([11, 16387, 0], dtype=torch.int32)
        for layer in (14, 20, 24):
            self.assertEqual(self.select(layer).shape, (2, 512))
        self.assertEqual(self.ops.quant_lightning_indexer.call_count, 2)
        for op in (self.ops.quant_lightning_indexer_metadata, self.ops.quant_sparse_lightning_indexer_metadata):
            visible, table, owners = op.call_args.args[:3]
            self.assertEqual((visible.tolist(), owners.tolist()), ([11, 16387], [0, 1]))
            torch.testing.assert_close(table[:, :129], self.meta.block_table[:2])
        self.fallback.assert_not_called()

    def test_mixed_batch_preserves_request_and_row_order(self):
        # One decode row followed by two prefill rows from another request.
        self.meta.num_prefills = self.meta.num_decodes = 1
        self.meta.num_input_tokens = self.meta.num_actual_tokens = 3
        self.meta.query_start_loc = torch.tensor([0, 1, 3], dtype=torch.int32)
        self.positions = torch.tensor([10, 16385, 16386])
        for buf in vars(self.shared).values():
            buf.resize_(3, *buf.shape[1:]).fill_(-2)
        self.prepared.query = self.prepared.quantized_query = (
            torch.arange(3, dtype=torch.uint8)[:, None, None].expand(3, 32, 64).contiguous()
        )
        self.prepared.query_scale = self.prepared.query[:, :, :4].contiguous()
        self.prepared.weights = torch.randn(3, 32)
        blocks = self.blocks[[0, 1, 1]]
        blocks[1, 1:-1] += 1
        indices = torch.full((3, 512), -1, dtype=torch.int32)
        indices[:, 0] = 0
        compact = torch.tensor([11, 16378, 16379], dtype=torch.int32)
        self.ops.quant_lightning_indexer.return_value = (indices, None, blocks, compact)
        self.select(20)
        self.assertEqual(self.shared.candidate_lengths.tolist(), [[2], [2048], [2048]])
        expected = torch.full_like(indices, -1)
        expected[:, :2] = torch.tensor([[10, -1], [1, 16385], [2, 16386]])
        self.ops.quant_sparse_lightning_indexer.return_value = expected
        torch.testing.assert_close(self.select(24), expected)
        self.assertEqual(self.shared.topk_lengths.tolist(), [[1], [2], [2]])
        self.ops.quant_sparse_lightning_indexer_metadata.assert_called_once()
        plan = self.ops.quant_sparse_lightning_indexer_metadata.call_args
        visible, table, owners, _, candidates, _, _ = plan.args
        self.assertEqual(visible.tolist(), [11, 16386, 16387])
        self.assertEqual(owners.tolist(), [0, 1, 1])
        torch.testing.assert_close(table[:, :129], self.meta.block_table[[0, 1, 1]])
        torch.testing.assert_close(candidates, blocks)
        torch.testing.assert_close(plan.kwargs["compact_lens"], compact)
        self.ops.quant_sparse_lightning_indexer.assert_called_once()
        (q, sf), _, weights, _ = self.ops.quant_sparse_lightning_indexer.call_args.args
        torch.testing.assert_close(q[:, 0].view(torch.uint8), self.prepared.query)
        torch.testing.assert_close(sf[:, 0].view(torch.uint8), self.prepared.query_scale)
        torch.testing.assert_close(weights, self.prepared.weights.bfloat16())
        self.fallback.assert_not_called()

    def test_c2_multiple_queries_short_capacity(self):
        self.meta.storage_block_size = 64
        self.source.kv_cache = (self.raw[:, :4096].view(258, 64, 1, 64), self.raw[:, 4096:4352].view(258, 64, 1, 4))
        self.meta.compress_ratio = self.attn.indexer.compress_ratio = 2
        self.meta.max_cache_seq_len = 5
        self.meta.num_reqs = self.meta.num_actual_reqs = 1
        self.meta.query_start_loc = torch.tensor([0, 2], dtype=torch.int32)
        self.meta.cache_seq_lens = torch.tensor([5], dtype=torch.int32)
        self.meta.num_prefills = 1
        self.meta.num_decodes = 0
        self.positions = torch.tensor([8, 9])
        self.prepared.query_scale = self.prepared.query_scale.flatten(-2)
        out = self.select(14)
        visible, table, ids, page, _, capacity = self.ops.quant_lightning_indexer_metadata.call_args.args
        self.assertEqual((visible.tolist(), ids.tolist()), ([4, 5], [0, 0]))
        self.assertEqual((page, capacity, table.shape), (64, 16384, (2, 256)))
        torch.testing.assert_close(table[0], table[1])
        self.assertEqual(out[:, :2].tolist(), [[1, -1], [0, -1]])
        self.assertTrue((self.shared.candidates == -2).all())

    def test_empty_cache_clears_source_after_previous_forward(self):
        self.select(20)
        self.meta.max_cache_seq_len = 0
        self.assertTrue((self.select(20) == -1).all())
        self.assertIsNone(self.meta.indexer_compact_lens)
        self.assertTrue((self.shared.candidate_lengths == 0).all())
        self.assertTrue((self.shared.topk_lengths == 0).all())

    def test_invalid_blocks_never_reach_gather(self):
        self.blocks[0, 0] = torch.iinfo(torch.int32).max
        with self.assertRaisesRegex(RuntimeError, "Invalid FlashInfer QLI candidate blocks"):
            self.select(20)
        self.assertIsNone(self.meta.indexer_compact_lens)
        self.assertTrue((self.shared.candidates == -2).all())
        self.assertTrue((self.shared.candidate_lengths == -2).all())
        self.fallback.assert_not_called()

    def test_fallback_keeps_original_cache_and_no_stale_candidates(self):
        self.select(20)
        for condition in (
            patch.object(fi, "_in_capture", return_value=True),
            patch.object(self.meta, "causal", False),
            patch.object(self.meta, "num_input_tokens", 1),
            patch.object(self.meta, "num_actual_reqs", 3),
            patch.object(self.meta, "storage_block_size", 32),
            patch.object(self.attn.indexer, "index_topk", 1024),
            patch.object(self.source, "kv_cache", tuple(v.clone() for v in self.source.kv_cache)),
        ):
            self.fallback.reset_mock()
            with condition:
                self.select(20)
                self.assertIsNone(self.meta.indexer_compact_lens)
                self.select(24)
            self.assertEqual(self.fallback.call_count, 2)
            self.assertIs(self.fallback.call_args.args[3][2], self.folded)
        self.ops.quant_sparse_lightning_indexer.assert_not_called()

    def test_only_qli_falls_back_and_sparse_uses_fresh_cann_blocks(self):
        self.select(20)
        self.assertEqual(self.meta.indexer_compact_lens.tolist(), [11, 16379])
        # CANN can return unordered blocks and omit the final partial block.
        fresh = self.blocks[:, None].clone()
        fresh[0, 0, :2] = torch.tensor([1, 0])
        fresh[1, 0] = torch.arange(2047, -1, -1)

        def cann_source(*args, candidate_lengths, **kwargs):
            candidate_lengths.copy_(torch.tensor([[2], [2048]], dtype=torch.int32))
            return self.shared.topk_indices, fresh.clone()

        self.ops.quant_lightning_indexer.side_effect = NotImplementedError
        self.fallback.side_effect = cann_source
        self.select(20)
        self.assertIsNone(self.meta.indexer_compact_lens)
        self.select(24)
        self.fallback.assert_called_once()
        self.ops.quant_sparse_lightning_indexer.assert_called_once()
        plan = self.ops.quant_sparse_lightning_indexer_metadata.call_args
        self.assertEqual(plan.kwargs["compact_lens"].tolist(), [11, 16384])
        self.assertEqual(plan.args[4][0, :3].tolist(), [0, 1, -1])
        torch.testing.assert_close(plan.args[4][1], torch.arange(2048, dtype=torch.int32))
        torch.testing.assert_close(self.shared.candidates, fresh)
        self.assertEqual(self.shared.candidate_lengths.tolist(), [[2], [2048]])

    def test_only_sparse_falls_back_with_block_counts_and_folded_k(self):
        self.select(20)
        original = self.shared.candidates.clone()
        self.ops.quant_sparse_lightning_indexer.side_effect = NotImplementedError
        self.select(24)
        self.fallback.assert_called_once()
        call = self.fallback.call_args
        self.assertIs(call.args[3][2], self.folded)
        self.assertTrue(call.kwargs["uses_candidate_filter"])
        self.assertEqual(call.kwargs["candidate_lengths"].tolist(), [[2], [2048]])
        torch.testing.assert_close(call.kwargs["candidates"], original)
        self.assertEqual(self.meta.indexer_compact_lens.tolist(), [11, 16379])

    def test_malformed_sparse_lengths_cannot_broadcast(self):
        self.select(20)
        for lengths in (torch.tensor([11], dtype=torch.int32), torch.tensor([11, 16379], dtype=torch.int64)):
            self.meta.indexer_compact_lens = lengths
            self.select(24)
        self.assertEqual(self.fallback.call_count, 2)
        self.ops.quant_sparse_lightning_indexer_metadata.assert_not_called()

    def test_packed_query_requires_scale(self):
        self.prepared.query_scale = None
        with self.assertRaisesRegex(ValueError, "query_scale"):
            self.select(20)
        self.fallback.assert_not_called()
        self.ops.quant_lightning_indexer.assert_not_called()

    def test_unpacked_query_uses_a5_quantizer_once_even_on_fallback(self):
        packed, scale = self.prepared.quantized_query, self.prepared.query_scale
        self.prepared.quantized_query = None
        self.prepared.query_scale = None
        self.prepared.query = torch.randn(2, 32, 128, dtype=torch.bfloat16)
        with patch.object(DeepseekV41Indexer, "quantize_query", return_value=(packed, scale)) as quantize:
            self.select(20)
            quantize.assert_called_once_with(self.prepared.query)
            self.ops.quant_lightning_indexer.assert_called_once()
            self.fallback.assert_not_called()
            quantize.reset_mock()
            self.ops.quant_sparse_lightning_indexer.side_effect = NotImplementedError
            self.select(24)
            quantize.assert_called_once_with(self.prepared.query)
        self.fallback.assert_called_once()
        self.assertIs(self.fallback.call_args.args[0], self.prepared.query)
        self.assertIs(self.fallback.call_args.kwargs["quantized_query"], packed)
        self.assertIs(self.fallback.call_args.kwargs["query_scale"], scale)

    def test_dense_2048_preserves_output_and_does_not_publish_candidates(self):
        self.attn.indexer.index_topk = 2048
        self.shared.topk_indices = torch.empty(2, 2048, dtype=torch.int32)
        indices = torch.arange(2048, dtype=torch.int32).repeat(2, 1)
        self.ops.quant_lightning_indexer.return_value = (indices, None, self.blocks, None)
        out = self.select(14)
        self.assertEqual(self.ops.quant_lightning_indexer.call_args.kwargs["topk"], 2048)
        self.assertEqual(out.data_ptr(), self.shared.topk_indices.data_ptr())
        self.assertEqual(self.shared.topk_lengths.tolist(), [[11], [2048]])
        self.assertTrue((out[0, 11:] == -1).all())
        self.assertTrue((self.shared.candidates == -2).all())

    def test_missing_indexer_wheel_falls_back_but_device_error_propagates(self):
        with patch.object(self, "ops", SimpleNamespace()):
            self.select(20)
        self.fallback.assert_called_once()
        fi._load_ops.cache_clear()
        self.ops.quant_lightning_indexer.side_effect = RuntimeError("kernel error")
        with self.assertRaisesRegex(RuntimeError, "kernel error"):
            self.select(20)
        self.assertIsNone(self.meta.indexer_compact_lens)

    def test_capture_does_not_retain_plan_handles_across_graphs(self):
        self.meta.indexer_graph_mode = True
        with patch.object(fi, "_capture_safe", return_value=True):
            with patch.object(fi, "_in_capture", return_value=False):
                self.select(20)
                self.select(24)
            with (
                patch.object(fi, "_in_capture", return_value=True),
                patch("vllm_ascend.compilation.updatable_graph.get_capture_resource") as get_resource,
            ):
                self.select(20)
                self.select(24)
        get_resource.assert_not_called()
        self.fallback.assert_not_called()
