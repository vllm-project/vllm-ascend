# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from vllm_ascend import utils
from vllm_ascend.attention import dsa_v41
from vllm_ascend.models.deepseek_v41 import indexer
from vllm_ascend.ops.triton import paged_mqa_rows


class TestV41MQAChunks(TestCase):
    def test_c2_prefill_gather_limits(self):
        meta = SimpleNamespace(num_reqs=8, max_cache_seq_len=65535)
        self.assertEqual(indexer._c2_prefill_pitch(32768, meta, 69632), 65536)
        self.assertEqual(indexer._c2_prefill_pitch(4095, meta, 69632), 0)
        self.assertEqual(indexer._c2_prefill_pitch(32768, meta, 1024), 0)
        meta.num_reqs = 32
        self.assertEqual(indexer._c2_prefill_pitch(32768, meta, 69632), 0)
        self.assertEqual(indexer._c2_prefill_pitch(4096, meta, 69632), 0)

    def test_c2_prefill_falls_back_without_aligned_flashmla_gather(self):
        paged_mqa_rows._index_gather.cache_clear()
        self.addCleanup(paged_mqa_rows._index_gather.cache_clear)
        meta = SimpleNamespace(num_reqs=1, max_cache_seq_len=512, block_table=torch.zeros(1, 8))
        query = torch.zeros(4096, 1, 64, dtype=torch.uint8)
        positions = torch.arange(4096)
        output = torch.empty(4096, 8, dtype=torch.int32)
        for pad, offset in ((4, 0), (32, 4), (32, 0)):
            with self.subTest(pad=pad, offset=offset):
                raw = torch.empty(8, 64 * 68 + pad, dtype=torch.uint8)
                view = raw[:, offset : offset + 64 * 68].view(8, 64, 1, 68)
                with (
                    patch.dict(
                        "sys.modules",
                        {
                            "deep_select": SimpleNamespace(get_stride_requirement=lambda: (1024, 32)),
                            "vllm_ascend.models.deepseek_v41.flashmla_kv.cache": None,
                        },
                    ),
                    patch.object(indexer, "supports_paged_inputs", return_value=True),
                    patch.object(indexer, "_paged_logits", return_value=(None, positions)),
                    patch.object(indexer, "_topk", side_effect=lambda scores, valid, out: out.fill_(5)),
                    patch.object(indexer, "_select_contiguous_c2", wraps=indexer._select_contiguous_c2) as gather,
                ):
                    output.fill_(-1)
                    indexer.select_c2_mqa(view, query, positions, positions, positions, None, meta, 512, output, None)
                    self.assertTrue(torch.all(output == 5))
                    self.assertEqual(gather.called, pad == 32 and offset == 0)

    def test_c2_prefill_caches_loader_oserror(self):
        paged_mqa_rows._index_gather.cache_clear()
        self.addCleanup(paged_mqa_rows._index_gather.cache_clear)
        with (
            patch.object(paged_mqa_rows, "logger") as logger,
            patch("builtins.__import__", side_effect=OSError("cannot open shared object file")),
        ):
            self.assertIsNone(paged_mqa_rows._index_gather())
            self.assertIsNone(paged_mqa_rows._index_gather())
        logger.warning.assert_called_once()

    def test_prefill_chunk_limits(self):
        size = indexer._mqa_chunk_size
        self.assertEqual(size(32768, 69632), 4096)
        self.assertEqual(size(4096, 69632), 4096)
        self.assertEqual(size(1260, 139264), 1260)
        self.assertEqual(size(4096, 139264), 3848)
        with patch.object(indexer, "_MQA_PREFILL_LOGITS_BYTES", 16 * 1024):
            self.assertEqual(size(17, 512), 16)
            self.assertEqual(size(17, 513), 8)
            self.assertEqual(size(17, 32768), 1)

    def test_c2_chunk_slices_use_global_rows_and_packed_query_scales(self):
        query = torch.zeros(5, 32, 64, dtype=torch.uint8)
        scale = torch.arange(160, dtype=torch.int16).repeat(2, 1).t()
        positions = torch.tensor([0, 1, 4, 5, 6])
        output = torch.empty(5, 8, dtype=torch.int32)
        lengths = torch.empty(5, dtype=torch.int32)
        view = Mock()
        metadata = Mock()
        paged_calls = []

        def paged(views, q, sf, weights, pos, slots, meta, width, topk, out_lengths, *, row_offset, plan=None):
            self.assertIs(views, view)
            self.assertIs(meta, metadata)
            self.assertIsNone(slots)
            self.assertIsNone(plan)
            self.assertEqual(sf[:, 0].tolist(), list(range(row_offset * 32, (row_offset + q.shape[0]) * 32)))
            paged_calls.append((row_offset, pos.tolist()))
            visible = ((pos + 1) // 2).to(torch.int32)
            out_lengths.copy_(visible)
            return torch.zeros(q.shape[0], width), visible

        def topk(scores, valid, out):
            cols = torch.arange(out.shape[1], dtype=torch.int32)
            out.copy_(torch.where(cols < valid[:, None], cols, -1))

        with (
            patch.dict("sys.modules", deep_select=SimpleNamespace(get_stride_requirement=lambda: (1024, 32))),
            patch.object(indexer, "supports_paged_inputs", return_value=True),
            patch.object(indexer, "_paged_logits", side_effect=paged),
            patch.object(indexer, "_topk", side_effect=topk),
            patch.object(indexer, "_mqa_chunk_size", return_value=2),
        ):
            actual = indexer.select_c2_mqa(
                view, query, scale, torch.ones(5, 32), positions, None, metadata, 512, output, lengths
            )
        self.assertIs(actual, output)
        self.assertEqual(paged_calls, [(0, [0, 1]), (2, [4, 5]), (4, [6])])
        self.assertEqual(lengths.tolist(), [0, 1, 2, 3, 3])
        self.assertEqual(output[:, 0].tolist(), [-1, 0, 0, 0, 0])

    def test_c1_chunks_reuse_candidates_without_retaining_page_tables(self):
        self._check_c1_chunks(split_consumers=True)

    def test_c1_sparse_consumers_can_reuse_one_plan_after_dense_split(self):
        self._check_c1_chunks(split_consumers=False)

    def _check_c1_chunks(self, *, split_consumers):
        positions = torch.arange(17)
        query = torch.zeros(17, 32, 64, dtype=torch.uint8)
        scale = torch.zeros(17, 32, 4, dtype=torch.uint8)
        view = torch.empty(1, 64, 1, 68, dtype=torch.uint8)
        metadata = SimpleNamespace(
            storage_block_size=64, block_table=torch.zeros(1, 1), cache_seq_lens=torch.tensor([17])
        )
        shared = SimpleNamespace(
            candidates=torch.empty(17, 1, 256 if split_consumers else 8, dtype=torch.int32),
            topk_indices=torch.empty(17, 8, dtype=torch.int32),
            topk_lengths=None,
        )

        def paged(views, q, sf, weights, pos, *args, row_offset, **kwargs):
            self.assertEqual(pos[0].item(), row_offset)
            return torch.zeros(q.shape[0], 512), pos.int() + 1, None, None

        def build_rows(pos, *args, row_offset):
            self.assertEqual(pos[0].item(), row_offset)
            return pos.int() + 1, None, None

        def select_blocks(scores, visible, blocks, block_size):
            blocks.copy_(visible[:, None].expand_as(blocks))

        def sparse(views, q, sf, weights, blocks, plan, block_size, output, lengths):
            visible, _, _, compact, _ = plan
            self.assertEqual(blocks[:, 0].tolist(), visible.tolist())
            self.assertIs(compact, visible)
            output.copy_(visible[:, None].expand_as(output))
            return plan

        with (
            patch.dict("sys.modules", deep_select=SimpleNamespace(get_stride_requirement=lambda: (1024, 32))),
            patch.object(indexer, "audited_page_view", return_value=view),
            patch.object(indexer, "supports_paged_inputs", return_value=True),
            patch.object(indexer, "_paged_logits", side_effect=paged) as dense,
            patch.object(indexer, "_select_candidates", side_effect=select_blocks),
            patch.object(indexer, "_topk"),
            patch.object(indexer, "build_mqa_rows", side_effect=build_rows) as build,
            patch.object(indexer, "_sparse_select", side_effect=sparse) as sparse_select,
            patch.dict(
                "sys.modules",
                {
                    "vllm_ascend.ops.tilelang.candidate_compact_lengths": SimpleNamespace(
                        candidate_compact_lengths=lambda blocks, visible, block_size: visible
                    ),
                },
            ),
            patch.object(indexer, "_MQA_PREFILL_LOGITS_BYTES", 32768),
        ):
            for produce in (True, False, False):
                indexer.select_c1_mqa(
                    (view, view),
                    "source",
                    0,
                    produce,
                    8,
                    query,
                    scale,
                    torch.ones(17, 32),
                    positions,
                    None,
                    metadata,
                    2048,
                    shared,
                )
                self.assertEqual(shared.flashmla_c1_plan[1] is None, produce or split_consumers)
        self.assertEqual(dense.call_count, 3)
        self.assertEqual(build.call_count, 6 if split_consumers else 1)
        self.assertEqual(sparse_select.call_count, 6 if split_consumers else 2)
        self.assertEqual(shared.topk_indices[:, 0].tolist(), list(range(1, 18)))


class TestV41MQADecode(TestCase):
    def test_eager_decode_keeps_whole_batch_and_reuses_c1_schedule(self):
        # Both C1 and C2 exceed the former 64 MiB logits limit without a graph plan.
        tokens, context = 256, 524288
        query = torch.empty(tokens, 32, 64, dtype=torch.uint8)
        scale = torch.empty(tokens, 32, 4, dtype=torch.uint8)
        weights = torch.ones(tokens, 32)
        positions = torch.arange(tokens)
        slots = torch.arange(tokens)
        view = torch.empty(1, 128, 1, 68, dtype=torch.uint8)
        meta = SimpleNamespace(storage_block_size=128, block_table=torch.zeros(1, 1), cache_seq_lens=positions)
        output = torch.empty(tokens, 8, dtype=torch.int32)
        shared = SimpleNamespace(
            candidates=torch.empty(tokens, 1, 8, dtype=torch.int32), topk_indices=output, topk_lengths=None
        )
        visible = positions.int() + 1
        scheduled = (visible, None, None, visible, object())
        modules = {
            "deep_select": SimpleNamespace(get_stride_requirement=lambda: (1024, 32)),
            "vllm_ascend.ops.tilelang.candidate_compact_lengths": SimpleNamespace(
                candidate_compact_lengths=Mock(return_value=visible)
            ),
        }
        with (
            patch.dict("sys.modules", modules),
            patch.object(indexer, "audited_page_view", return_value=view),
            patch.object(indexer, "supports_paged_inputs", return_value=True),
            patch.object(indexer, "_paged_logits", return_value=(None, visible)) as dense,
            patch.object(indexer, "_select_candidates"),
            patch.object(indexer, "_topk"),
            patch.object(indexer, "_sparse_select", return_value=scheduled) as sparse,
        ):
            inputs = (query, scale, weights, positions, slots, meta)
            indexer.select_c2_mqa(view, *inputs, context // 2, output, None)
            dense.assert_called_once()
            dense.return_value = (None, visible, None, None)
            for layer in (20, 24, 28):
                indexer.select_c1_mqa((view, view), "source", layer, layer == 20, 8, *inputs, context, shared)
        self.assertIs(shared.flashmla_c1_plan[1], scheduled)
        self.assertEqual(dense.call_count, 2)
        for call in dense.call_args_list:
            self.assertIs(call.args[1], query)
            self.assertIs(call.args[5], slots)
        self.assertEqual(sparse.call_count, 2)
        self.assertIs(sparse.call_args.args[1], query)
        self.assertIs(sparse.call_args.args[5], scheduled)

    def test_prefill_and_decode_select_shared_topk(self):
        prefix = "model.layers.0.self_attn.indexer.k_cache"
        positions = torch.tensor([7])
        shared = SimpleNamespace(topk_indices=torch.zeros(2, 512, dtype=torch.int32), topk_lengths=None)
        output = shared.topk_indices[: positions.numel()]
        attn = SimpleNamespace(shared_state=shared, indexer=SimpleNamespace(mqa_context=16384, select_projected=Mock()))
        swa = SimpleNamespace(
            num_actual_reqs=1,
            num_decodes=1,
            num_prefills=0,
            flat_slot_mapping=positions,
            flashmla_mqa_plans=None,
            causal=True,
            num_actual_tokens=1,
        )
        cache = SimpleNamespace(max_cache_seq_len=8, storage_block_size=64)
        metadata = SimpleNamespace(swa=swa, indexer=SimpleNamespace(cache=cache))
        query = torch.zeros(1, 32, 64, dtype=torch.uint8)
        prepared = dsa_v41.DeepseekV41PreparedIndexer(
            query=query,
            quantized_query=query,
            query_scale=torch.ones(1, 32, 4, dtype=torch.uint8),
            weights=torch.ones(1, 32),
        )
        raw = torch.zeros(2, 64 * 68, dtype=torch.uint8)
        planes = raw[:, : 64 * 64].view(2, 64, 1, 64), raw[:, 64 * 64 :].view(2, 64, 1, 4)
        context = SimpleNamespace(
            no_compile_layers={prefix: SimpleNamespace(kv_cache=planes)},
            cudagraph_runtime_mode=dsa_v41.CUDAGraphMode.NONE,
        )
        impl = dsa_v41.AscendDSAV41Impl.__new__(dsa_v41.AscendDSAV41Impl)
        impl.use_deepselect_indexer = True
        impl.index_k_source_prefix = prefix
        impl.topology = SimpleNamespace(candidate_block_size=8)
        for ratio, prefills in ((1, 0), (2, 0), (1, 1), (2, 1)):
            with self.subTest(ratio=ratio, prefills=prefills):
                swa.num_prefills = prefills
                swa.num_decodes = 1 - prefills
                impl.role = SimpleNamespace(
                    has_long_context=True,
                    is_index_source=True,
                    compress_ratio=ratio,
                    layer_idx=0,
                    is_candidate_source=ratio == 1,
                    uses_candidate_filter=False,
                )
                with (
                    patch.object(dsa_v41, "get_forward_context", return_value=context),
                    patch.object(dsa_v41, "uses_a5_packed_cache", return_value=True),
                    patch.object(indexer, "select_c1_mqa", autospec=True, return_value=output) as c1,
                    patch.object(indexer, "select_c2_mqa", autospec=True, return_value=output) as c2,
                ):
                    selected = impl._select_sparse_indices(attn, positions, metadata, prepared_indexer=prepared)
                self.assertIs(selected, output)
                if ratio == 1:
                    c1.assert_called_once()
                    self.assertIs(c1.call_args.args[-1], shared)
                    self.assertIs(c1.call_args.args[9], None if prefills else positions)
                    c2.assert_not_called()
                else:
                    c2.assert_called_once()
                    self.assertIs(c2.call_args.args[5], None if prefills else positions)
                    passed_output = c2.call_args.args[-2]
                    self.assertEqual(passed_output.shape, output.shape)
                    self.assertEqual(passed_output.data_ptr(), output.data_ptr())
                    c1.assert_not_called()
                attn.indexer.select_projected.assert_not_called()

    def test_mixed_eager_mqa_requires_live_rows(self):
        impl = dsa_v41.AscendDSAV41Impl.__new__(dsa_v41.AscendDSAV41Impl)
        impl.use_deepselect_indexer = True
        # The runner reclassifies an existing prompt's one-token tail as decode.
        common = SimpleNamespace(
            is_prefilling=torch.tensor([False, True]),
            query_start_loc_cpu=torch.tensor([0, 1, 2049], dtype=torch.int32),
        )
        dec, dt, pre, pt = dsa_v41._request_counts(common, 2)
        self.assertEqual((dec, dt, pre, pt), (1, 1, 1, 2048))
        swa = SimpleNamespace(
            num_reqs=2,
            num_actual_reqs=2,
            num_decodes=dec,
            num_decode_tokens=dt,
            num_prefills=pre,
            num_prefill_tokens=pt,
            num_input_tokens=2049,
            num_actual_tokens=2049,
            flashmla_mqa_plans=None,
            causal=True,
        )
        cache = SimpleNamespace(max_cache_seq_len=4097)
        metadata = SimpleNamespace(swa=swa, indexer=SimpleNamespace(cache=cache))
        prepared = SimpleNamespace(quantized_query=torch.empty(2049, 1))
        context = SimpleNamespace(cudagraph_runtime_mode=dsa_v41.CUDAGraphMode.NONE)
        with (
            patch.object(dsa_v41, "get_forward_context", return_value=context),
            patch.object(dsa_v41, "uses_a5_packed_cache", return_value=True) as packed,
        ):
            self.assertTrue(impl._can_use_mqa(prepared, metadata))
            for field, value in (
                ("num_reqs", 3),
                ("num_actual_reqs", 3),
                ("num_input_tokens", 2056),
                ("num_decode_tokens", 0),
                ("num_prefill_tokens", 2047),
                ("flashmla_mqa_plans", {"source": object()}),
                ("causal", False),
            ):
                with self.subTest(field=field), patch.object(swa, field, value):
                    self.assertFalse(impl._can_use_mqa(prepared, metadata))
            with patch.object(prepared, "quantized_query", torch.empty(2056, 1)):
                self.assertFalse(impl._can_use_mqa(prepared, metadata))
            with patch.object(context, "cudagraph_runtime_mode", dsa_v41.CUDAGraphMode.FULL):
                self.assertFalse(impl._can_use_mqa(prepared, metadata))
            with patch.object(impl, "use_deepselect_indexer", False):
                self.assertFalse(impl._can_use_mqa(prepared, metadata))
            packed.return_value = False
            self.assertFalse(impl._can_use_mqa(prepared, metadata))

    def test_graph_registers_indexer_task_once_without_context_parallelism(self):
        builder = dsa_v41.AscendDSAV41IndexerMetadataBuilder.__new__(dsa_v41.AscendDSAV41IndexerMetadataBuilder)
        text = dict(
            compress_ratios=[2],
            num_hidden_layers=1,
            index_source_layer_ids=[0],
            candidate_source_layer_id=-1,
            index_n_heads=32,
            index_topk=512,
        )
        parallel = SimpleNamespace(
            pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
        )
        builder.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=16384, hf_text_config=text),
            parallel_config=parallel,
            cache_config=SimpleNamespace(block_size=128),
            kernel_config=SimpleNamespace(sparse_indexer_topk_backend="deep_select"),
        )
        builder._device_metadata_tasks = ()
        positions = torch.tensor([7])
        metadata = {
            "layer.swa_cache": SimpleNamespace(
                positions=positions, flat_slot_mapping=positions, flashmla_mqa_plans=None
            ),
            "layer.indexer.k_cache": SimpleNamespace(
                global_metadata=None,
                num_input_tokens=1,
                num_reqs=1,
                query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                cache_seq_lens=torch.tensor([4], dtype=torch.int32),
                block_table=torch.tensor([[0]], dtype=torch.int32),
                compress_ratio=2,
                storage_block_size=64,
            ),
        }
        for in_graph, pcp, dcp, should_register in (
            (True, 1, 1, True),
            (False, 1, 1, False),
            (True, 2, 1, False),
            (True, 1, 2, False),
        ):
            with self.subTest(in_graph=in_graph, pcp=pcp, dcp=dcp):
                builder._device_metadata_in_graph = in_graph
                parallel.prefill_context_parallel_size, parallel.decode_context_parallel_size = pcp, dcp
                prepared_ids: set[int] = set()
                with (
                    patch.object(utils, "_has_deepgemm_mqa", return_value=True),
                    patch.object(utils, "_supports_deepselect_outputs", return_value=True),
                ):
                    for _ in range(2):
                        builder.prepare_step_metadata(metadata, ["layer.indexer.k_cache"], 1, prepared_ids)
                tasks = builder.take_device_metadata_tasks()
                expected = [(dsa_v41.DeviceMetadataStage.INDEXER, id(builder))] if should_register else []
                self.assertEqual([(task.stage, task.group_id) for task in tasks], expected)
