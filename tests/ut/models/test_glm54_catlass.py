# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from weakref import ref

import torch
from vllm.config import KVTransferConfig

from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.models.glm54 import catlass
from vllm_ascend.models.glm54.attention import Glm54HiSparseImpl, Glm54SFAImpl
from vllm_ascend.models.glm54.hisparse import make_two_bank_attention


class TestGlm54Catlass(unittest.TestCase):
    def setUp(self):
        self.query = torch.ones(3, 8, 512, dtype=torch.bfloat16)
        self.rope = torch.full((3, 8, 64), 2, dtype=torch.bfloat16)
        self.history = torch.zeros(2, 2, 128, 656, dtype=torch.float8_e4m3fn)[:, 1]
        self.slots = torch.full((3, 2048), -1, dtype=torch.int32)
        self.slots[0, :4] = torch.tensor([127, -1, 128, 128])
        self.slots[1, 0] = 1
        self.window = torch.zeros(4, 128, 1, 656, dtype=torch.float8_e4m3fn)
        self.table = torch.tensor([[0, 3]], dtype=torch.int32)
        self.meta = SimpleNamespace(
            num_prefills=0,
            num_decode_tokens=3,
            c8_overlap=True,
            pcp_partitioned=False,
            req_id_per_token=torch.tensor([0, 0, 1], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
            seq_lens=torch.tensor([129], dtype=torch.int32),
        )

    @patch.object(catlass, "_supported_query", return_value=True)
    def test_both_passes_keep_physical_rows_and_causal_window(self, _):
        result = torch.ones(3, 64, 512, dtype=torch.bfloat16)
        impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
        impl.c8_cache_dtype = self.history.dtype
        impl.scale = 0.0625
        impl.has_kv_reuse_cache = True
        impl._qsfa_op = Mock(return_value=(result, None))
        impl._qsmla_csa_op = Mock(return_value=(result, None))
        first = impl._attention_physical(self.query, self.rope, self.history, self.slots, lengths=(1, 1))
        torch.testing.assert_close(first, self.query)
        (query, kv, indices, pages, lengths), kwargs = impl._qsfa_op.call_args
        self.assertEqual(kv.data_ptr(), self.history.data_ptr())
        self.assertEqual(kwargs["sparse_mode"], 0)
        self.assertEqual(kwargs["softmax_scale"], impl.scale)
        self.assertEqual(kwargs["backend"], "catlass_dsl")
        torch.testing.assert_close(query[:, :8], torch.cat((self.query, self.rope), dim=-1))
        self.assertEqual(pages[0, :4].tolist(), [0, -1, 2, 2])
        self.assertEqual(indices[0, :4].tolist(), [127, 255, 256, 384])
        self.assertEqual(lengths.tolist(), [2048 * 128] * 3)

        attend = make_two_bank_attention(SimpleNamespace(impl=impl), (self.window,), self.meta, self.table, 128)
        later = attend(self.query, self.rope, None)
        torch.testing.assert_close(later[:2], self.query[:2])
        self.assertFalse(later[2].any())
        _, window, main, local_pages, main_pages, selected, ends, used = impl._qsmla_csa_op.call_args.args
        self.assertIs(window, self.window)
        self.assertEqual(main.data_ptr(), kv.data_ptr())
        torch.testing.assert_close(main_pages, pages)
        torch.testing.assert_close(selected, indices)
        self.assertEqual(local_pages.tolist(), [[-1, 0], [0, 3], [-1, -1]])
        self.assertEqual(ends.tolist(), [256, 129, 0])
        self.assertEqual(used.tolist(), [2048 * 128, 2048 * 128, 0])
        self.assertIs(impl._loop_decode_kv[1], self.slots)

    def test_interleaved_partial_page_keeps_layer_offset_and_physical_slots(self):
        # Same stride and page parity as a 40,370-block GLM-5.3 pool.
        storage = torch.zeros(2, 576, 656, dtype=self.history.dtype)
        cache = storage[:, 384:512]
        slots = self.slots.clone()
        slots[0, :5] = torch.tensor([127, 128, 255, -1, 128])
        kv, pages, indices = catlass._history_pages(self.query, cache, slots, False)
        self.assertEqual(kv.shape, (6, 128, 1, 656))
        self.assertEqual(kv.data_ptr(), cache.data_ptr())
        self.assertEqual(pages[0, :5].tolist(), [0, 4, 5, -1, 4])
        self.assertEqual(indices[0, :5].tolist(), [127, 192, 319, 511, 576])
        self.assertEqual(kv[5, 63].data_ptr(), cache[1, 127].data_ptr())
        self.assertEqual(cache.shape, (2, 128, 656))

    def test_hma_page_count_does_not_change_dispatch(self):
        for blocks in (40369, 40370, 40371):
            slab = torch.empty(blocks, 576, 656, dtype=self.history.dtype, device="meta")
            for offset in (0, 128, 256, 384):
                cache = slab[:, offset : offset + 128]
                flat, block, stride, capacity = catlass.c8_storage_view(cache)
                pages = catlass._c8_pages(flat, block, stride)
                self.assertIsNotNone(pages)
                self.assertEqual(pages.storage_offset(), cache.storage_offset())
                self.assertEqual(capacity, blocks * 128)
                self.assertEqual(pages.shape[0], ((blocks - 1) * 576 + 127) // 128 + 1)

    def test_last_token_mapping_is_independent_of_sequence_length(self):
        for length in (4096, 16384, 65536, 131072, 1048576 - 1024, 1048576):
            for delta in (-1, 0, 1):
                last = length + delta - 1
                blocks = last // 128 + 1
                slab = torch.empty(blocks, 576, 656, dtype=self.history.dtype, device="meta")
                cache = slab[:, 384:512]
                slots = self.slots.clone()
                slots[0, :4] = torch.tensor([0, last, -1, blocks * 128])
                flat, block, stride, capacity = catlass.c8_storage_view(cache)
                kv = catlass._c8_pages(flat, block, stride)
                mapped = catlass.map_c8_physical_indices(slots, block, stride, capacity)
                row = mapped[0, 1].item()
                self.assertEqual(row, (last // 128) * 576 + last % 128)
                self.assertLess(row, kv.shape[0] * 128)
                self.assertEqual(mapped[0, 2:4].tolist(), [-1, -1])

    @patch.object(catlass, "_supported_query", return_value=True)
    def test_gather_and_paged_require_backed_final_page(self, _):
        launch = Mock(return_value=self.query)
        gather = catlass.QSFAGather(launch)
        plan = torch.zeros(3, catlass.gather_plan_width(2048), dtype=torch.int32)
        host = torch.zeros(256, 1, 656, dtype=self.history.dtype)
        with patch.object(catlass.torch, "npu", create=True) as npu:
            npu.is_current_stream_capturing.return_value = False
            for offset in (384, 385):
                storage = torch.zeros(2, 576, 656, dtype=self.history.dtype)
                cache = storage[:, offset : offset + 128]
                result = gather(self.query, self.rope, cache, self.slots, plan, host, 0.125)
                history = catlass._history_pages(self.query, cache, self.slots, True)
                if offset == 384:
                    self.assertIsNotNone(result)
                    self.assertEqual(launch.call_args.args[3].data_ptr(), cache.data_ptr())
                    self.assertEqual(history[0].data_ptr(), cache.data_ptr())
                else:
                    self.assertIsNone(result)
                    self.assertIsNone(history)
        launch.assert_called_once()

    def test_refill_selection_is_batch_local(self):
        impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
        impl.index_group_index = 0
        impl._qsfa_op = Mock()
        with patch.object(AscendHiSparseImpl, "forward", side_effect=lambda *args: args[3]) as forward:
            decode = impl.forward("main", None, None, self.meta)
            self.assertFalse(decode.c8_overlap)
            self.assertTrue(self.meta.c8_overlap)
            impl._qsfa_gather = Mock()
            self.assertIs(impl.forward("main", None, None, self.meta), self.meta)
            self.meta.num_prefills = 1
            self.assertFalse(impl.forward("main", None, None, self.meta).c8_overlap)
            self.assertTrue(self.meta.c8_overlap)
            self.assertEqual(forward.call_count, 3)

    @patch.object(catlass, "_supported_query", return_value=True)
    def test_unsupported_layout_and_launch_error(self, _):
        op = Mock(side_effect=RuntimeError("launch failed"))
        args = op, self.query, self.rope, self.history
        self.assertIsNone(catlass.try_qsfa(*args, self.slots[:, :128], False, 0.125))
        impl = SimpleNamespace(_qsmla_csa_op=op)
        self.meta.num_prefills = 1
        self.assertIsNone(
            catlass.try_qsmla_csa(impl, self.query, self.rope, self.slots, self.meta, self.window, self.table, 64)
        )
        op.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "launch failed"):
            catlass.try_qsfa(*args, self.slots, True, 0.125)
        self.assertEqual(op.call_count, 1)

    @patch.object(catlass, "_supported_query", return_value=True)
    def test_gather_reuses_binding_and_retains_original_selection(self, _):
        impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
        impl.index_group_index, impl.scale, impl.has_kv_reuse_cache = 0, 0.0625, True
        result = self.query.clone()
        launch = Mock(return_value=result)
        impl._qsfa_gather = catlass.QSFAGather(launch)
        impl._qsfa_op = Mock()
        bitmap = torch.full((3, 2056), -1, dtype=torch.int32)
        host = torch.zeros(256, 1, 656, dtype=self.history.dtype)
        source, target, counts = self.slots.clone(), self.slots.clone(), torch.IntTensor([2, 0, 0])

        plan = torch.cat([bitmap.flatten(), source.flatten(), target.flatten(), counts]).view(3, -1)

        def run(mapped_host):
            return impl._attention_physical(
                self.query,
                self.rope,
                self.history,
                self.slots,
                lengths=(1, 1),
                indices_are_mapped=True,
                overlap_inputs=(plan, mapped_host),
            )

        with (
            patch.object(catlass.torch, "npu", create=True) as npu,
            patch.object(AscendHiSparseImpl, "_attention_physical", return_value=None) as native,
        ):
            npu.is_current_stream_capturing.return_value = False
            eager = run(host)
            self.assertIsNone(launch.call_args.kwargs["keepalive"])
            torch.testing.assert_close(launch.call_args.args[0], torch.cat((self.query, self.rope), dim=-1))
            npu.is_current_stream_capturing.return_value = True
            launch.return_value = torch.nn.functional.pad(result, (0, 0, 0, 56))
            replay = run(host)
            result.zero_()
            launch.return_value.zero_()
            torch.testing.assert_close(eager, self.query)
            torch.testing.assert_close(replay, self.query)
            args, kwargs = launch.call_args
            self.assertEqual(args[0].shape, (3, 64, 576))
            torch.testing.assert_close(args[0][:, :8], torch.cat((self.query, self.rope), dim=-1))
            self.assertFalse(args[0][:, 8:].any())
            self.assertEqual(args[1:3], (host.data_ptr(), 256))
            self.assertEqual(args[3].data_ptr(), self.history.data_ptr())
            self.assertEqual(args[3].shape, (3, 128, 1, 656))
            self.assertEqual(args[3].dtype, torch.uint8)
            torch.testing.assert_close(args[4], source)
            torch.testing.assert_close(args[5], target)
            torch.testing.assert_close(kwargs["miss_counts"], counts)
            self.assertIsNotNone(kwargs["keepalive"])
            self.assertIs(impl._loop_decode_kv[1], self.slots)
            self.assertTrue(impl._loop_decode_kv[2])
            native.assert_not_called()

            # The resolver has advanced. Never replay it or use paged QSFA on pending misses.
            launch.side_effect = RuntimeError("launch failed")
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                run(host)
            native.assert_not_called()
            self.assertIsNone(run(host[:127]))
            self.assertIsNone(run(host.clone()))
            self.assertEqual(native.call_count, 2)
            torch.testing.assert_close(native.call_args.kwargs["overlap_inputs"][0], bitmap)
            impl._qsfa_op.assert_not_called()

    @patch.object(catlass, "_supported_query", return_value=True)
    def test_gather_capture_releases_launch_tensors_and_keeps_executor(self, _):
        host = torch.zeros(256, 1, 656, dtype=self.history.dtype)
        query = self.query.repeat(1, 8, 1)
        rope = self.rope.repeat(1, 8, 1)
        executor = Mock()
        compiled = ref(executor)
        temporaries: list[ref[torch.Tensor]] = []

        def launch(packed, *args, keepalive, **kwargs):
            out = packed[..., :512].contiguous()
            if keepalive is not None:
                scratch = torch.empty(16)
                temporaries.extend(map(ref, (packed, out, scratch)))
                # Exercise both the flattened and cached launch payloads. Even
                # keeping only the argument tuple can indirectly retain storage.
                inputs = (packed, out, scratch)
                keepalive.append(packed)
                keepalive.extend((out, inputs) if packed.shape[0] == 1 else (out, scratch, *inputs))
                keepalive.extend((compiled(), (packed, scratch)))
            return out

        gather = catlass.QSFAGather(launch)

        def run(rows, binding):
            plan = torch.zeros(rows, catlass.gather_plan_width(2048), dtype=torch.int32)
            return gather(query[:rows], rope[:rows], self.history, self.slots[:rows], plan, binding, 0.0625)

        with patch.object(catlass.torch, "npu", create=True) as npu:
            for rows in (3, 1, 3):
                npu.is_current_stream_capturing.return_value = False
                run(rows, host)
                npu.is_current_stream_capturing.return_value = True
                result = run(rows, host)
                torch.testing.assert_close(result, query[:rows])
                self.assertTrue(all(t() is None for t in temporaries))
            del executor
            self.assertIsNotNone(compiled())
            self.assertEqual(len(gather._graph_executors), 1)
            replacement = host.clone()
            self.assertIsNone(run(3, replacement))
            self.assertIsNone(compiled())
            self.assertIsNone(run(1, replacement))

    @patch.object(catlass, "_supported_query", return_value=True)
    def test_prefetched_follower_uses_resident_qsfa(self, _):
        impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
        impl.index_group_index, impl.scale = 1, 0.0625
        impl._qsfa_op = Mock(return_value=(torch.ones(3, 64, 512, dtype=self.query.dtype), None))
        out = impl._attention_physical(
            self.query,
            self.rope,
            self.history,
            self.slots,
            lengths=(1, 1),
            indices_are_mapped=True,
            overlap_inputs=(Mock(), Mock()),
        )
        torch.testing.assert_close(out, self.query)

    def test_resident_prefill_keeps_short_queries_and_separate_tables(self):
        impl = Glm54SFAImpl.__new__(Glm54SFAImpl)
        impl.scale = 0.125
        impl.topk_indices_buffer = self.slots
        impl._qsfa_op = Mock(return_value=(torch.ones(2, 64, 512), None))
        impl._qsmla_csa_op = Mock(return_value=(torch.full((2, 64, 512), 2.0), None))
        ends = torch.IntTensor([1, 1, 2])
        lengths = torch.IntTensor([129, 0, 1])
        main = torch.IntTensor([[1, 0], [0, 0], [0, 1]])
        window = torch.IntTensor([[0, 2], [0, 0], [1, 0]])
        meta = SimpleNamespace(num_actual_tokens=2, block_table=main, cum_query_lens=ends, seq_lens=lengths)
        history = self.history.unsqueeze(2)
        first = impl._execute_sparse_flash_attention_process(
            self.query, self.rope, (history,), self.slots.unsqueeze(1), meta, ends, lengths
        )
        torch.testing.assert_close(first[:2], torch.ones(2, 8, 512))
        self.assertEqual(first[2].count_nonzero(), 0)
        second = impl._attend_window(
            self.query[:2], self.rope[:2], (history,), (self.window,), meta, SimpleNamespace(block_table=window), 128
        )
        torch.testing.assert_close(second, torch.full((2, 8, 512), 2.0))
        args, kwargs = impl._qsfa_op.call_args
        self.assertIs(args[1], history)
        self.assertEqual(kwargs["sparse_mode"], 3)
        torch.testing.assert_close(args[3], main)
        torch.testing.assert_close(args[4], lengths)
        args, kwargs = impl._qsmla_csa_op.call_args
        self.assertIs(args[1], self.window)
        self.assertIs(args[2], history)
        torch.testing.assert_close(args[3], window)
        torch.testing.assert_close(args[4], main)
        for op in (impl._qsfa_op, impl._qsmla_csa_op):
            args, kwargs = op.call_args
            self.assertEqual(args[0].shape, (2, 64, 576))
            self.assertEqual(kwargs["backend"], "catlass_dsl")
            self.assertEqual(kwargs["cu_seqlens_q"].tolist(), [0, 1, 1, 2])

    def test_only_pure_producers_require_catlass(self):
        impl = Glm54SFAImpl.__new__(Glm54SFAImpl)
        impl.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype="fp8"),
            attention_config=SimpleNamespace(indexer_kv_dtype="mxfp8"),
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
            model_config=SimpleNamespace(enforce_eager=True),
            kv_transfer_config=KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role="kv_both"),
        )
        impl.c8_cache_dtype, impl.num_heads = torch.float8_e4m3fn, 64
        with (
            patch("vllm_ascend.models.glm54.attention._Glm54SFAMixin.__init__", return_value=None),
            patch.object(catlass, "resident_ops", return_value=(Mock(), Mock())) as load,
        ):
            impl.__init__()
            impl.vllm_config.kv_transfer_config = KVTransferConfig(
                kv_connector="MooncakePullConnector", kv_role="kv_producer"
            )
            impl.__init__()
            impl.vllm_config.kv_transfer_config.kv_connector = "MooncakeConnectorV2"
            impl.vllm_config.attention_config.indexer_kv_dtype = "fp8"
            impl.__init__()
            load.assert_not_called()
            impl.vllm_config.attention_config.indexer_kv_dtype = "mxfp8"
            impl.__init__()
            self.assertEqual((impl._qsfa_op, impl._qsmla_csa_op), load.return_value)
            impl.num_heads = 16
            with self.assertRaisesRegex(ValueError, "CATLASS"):
                impl.__init__()

    def test_producer_requires_both_catlass_operators(self):
        with (
            patch("vllm_ascend.models.glm54.flashinfer.catlass_available", return_value=True),
            patch.object(catlass, "load_op", side_effect=lambda name: None if name.startswith("mixed") else Mock()),
            self.assertRaisesRegex(RuntimeError, "CATLASS"),
        ):
            catlass.resident_ops()

    def test_missing_wheel_entry_leaves_other_pass_available(self):
        qsfa = Mock()
        wheel = SimpleNamespace(glm_v5=SimpleNamespace(quant_sparse_flash_attention=qsfa))
        catlass.load_op.cache_clear()
        self.addCleanup(catlass.load_op.cache_clear)
        with patch.dict(sys.modules, {"flashinfer": wheel, "catlass.tla": None}):
            self.assertIsNone(catlass.load_op("quant_sparse_flash_attention"))
        catlass.load_op.cache_clear()
        with patch.dict(sys.modules, {"flashinfer": wheel, "catlass.tla": Mock()}):
            self.assertIsNone(catlass.load_op("mixed_quant_sparse_flash_mla"))
            self.assertIs(catlass.load_op("quant_sparse_flash_attention"), qsfa)

    def test_fp8_loads_available_operators_independently(self):
        def build():
            impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
            impl.c8_cache_dtype, impl.num_heads = torch.float8_e4m3fn, 8
            impl.index_group_index, impl.ascend_hisparse_cache_handle = 0, Mock()
            impl.__init__()
            return impl

        with (
            patch("vllm_ascend.models.glm54.attention._Glm54SFAMixin.__init__", return_value=None),
            patch("vllm_ascend.device.hardware_profile.get_current_hardware_profile") as profile,
            patch.object(catlass, "load_op") as load,
        ):
            profile.return_value.supports.return_value = False
            build()
            load.assert_not_called()
            profile.return_value.supports.return_value = True
            qsfa, csa, gather = Mock(), Mock(), Mock()
            for first, later, fused in [
                (qsfa, csa, gather),
                (qsfa, None, None),
                (None, csa, gather),
                (None, None, None),
            ]:
                load.side_effect = {
                    "quant_sparse_flash_attention": first,
                    "mixed_quant_sparse_flash_mla": later,
                    "mixed_qsfa_gather": fused,
                }.get
                impl = build()
                self.assertIs(impl._qsfa_op, first)
                self.assertIs(impl._qsmla_csa_op, later)
                self.assertIs(impl._qsfa_gather.gather_qsfa_kernel if impl._qsfa_gather else None, fused)

    @patch.object(catlass, "_supported_query", return_value=True)
    def test_paged_prefill_skips_decode_prefix(self, _):
        impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
        impl._qsfa_op = Mock(return_value=(torch.ones(3, 64, 512), None))
        self.meta.num_decodes = self.meta.num_decode_tokens = 1
        self.meta.num_actual_tokens = 4
        self.meta.num_prefills = 2
        self.meta.query_start_loc = torch.IntTensor([0, 1, 3, 4])
        self.meta.seq_lens = torch.IntTensor([501, 129, 23])
        table = torch.IntTensor([[2, 3], [1, 0]])
        impl.scale = 0.125
        out = impl._run_paged_prefill(
            self.query,
            self.rope,
            self.slots,
            self.meta,
            self.meta.query_start_loc[1:],
            self.meta.seq_lens,
            (self.window,),
            table,
        )
        args, kwargs = impl._qsfa_op.call_args
        self.assertEqual(args[0].shape, (3, 64, 576))
        self.assertEqual(out.shape, self.query.shape)
        self.assertEqual(kwargs["sparse_mode"], 3)
        self.assertEqual(kwargs["cu_seqlens_q"].tolist(), [0, 2, 3])
        self.assertEqual(args[4].tolist(), [129, 23])
        self.assertEqual(args[3].tolist(), table.tolist())
        torch.testing.assert_close(args[2], self.slots)
