# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from vllm.config import CUDAGraphMode
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_ascend import platform
from vllm_ascend.models.deepseek_v41 import operator_backend
from vllm_ascend.models.deepseek_v41.cache_config import resolve_packed_kv_format
from vllm_ascend.models.deepseek_v41.flashinfer import mla, runtime


def _make_sparse_mla_op(*, with_ori_topk_length: bool = True):
    if with_ori_topk_length:

        def op(
            q,
            ori_kv,
            cmp_kv,
            indices,
            ori_block_table,
            cmp_block_table,
            cu_q,
            cu_ori,
            cu_cmp,
            kv_indptr,
            ori_lens,
            cmp_lens,
            cmp_topk_length,
            sinks,
            *,
            ori_topk_length=None,
            cmp_ratio=1,
            ori_mask_mode=4,
            cmp_mask_mode=0,
            ori_win_left=127,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_BBND",
            softmax_scale=1.0,
            backend="catlass_dsl",
            return_softmax_lse=False,
        ):
            return q, None

        return op

    def legacy_op(
        q,
        ori_kv,
        cmp_kv,
        indices,
        ori_block_table,
        cmp_block_table,
        cu_q,
        cu_ori,
        cu_cmp,
        kv_indptr,
        ori_lens,
        cmp_lens,
        cmp_topk_length,
        sinks,
        *,
        cmp_ratio=1,
        ori_mask_mode=4,
        cmp_mask_mode=0,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        softmax_scale=1.0,
        backend="catlass_dsl",
        return_softmax_lse=False,
    ):
        return q, None

    return legacy_op


class TestFlashInferSelection(TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            model_config=SimpleNamespace(
                architectures=["DeepseekV41ForCausalLM"],
                hf_config=SimpleNamespace(model_type="deepseek_v41"),
                hf_text_config=SimpleNamespace(num_attention_heads=64, sliding_window=128),
                max_model_len=131072,
                enforce_eager=False,
            ),
            attention_config=SimpleNamespace(backend=AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                pipeline_parallel_size=1,
                tensor_parallel_size=1,
                worker_cls="test",
            ),
            cache_config=SimpleNamespace(cache_dtype="auto", swa_bounded_replay=False),
            compilation_config=None,
            observability_config=None,
            scheduler_config=SimpleNamespace(max_num_batched_tokens=4096, max_num_seqs=256),
            speculative_config=None,
            kv_transfer_config=None,
        )
        runtime.load_sparse_mla.cache_clear()
        self.addCleanup(runtime.load_sparse_mla.cache_clear)

    def _setup_platform(self, *, recompute=False):
        scheduler = SimpleNamespace(
            recompute_scheduler_enable=recompute,
            dyntra_lb_config=SimpleNamespace(enabled=False),
            decoder_append_prefill_enable=False,
            batch_job_sched_config=SimpleNamespace(enabled=False),
            enable_balance_scheduling=False,
        )
        with patch.object(platform, "_force_fx_aot_cache"), patch.object(platform, "refresh_block_size"):
            platform._fix_incompatible_config(self.config)
            platform._setup_worker_and_scheduler(self.config, SimpleNamespace(scheduler_config=scheduler))

    def test_existing_routes_never_require_flashinfer(self):
        for backend in (None, AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41):
            self.config.attention_config.backend = backend
            with (
                self.subTest(backend=backend),
                patch.object(runtime, "import_module", side_effect=AssertionError("unexpected FlashInfer import")),
                patch("vllm_ascend.device.device_op.DeviceOperator.get_dsv41_packed_cache_ops") as original,
            ):
                self._setup_platform()
                self.assertIs(self.config.attention_config.backend, backend)
                self.assertIs(operator_backend.resolve_packed_cache_ops_cls(self.config), original.return_value)
                self.assertIs(operator_backend.resolve_packed_cache_ops(self.config), original.return_value)

    def test_explicit_route_and_missing_wheel(self):
        with (
            patch.object(runtime, "uses_a5_packed_cache", return_value=True),
            patch.object(runtime, "import_module", side_effect=ImportError),
            self.assertRaisesRegex(RuntimeError, "flashinfer-ascend-a5"),
        ):
            self._setup_platform()
        with (
            patch.object(runtime, "load_sparse_mla"),
            patch.object(runtime, "uses_a5_packed_cache", return_value=True),
        ):
            self._setup_platform()
        with patch.object(
            mla.FlashInferPackedCacheOps, "__init__", side_effect=AssertionError("unexpected backend instantiation")
        ):
            backend_cls = operator_backend.resolve_packed_cache_ops_cls(self.config)
        assert backend_cls is mla.FlashInferPackedCacheOps
        self.assertFalse(backend_cls.uses_a5_smla_metadata)
        self.assertTrue(backend_cls.needs_graph_replay_window_buffer)
        backend = operator_backend.resolve_packed_cache_ops(self.config)
        assert isinstance(backend, mla.FlashInferPackedCacheOps)
        self.assertIs(backend.kv_format, resolve_packed_kv_format(self.config))
        self.assertEqual(
            {name for name, enabled in vars(backend.capabilities).items() if enabled}, {"mla", "qli", "qsli"}
        )
        with self.assertRaises(FrozenInstanceError):
            backend.capabilities.qli = True
        self.assertIsNone(backend.prepare_weights(None))
        self.assertIsNone(backend.run_prolog(None, None, None, None, None))
        self.assertIsNone(backend.run_epilogue(None, None, None, None))
        self.assertIsNone(backend.run_indexer(None, None, None, None, None, sparse=False))
        self.assertIsNone(backend.run_indexer(None, None, None, None, None, sparse=True))
        self.assertIsNone(backend.run_compressor(None, None, None))

    def test_bounded_replay_accepts_general_tp_and_sliding_window(self):
        self.config.cache_config.swa_bounded_replay = True
        self.config.parallel_config.tensor_parallel_size = 2
        text = self.config.model_config.hf_text_config
        text.num_attention_heads = 64
        text.sliding_window = 256
        module = SimpleNamespace(mixed_quant_sparse_flash_mla=_make_sparse_mla_op(with_ori_topk_length=True))
        with (
            patch.object(runtime, "uses_a5_packed_cache", return_value=True),
            patch.object(runtime, "import_module", return_value=module),
        ):
            runtime.validate_flashinfer_config(self.config)
            self._setup_platform()
            self.config.speculative_config = SimpleNamespace(method="dspark")
            runtime.validate_flashinfer_config(self.config)

    def test_only_reachable_graph_rows_count_towards_the_limit(self):
        config = self.config
        config.scheduler_config.max_num_batched_tokens = 32768
        config.scheduler_config.max_num_seqs = 4096
        config.uniform_decode_query_len = 5
        config.get_decode_cudagraph_query_lens = lambda q: {q: config.scheduler_config.max_num_seqs}
        compilation = config.compilation_config = SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            prefill_cudagraph_capture_token_sizes=[32768],
            decode_cudagraph_capture_request_sizes=[3277],
            max_cudagraph_capture_size=32768,
            max_decode_cudagraph_capture_tokens=16384,
        )
        with patch.object(runtime, "uses_a5_packed_cache", return_value=True), patch.object(runtime, "load_sparse_mla"):
            # The decode budget clips the last request bucket. The prefill grid is inactive.
            runtime.validate_flashinfer_config(config)
            compilation.max_decode_cudagraph_capture_tokens = 16385
            with self.assertRaisesRegex(ValueError, "16385"):
                runtime.validate_flashinfer_config(config)
            config.uniform_decode_query_len = 6
            config.speculative_config = SimpleNamespace(
                method="dspark",
                enforce_eager=False,
                prefill_context_kv_only=False,
                speculator_config=SimpleNamespace(num_query_tokens=5),
            )
            with self.assertRaisesRegex(ValueError, "16385"):
                runtime.validate_flashinfer_config(config)
            config.speculative_config.enforce_eager = True
            runtime.validate_flashinfer_config(config)
            compilation.cudagraph_mode = CUDAGraphMode.FULL
            compilation.splitting_ops_contain_attention = lambda: False
            runtime.validate_flashinfer_config(config)
            compilation.splitting_ops_contain_attention = lambda: True
            with self.assertRaisesRegex(ValueError, "32768"):
                runtime.validate_flashinfer_config(config)
            compilation.cudagraph_mode = CUDAGraphMode.PIECEWISE
            with self.assertRaisesRegex(ValueError, "32768"):
                runtime.validate_flashinfer_config(config)
            compilation.prefill_cudagraph_capture_token_sizes = [16384]
            runtime.validate_flashinfer_config(config)
            compilation.cudagraph_mode = CUDAGraphMode.NONE
            runtime.validate_flashinfer_config(config)

    def test_load_sparse_mla_requires_ori_topk_length_abi(self):
        updated_op = _make_sparse_mla_op(with_ori_topk_length=True)
        updated_module = SimpleNamespace(mixed_quant_sparse_flash_mla=updated_op)
        with (
            patch.object(runtime, "import_module", return_value=updated_module),
            patch.object(runtime, "uses_a5_packed_cache", return_value=True),
        ):
            self.assertIs(runtime.load_sparse_mla(), updated_op)
            runtime.validate_flashinfer_config(self.config)

        runtime.load_sparse_mla.cache_clear()
        legacy_module = SimpleNamespace(mixed_quant_sparse_flash_mla=_make_sparse_mla_op(with_ori_topk_length=False))
        with (
            patch.object(runtime, "import_module", return_value=legacy_module),
            patch.object(runtime, "uses_a5_packed_cache", return_value=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "ori_topk_length"):
                runtime.load_sparse_mla()
            with self.assertRaisesRegex(RuntimeError, "ori_topk_length"):
                self._setup_platform()

    def test_reject_incompatible_configuration_before_import(self):
        with (
            patch.object(runtime, "uses_a5_packed_cache", return_value=False),
            self.assertRaisesRegex(ValueError, "Ascend 950"),
        ):
            runtime.validate_flashinfer_config(self.config)
        with patch.object(runtime, "uses_a5_packed_cache", return_value=True):
            for field in (
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
                "pipeline_parallel_size",
            ):
                setattr(self.config.parallel_config, field, 2)
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "PCP=DCP=PP=1"):
                    runtime.validate_flashinfer_config(self.config)
                setattr(self.config.parallel_config, field, 1)
            self.config.kv_transfer_config = SimpleNamespace(kv_connector="AscendStoreConnector")
            with self.assertRaisesRegex(ValueError, "MooncakeConnectorV2"):
                runtime.validate_flashinfer_config(self.config)
            self.config.kv_transfer_config = SimpleNamespace(
                kv_connector="MooncakeConnectorV2", kv_connector_extra_config={"use_layerwise": True}
            )
            with self.assertRaisesRegex(ValueError, "MooncakeConnectorV2"):
                runtime.validate_flashinfer_config(self.config)
            self.config.kv_transfer_config = SimpleNamespace(
                kv_connector="MooncakeConnectorV2", kv_connector_extra_config={}
            )
            with patch.object(runtime, "load_sparse_mla"):
                runtime.validate_flashinfer_config(self.config)
                self.config.kv_transfer_config.kv_connector_module_path = "third_party.connector"
                with self.assertRaisesRegex(ValueError, "built-in pull-mode"):
                    runtime.validate_flashinfer_config(self.config)


class TestFlashInferWriter(TestCase):
    def test_packed_rows_in_strided_pages(self):
        slots = torch.tensor([3, -1, 5, 6])
        values = torch.zeros(4, 512, dtype=torch.bfloat16)
        for kind, size, group, algorithm in (("win", 512, 32, 1), ("cmp", 256, 16, 3)):
            scales = 512 // group
            pages = torch.zeros(2, 4, 1, size + scales, dtype=torch.uint8)[:, :3]
            data = torch.full((4, size), 13, dtype=torch.uint8)
            scale = torch.full((4, scales // 2, 2), 23, dtype=torch.uint8)
            with (
                self.subTest(kind=kind),
                patch.object(mla.torch_npu, "npu_dynamic_mx_quant", return_value=(data, scale), create=True) as quant,
                patch("vllm_ascend.hisparse.cache_ops.scatter_packed_kv") as scatter,
            ):
                mla.write_attention_cache(pages, slots, values, kind=kind)
                self.assertEqual(quant.call_args.kwargs["scale_alg"], algorithm)
                self.assertEqual(quant.call_args.kwargs["block_size"], group)
                payload, scale_bytes, target, physical_slots = scatter.call_args.args
                self.assertEqual(target.data_ptr(), pages.data_ptr())
                self.assertEqual(target.shape, pages.squeeze(-2).shape)
                self.assertEqual(target.stride(0), pages.stride(0))
                torch.testing.assert_close(physical_slots, slots)
                torch.testing.assert_close(payload, data)
                torch.testing.assert_close(scale_bytes, scale.flatten(1))

    def test_wrong_cache_rejected_before_write(self):
        for kind, width in (("win", 544), ("cmp", 320), ("win", 288)):
            cache = torch.empty(1, 128, 1, width, dtype=torch.uint8)
            with self.subTest(kind=kind, width=width), self.assertRaisesRegex(ValueError, "uint8 KV pages"):
                mla.write_attention_cache(cache, torch.tensor([0]), torch.zeros(1, 512), kind=kind)


class TestFlashInferSparseMLA(TestCase):
    def setUp(self):
        self.backend = mla.FlashInferPackedCacheOps(SimpleNamespace())
        self.q = torch.zeros(3, 64, 512, dtype=torch.bfloat16)
        self.cache = torch.empty(2, 128, 1, 528, dtype=torch.uint8)
        self.swa = SimpleNamespace(
            num_reqs=2,
            block_table=torch.tensor([[1], [0]], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
            seq_lens=torch.tensor([7, 11], dtype=torch.int32),
            positions=torch.tensor([5, 6, 10]),
            ori_mask_mode=4,
            # A replay floor can shorten the window without changing absolute positions.
            ori_topk_length=torch.tensor([[3], [4], [8]], dtype=torch.int32),
        )
        self.metadata = SimpleNamespace(swa=self.swa, attention=None, positions=self.swa.positions)

    def _run(self, long_cache=None, indices=None, lengths=None):
        output = torch.ones_like(self.q)
        op = Mock(return_value=(output, None))
        with patch.object(mla, "load_sparse_mla", return_value=op) as load:
            result = self.backend.run_sparse_mla(
                self.q,
                self.cache,
                long_cache,
                self.metadata,
                indices,
                window_size=128,
                sinks=torch.zeros(64),
                softmax_scale=512**-0.5,
                compressed_lengths=lengths,
            )
        self.assertIs(result, output)
        load.assert_called_once_with()
        return op.call_args

    def test_swa_and_draft_windows(self):
        for draft in (False, True):
            with self.subTest(draft=draft):
                self.swa.ori_mask_mode = 0 if draft else 4
                args, kwargs = self._run()
                self.assertIsNone(args[2])
                self.assertEqual(args[6].tolist(), [0, 2, 3])
                self.assertEqual(args[10].tolist(), [7, 11])
                self.assertEqual(self.swa.positions.tolist(), [5, 6, 10])
                self.assertEqual(self.swa.ori_topk_length.tolist(), [[3], [4], [8]])
                self.assertEqual(kwargs["ori_mask_mode"], 5 if draft else 4)
                self.assertEqual(kwargs["ori_win_left"], 128 if draft else 127)
                self.assertEqual(kwargs["ori_win_right"], 0)
                if draft:
                    self.assertIsNone(kwargs.get("ori_topk_length"))
                else:
                    torch.testing.assert_close(kwargs["ori_topk_length"], self.swa.ori_topk_length)

    def test_ordinary_window_omits_ori_topk_length(self):
        self.swa.ori_topk_length = None
        args, kwargs = self._run()
        self.assertNotIn("ori_topk_length", kwargs)
        self.assertEqual(args[7].tolist(), [0, 7, 18])

    def test_run_sparse_mla_does_not_import_private_catlass_kernels(self):
        runtime.load_sparse_mla.cache_clear()
        self.addCleanup(runtime.load_sparse_mla.cache_clear)
        self.assertFalse(hasattr(self.backend, "runtime"))
        imported: list[str] = []
        op = _make_sparse_mla_op(with_ori_topk_length=True)

        def fake_import(name: str):
            imported.append(name)
            if name != "flashinfer.deepseek_v4_1":
                raise AssertionError(f"unexpected private module import: {name}")
            return SimpleNamespace(mixed_quant_sparse_flash_mla=op)

        with patch.object(runtime, "import_module", side_effect=fake_import):
            result = self.backend.run_sparse_mla(
                self.q,
                self.cache,
                None,
                self.metadata,
                None,
                window_size=128,
                sinks=torch.zeros(64),
                softmax_scale=512**-0.5,
            )
        torch.testing.assert_close(result, self.q)
        self.assertEqual(imported, ["flashinfer.deepseek_v4_1"])

    def test_query_row_limit_is_per_call(self):
        self.swa.ori_topk_length = None
        self.swa.seq_lens = torch.tensor([131072, 1], dtype=torch.int32)
        self.swa.query_start_loc = torch.tensor([0, 16383, 16384], dtype=torch.int32)
        q = torch.empty(16384, 1, 512, dtype=torch.bfloat16)
        kwargs = dict(window_size=128, sinks=torch.zeros(1), softmax_scale=0.1)
        with patch.object(mla, "load_sparse_mla", return_value=Mock(return_value=(q, None))) as load:
            self.assertIs(self.backend.run_sparse_mla(q, self.cache, None, self.metadata, None, **kwargs), q)
            for rows in (0, 16385):
                with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "query rows"):
                    self.backend.run_sparse_mla(
                        q[:1].expand(rows, -1, -1), self.cache, None, self.metadata, None, **kwargs
                    )
            load.return_value.assert_called_once()

    def test_uncompacted_c1_masks_empty_graph_rows(self):
        self.swa.seq_lens[1] = 0
        self.swa.positions[-1] = 0
        self.swa.ori_topk_length = None
        self.metadata.attention = SimpleNamespace(
            block_table=self.swa.block_table, compress_ratio=1, cache_seq_lens=self.swa.seq_lens
        )
        indices = torch.zeros(3, 1, dtype=torch.int32)
        long_cache = torch.empty(2, 128, 1, 288, dtype=torch.uint8)
        args, _ = self._run(long_cache, indices)
        self.assertEqual(args[3].tolist(), [[0], [0], [-1]])
        self.assertFalse(indices.any())

    def test_csa_sanitizes_sentinels_and_respects_compaction(self):
        self.metadata.attention = SimpleNamespace(
            block_table=torch.tensor([[0], [1]], dtype=torch.int32),
            compress_ratio=2,
            cache_seq_lens=torch.tensor([3, 5], dtype=torch.int32),
        )
        long_cache = torch.empty(2, 64, 1, 288, dtype=torch.uint8)
        sentinel = torch.iinfo(torch.int32).max
        selected = torch.tensor([[0, 2, sentinel], [sentinel, -1, -1], [1, 3, 4]], dtype=torch.int32)
        for compacted in (True, False):
            with self.subTest(compacted=compacted):
                lengths = torch.tensor([[2], [0], [3]], dtype=torch.int32) if compacted else None
                indices = selected.clone()
                args, kwargs = self._run(long_cache, indices, lengths)
                torch.testing.assert_close(indices, selected)
                self.assertEqual(kwargs["cmp_ratio"], 2)
                self.assertEqual(kwargs["cmp_mask_mode"], 0 if compacted else 3)
                self.assertEqual(args[3].tolist(), [[0, 2, -1], [-1, -1, -1], [1, 3, 4]])
                self.assertEqual(args[11].tolist(), [3, 5])
                if compacted:
                    self.assertEqual(args[12].tolist(), [2, 0, 3])
                else:
                    self.assertIsNone(args[12])

    def test_ori_lens_keeps_dummy_requests_zero_and_lifts_short_live_requests(self):
        self.q = torch.zeros(24, 64, 512, dtype=torch.bfloat16)
        self.swa.num_reqs = 4
        self.swa.block_table = torch.tensor([[0], [1], [0], [0]], dtype=torch.int32)
        # MTP=5 padded batch: req 0 has seq_lens >= q_len, req 1 has 0 < seq_lens < q_len,
        # and reqs 2-3 are FULL-graph/FIA dummy requests with seq_lens == 0 and dummy span 6.
        self.swa.query_start_loc = torch.tensor([0, 6, 12, 18, 24], dtype=torch.int32)
        self.swa.seq_lens = torch.tensor([18, 2, 0, 0], dtype=torch.int32)
        self.swa.positions = torch.cat(
            [
                torch.arange(12, 18, dtype=torch.int64),
                torch.arange(0, 6, dtype=torch.int64),
                torch.zeros(12, dtype=torch.int64),
            ]
        )
        self.swa.ori_topk_length = torch.cat(
            [
                torch.full((6, 1), 18, dtype=torch.int32),
                torch.full((6, 1), 2, dtype=torch.int32),
                torch.zeros((12, 1), dtype=torch.int32),
            ]
        )
        self.metadata.positions = self.swa.positions
        long_cache = torch.empty(2, 64, 1, 288, dtype=torch.uint8)
        indices = torch.zeros(24, 2, dtype=torch.int32)
        compacted_lengths = torch.cat(
            [
                torch.full((12, 1), 2, dtype=torch.int32),
                torch.zeros((12, 1), dtype=torch.int32),
            ]
        )

        cases = (
            ("swa_only", None, None, None),
            ("csa_compacted", long_cache, indices, compacted_lengths),
            ("csa_uncompacted", long_cache, indices, None),
        )
        for name, cmp_cache, cmp_indices, cmp_lengths in cases:
            with self.subTest(case=name):
                if cmp_cache is None:
                    self.metadata.attention = None
                else:
                    self.metadata.attention = SimpleNamespace(
                        block_table=self.swa.block_table,
                        compress_ratio=2,
                        cache_seq_lens=torch.tensor([9, 1, 0, 0], dtype=torch.int32),
                    )
                args, _ = self._run(
                    cmp_cache,
                    None if cmp_indices is None else cmp_indices.clone(),
                    cmp_lengths,
                )
                cu_ori = args[7]
                ori_lens = args[10]
                self.assertEqual(ori_lens.dtype, torch.int32)
                self.assertEqual(cu_ori.dtype, torch.int32)
                self.assertEqual(ori_lens.tolist(), [18, 6, 0, 0])
                self.assertEqual(cu_ori.tolist(), [0, 18, 24, 24, 24])
                self.assertEqual((cu_ori[1:] - cu_ori[:-1]).tolist(), [18, 6, 0, 0])
                if cmp_cache is not None:
                    self.assertEqual(args[11].tolist(), [9, 1, 0, 0])
                    self.assertEqual(args[8].tolist(), [0, 9, 10, 10, 10])
                    if cmp_lengths is None:
                        self.assertEqual(args[3][12:].tolist(), [[-1, -1]] * 12)
                    else:
                        self.assertEqual(args[12][12:].tolist(), [0] * 12)
