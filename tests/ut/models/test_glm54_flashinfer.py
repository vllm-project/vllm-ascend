# SPDX-License-Identifier: Apache-2.0
"""GLM Loop contracts at the FlashInfer Ascend wheel boundary."""

import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from vllm_ascend.attention import indexer
from vllm_ascend.attention.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.models.glm54 import flashinfer as fi
from vllm_ascend.models.glm54 import mla_prolog as mla
from vllm_ascend.models.glm54.indexer import Glm54IndexerBackend, Glm54IndexerMetadataBuilder


def _indexer():
    impl = Glm54IndexerBackend.__new__(Glm54IndexerBackend)
    torch.nn.Module.__init__(impl)
    impl.n_head, impl.head_dim, impl.topk_tokens = 32, 128, 2048
    impl.enable_sparse_li_c4 = impl.enable_sparse_li_c8 = False
    impl.enable_sparse_li_mxfp8 = True
    impl.indexer_select = None
    impl.wk_weights_proj = impl.wq_b = Mock()
    impl.pcp_size = 1
    return impl


def _mla_owner():
    return NS(
        kv_cache_dtype="fp8",
        vllm_config=NS(lora_config=None),
        rl_weight_update_enabled=False,
        use_rope=True,
        is_kv_consumer=False,
        enable_sparse_sfa_c8=True,
        sfa_qsfa_tile_size=128,
        sfa_qsfa_k_nope_clip_alpha=None,
        fused_qkv_a_proj=NS(weight_scale=torch.arange(48, dtype=torch.uint8).view(3, 8, 2)),
        q_proj=NS(weight_scale=torch.ones(2, 5, 2, dtype=torch.uint8)),
        q_lora_rank=6,
        weight_dq_scale=torch.ones(6, 6, dtype=torch.uint8),
        weight_dkv_kr_scale=torch.ones(2, 6, dtype=torch.uint8),
        weight_uq_qr_scale=torch.ones(5, 4, dtype=torch.uint8),
    )


def _metadata(slots):
    rows = len(slots)
    ends = torch.tensor([rows], dtype=torch.int32)
    lengths = torch.tensor([129], dtype=torch.int32)
    slots = torch.tensor(slots)
    return indexer.AscendSFAIndexerMetadata(
        num_actual_tokens=rows,
        slot_mapping=slots,
        cache_scatter_indices=torch.stack((slots // 128, slots % 128), dim=1),
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, rows], dtype=torch.int32),
        actual_seq_lengths_query=ends,
        actual_seq_lengths_key=lengths,
        cum_query_lens=ends,
        seq_lens=lengths,
        cos=torch.empty(rows, 64),
        sin=torch.empty(rows, 64),
    )


class TestFlashInferGLM54(unittest.TestCase):
    def test_mxfp8_scatters_before_topk_and_skips_shared_queries(self):
        hidden = torch.zeros(2, 6144, dtype=torch.bfloat16)
        q = torch.empty(2, 32, 128, dtype=torch.float8_e4m3fn)
        qs = torch.empty(2, 32, 2, 2, dtype=torch.float8_e8m0fnu)
        weights = torch.ones(2, 32)
        local = torch.arange(256, dtype=torch.uint8).view(2, 128).view(q.dtype)
        scales = torch.arange(8, dtype=torch.uint8).view(2, 1, 2, 2).view(qs.dtype)
        meta = _metadata([128, 127])

        def scatter(cache, coords, updates):
            for row, pos in enumerate(coords.tolist()):
                cache[tuple(pos)].view(torch.uint8).copy_(updates[row].view(torch.uint8))

        def select(query, query_scale, scores, key, scale, metadata, topk):
            self.assertIs(query_scale, qs)
            self.assertIs(scores, weights)
            self.assertEqual(scale.shape, (2, 128, 1, 2, 2))
            self.assertEqual(scale.data_ptr(), impl.k_cache.kv_cache[1].data_ptr())
            pages, rows = metadata.cache_scatter_indices.T
            torch.testing.assert_close(key.view(torch.uint8)[pages, rows, 0], local.view(torch.uint8))
            torch.testing.assert_close(scale.view(torch.uint8)[pages, rows], scales.view(torch.uint8))
            return key

        for strided in (False, True):
            with self.subTest(strided=strided), patch.object(indexer, "DeviceOperator") as device:
                device.scatter_cache.side_effect = scatter
                impl = _indexer()
                raw = torch.zeros(2, 128 * 132, dtype=torch.uint8)
                key = raw[:, : 128 * 128].view(2, 128, 1, 128).view(q.dtype)
                ks = raw[:, 128 * 128 :].view(2, 128, 1, 4).view(qs.dtype)
                if not strided:
                    key, ks = key.contiguous(), ks.contiguous()
                impl.k_cache = NS(kv_cache=(key, ks))
                impl.indexer_select = select
                impl._forward_q = Mock(return_value=(q.flatten(0, 1), qs, q.shape, weights))
                impl.forward_k = Mock(return_value=(local, scales, weights))
                self.assertIs(impl(hidden, (q, qs), hidden, meta), key)
                ks.view(torch.uint8).zero_()
                self.assertIsNone(impl(hidden, None, hidden, meta, compute_topk=False))
                self.assertEqual(ks[0, 127].view(torch.uint8).tolist(), [[4, 5, 6, 7]])
                impl._forward_q.assert_called_once()
                self.assertEqual(impl.forward_k.call_count, 2)
                self.assertEqual(device.scatter_cache.call_count, 4)

    def test_catlass_requires_fp8_attention_jit_and_dsl(self):
        self.addCleanup(fi.catlass_available.cache_clear)
        config = NS(jit_disabled=Mock(return_value=False))
        with (
            patch.object(fi, "get_current_hardware_profile") as profile,
            patch.dict(sys.modules, {"flashinfer.config": config}),
        ):
            for supported, disabled, installed in (
                (True, False, True),
                (False, False, True),
                (True, True, True),
                (True, False, False),
            ):
                with (
                    self.subTest(supported=supported, disabled=disabled, installed=installed),
                    patch.dict(sys.modules, {"catlass.tla": NS() if installed else None}),
                ):
                    profile.return_value.supports.return_value = supported
                    config.jit_disabled.return_value = disabled
                    fi.catlass_available.cache_clear()
                    self.assertEqual(fi.catlass_available(), supported and not disabled and installed)

    def test_qli_is_automatic_only_for_mxfp8_with_catlass(self):
        def init(backend, source, rope_dim):
            torch.nn.Module.__init__(backend)
            backend.enable_sparse_li_mxfp8 = source.mxfp8

        self.addCleanup(fi.load_qli.cache_clear)
        with (
            patch.object(indexer.AscendSFAIndexerBackend, "__init__", init),
            patch.object(fi, "catlass_available", return_value=True) as available,
            patch.dict(sys.modules, {"flashinfer.attention": NS(quant_lightning_indexer=Mock())}),
        ):
            fi.load_qli.cache_clear()
            self.assertIsInstance(Glm54IndexerBackend(NS(mxfp8=True), 64).indexer_select, fi.QliSelector)
            self.assertIsNone(Glm54IndexerBackend(NS(mxfp8=False), 64).indexer_select)
            available.return_value = False
            fi.load_qli.cache_clear()
            self.assertIsNone(Glm54IndexerBackend(NS(mxfp8=True), 64).indexer_select)

    def test_hisparse_keeps_its_cache_writer_and_physical_page_mapping(self):
        from vllm_ascend.models.glm54.attention import Glm54HiSparseIndexerBackend

        backend = Glm54HiSparseIndexerBackend
        self.assertTrue(Glm54IndexerBackend.supports_fused_cache_store())
        self.assertFalse(backend.supports_fused_cache_store())
        self.assertIs(backend.forward, Glm54IndexerBackend.forward)
        builder = backend.get_builder_cls()
        self.assertTrue(issubclass(builder, Glm54IndexerMetadataBuilder))
        self.assertIs(builder._build, indexer.AscendHiSparseIndexerMetadataBuilder._build)

        impl = backend.__new__(backend)
        impl.enable_sparse_li_mxfp8 = False
        impl.enable_sparse_li_c8 = True
        key = torch.empty(1, 128, dtype=torch.int8)
        scale = torch.ones(1, 1)
        slots, indices = torch.tensor([128]), torch.tensor([[1, 0]])
        with patch.object(indexer.AscendHiSparseIndexerBackend, "write_cache", autospec=True) as write:
            impl.write_cache(key, scale, slots, indices)
            write.assert_called_once_with(impl, key, scale, slots, indices)

    def test_mla_is_automatic_only_for_compatible_layers(self):
        owner = _mla_owner()
        native = Mock()
        with (
            patch.object(mla, "catlass_available", return_value=True) as available,
            patch.object(mla, "_load_kernel", return_value=Mock()) as load,
            patch.object(mla, "prepare_mla_scales", return_value=None),
        ):
            self.assertIsNot(mla.wrap_mla_prolog(owner, native), native)
            available.return_value = False
            self.assertIs(mla.wrap_mla_prolog(owner, native), native)
            available.return_value = True
            owner.kv_cache_dtype = "int8"
            self.assertIs(mla.wrap_mla_prolog(owner, native), native)
            owner.kv_cache_dtype = "fp8"
            owner.vllm_config.lora_config = NS()
            self.assertIs(mla.wrap_mla_prolog(owner, native), native)
            load.assert_called_once_with()

    def test_missing_wheel_entries_keep_native_operators(self):
        loaders = ((fi.load_qli, "flashinfer.attention"), (mla._load_kernel, "flashinfer.attention.mla_prolog_opt"))
        for loader, module in loaders:
            loader.cache_clear()
            self.addCleanup(loader.cache_clear)
            with patch.object(fi, "catlass_available", return_value=True), patch.dict(sys.modules, {module: None}):
                self.assertIsNone(loader())

    def test_mxfp8_cache_keeps_flat_scales_and_delegates_scalar_fp8(self):
        config = NS(
            cache_config=NS(cache_dtype="fp8"),
            model_config=NS(dtype=torch.bfloat16),
            attention_config=NS(indexer_kv_dtype="mxfp8"),
        )
        source = AscendSFAIndexerCacheSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
        impl = _indexer()
        impl.enable_sparse_li_mxfp8 = False
        with patch.object(indexer, "enable_sfa_dcp_replicated_indexer", return_value=False):
            spec = impl._build_cache_spec(source, config)
            self.assertEqual(impl.num_cache_tensors, 2)
            views = spec.split(torch.empty((2, spec.page_size_bytes), dtype=torch.uint8))
            self.assertEqual(tuple(v.shape for v in views), ((2, 128, 1, 128), (2, 128, 1, 4)))
            self.assertEqual(tuple(v.dtype for v in views), (torch.float8_e4m3fn, torch.float8_e8m0fnu))
            self.assertFalse(spec.cache_sparse_li_c4 or spec.cache_sparse_li_c8)
            config.attention_config.indexer_kv_dtype = "fp8"
            impl.enable_sparse_li_c8 = True
            impl.c8_k_cache_dtype, impl.c8_k_scale_cache_dtype = torch.float8_e4m3fn, torch.float32
            scalar = impl._build_cache_spec(source, config)
            self.assertEqual((scalar.scale_dim, scalar.scale_dtype), (1, torch.float32))
            self.assertFalse(impl.enable_sparse_li_mxfp8)

    def test_mxfp8_quantization_preserves_key_and_query_heads(self):
        impl = _indexer()
        for heads in (1, 32):
            x = torch.zeros(2, heads, 128, dtype=torch.bfloat16)
            values = torch.empty(2 * heads, 128, dtype=torch.float8_e4m3fn)
            scales = torch.arange(2 * heads * 4, dtype=torch.uint8).view(-1, 2, 2)
            with patch.object(indexer.torch_npu, "npu_dynamic_mx_quant", create=True, return_value=(values, scales)):
                result, paired = impl._quantize_transformed_li_tensor(x)
            self.assertIs(result, values)
            self.assertEqual(paired.shape, (2, heads, 2, 2))
            self.assertEqual(paired.dtype, torch.float8_e8m0fnu)
            self.assertEqual(paired.data_ptr(), scales.data_ptr())

    def test_qli_graph_requires_safe_warm_shape(self):
        q = torch.empty(2, 32, 128)
        kv = torch.empty(2, 128, 1, 128)
        meta = NS(block_table=torch.empty(2, 1))
        with (
            patch.object(torch, "npu", create=True) as npu,
            patch.object(fi, "can_capture", side_effect=[True, False]),
            patch.object(fi, "select_indices", return_value=q) as select,
        ):
            for safe in (True, False):
                selector = fi.QliSelector()
                args = (q, None, None, kv, kv, meta, 2048)
                npu.is_current_stream_capturing.return_value = True
                self.assertIsNone(selector(*args))
                npu.is_current_stream_capturing.return_value = False
                self.assertIs(selector(*args), q)
                npu.is_current_stream_capturing.return_value = True
                self.assertIs(selector(*args), q if safe else None)
                self.assertIsNone(selector(q[:1], *args[1:]))
            self.assertEqual(select.call_count, 3)

    def test_qli_decode_capture_without_replay_spec(self):
        class SchemaError(Exception):
            pass

        safe = "capture_safe"
        descriptor = NS(graph_capability=safe, graph_param_updates=(), graph_replay=None)
        registry = {"catlass_dsl/attention/quant_lightning_indexer/Ascend950": descriptor}
        runtime = NS(SchemaError=SchemaError, get_global_registry=lambda: registry)
        requirements = Mock(side_effect=SchemaError("missing replay evidence"))
        npu = NS(GraphCapability=NS(CAPTURE_SAFE=safe), graph_requirements=requirements)
        q = torch.empty(2, 32, 128)
        kv = torch.empty(2, 128, 1, 128)
        prefill = torch.empty(4, 32, 128)
        meta = NS(block_table=torch.empty(2, 1))
        self.addCleanup(fi.can_capture.cache_clear)
        with (
            patch.dict(sys.modules, {"flashinfer.npu": npu, "flashinfer.runtime": runtime}),
            patch.object(torch, "npu", create=True) as device,
            patch.object(fi, "select_indices", return_value=q),
        ):
            for capability, updates, spec, allowed in (
                (safe, (), None, True),
                ("not_capturable", (), None, False),
                (safe, ("seq_len",), None, False),
                (safe, (), object(), False),
            ):
                with self.subTest(capability=capability, updates=updates, spec=spec):
                    fi.can_capture.cache_clear()
                    descriptor.graph_capability = capability
                    descriptor.graph_param_updates = updates
                    descriptor.graph_replay = spec
                    selector = fi.QliSelector()
                    args = (q, None, None, kv, kv, meta, 2048)
                    device.is_current_stream_capturing.return_value = False
                    self.assertIs(selector(*args), q)
                    self.assertIs(selector(prefill, *args[1:]), q)
                    device.is_current_stream_capturing.return_value = True
                    self.assertIs(selector(*args), q if allowed else None)
                    self.assertIsNone(selector(prefill, *args[1:]))
                    self.assertIsNone(selector(q, None, None, kv.transpose(1, 3), *args[4:]))

    def test_mxfp8_prefill_keeps_causal_lengths_across_wheel_calls(self):
        meta = NS(
            pcp_partitioned=False,
            query_start_loc=torch.tensor([0, 2, 7, 10], dtype=torch.int32),
            actual_seq_lengths_key=torch.tensor([6, 20, 100], dtype=torch.int32),
            block_table=torch.arange(3, dtype=torch.int32).view(3, 1),
        )
        q = torch.empty(10, 32, 128, dtype=torch.float8_e4m3fn)
        scales = torch.empty(10, 32, 2, 2, dtype=torch.float8_e8m0fnu)
        key = torch.empty(3, 128, 1, 128, dtype=q.dtype)
        ks = torch.empty(3, 128, 1, 2, 2, dtype=scales.dtype)
        parts = torch.arange(10, dtype=torch.int32)[:, None, None].expand(-1, 1, 2048).split(4)
        op = Mock(side_effect=[(part, None) for part in parts])
        with (
            patch.object(fi, "MAX_QLI_ROWS", 4),
            patch.object(fi, "load_qli", return_value=op),
        ):
            out = fi.select_indices(q, scales, torch.zeros(10, 32), key, ks, meta, 2048)
        self.assertEqual(out[:, 0, 0].tolist(), list(range(10)))
        self.assertEqual(op.call_count, 3)
        expected = [
            ([0, 2, 4, 4], [6, 17, 0]),
            ([0, 0, 3, 4], [0, 20, 98]),
            ([0, 0, 0, 2], [0, 0, 100]),
        ]
        for call, (starts, lengths) in zip(op.call_args_list, expected):
            self.assertEqual(call.kwargs["backend"], "catlass_dsl")
            self.assertEqual(call.args[5].tolist(), starts)
            self.assertEqual(call.args[6].tolist(), lengths)
            self.assertIs(call.args[7], meta.block_table)
        self.assertEqual(meta.query_start_loc.tolist(), [0, 2, 7, 10])
        self.assertEqual(meta.actual_seq_lengths_key.tolist(), [6, 20, 100])

    def test_decode_reuses_the_same_storage_for_catlass_and_native_mxfp8(self):
        q = torch.empty(1, 32, 128, dtype=torch.float8_e4m3fn)
        scales = torch.empty(1, 32, 2, 2, dtype=torch.float8_e8m0fnu)
        key = torch.empty(2, 128, 1, 128, dtype=q.dtype)
        ks = torch.empty(2, 128, 1, 4, dtype=scales.dtype)
        weights = torch.zeros(1, 32, dtype=torch.bfloat16)
        meta = _metadata([128])
        impl = _indexer()
        impl.indexer_select = fi.select_indices
        impl.k_cache = NS(kv_cache=(key, ks))
        impl.forward_k = Mock(return_value=(None, None, weights))
        impl.write_cache = Mock()
        impl._forward_q = Mock(return_value=(q.flatten(0, 1), scales, q.shape, weights))
        expected = torch.zeros(1, 1, 2048, dtype=torch.int32)
        op = Mock(return_value=(expected, None))
        native = Mock(return_value=(expected, None))
        plan = Mock(return_value=torch.tensor([3], dtype=torch.int32))
        ops = NS(quant_lightning_indexer_metadata=plan, quant_lightning_indexer=native)
        with (
            patch.object(fi, "load_qli", return_value=op),
            patch.dict(sys.modules, {"cann_ops_transformer": NS(ops=ops)}),
            patch.object(indexer, "DeviceOperator") as device,
        ):
            self.assertIs(impl(q, q, q, meta), expected)
            self.assertEqual(op.call_args.kwargs, {"topk": 2048, "backend": "catlass_dsl"})
            self.assertEqual(op.call_args.args[4].data_ptr(), ks.data_ptr())
            self.assertEqual(op.call_args.args[4].shape, (2, 128, 1, 2, 2))
            op.side_effect = RuntimeError("launch failed")
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                impl(q, q, q, meta)
            native.assert_not_called()
            impl.k_cache.kv_cache = (key, torch.empty(2, 128, 1, 1, dtype=torch.float32))
            with self.assertRaisesRegex(ValueError, "E8M0"):
                impl(q, q, q, meta)
            meta.topk_selector = Mock(return_value=expected)
            self.assertIs(impl(q, q, q, meta), expected)
            meta.topk_selector.assert_called_once()
            self.assertEqual(op.call_count, 2)

            impl.k_cache.kv_cache = (key, ks)
            meta.topk_selector = None
            impl.indexer_select = None
            self.assertIs(impl(q, q, q, meta), expected)
            self.assertEqual(plan.call_args.kwargs["quant_mode"], 3)
            self.assertEqual(native.call_args.kwargs["quant_mode"], 3)
            self.assertIs(native.call_args.args[1], key)
            self.assertEqual(native.call_args.args[2].dtype, torch.float32)
            self.assertIs(native.call_args.args[3], scales)
            self.assertEqual(native.call_args.args[4].data_ptr(), ks.data_ptr())
            self.assertEqual(native.call_args.args[4].shape, (2, 128, 1, 2, 2))
            device.indexer_select_post_process.assert_not_called()

    def test_graph_shares_refreshed_lengths_between_catlass_and_native(self):
        def init(builder, *args):
            builder.use_rope = True
            builder._max_num_reqs = 2

        spec = NS(dtype=torch.float8_e4m3fn, scale_dtype=torch.float8_e8m0fnu)
        config = NS(model_config=NS(enforce_eager=False, hf_text_config=NS(rope_parameters={})))
        with patch.object(indexer.AscendSFAIndexerMetadataBuilder, "__init__", init):
            builder = Glm54IndexerMetadataBuilder(spec, [], config, torch.device("cpu"))
        meta = _metadata([128])
        plan = Mock(return_value=torch.tensor([7], dtype=torch.int32))
        meta.qli_inputs = builder._qli_metadata_buffers.build(0, meta.query_start_loc, meta.seq_lens, plan)
        self.assertEqual(plan.call_args.kwargs["quant_mode"], 3)
        impl = _indexer()
        key = torch.empty(2, 128, 1, 128, dtype=spec.dtype)
        ks = torch.empty(2, 128, 1, 4, dtype=spec.scale_dtype)
        impl.k_cache = NS(kv_cache=(key, ks))
        impl.indexer_select = Mock(return_value=None)
        q = torch.empty(1, 32, 128, dtype=spec.dtype)
        qs = torch.empty(1, 32, 2, 2, dtype=spec.scale_dtype)
        weights = torch.ones(1, 32)
        impl.forward_k = Mock(return_value=(None, None, weights))
        impl._forward_q = Mock(return_value=(q.flatten(0, 1), qs, q.shape, weights))
        impl.write_cache = Mock()
        expected = torch.zeros(1, 1, 2048, dtype=torch.int32)
        native = Mock(return_value=(expected, None))
        ops = NS(quant_lightning_indexer_metadata=plan, quant_lightning_indexer=native)
        with patch.dict(sys.modules, {"cann_ops_transformer": NS(ops=ops)}):
            self.assertIs(impl(q, q, q, meta), expected)
        plan.assert_called_once()
        self.assertIs(native.call_args.kwargs["metadata"], meta.qli_inputs.metadata)
        self.assertIs(native.call_args.kwargs["cu_seqlens_q"], meta.qli_inputs.query_start_loc)
        self.assertEqual(native.call_args.kwargs["quant_mode"], 3)

        op = Mock(return_value=(expected, None))
        with patch.object(fi, "load_qli", return_value=op):
            paired = ks.unflatten(-1, (2, 2))
            self.assertIs(fi.select_indices(q, qs, weights, key, paired, meta, 2048), expected)
            starts, lengths = op.call_args.args[5:7]
            self.assertEqual(starts.data_ptr(), meta.qli_inputs.query_start_loc.data_ptr())
            self.assertEqual(lengths.data_ptr(), meta.qli_inputs.seq_lens.data_ptr())
            builder._qli_metadata_buffers.build(0, torch.tensor([0, 1]), torch.tensor([130]), plan)
            self.assertEqual(lengths.tolist(), [130])
            self.assertEqual(meta.actual_seq_lengths_key.tolist(), [129])

    def test_mla_skips_prepacking_when_projections_or_scales_are_missing(self):
        owner = _mla_owner()
        with patch.dict(sys.modules, {"flashinfer.attention.mla_prolog_opt": NS(SUPPORTS_PREPACKED_MX_SCALES=True)}):
            for name in ("fused_qkv_a_proj", "q_proj", "weight_dq_scale", "weight_uq_qr_scale", "weight_dkv_kr_scale"):
                with self.subTest(missing=name):
                    incomplete = NS(**vars(owner))
                    delattr(incomplete, name)
                    self.assertIsNone(mla.prepare_mla_scales(incomplete))
                    setattr(incomplete, name, None)
                    self.assertIsNone(mla.prepare_mla_scales(incomplete))
            for name in ("fused_qkv_a_proj", "q_proj"):
                for projection in (NS(), NS(weight_scale=None)):
                    with self.subTest(layer=name, projection=projection), patch.object(owner, name, projection):
                        self.assertIsNone(mla.prepare_mla_scales(owner))

    def test_mla_scale_layout_is_capability_gated_and_invalidated(self):
        owner = _mla_owner()
        fused, uq = owner.fused_qkv_a_proj.weight_scale, owner.q_proj.weight_scale
        with patch.dict(sys.modules, {"flashinfer.attention.mla_prolog_opt": NS()}):
            self.assertIsNone(mla.prepare_mla_scales(owner))
        with patch.dict(sys.modules, {"flashinfer.attention.mla_prolog_opt": NS(SUPPORTS_PREPACKED_MX_SCALES=True)}):
            owner._flashinfer_mla_scales = mla.prepare_mla_scales(owner)
        legacy = [
            x.view(torch.float8_e8m0fnu)
            for x in (owner.weight_dq_scale, owner.weight_uq_qr_scale, owner.weight_dkv_kr_scale)
        ]
        packed = mla.mla_weight_scales(owner, *legacy)
        for a, b in zip(packed, (fused[:, :6], uq, fused[:, 6:])):
            torch.testing.assert_close(a.view(torch.uint8), b)
            self.assertTrue(a.is_contiguous())
        replacement = legacy[0].clone()
        self.assertIs(mla.mla_weight_scales(owner, replacement, *legacy[1:])[0], replacement)

    def test_mla_graph_never_launches_cold_binding_or_unsafe_wheel(self):
        token = NS(device=NS(type="npu"), shape=(6, 6144))
        owner = NS(rl_weight_update_enabled=False, vllm_config=NS(), _flashinfer_mla_ready=set())
        slots = torch.zeros(6, dtype=torch.int32)
        args = [None] * 18
        args[11] = slots
        args[13] = torch.empty(1, 2, 2)
        capture = Mock(return_value=True)
        result = Mock()
        with (
            patch.object(mla, "checked_mla_call", return_value=(args, 1)),
            patch.object(mla, "binding_key", return_value="storage"),
            patch.object(mla, "_load_kernel", return_value=Mock()) as load,
            patch.object(mla, "can_capture", return_value=True) as safe,
            patch.object(mla, "launch_mla", return_value=result) as launch,
            patch.object(torch, "npu", NS(is_current_stream_capturing=capture), create=True),
        ):

            def run():
                return mla.try_mla(owner, token, None, None, slots, None, {}, {})

            self.assertIsNone(run())
            load.assert_not_called()
            safe.assert_not_called()
            capture.return_value = False
            safe.return_value = False
            self.assertIs(run(), result)
            self.assertFalse(owner._flashinfer_mla_ready)
            capture.return_value = True
            self.assertIsNone(run())
            capture.return_value = False
            safe.return_value = True
            self.assertIs(run(), result)
            self.assertIn((6, slots.dtype, "storage"), owner._flashinfer_mla_ready)
            capture.return_value = True
            self.assertIs(run(), result)
            self.assertEqual(safe.call_count, 2)
            self.assertEqual(launch.call_count, 3)
            slots = slots.long()
            args[11] = slots
            self.assertIsNone(run())

    def test_mla_fallback_precedes_kv_write_and_never_retries_a_failure(self):
        owner = _mla_owner()
        native = Mock(return_value="native")
        kwargs = dict(token_x=1, rope_cos=2, rope_sin=3, cache_index=4, kv_cache=5)
        with (
            patch.object(mla, "catlass_available", return_value=True),
            patch.object(mla, "_load_kernel", return_value=Mock()),
            patch.object(mla, "prepare_mla_scales", return_value=None),
            patch.object(mla, "try_mla", side_effect=[None, (1, 2, 3, 4), RuntimeError("launch failed")]),
        ):
            run = mla.wrap_mla_prolog(owner, native)
            self.assertEqual(run(**kwargs), "native")
            self.assertEqual(run(**kwargs), (1, 2, None, 3, 4))
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                run(**kwargs)
            native.assert_called_once_with(**kwargs)

    def test_mla_launch_keeps_packed_query_views_and_scale(self):
        full = torch.empty(2, 64, 576, dtype=torch.bfloat16)
        norm, scale = torch.empty(2, 2048), torch.ones(2, 64)
        op = Mock(return_value=(full, None, None, None, None, norm, scale))
        latent, rope, q_norm, q_scale = mla.launch_mla(op, (), 1)
        self.assertEqual(latent.shape, (2, 64, 512))
        self.assertEqual(rope.shape, (2, 64, 64))
        self.assertIs(q_norm, norm)
        self.assertIs(q_scale, scale)
        self.assertEqual(latent.data_ptr(), full.data_ptr())
        self.assertEqual(rope.data_ptr(), full[..., 512:].data_ptr())
        self.assertEqual(op.call_args.kwargs, dict(weight_layout=1, query_layout=1, backend="catlass_dsl"))
