# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from vllm_ascend.models.deepseek_v41.flashinfer import prolog_epilogue as ws2
from vllm_ascend.models.deepseek_v41.flashinfer.mla import FlashInferPackedCacheOps


class TestProjections(TestCase):
    def setUp(self):
        otp = patch.object(ws2, "oproj_tp_enable", return_value=False)
        self.otp = otp.start()
        self.addCleanup(otp.stop)
        self.ops = Mock()
        self.role = SimpleNamespace(has_long_context=True, is_index_source=True)
        self.adapter = ws2.FlashInferProjections(self.role, self.ops, enable_c2=True)
        self.backend = FlashInferPackedCacheOps(SimpleNamespace())
        self.backend.projections = self.adapter
        self.attn = Mock(norm_eps=1e-6, output_token_shard_size=1)
        for layer in (self.attn.wq_a, self.attn.wkv, self.attn.wq_b):
            layer.quant_method = SimpleNamespace(group_size=32, dynamic_mx_quant_scale_alg=1)
        self.attn.indexer.fused_prologue_qw = object()
        self.attn.compressor.width = 512
        self.attn.compressor.state_cache.kv_cache = torch.empty(5, 32, 1, 1024)
        self.meta = Mock(num_reqs=2, query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32))
        self.meta.c2_ring_metadata = torch.tensor([[127, 2], [1, 1], [0, 1], [0, 1], [4, 3]], dtype=torch.int32)
        self.meta.rope.return_value = (torch.ones(2, 64), torch.zeros(2, 64))
        self.meta.swa.flat_slot_mapping = torch.arange(2)
        self.x = torch.zeros(2, 5120, dtype=torch.bfloat16)

    def _set_projection_shapes(self, groups=1):
        self.attn.wq_b.weight = torch.empty(1280, 64 * 512, device="meta", dtype=torch.float8_e4m3fn)
        self.attn.wo_a.weight = torch.empty(groups * 1024, 4096, device="meta", dtype=torch.float8_e4m3fn)
        self.attn.wo_b.weight = torch.empty(5120, groups * 1024, device="meta", dtype=torch.float8_e4m3fn)

    def test_group_dispatch_and_inverse_rope(self):
        for groups in (1, 2, 4, 8):
            with self.subTest(groups=groups):
                backend = FlashInferPackedCacheOps()
                backend.projections = ws2.FlashInferProjections(self.role, self.ops, enable_c2=False)
                x = torch.empty(2, groups * 8, 512, dtype=torch.bfloat16)
                self.attn.wq_b.weight = torch.empty(0)
                for layer, k, n in ((self.attn.wo_a, 4096, groups * 1024), (self.attn.wo_b, groups * 1024, 5120)):
                    layer.weight = torch.empty(k, n, device="meta", dtype=torch.float8_e4m3fn)
                    layer.weight_scale = torch.empty(k // 64, n, 2, device="meta", dtype=torch.uint8)
                with patch.object(ws2, "_nd", side_effect=lambda value: value):
                    backend.prepare_weights(self.attn)
                    result = backend.run_epilogue(self.attn, x, None, self.meta)
                if groups == 4:
                    self.assertIsNone(result)
                else:
                    self.assertIs(result, self.ops.mla_epilogue_950.return_value)
                    sin, cos = self.ops.mla_epilogue_950.call_args.args[-2:]
                    self.assertEqual(sin.sum(), 0)
                    self.assertEqual(cos.sum(), 128)
        self.assertEqual(self.ops.mla_epilogue_950.call_count, 3)

    def test_source_handoff_and_in_place_write(self):
        self.adapter.prolog_weights = (None,) * 6
        cache = torch.zeros(2, 128, 1, 528, dtype=torch.uint8)
        qr = torch.empty(2, 1280, dtype=torch.float8_e4m3fn)
        scale = torch.empty(2, 40, dtype=torch.float8_e8m0fnu)

        self.meta.swa.flat_slot_mapping = torch.arange(2).repeat(2, 1)[1]

        def prolog(*args, norm_eps):
            self.assertEqual(args[-2].storage_offset(), 0)
            torch.testing.assert_close(args[-2], self.meta.swa.flat_slot_mapping)
            args[-1].view(torch.uint8)[0, 0].fill_(17)
            return torch.empty(2, 64, 512, dtype=torch.bfloat16), qr, scale

        self.ops.mla_prolog_950.side_effect = prolog
        with patch.object(ws2, "_mx_input", return_value=(self.x, None)):
            for source in (True, False):
                self.role.is_index_source = source
                output = self.backend.run_prolog(self.attn, self.x, None, cache, self.meta)
                assert output is not None
                self.assertEqual(output.q_nope.shape[-1], 448)
                self.assertIsNone(output.qr_out)
                self.assertIs(output.qr_fp8, qr if source else None)
                if source:
                    assert output.qr_scale is not None
                    torch.testing.assert_close(output.qr_scale, scale.view(torch.uint8).view(2, 20, 2))
                else:
                    self.assertIsNone(output.qr_scale)
                self.assertTrue((cache[0, 0] == 17).all())
                self.assertFalse(cache[0, 1].any())

    def test_prolog_failure_after_swa_write_propagates(self):
        from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl

        self.attn.packed_cache_ops = self.backend
        self.adapter.prolog_weights = (None,) * 6
        self.meta.swa.num_actual_tokens = 2
        cache = torch.zeros(1, 8, 1, 528, dtype=torch.uint8)
        self.attn.dsa_attn.swa_cache_layer.kv_cache = cache
        impl = Mock()

        def fail(*args, norm_eps):
            args[-1].view(torch.uint8)[0, 0].fill_(17)
            raise RuntimeError("Prolog failed")

        self.ops.mla_prolog_950.side_effect = fail
        with (
            patch.object(ws2, "_mx_input", return_value=(self.x, None)),
            self.assertRaisesRegex(RuntimeError, "Prolog"),
        ):
            AscendDSAV41Impl._prepare_inputs_and_caches(impl, self.attn, self.x, self.meta, {})
        self.assertTrue((cache[0, 0] == 17).all())
        self.ops.mla_prolog_950.assert_called_once()
        impl._preprocess.assert_not_called()

    def test_loaded_weight_orientation_and_scale_bytes(self):
        weight = torch.arange(128, dtype=torch.uint8).reshape(64, 2).view(torch.float8_e4m3fn)
        scales = torch.tensor([[[127, 128], [129, 130]]], dtype=torch.uint8)
        with patch.object(ws2, "_nd", side_effect=lambda value: value):
            matrix, scale = ws2._projection(SimpleNamespace(weight=weight, weight_scale=scales))
        torch.testing.assert_close(matrix.view(torch.uint8), weight.view(torch.uint8).T)
        torch.testing.assert_close(scale.view(torch.uint8), scales.transpose(0, 1))

    def test_c2_projection_order_and_ring(self):
        weights = torch.tensor([[1], [2]], dtype=torch.bfloat16).repeat_interleave(512, dim=0).expand(-1, 5120)
        self.attn.compressor.ratio = 2
        self.attn.compressor.c2_projection_weight = weights
        self.ops.compressor.return_value = (self.x, None, None)
        result = self.backend.run_compressor(self.attn, self.x, self.meta)
        self.assertIs(result, self.x)
        args, kwargs = self.ops.compressor.call_args
        self.assertEqual(args[1][0, 0].item(), 2)
        self.assertEqual(args[2][0, 0].item(), 1)
        self.assertEqual(args[3].data_ptr(), self.attn.compressor.state_cache.kv_cache.data_ptr())
        self.assertEqual((kwargs["cmp_ratio"], kwargs["cache_mode"]), (2, 2))

        ring = self.meta.c2_ring_metadata
        self.assertEqual(kwargs["start_pos"].data_ptr(), ring[0].data_ptr())
        self.assertEqual(kwargs["seqused"].data_ptr(), ring[1].data_ptr())
        self.assertEqual(kwargs["state_block_table"].data_ptr(), ring[4].data_ptr())
        self.assertEqual(kwargs["cu_seqlens"].data_ptr(), self.meta.query_start_loc.data_ptr())
        ring[0].add_(1)
        self.assertEqual(kwargs["start_pos"].tolist(), [128, 3])

    def test_default_backend_keeps_c2_native_and_skips_sharded_weights(self):
        attn = self.attn
        attn.role = self.role
        attn.compressor.ratio = 2
        self._set_projection_shapes()
        backend = FlashInferPackedCacheOps()
        with patch.object(ws2, "import_module", return_value=self.ops), patch.object(ws2, "_weights") as convert:
            for otp, shard in ((False, 1), (True, 1), (False, 2)):
                self.otp.return_value = otp
                attn.output_token_shard_size = shard
                convert.reset_mock()
                backend.prepare_weights(attn)
                self.assertEqual(convert.call_count, 2 if not otp and shard == 1 else 1)
                self.assertIsNone(backend.run_compressor(attn, self.x, None))
        attn.compressor.refresh_c2_projection_weight.assert_not_called()
        self.ops.compressor.assert_not_called()

    def test_lora_keeps_native_projection_modules(self):
        self.attn.role = self.role
        for groups in (1, 2, 8):
            self._set_projection_shapes(groups)
            with (
                self.subTest(groups=groups),
                patch.object(ws2, "import_module", return_value=self.ops),
                patch.object(ws2, "_weights", return_value=(self.x,)) as convert,
            ):
                eligible = FlashInferPackedCacheOps(SimpleNamespace(lora_config=None))
                eligible.prepare_weights(self.attn)
                assert eligible.projections is not None
                self.assertIsNotNone(eligible.projections.prolog_weights)
                self.assertIsNotNone(eligible.projections.epilogue_weights)
                convert.reset_mock()

                lora = FlashInferPackedCacheOps(SimpleNamespace(lora_config=object()))
                lora.prepare_weights(self.attn)
                self.assertIsNone(lora.projections)
                convert.assert_not_called()

    def test_missing_operator_only_disables_its_own_stage(self):
        attn = self.attn
        self._set_projection_shapes()
        attn.compressor.ratio = 2
        for missing in ("mla_prolog_950", "mla_epilogue_950", "compressor"):
            ops = Mock()
            delattr(ops, missing)
            attn.compressor.refresh_c2_projection_weight.reset_mock()
            with self.subTest(missing=missing), patch.object(ws2, "_weights", return_value=(self.x,)) as convert:
                adapter = ws2.FlashInferProjections(self.role, ops, enable_c2=True)
                adapter.process_weights_after_loading(attn)
                self.assertEqual(adapter.prolog_weights is None, missing == "mla_prolog_950")
                self.assertEqual(adapter.epilogue_weights is None, missing == "mla_epilogue_950")
                self.assertEqual(convert.call_count, 2 if missing == "compressor" else 1)
                self.assertEqual(attn.compressor.refresh_c2_projection_weight.called, missing != "compressor")
                if missing == "compressor":
                    self.assertIsNone(adapter.run_compressor(attn, self.x, self.meta))
                elif missing == "mla_prolog_950":
                    self.assertIsNone(adapter.run_prolog(attn, self.x, None, None, self.meta))
                else:
                    self.assertIsNone(adapter.run_epilogue(attn, self.x.view(2, 10, 512)[:, :8], None, self.meta))

    def test_unsupported_input_scheme_keeps_epilogue(self):
        attn = self.attn
        self._set_projection_shapes()
        attn.wq_a.quant_method = attn.wkv.quant_method = SimpleNamespace(group_size=64)
        with patch.object(ws2, "_weights") as convert:
            self.backend.prepare_weights(attn)
        convert.assert_called_once_with(None, attn.wo_a, attn.wo_b)
        self.assertIsNone(self.adapter.prolog_weights)
        self.assertIs(self.adapter.epilogue_weights, convert.return_value)

    def test_partial_heads_fall_back_before_quantization(self):
        self.attn.wq_b.weight = torch.empty(1280, 4096, device="meta", dtype=torch.float8_e4m3fn)
        self.attn.wo_a.weight = torch.empty(4096, 4096, device="meta", dtype=torch.float8_e4m3fn)
        self.attn.compressor = None
        self.backend.prepare_weights(self.attn)
        self.assertIsNone(self.backend.run_prolog(self.attn, self.x, None, None, self.meta))
        self.ops.mla_prolog_950.assert_not_called()

    def test_non_c2_has_no_state_mutation(self):
        self.attn.compressor.ratio = 1
        self.assertIsNone(self.backend.run_compressor(self.attn, self.x, self.meta))
        self.ops.compressor.assert_not_called()

    def test_unfused_indexer_falls_back_before_swa_write(self):
        self._set_projection_shapes()
        self.attn.indexer.fused_prologue_qw = None
        with patch.object(ws2, "_weights") as convert:
            self.backend.prepare_weights(self.attn)
        convert.assert_called_once_with(None, self.attn.wo_a, self.attn.wo_b)
        cache = torch.empty(1, 8, 1, 528, dtype=torch.uint8)
        self.assertIsNone(self.backend.run_prolog(self.attn, self.x, None, cache, self.meta))
        self.ops.mla_prolog_950.assert_not_called()

    def test_shared_qr_and_native_input_policy(self):
        from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl

        attn = self.attn
        attn.compressor = None
        attn.wq_b.weight = torch.empty(1280, 64 * 512, device="meta", dtype=torch.float8_e4m3fn)
        attn.wo_a.weight = torch.empty(0)
        scheme = SimpleNamespace(group_size=32, dynamic_mx_quant_scale_alg=0)
        attn.wq_a.quant_method = SimpleNamespace(quant_method=scheme)
        attn.wq_b.quant_method = scheme
        attn.packed_cache_ops = self.backend
        attn.indexer.fused_prologue_qw = object()
        attn.dsa_attn.swa_cache_layer.kv_cache = torch.empty(1, 8, 1, 528, dtype=torch.uint8)
        with patch.object(ws2, "_weights", return_value=(None,) * 6):
            self.backend.prepare_weights(attn)
            self.assertIsNone(self.adapter.prolog_weights)
            attn.wkv.quant_method = scheme
            self.backend.prepare_weights(attn)
        cv = attn.dsa_attn.dsa_attn.impl.cv_wq_b
        packed = torch.empty(2, 1280, dtype=torch.float8_e4m3fn)
        scale = torch.arange(80, dtype=torch.uint8).view(2, 40).view(torch.float8_e8m0fnu)
        self.ops.mla_prolog_950.return_value = (torch.ones(2, 64, 512), packed, scale)
        self.meta.swa.num_actual_tokens = 2
        impl = Mock()
        with patch.object(ws2, "_mx_input", return_value=(self.x, None)) as mx:
            q, _ = AscendDSAV41Impl._prepare_inputs_and_caches(impl, attn, self.x, self.meta, {})
        self.assertEqual(mx.call_args.args[1], 0)
        cv.quantize.assert_not_called()
        cv.matmul.assert_not_called()
        self.assertTrue(q.eq(1).all())
        payload, scales = impl._prepare_indexer_inputs.call_args.args[2]
        self.assertIs(payload, packed)
        self.assertEqual(scales.data_ptr(), scale.data_ptr())
        torch.testing.assert_close(scales, scale.view(torch.uint8).view(2, 20, 2))

    def test_reload_rebuilds_weights_before_inference(self):
        from vllm_ascend.models.deepseek_v41.model import DeepseekV41Attention

        self.attn.packed_cache_ops = self.backend
        self.attn.compressor = None
        self.attn.wq_b.weight = torch.empty(1280, 64 * 512, device="meta", dtype=torch.float8_e4m3fn)
        self.attn.wo_a.weight = torch.empty(0)
        pairs = [(torch.full((1,), i), torch.full((1,), i + 10)) for i in range(6)]
        with patch.object(ws2, "_projection", side_effect=pairs):
            DeepseekV41Attention.process_weights_after_loading(self.attn)
            captured = self.adapter.prolog_weights
            assert captured is not None
            DeepseekV41Attention.process_weights_after_loading(self.attn)
        self.assertIs(self.adapter.prolog_weights, captured)
        self.assertEqual([t.item() for t in captured], [3, 4, 5, 13, 14, 15])

    def test_dispatch_consumes_rotated_q_and_prepared_indexer(self):
        from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl

        impl = Mock()
        attn = self.attn
        attn.packed_cache_ops = self.ops
        q = torch.ones(2, 64, 512)
        qr = torch.ones(2, 1280, dtype=torch.bfloat16)
        self.ops.run_prolog.return_value = ws2.PrologResult(q[..., :448], q[..., 448:], qr)
        self.meta.swa.num_actual_tokens = 2
        result, prepared = AscendDSAV41Impl._prepare_inputs_and_caches(impl, attn, self.x, self.meta, {})
        torch.testing.assert_close(result, q)
        self.assertIs(prepared, impl._prepare_indexer_inputs.return_value)
        self.assertIs(impl._prepare_indexer_inputs.call_args.args[2], qr)
        self.assertIs(self.ops.run_prolog.call_args.args[3], attn.dsa_attn.swa_cache_layer.kv_cache)
        self.assertIs(impl._prepare_compressed_cache.call_args.args[-1], prepared)
        impl._preprocess.assert_not_called()
        impl._write_swa_cache.assert_not_called()
        self.ops.run_prolog.return_value = None
        self.assertIs(
            AscendDSAV41Impl._prepare_inputs_and_caches(impl, attn, self.x, self.meta, {}),
            impl._preprocess.return_value,
        )

    def test_dispatch_requires_scale_for_fp8_qr(self):
        from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl

        self.attn.packed_cache_ops = self.ops
        self.meta.swa.num_actual_tokens = 2
        q = torch.ones(2, 64, 512)
        qr = torch.empty(2, 1280, dtype=torch.float8_e4m3fn)
        for scale in (torch.zeros(2, 20, 2, dtype=torch.uint8), None):
            with self.subTest(has_scale=scale is not None):
                impl = Mock()
                self.ops.run_prolog.reset_mock()
                self.ops.run_prolog.return_value = ws2.PrologResult(
                    q[..., :448], q[..., 448:], qr_fp8=qr, qr_scale=scale, q_full=q
                )
                if scale is None:
                    with self.assertRaisesRegex(ValueError, "FP8 QR requires qr_scale"):
                        AscendDSAV41Impl._prepare_inputs_and_caches(impl, self.attn, self.x, self.meta, {})
                    impl._prepare_indexer_inputs.assert_not_called()
                    impl._prepare_compressed_cache.assert_not_called()
                else:
                    result, _ = AscendDSAV41Impl._prepare_inputs_and_caches(impl, self.attn, self.x, self.meta, {})
                    self.assertIs(result, q)
                    forwarded_qr, forwarded_scale = impl._prepare_indexer_inputs.call_args.args[2]
                    self.assertIs(forwarded_qr, qr)
                    self.assertIs(forwarded_scale, scale)
                self.ops.run_prolog.assert_called_once()
                impl._preprocess.assert_not_called()
                impl._write_swa_cache.assert_not_called()

    def test_group_four_falls_through_to_native_projector(self):
        from vllm_ascend.attention import dsa_v41 as dsa

        impl = object.__new__(dsa.AscendDSAV41Impl)
        self.attn.packed_cache_ops = self.backend
        self.meta.positions = torch.arange(2)
        buf = torch.zeros_like(self.x)
        output = torch.zeros(2, 32, 512, dtype=torch.bfloat16)
        projector = self.attn.dsa_attn.dsa_attn.impl
        projector._forward_o_proj.side_effect = lambda value, dest: dest.copy_(value[:, 0, :1].expand_as(dest))
        with (
            patch.object(dsa, "oproj_tp_enable", return_value=False),
            patch.object(
                dsa.AscendDSAV41Impl, "_apply_rotary", side_effect=lambda _, x, *args, **kw: x.fill_(5)
            ) as rotary,
        ):
            impl._finish_output(self.attn, output, self.x, self.meta, buf)
        self.assertTrue((buf == 5).all())
        self.assertTrue(rotary.call_args.kwargs["inverse"])
        self.ops.mla_epilogue_950.assert_not_called()

    def test_fused_output_skips_second_inverse_and_clears_padding(self):
        from vllm_ascend.attention import dsa_v41 as dsa

        impl = object.__new__(dsa.AscendDSAV41Impl)
        self.attn.packed_cache_ops = self.ops
        self.meta.positions = torch.arange(1)
        self.attn.wo_b.reduce_results = False
        self.ops.run_epilogue.return_value = torch.ones_like(self.x[:1])
        buf = torch.full_like(self.x, 3)
        with (
            patch.object(dsa, "oproj_tp_enable", return_value=False),
            patch.object(dsa.AscendDSAV41Impl, "_apply_rotary") as rotate,
        ):
            impl._finish_output(self.attn, torch.empty(1, 8, 512), self.x, self.meta, buf)
        self.assertTrue((buf[0] == 1).all())
        self.assertFalse(buf[1].any())
        rotate.assert_not_called()

    def test_tp_reduces_fused_output_before_copy(self):
        from vllm_ascend.attention import dsa_v41 as dsa

        self.attn.packed_cache_ops = self.ops
        self.attn.wo_b.reduce_results = True
        self.attn.wo_b.tp_size = 2
        self.ops.run_epilogue.return_value = self.x
        self.meta.positions = torch.arange(2)
        output = torch.empty_like(self.x)
        with (
            patch.object(dsa, "oproj_tp_enable", return_value=False),
            patch.object(dsa, "tensor_model_parallel_all_reduce", return_value=self.x + 1) as reduce,
        ):
            dsa.AscendDSAV41Impl._finish_output(Mock(), self.attn, self.x, self.x, self.meta, output)
        reduce.assert_called_once_with(self.x)
        torch.testing.assert_close(output, self.x + 1)

    def test_grouped_loader_keeps_e8m0_bits(self):
        matrix = torch.arange(256, dtype=torch.uint8).reshape(2, 64, 2)
        scales = torch.tensor([0, 127, 254, 255, 1, 3, 7, 10], dtype=torch.uint8).reshape(2, 1, 2, 2)
        layer = SimpleNamespace(weight=matrix.view(torch.float8_e4m3fn), weight_scale=scales.view(torch.float8_e8m0fnu))
        with patch.object(ws2, "_nd", side_effect=lambda value: value):
            weight, scale = ws2._projection(layer)
        torch.testing.assert_close(weight.view(torch.uint8), matrix.transpose(1, 2).reshape(4, 64))
        torch.testing.assert_close(scale.view(torch.uint8), scales.reshape(4, 1, 2))

    def test_non_flashinfer_path_delegates_to_existing_inputs(self):
        from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl

        impl = Mock()
        native = SimpleNamespace()
        original = AscendDSAV41Impl._prepare_inputs_and_caches(impl, native, self.x, self.meta, {})
        self.assertIs(original, impl._preprocess.return_value)
        impl._preprocess.assert_called_once_with(native, self.x, self.meta, self.meta)

    def test_cache_dtype_checked_before_byte_view(self):
        self.adapter.prolog_weights = (None,) * 6
        cache = torch.empty(1, 8, 1, 528, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "byte-packed SWA"):
            self.backend.run_prolog(self.attn, self.x, None, cache, self.meta)
        self.ops.mla_prolog_950.assert_not_called()

    def test_local_only_layer_ignores_index_source_flag(self):
        self.role.has_long_context = False
        self.adapter.prolog_weights = (None,) * 6
        self.ops.mla_prolog_950.return_value = (torch.empty(2, 64, 512), None, None)
        cache = torch.empty(1, 8, 1, 528, dtype=torch.uint8)
        with patch.object(ws2, "_mx_input", return_value=(self.x, None)):
            output = self.backend.run_prolog(self.attn, self.x, None, cache, self.meta)
        assert output is not None
        self.assertEqual(output.q_nope.shape[-1], 448)
        self.assertIsNone(output.qr_out)

    def test_kernel_error_after_state_access_is_not_retried(self):
        self.attn.compressor.ratio = 2
        self.attn.compressor.c2_projection_weight = torch.empty(1024, 5120, device="meta", dtype=torch.bfloat16)
        self.ops.compressor.side_effect = RuntimeError("C2 dispatch failed")
        with self.assertRaisesRegex(RuntimeError, "C2 dispatch failed"):
            self.backend.run_compressor(self.attn, self.x, self.meta)
        self.ops.compressor.assert_called_once()
