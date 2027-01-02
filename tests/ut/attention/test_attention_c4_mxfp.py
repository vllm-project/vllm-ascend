# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused unit tests for C4 MXFP attention and ModelSlim loading."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from vllm.model_executor.layers.attention import Attention

from tests.ut.base import TestBase
from vllm_ascend.attention import attention_c4_mxfp
from vllm_ascend.attention.attention_c4_mxfp import (
    AscendC4MXFPAttentionBackend,
    AscendC4MXFPAttentionBackendImpl,
    mxfp4_cache_spec,
    mxfp4_cache_views_for_spec,
    mxfp_blocks_per_page,
)
from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl, AscendMetadata
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.quantization.configs import modelslim_config
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
from vllm_ascend.quantization.methods.kv_cache import mxfp_c4, mxfp_c8
from vllm_ascend.quantization.methods.kv_cache.mxfp_c4 import (
    _c4_rotation_loader,
    _c4_scale_loader,
    _validate_mxfp4_mtp,
)

TARGET = "model.layers.3.self_attn"


class TestC4MXFPCacheLayout(TestBase):
    def test_packed_views_cover_supported_layouts(self):
        from vllm_ascend.worker.v2.attn_utils import create_cache_component_views

        cases = (("PA_NZ", 256, 2, 2, 256), ("PA_BBND", 256, 2, 2, 0), ("PA_BNBD", 128, 1, 2, 0))
        for layout, dim, heads, ratio, padding in cases:
            with self.subTest(layout=layout):
                spec = mxfp4_cache_spec(
                    FullAttentionSpec(block_size=512 * ratio, num_kv_heads=heads, head_size=dim, dtype=torch.bfloat16)
                )
                payload = 512 * heads * (dim + dim // 32)
                self.assertEqual(spec.state_content_bytes, dim + dim // 32)
                pitch = payload + padding
                spec = replace(spec, page_size_padded=ratio * pitch)
                blocks = 2 * ratio
                backing = torch.full((128 + blocks * pitch + 64,), 99, dtype=torch.int8)
                raw = backing[128:-64]
                k, ks, v = mxfp4_cache_views_for_spec(raw, spec, 512, layout=layout)

                self.assertEqual(v.shape, k.shape)
                self.assertEqual(k.stride(0), pitch)
                self.assertEqual(ks.stride(0), pitch)
                if layout == "PA_NZ":
                    self.assertEqual(k.shape, (blocks, heads, dim // 64, 512, 32))
                    self.assertEqual(ks.shape, (blocks, heads, 32, dim // 64, 16, 2))
                    shapes, dtypes = AscendC4MXFPAttentionBackend.get_runtime_shapes_and_dtypes(
                        spec, 2, kernel_block_size=512
                    )
                    unified = create_cache_component_views(raw, shapes, dtypes, pitch)
                    for actual, expected in zip(unified, (k, ks, v), strict=True):
                        self.assertEqual(actual.data_ptr(), expected.data_ptr())
                else:
                    rows = (512, heads) if layout == "PA_BBND" else (heads, 512)
                    self.assertEqual(k.shape, (blocks, *rows, dim // 2))
                    self.assertEqual(ks.shape, (blocks, *rows, dim // 64, 2))

                pages = raw.view(blocks, pitch)
                start = 0
                for marker, view in enumerate((k, ks, v), start=1):
                    end = start + view[0].numel()
                    view[1].fill_(marker)
                    self.assertTrue((pages[1, start:end] == marker).all())
                    start = end
                self.assertEqual(start, payload)
                self.assertTrue((pages[1, payload:] == 99).all())
                self.assertTrue((pages[0] == 99).all() and (pages[2:] == 99).all())
                self.assertTrue((backing[:128] == 99).all() and (backing[-64:] == 99).all())

    def test_hybrid_planning_rejects_partial_kernel_pages(self):
        spec = AscendC4MXFPAttentionBackend.customize_spec(
            FullAttentionSpec(block_size=1, num_kv_heads=2, head_size=256, dtype=torch.uint8)
        )
        self.assertEqual(spec.page_size_bytes, 2 * 264)
        self.assertEqual(AscendC4MXFPAttentionBackend.get_supported_kernel_block_sizes(), [512])
        with self.assertRaisesRegex(ValueError, "whole kernel blocks"):
            mxfp_blocks_per_page(128, 512)
        padded = replace(spec, block_size=1024, page_size_padded=1024 * 2 * 264 + 1)
        with self.assertRaisesRegex(ValueError, "aligned stride"):
            AscendC4MXFPAttentionBackend.get_runtime_shapes_and_dtypes(padded, 1, kernel_block_size=512)


class _C4LayerTest(TestBase):
    def setUp(self):
        self.config = SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype="mxfp4"),
            speculative_config=None,
            kv_transfer_config=None,
            model_config=SimpleNamespace(dtype=torch.bfloat16, hf_config=SimpleNamespace(model_type="qwen3_5")),
        )
        for module, name in (
            (mxfp_c4, "get_current_vllm_config"),
            (mxfp_c8, "get_current_vllm_config"),
            (modelslim_config, "get_current_vllm_config"),
            (modelslim_config, "get_current_vllm_config_or_none"),
        ):
            config = patch.object(module, name, return_value=self.config)
            config.start()
            self.addCleanup(config.stop)

    def _layer(self, desc, prefix=TARGET, dim=256):
        layer = torch.nn.Module()
        layer.num_kv_heads = 2
        layer.head_size = layer.head_size_v = dim
        layer.impl = object.__new__(AscendAttentionBackendImpl)
        layer.quant_config = AscendModelSlimConfig(desc)
        method = layer.quant_config.get_quant_method(Mock(spec=Attention, kv_cache_dtype="mxfp4"), prefix + ".attn")
        method.create_weights(layer)
        return layer, method

    def _load(self, layer, tensors, prefix=TARGET):
        params = dict(layer.named_parameters())
        mapper = layer.quant_config.get_cache_scale_mapper()
        for name, weight in mapper.apply((f"{prefix}.{key}", value) for key, value in tensors.items()):
            param = params[name.removeprefix(prefix + ".attn.")]
            param.weight_loader(param, weight)

    def _check_static_scale(self, layer, expected):
        torch.testing.assert_close(layer.v_cache_scale, expected)
        torch.testing.assert_close(layer.v_cache_scale_float_reciprocal, torch.exp2(127 - expected.float()).bfloat16())
        descale = layer._mxfp_static_v_descale
        self.assertEqual(descale.dtype, torch.float8_e8m0fnu)
        self.assertTrue(descale.is_contiguous())
        self.assertNotIn("_mxfp_static_v_descale", layer.state_dict())
        torch.testing.assert_close(descale.view(torch.uint8), expected.view(2, -1, 1).expand(-1, -1, 2))


class TestC4MXFPQuantization(_C4LayerTest):
    def test_c4_selection_controls_rotation_mapping(self):
        rotations = {f"{TARGET}.{name}_rot": "FLOAT" for name in "qkvo"}
        qsa = AscendModelSlimConfig(
            {
                **rotations,
                TARGET + ".fa_v.scale": "FAQuant",
                TARGET + ".quant_type": "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL",
                TARGET + ".indexer.quant_type": "QK_MXFP4_DYNAMIC",
            }
        )
        dense = AscendModelSlimConfig(
            {
                **rotations,
                TARGET + ".fa_v.scale": "FAQuant",
                TARGET + ".quant_type": "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL",
            }
        )
        partial = AscendModelSlimConfig({TARGET + ".q_rot": "FLOAT"})
        with self.assertRaisesRegex(ValueError, "must declare q_rot and k_rot together"):
            partial.get_quant_method(Mock(spec=Attention, kv_cache_dtype="mxfp4"), TARGET + ".attn")

        self.assertFalse(dense.enable_qfa_mxfp_c4_quant)
        dense.get_quant_method(Mock(spec=Attention, kv_cache_dtype="mxfp4"), TARGET + ".attn")
        for quant, is_dense in ((qsa, False), (dense, True)):
            with self.subTest(is_dense=is_dense):
                self.assertEqual(quant.enable_qfa_mxfp_c4_quant, is_dense)
                mapper = quant.get_cache_scale_mapper()
                self.assertEqual(mapper._map_name(TARGET + ".fa_v.scale"), TARGET + ".attn.v_cache_scale")
                self.assertEqual(
                    mapper._map_name(TARGET + ".q_rot"),
                    TARGET + ".attn._mxfp_q_rot" if is_dense else TARGET + ".q_rot",
                )

    def test_reload_only_remaps_weights_after_c4_layer_selection(self):
        desc = {
            TARGET + ".q_rot": "FLOAT",
            TARGET + ".k_rot": "FLOAT",
            TARGET + ".quant_type": "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL",
            TARGET + ".fa_v.scale": "FAQuant",
        }
        quant = AscendModelSlimConfig(desc)
        self.assertEqual(quant.get_cache_scale_mapper()._map_name(TARGET + ".q_rot"), TARGET + ".q_rot")
        quant.get_quant_method(Mock(spec=Attention, kv_cache_dtype="mxfp4"), TARGET + ".attn")
        with patch.object(modelslim_config, "get_current_vllm_config_or_none", return_value=None):
            mapper = quant.get_cache_scale_mapper()
            self.assertEqual(mapper._map_name(TARGET + ".q_rot"), TARGET + ".attn._mxfp_q_rot")
            self.assertEqual(mapper._map_name(TARGET + ".fa_v.scale"), TARGET + ".attn.v_cache_scale")

    def test_modelslim_fa3_scale_is_loaded_as_static_layer_scale(self):
        raw = torch.tensor([124, 126, 127, 128], dtype=torch.uint8).repeat(128).view(512, 1)
        desc = {
            TARGET + ".quant_type": "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL",
            TARGET + ".fa_v.scale": "FAQuant",
            "fa_quant_type": "FAKQuant",
            TARGET + ".fa_v.offset": "FAQuant",
        }
        layer, method = self._layer(desc)
        self._load(layer, {"fa_v.scale": raw, "fa_v.offset": torch.zeros_like(raw)})
        method.process_weights_after_loading(layer)
        self._check_static_scale(layer, raw.flatten())

    def test_v_scale_and_rotation_validation(self):
        layer, _ = self._layer({})
        with self.assertRaisesRegex(ValueError, "not declared"):
            layer.v_cache_scale.weight_loader(layer.v_cache_scale, torch.full((512,), 128, dtype=torch.uint8))
        with self.assertRaisesRegex(ValueError, "finite"):
            _c4_scale_loader(torch.empty(512, dtype=torch.uint8), torch.full((512, 1), 0, dtype=torch.uint8))

        with self.assertRaisesRegex(ValueError, "must declare q_rot and k_rot together"):
            self._layer({TARGET + ".q_rot": "FLOAT"})
        rotation = torch.eye(256).roll(1, 0)
        desc = {f"{TARGET}.{name}": "FLOAT" for name in ("q_rot", "k_rot")}
        layer, method = self._layer(desc)
        self._load(layer, {"q_rot": rotation, "k_rot": rotation.T.contiguous()})
        with self.assertRaisesRegex(ValueError, "matching finite"):
            method.process_weights_after_loading(layer)

    def test_rotation_loader_requires_fp32_square_weights(self):
        with self.assertRaisesRegex(ValueError, "FP32"):
            _c4_rotation_loader(torch.empty(256, 256), torch.eye(256, dtype=torch.bfloat16))

    def test_v_scale_sharding_covers_split_and_replicated_heads(self):
        for tp, heads, rank, expected in ((2, 4, 1, [2, 3]), (4, 2, 2, [1])):
            with (
                self.subTest(tp=tp, heads=heads),
                patch.object(mxfp_c4, "get_tensor_model_parallel_world_size", return_value=tp),
                patch.object(mxfp_c4, "get_tensor_model_parallel_rank", return_value=rank),
            ):
                weights = torch.arange(124, 124 + heads, dtype=torch.uint8).view(-1, 1).expand(-1, 256)
                param = torch.empty(len(expected) * 256, dtype=torch.uint8)
                _c4_scale_loader(param, weights, head_size=256)
                torch.testing.assert_close(param.view(-1, 256), weights[expected])

    def test_v_scale_rejects_incompatible_tp(self):
        with (
            patch.object(mxfp_c4, "get_tensor_model_parallel_world_size", return_value=3),
            patch.object(mxfp_c4, "get_tensor_model_parallel_rank", return_value=0),
            self.assertRaisesRegex(ValueError, "heads incompatible with TP=3"),
        ):
            _c4_scale_loader(torch.empty(256, dtype=torch.uint8), torch.full((512,), 127, dtype=torch.uint8))


class TestC4MXFPMTP(TestBase):
    @staticmethod
    def _speculative(target, draft, method="mtp", dtype="mxfp4"):
        return SimpleNamespace(
            method=method,
            kv_cache_dtype=dtype,
            target_model_config=SimpleNamespace(architecture=target),
            draft_model_config=SimpleNamespace(architecture=draft),
        )

    def test_mtp_validator_accepts_native_pair_and_rejects_other_combinations(self):
        _validate_mxfp4_mtp(self._speculative("Qwen3_5ForCausalLM", "Qwen3_5MTP"))
        with self.assertRaisesRegex(ValueError, "kv_cache_dtype"):
            _validate_mxfp4_mtp(self._speculative("Qwen3_5ForCausalLM", "Qwen3_5MTP", dtype="mxfp8"))
        with self.assertRaisesRegex(NotImplementedError, "native MTP"):
            _validate_mxfp4_mtp(self._speculative("Qwen3_5ForCausalLM", "DeepSeekMTP"))

    def test_target_and_draft_share_three_cache_views(self):
        from vllm_ascend.worker.v2 import attn_utils

        config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="mxfp4"))
        spec = mxfp4_cache_spec(FullAttentionSpec(block_size=512, num_kv_heads=2, head_size=256, dtype=torch.uint8))
        group = attn_utils.AttentionGroup(
            kv_cache_group_id=0,
            kv_cache_spec=spec,
            layer_names=["target", "draft"],
            backend=AscendC4MXFPAttentionBackend,
        )
        cache = SimpleNamespace(num_blocks=2, kv_cache_groups=[group], kv_cache_tensors=[])
        raw = {name: torch.zeros(2 * spec.page_size_bytes, dtype=torch.int8) for name in group.layer_names}
        with patch.object(attn_utils, "get_current_vllm_config", return_value=config):
            views = attn_utils._reshape_kv_cache_v2([group], raw, "mxfp4", [512], {}, cache)
        self.assertEqual(set(views), {"target", "draft"})
        for name in group.layer_names:
            k, ks, v = views[name]
            self.assertEqual((k.dtype, ks.dtype, v.dtype), (torch.uint8,) * 3)
            self.assertEqual(k.shape, (2, 2, 4, 512, 32))
            self.assertEqual(k.shape, v.shape)
            self.assertEqual(k.data_ptr(), raw[name].data_ptr())


class TestC4MXFPQfaQueryPlan(_C4LayerTest):
    def _prepare_layer(self, prefix, dim, use_qk, use_v):
        tensors = {}
        if use_qk:
            tensors["q_rot"] = tensors["k_rot"] = torch.eye(dim).roll(1, 0)
        if use_v:
            tensors["v_rot"] = torch.eye(dim).roll(2, 0)
            tensors["o_rot"] = tensors["v_rot"].T.contiguous()
        desc = {f"{prefix}.{name}": "FLOAT" for name in tensors} | {
            prefix + ".quant_type": "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL",
            prefix + ".fa_v.scale": "FAQuant",
            prefix + ".fa_v.offset": "FAQuant",
            "fa_quant_type": "FAKQuant",
        }
        scale = (torch.arange(2 * dim) % 17 + 114).to(torch.uint8)
        tensors.update({"fa_v.scale": scale.view(-1, 1), "fa_v.offset": torch.zeros((2 * dim, 1), dtype=torch.uint8)})
        layer, method = self._layer(desc, prefix, dim)
        self._load(layer, tensors, prefix)
        method.process_weights_after_loading(layer)
        self._check_static_scale(layer, scale)
        impl = layer.impl
        impl.num_heads, impl.num_kv_heads, impl.head_size, impl.scale = 16, 2, dim, dim**-0.5
        impl.kv_sharing_target_layer_name = impl.sliding_window = None
        impl.vllm_config = self.config
        return layer

    def test_dispatches_fused_and_unfused_paths_once_each(self):
        for device, has_tilelang, use_qk, use_v in (
            (AscendDeviceType.A3, True, False, False),
            (AscendDeviceType.A5, True, True, True),
            (AscendDeviceType.A5, False, True, True),
        ):
            with self.subTest(device=device, has_tilelang=has_tilelang):
                self._forward(256, use_qk, use_v, device=device, has_tilelang=has_tilelang, tokens=1)

    def _forward(self, dim, use_qk, use_v, *, device, has_tilelang, tokens):
        from vllm_ascend.ops.tilelang import qkv_rotate_quant_cache
        from vllm_ascend.ops.triton import mxfp4_cache

        with (
            patch.object(mxfp_c4, "HAS_TILELANG", has_tilelang),
            patch.object(mxfp_c4, "get_current_hardware_profile", return_value=get_hardware_profile(device)),
        ):
            layer = self._prepare_layer(TARGET, dim, use_qk, use_v)
        q = torch.randn((tokens, 16, dim), dtype=torch.bfloat16)
        k, v = (torch.randn((tokens, 2, dim), dtype=torch.bfloat16) for _ in range(2))
        qfa_output = torch.randn_like(q)
        output = torch.full((tokens + 1, 16, dim), 37, dtype=torch.bfloat16)
        metadata = AscendMetadata(
            num_actual_tokens=tokens,
            max_query_len=1,
            slot_mapping=torch.arange(tokens),
            causal=True,
            query_start_loc_gpu=torch.arange(tokens + 1, dtype=torch.int32),
            seq_lens_gpu=torch.ones(tokens, dtype=torch.int32),
        )
        spec = mxfp4_cache_spec(FullAttentionSpec(block_size=512, num_kv_heads=2, head_size=dim, dtype=torch.uint8))
        cache = mxfp4_cache_views_for_spec(torch.empty(spec.page_size_bytes, dtype=torch.int8), spec, 512)
        packed = torch.zeros((tokens, 16, dim // 2), dtype=torch.uint8)
        scales = torch.zeros((tokens, 16, dim // 64, 2), dtype=torch.uint8)
        ops = SimpleNamespace(quant_flash_attn=Mock(return_value=(qfa_output, None)), quant_flash_attn_metadata=Mock())
        with (
            patch.dict("sys.modules", {"flashinfer": ops}),
            patch.object(attention_c4_mxfp, "notify_kv_cache_written"),
            patch.object(
                qkv_rotate_quant_cache,
                "qkv_rotate_quant_cache",
                return_value=(packed, scales.view(2, tokens, 8, dim // 64, 2)),
            ) as prepare,
            patch.object(
                attention_c4_mxfp.torch_npu,
                "npu_dynamic_mx_quant",
                side_effect=[(packed, scales), (packed[:, :2], scales[:, :2])],
            ) as quantize,
            patch.object(mxfp4_cache, "write_mxfp4_cache") as write,
        ):
            self.assertIs(layer.impl.forward(layer, q, k, v, cache, metadata, output=output), output)

        expected = qfa_output @ layer._mxfp_v_rotation_t if use_v else qfa_output
        torch.testing.assert_close(output[:tokens], expected)
        self.assertTrue((output[tokens:] == 37).all())
        fused = device == AscendDeviceType.A5 and has_tilelang and use_qk
        self.assertEqual(prepare.call_count, int(fused))
        self.assertEqual(write.call_count, int(not fused))
        self.assertEqual(quantize.call_count, 0 if fused else 2)
        qfa = ops.quant_flash_attn.call_args
        self.assertEqual(qfa.kwargs["quant_mode"], 14)
        self.assertEqual(qfa.kwargs["quant_schema"], 2)
        self.assertIs(qfa.args[5], layer._mxfp_static_v_descale)

    def test_rejects_shared_or_incomplete_cache(self):
        impl = object.__new__(AscendC4MXFPAttentionBackendImpl)
        impl.vllm_config = self.config
        for target, count, error in (("other_layer", 3, "cross-layer"), (None, 2, "cache views")):
            impl.kv_sharing_target_layer_name = target
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, error):
                impl.forward(None, None, None, None, (None,) * count, AscendMetadata(), output=torch.empty(1))


class TestC4MXFPQfaMetadataPlan(TestBase):
    def test_discarded_capture_does_not_reuse_live_metadata(self):
        first, second = (object.__new__(AscendC4MXFPAttentionBackendImpl) for _ in range(2))
        metadata = AscendMetadata(
            num_actual_tokens=5,
            query_start_loc_gpu=torch.tensor([0, 5], dtype=torch.int32),
            seq_lens_gpu=torch.tensor([5], dtype=torch.int32),
        )
        first._begin_qfa_layer(metadata)
        dry = first._qfa_step_lengths(metadata, 5)
        dry[0].zero_()
        dry[1].zero_()
        metadata.qfa_metadata_cache["plan"] = object()
        second._begin_qfa_layer(metadata)
        self.assertIs(second._qfa_step_lengths(metadata, 5), dry)
        first._begin_qfa_layer(metadata)
        live = first._qfa_step_lengths(metadata, 5)
        self.assertEqual(live[0].tolist(), [0, 5])
        self.assertEqual(live[1].tolist(), [5])
        self.assertNotIn("plan", metadata.qfa_metadata_cache)
