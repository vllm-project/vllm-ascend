# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""C4 MXFP attention, static V scales and packed KV cache."""

from dataclasses import replace
from itertools import product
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
DRAFT = "mtp.layers.0.self_attn"


class TestC4MXFPCacheLayout(TestBase):
    def test_packed_sections_preserve_page_padding_and_storage_offset(self):
        from vllm_ascend.worker.v2.attn_utils import create_cache_component_views

        # Each physical block stores K, K scales and V. V scales live on the layer.
        for layout, dim, heads, ratio, padding in (
            ("PA_NZ", 256, 2, 1, 0),
            ("PA_NZ", 256, 2, 9, 256),
            ("PA_NZ", 128, 1, 8, 256),
            ("PA_BBND", 256, 2, 2, 0),
            ("PA_BNBD", 256, 2, 2, 8192),
        ):
            with self.subTest(layout=layout, dim=dim, ratio=ratio):
                spec = mxfp4_cache_spec(
                    FullAttentionSpec(block_size=512 * ratio, num_kv_heads=heads, head_size=dim, dtype=torch.bfloat16)
                )
                payload = 512 * heads * (dim + dim // 32)
                self.assertEqual(spec.state_content_bytes, dim + dim // 32)
                self.assertEqual(spec.page_size_bytes, ratio * payload)
                pitch = payload + padding
                spec = replace(spec, page_size_padded=ratio * pitch)
                blocks = 2 * ratio
                backing = torch.full((128 + blocks * pitch + 64,), 99, dtype=torch.int8)
                raw = backing[128:-64]
                k, ks, v = mxfp4_cache_views_for_spec(raw, spec, 512, layout=layout)
                if layout == "PA_NZ":
                    self.assertEqual(k.shape, (blocks, heads, dim // 64, 512, 32))
                    self.assertEqual(ks.shape, (blocks, heads, 32, dim // 64, 16, 2))
                    shapes, dtypes = AscendC4MXFPAttentionBackend.get_runtime_shapes_and_dtypes(
                        spec, 2, kernel_block_size=512
                    )
                    self.assertEqual(shapes, (k.shape, ks.shape, v.shape))
                    self.assertEqual(dtypes, (torch.uint8,) * 3)
                    unified = create_cache_component_views(raw, shapes, dtypes, pitch)
                    for actual, expected in zip(unified, (k, ks, v), strict=True):
                        self.assertEqual(actual.data_ptr(), expected.data_ptr())
                        self.assertEqual(actual.stride(), expected.stride())
                else:
                    rows = (512, heads) if layout == "PA_BBND" else (heads, 512)
                    self.assertEqual(k.shape, (blocks, *rows, dim // 2))
                    self.assertEqual(ks.shape, (blocks, *rows, dim // 64, 2))
                self.assertEqual(v.shape, k.shape)
                pages = raw.view(blocks, pitch)
                start = 0
                for marker, view in enumerate((k, ks, v), start=1):
                    self.assertEqual(view.stride(0), pitch)
                    self.assertTrue(view[0].is_contiguous())
                    end = start + view[0].numel()
                    view[1].fill_(marker)
                    self.assertTrue((pages[1, start:end] == marker).all())
                    start = end
                self.assertEqual(start, payload)
                self.assertTrue((pages[1, payload:] == 99).all())
                self.assertTrue((pages[0] == 99).all() and (pages[2:] == 99).all())
                self.assertTrue((backing[:128] == 99).all() and (backing[-64:] == 99).all())

    def test_hybrid_planning_allows_one_token_but_views_require_whole_blocks(self):
        spec = AscendC4MXFPAttentionBackend.customize_spec(
            FullAttentionSpec(block_size=1, num_kv_heads=2, head_size=256, dtype=torch.uint8)
        )
        self.assertEqual(spec.page_size_bytes, 2 * 264)
        self.assertEqual((spec.head_size, spec.head_size_v), (256, 256))
        self.assertEqual(AscendC4MXFPAttentionBackend.get_supported_kernel_block_sizes(), [512])
        for size in (0, 128, 768):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "whole kernel blocks"):
                mxfp_blocks_per_page(size, 512)
        for padding in (1, 32):
            padded = replace(spec, block_size=1024, page_size_padded=1024 * 2 * 264 + padding)
            with self.subTest(padding=padding), self.assertRaisesRegex(ValueError, "aligned stride"):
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
    def test_failed_dense_c4_selection_does_not_enable_mapping(self):
        quant = AscendModelSlimConfig({TARGET + ".q_rot": "FLOAT"})
        with self.assertRaisesRegex(ValueError, "must declare q_rot and k_rot together"):
            quant.get_quant_method(Mock(spec=Attention, kv_cache_dtype="mxfp4"), TARGET + ".attn")
        self.assertFalse(quant.enable_qfa_mxfp_c4_quant)

    def test_mxfp4_recipe_only_remaps_rotations_for_dense_c4(self):
        desc = {
            TARGET + ".fa_v.scale": "FAQuant",
            **{f"{TARGET}.{name}_rot": "FLOAT" for name in "qkvo"},
        }
        qsa = AscendModelSlimConfig(
            {
                **desc,
                TARGET + ".quant_type": "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL",
                TARGET + ".indexer.quant_type": "QK_MXFP4_DYNAMIC",
            }
        )
        dense = AscendModelSlimConfig({**desc, TARGET + ".quant_type": "V_MXFP4_PER_CHANNEL"})
        self.assertFalse(dense.enable_qfa_mxfp_c4_quant)
        dense.get_quant_method(Mock(spec=Attention, kv_cache_dtype="mxfp4"), TARGET + ".attn")
        for quant, is_dense in ((qsa, False), (dense, True)):
            with self.subTest(is_dense=is_dense):
                self.assertEqual(quant.enable_qfa_mxfp_c4_quant, is_dense)
                mapper = quant.get_cache_scale_mapper()
                self.assertEqual(mapper._map_name(TARGET + ".fa_v.scale"), TARGET + ".attn.v_cache_scale")
                for name in ("q_rot", "k_rot", "v_rot", "o_rot"):
                    source = f"{TARGET}.{name}"
                    self.assertEqual(mapper._map_name(source), f"{TARGET}.attn._mxfp_{name}" if is_dense else source)

    def test_reload_only_remaps_weights_after_c4_layer_selection(self):
        desc = {
            TARGET + ".q_rot": "FLOAT",
            TARGET + ".k_rot": "FLOAT",
            TARGET + ".quant_type": "V_MXFP4_PER_CHANNEL",
            TARGET + ".fa_v.scale": "FAQuant",
        }
        quant = AscendModelSlimConfig(desc)
        self.assertEqual(quant.get_cache_scale_mapper()._map_name(TARGET + ".q_rot"), TARGET + ".q_rot")
        quant.get_quant_method(Mock(spec=Attention, kv_cache_dtype="mxfp4"), TARGET + ".attn")
        with patch.object(modelslim_config, "get_current_vllm_config_or_none", return_value=None):
            mapper = quant.get_cache_scale_mapper()
            self.assertEqual(mapper._map_name(TARGET + ".q_rot"), TARGET + ".attn._mxfp_q_rot")
            self.assertEqual(mapper._map_name(TARGET + ".fa_v.scale"), TARGET + ".attn.v_cache_scale")

    def test_modelslim_fp32_and_fa3_scales(self):
        fp32 = torch.tensor([0.25, 0.35, 0.4, 0.5, 0.6, 0.9, 1.5, 2.6]).repeat(64)
        encoded = torch.tensor([125, 125, 126, 126, 126, 127, 128, 128], dtype=torch.uint8).repeat(64)
        raw = torch.tensor([124, 126, 127, 128], dtype=torch.uint8).repeat(128).view(512, 1)
        for prefix in (TARGET, DRAFT):
            for recipe, key, kind, weight, expected in (
                ("V_FP4_E2M1_PER_CHANNEL", "v_proj.v_scale", "FP4_E2M1_PER_CHANNEL", fp32, encoded),
                ("V_MXFP4_PER_CHANNEL", "fa_v.scale", "FAQuant", raw, raw.flatten()),
            ):
                with self.subTest(prefix=prefix, recipe=recipe):
                    desc = {prefix + ".quant_type": recipe, f"{prefix}.{key}": kind}
                    tensors = {key: weight}
                    if key == "fa_v.scale":
                        desc.update({"fa_quant_type": "FAKQuant", prefix + ".fa_v.offset": "FAQuant"})
                        tensors["fa_v.offset"] = torch.zeros_like(raw)
                    layer, method = self._layer(desc, prefix)
                    self._load(layer, tensors, prefix)
                    method.process_weights_after_loading(layer)
                    self._check_static_scale(layer, expected)
                    self.assertFalse(layer.impl.use_tilelang_qkv)

    def test_inconsistent_scale_declarations(self):
        fa3 = {"fa_v.scale": "FAQuant", "quant_type": "V_MXFP4_PER_CHANNEL"}
        fp32 = {"v_proj.v_scale": "FP4_E2M1_PER_CHANNEL"}
        for fields, error in (
            ({**fa3, "v_proj.kv_cache_scale": "V4"}, "Ambiguous"),
            ({**fp32, "v_proj.kv_cache_scale": "V4"}, "Ambiguous"),
            ({**fa3, "quant_type": "V_MXFP8_PER_CHANNEL"}, "Expected V_MXFP4"),
            ({"quant_type": "V_MXFP4_PER_CHANNEL"}, "Missing"),
            ({"quant_type": "V_FP4_E2M1_PER_CHANNEL"}, "Missing"),
            ({"v_proj.v_scale": "FLOAT"}, "Expected FP4_E2M1_PER_CHANNEL"),
        ):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, error):
                self._layer({f"{TARGET}.{key}": value for key, value in fields.items()})

    def test_v_scale_must_match_declared_weights(self):
        layer, _ = self._layer({})
        with self.assertRaisesRegex(ValueError, "not declared"):
            layer.v_cache_scale.weight_loader(layer.v_cache_scale, torch.full((512,), 128, dtype=torch.uint8))
        for key, kind in (("v_proj.kv_cache_scale", "V4"), ("v_proj.v_scale", "FP4_E2M1_PER_CHANNEL")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "not loaded"):
                layer, method = self._layer({f"{TARGET}.{key}": kind})
                method.process_weights_after_loading(layer)

    def test_invalid_scale_values_are_rejected_before_normalization(self):
        layer, _ = self._layer({TARGET + ".v_proj.v_scale": "FP4_E2M1_PER_CHANNEL"})
        with self.assertRaisesRegex(ValueError, "must be FP32"):
            layer.v_cache_scale.weight_loader(layer.v_cache_scale, torch.ones(512, dtype=torch.bfloat16))
        for bad in (0.0, -0.25, float("nan"), float("inf"), 2.0**-127):
            scales = torch.ones(512)
            scales[42] = bad
            with self.subTest(fp32=bad), self.assertRaisesRegex(ValueError, "V scale"):
                layer.v_cache_scale.weight_loader(layer.v_cache_scale, scales)
        for bad in (0, 255):
            with self.subTest(e8m0=bad), self.assertRaisesRegex(ValueError, "finite"):
                _c4_scale_loader(torch.empty(512, dtype=torch.uint8), torch.full((512, 1), bad, dtype=torch.uint8))

    def test_rotation_pairs_must_be_declared_loaded_and_consistent(self):
        rotation = torch.eye(256).roll(1, 0)
        for first, second in (("q_rot", "k_rot"), ("v_rot", "o_rot")):
            for name in (first, second):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "together"):
                    self._layer({f"{TARGET}.{name}": "FLOAT"})
            with self.subTest(pair=first):
                desc = {f"{TARGET}.{name}": "FLOAT" for name in (first, second)}
                layer, method = self._layer(desc)
                self._load(layer, {first: rotation})
                with self.assertRaisesRegex(ValueError, "matching finite"):
                    method.process_weights_after_loading(layer)
                self._load(layer, {second: rotation.T.contiguous() if first == "q_rot" else rotation})
                with self.assertRaisesRegex(ValueError, "matching finite"):
                    method.process_weights_after_loading(layer)

    def test_rotation_loader_requires_square_fp32_weights(self):
        for weight in (torch.eye(256, dtype=torch.bfloat16), torch.empty(128, 512)):
            with self.subTest(shape=weight.shape), self.assertRaisesRegex(ValueError, "FP32"):
                _c4_rotation_loader(torch.empty(256, 256), weight)

    def test_v_scale_sharding_and_replication(self):
        for tp, heads, expected in (
            (1, 2, [[0, 1]]),
            (2, 4, [[0, 1], [2, 3]]),
            (3, 6, [[0, 1], [2, 3], [4, 5]]),
            (3, 1, [[0], [0], [0]]),
            (4, 2, [[0], [0], [1], [1]]),
        ):
            for dim in (128, 256):
                weights = torch.arange(124, 124 + heads, dtype=torch.uint8).view(-1, 1).expand(-1, dim)
                for rank, indices in enumerate(expected):
                    with (
                        self.subTest(tp=tp, heads=heads, rank=rank, dim=dim),
                        patch.object(mxfp_c4, "get_tensor_model_parallel_world_size", return_value=tp),
                        patch.object(mxfp_c4, "get_tensor_model_parallel_rank", return_value=rank),
                    ):
                        param = torch.empty(len(indices) * dim, dtype=torch.uint8)
                        _c4_scale_loader(param, weights.reshape(-1, 1), head_size=dim)
                        torch.testing.assert_close(param.view(-1, dim), weights[indices])

    def test_incompatible_tp_is_rejected(self):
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

    def test_native_mtp_method_and_cache_dtype(self):
        for target, draft in (
            ("Qwen3_5MoeForConditionalGeneration", "Qwen3_5MoeMTP"),
            ("Qwen3_5ForCausalLM", "Qwen3_5MTP"),
        ):
            for dtype in (None, "mxfp4"):
                with self.subTest(target=target, dtype=dtype):
                    _validate_mxfp4_mtp(self._speculative(target, draft, dtype=dtype))
        for dtype in ("int8", "auto", "bfloat16", "mxfp8"):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "kv_cache_dtype"):
                _validate_mxfp4_mtp(self._speculative("Qwen3_5ForConditionalGeneration", "Qwen3_5MTP", dtype=dtype))

    def test_other_draft_models_are_rejected(self):
        for target, draft, method in (
            ("Qwen3_5ForCausalLM", "DeepSeekMTP", "mtp"),
            ("Qwen3_5MoeForConditionalGeneration", "Qwen3_5MTP", "mtp"),
            ("OtherForCausalLM", "Qwen3_5MTP", "mtp"),
            ("Qwen3_5ForCausalLM", "Qwen3_5MTP", "draft_model"),
            ("Qwen3_5ForCausalLM", None, "mtp"),
        ):
            with (
                self.subTest(target=target, draft=draft, method=method),
                self.assertRaisesRegex(NotImplementedError, "native MTP"),
            ):
                _validate_mxfp4_mtp(self._speculative(target, draft, method))

    def test_target_and_draft_get_the_same_three_views(self):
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
        for name in group.layer_names:
            k, ks, v = views[name]
            self.assertEqual((k.dtype, v.dtype, ks.dtype), (torch.uint8,) * 3)
            self.assertEqual(k.shape, (2, 2, 4, 512, 32))
            self.assertEqual(k.shape, v.shape)
            self.assertEqual(k.data_ptr(), raw[name].data_ptr())


class TestC4MXFPQfaQueryPlan(_C4LayerTest):
    def _prepare_layer(self, prefix, dim, use_qk, use_v, use_scale):
        tensors = {}
        if use_qk:
            # A nonsymmetric rotation catches accidental transposes in both paths.
            tensors["q_rot"] = tensors["k_rot"] = torch.eye(dim).roll(1, 0)
        if use_v:
            tensors["v_rot"] = torch.eye(dim).roll(2, 0)
            tensors["o_rot"] = tensors["v_rot"].T.contiguous()
        desc = {f"{prefix}.{name}": "FLOAT" for name in tensors}
        scale = torch.full((2 * dim,), 127, dtype=torch.uint8)
        if use_scale:
            desc.update({"kv_cache_type": "V4", prefix + ".v_proj.kv_cache_scale": "V4"})
            scale = (torch.arange(2 * dim) % 17 + 114).to(torch.uint8)
            tensors["v_proj.kv_cache_scale"] = scale.view(-1, 1)
            tensors["v_proj.kv_cache_offset"] = torch.zeros_like(scale).view(-1, 1)
        layer, method = self._layer(desc, prefix, dim)
        self._load(layer, tensors, prefix)
        method.process_weights_after_loading(layer)
        self._check_static_scale(layer, scale)
        self.assertFalse(any(param.ndim == 2 for param in layer.parameters()))
        self.assertEqual(sum(buf.ndim == 2 for buf in layer.buffers()), 2 * (use_qk + use_v))
        for group, key in (("qk", "q_rot"), ("v", "v_rot")):
            if key in tensors:
                name = f"_mxfp_{group}_rotation"
                for suffix, expected in (("_t", tensors[key]), ("", tensors[key].T)):
                    rotation = getattr(layer, name + suffix)
                    self.assertTrue(rotation.is_contiguous())
                    torch.testing.assert_close(rotation, expected.bfloat16())
        impl = layer.impl
        impl.num_heads, impl.num_kv_heads, impl.head_size, impl.scale = 16, 2, dim, dim**-0.5
        impl.kv_sharing_target_layer_name = impl.sliding_window = None
        impl.vllm_config = self.config
        return layer

    def test_independent_rotations_and_static_scale_on_a3(self):
        # An installed TileLang package must not enable the A5-only kernel on A3.
        for prefix, qk, v, scale in product((TARGET, DRAFT), (False, True), (False, True), (False, True)):
            with self.subTest(prefix=prefix, qk=qk, v=v, scale=scale):
                self._forward(prefix, 256, qk, v, scale, device=AscendDeviceType.A3, has_tilelang=True, tokens=2)

    def test_tilelang_and_unfused_dispatch_on_a5(self):
        for dim, tilelang, v in product((128, 256), (False, True), (False, True)):
            with self.subTest(dim=dim, tilelang=tilelang, v=v):
                self._forward(TARGET, dim, True, v, True, device=AscendDeviceType.A5, has_tilelang=tilelang, tokens=1)

    def _forward(self, prefix, dim, use_qk, use_v, use_scale, *, device, has_tilelang, tokens):
        from vllm_ascend.ops.tilelang import qkv_rotate_quant_cache
        from vllm_ascend.ops.triton import mxfp4_cache

        with (
            patch.object(mxfp_c4, "HAS_TILELANG", has_tilelang),
            patch.object(mxfp_c4, "get_current_hardware_profile", return_value=get_hardware_profile(device)),
        ):
            layer = self._prepare_layer(prefix, dim, use_qk, use_v, use_scale)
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
        if device == AscendDeviceType.A5 and has_tilelang:
            prepare.assert_called_once()
            args = prepare.call_args.args
            self.assertIs(args[3], layer._mxfp_qk_rotation_t)
            self.assertIs(prepare.call_args.kwargs["v_rotation_t"], getattr(layer, "_mxfp_v_rotation_t", None))
            self.assertIs(args[4], layer.v_cache_scale_float_reciprocal)
            torch.testing.assert_close(args[5], metadata.slot_mapping)
            self.assertEqual(args[9:], (True, "PA_NZ"))
            written = args[6:9]
        else:
            prepare.assert_not_called()
            for call, tensor in zip(quantize.call_args_list, (q, k), strict=True):
                self.assertEqual((call.kwargs["block_size"], call.kwargs["scale_alg"]), (32, 2))
                torch.testing.assert_close(call.args[0], tensor @ layer._mxfp_qk_rotation if use_qk else tensor)
            write.assert_called_once()
            args = write.call_args.args
            torch.testing.assert_close(args[1], v @ layer._mxfp_v_rotation if use_v else v)
            self.assertIs(args[3], layer.v_cache_scale_float_reciprocal)
            written = args[4]

        qfa = ops.quant_flash_attn.call_args
        for call in (ops.quant_flash_attn_metadata.call_args, qfa):
            self.assertEqual(call.kwargs["backend"], "ascendc")
            self.assertEqual(call.kwargs["quant_mode"], 14)
            self.assertEqual(call.kwargs["layout_q_descale"], "N2TGD")
            self.assertNotIn("v_descale_mode", call.kwargs)
        self.assertIs(qfa.kwargs["metadata"], ops.quant_flash_attn_metadata.return_value)
        self.assertNotIn("out", qfa.kwargs)
        self.assertEqual(qfa.kwargs["quant_schema"], 2)
        self.assertIs(qfa.args[5], layer._mxfp_static_v_descale)
        k_cache, k_scale_cache, v_cache = cache
        for view, writer, index in zip((k_cache, v_cache, k_scale_cache), written, (1, 2, 4), strict=True):
            self.assertIs(writer, view)
            self.assertEqual(qfa.args[index].data_ptr(), view.data_ptr())

    def test_rejects_shared_or_incomplete_cache(self):
        impl = object.__new__(AscendC4MXFPAttentionBackendImpl)
        impl.vllm_config = self.config
        for target, count, error in (("other_layer", 3, "cross-layer"), (None, 2, "cache views")):
            impl.kv_sharing_target_layer_name = target
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, error):
                impl.forward(None, None, None, None, (None,) * count, AscendMetadata(), output=torch.empty(1))


class TestC4MXFPQfaMetadataPlan(TestBase):
    def test_discarded_capture_never_supplies_live_metadata(self):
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
        second._begin_qfa_layer(metadata)
        self.assertIs(second._qfa_step_lengths(metadata, 5), live)
