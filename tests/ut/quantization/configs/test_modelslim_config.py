import gc
import json
import os
import tempfile
import weakref
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from safetensors.torch import save_file
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.model_loader.reload import layerwise
from vllm.model_executor.models.utils import WeightsMapper

from tests.ut.base import TestBase
from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.quantization.configs.modelslim_config import (
    MODELSLIM_CONFIG_FILENAME,
    AscendModelSlimConfig,
    _make_modelslim_moe_weight_loader,
    get_quant_type_for_layer,
)
from vllm_ascend.utils import get_rotation_path, vllm_version_is


class TestAscendModelSlimConfig(TestBase):
    def setUp(self):
        self.sample_config = {
            "weight": "INT8",
            "fa_quant_type": "C8",
            "layers.1.fa_k.scale": "C8",
            "layer1.weight": "INT8",
            "layer2.weight": "FLOAT",
            "fused_layer.weight": "FLOAT",
            "fused_layer.shard1.weight": "FLOAT",
            "fused_layer.shard2.weight": "FLOAT",
            "shard1.weight": "FLOAT",
            "shard2.weight": "FLOAT",
        }
        self.ascend_config = AscendModelSlimConfig(self.sample_config)
        self.ascend_config.packed_modules_mapping = {}

    def test_init(self):
        self.assertEqual(self.ascend_config.quant_description, self.sample_config)

    def test_repr(self):
        repr_str = repr(self.ascend_config)
        self.assertTrue(repr_str.startswith("AscendModelSlimConfig:\n"))

    def test_from_metadata_only_config_defers_description_load(self):
        config = AscendModelSlimConfig.from_config({"quant_method": "ascend", "model_quant_type": "W8A8_DYNAMIC"})
        self.assertEqual(config.quant_description, {})

    def test_deepseek_v41_model_mapping_and_expert_discovery(self):
        from vllm.model_executor.model_loader.utils import configure_quant_config

        from vllm_ascend.models.deepseek_v41.dspark import DSparkDeepseekV41ForCausalLM
        from vllm_ascend.models.deepseek_v41.model import AscendDeepseekV41LLMForCausalLM
        from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM

        for model in (AscendDeepseekV41LLMForCausalLM, AscendDeepseekV41ForCausalLM, DSparkDeepseekV41ForCausalLM):
            for root in ("model.layers.0", "language_model.model.layers.0"):
                description = {
                    f"layers.0.ffn.{part}.{name}.weight": "W8A8_DYNAMIC"
                    for part in ("shared_experts", "experts.0")
                    for name in ("w1", "w2", "w3")
                }
                config = AscendModelSlimConfig(description)
                original = {key: list(value) for key, value in model.packed_modules_mapping.items()}
                try:
                    configure_quant_config(config, model)
                    config._update_packed_modules_mapping("deepseek_v41")
                    self.assertEqual(config.packed_modules_mapping["gate_up_proj"], ["gate_proj", "up_proj"])
                    for module in ("shared_experts.gate_up_proj", "experts"):
                        self.assertEqual(
                            get_quant_type_for_layer(
                                description,
                                f"{root}.mlp.{module}",
                                config.packed_modules_mapping,
                                prefix_mapper=lambda name, config=config: config.quant_prefix_mapper(
                                    "deepseek_v41", name
                                ),
                            ),
                            "W8A8_DYNAMIC",
                        )
                    description["layers.0.ffn.shared_experts.w3.weight"] = "FLOAT"
                    with self.assertRaises(ValueError):
                        get_quant_type_for_layer(
                            description,
                            f"{root}.mlp.shared_experts.gate_up_proj",
                            config.packed_modules_mapping,
                            prefix_mapper=lambda name, config=config: config.quant_prefix_mapper("deepseek_v41", name),
                        )
                finally:
                    model.packed_modules_mapping.clear()
                    model.packed_modules_mapping.update(original)

    def test_metadata_only_load_preserves_metadata(self):
        metadata = {"quant_method": "ascend", "model_quant_type": "W8A8_DYNAMIC"}
        config = AscendModelSlimConfig.from_config(metadata)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / MODELSLIM_CONFIG_FILENAME
            path.write_text(json.dumps({"layer.weight": "W8A8_DYNAMIC"}))
            config.maybe_update_config(directory)
        self.assertEqual(config.quant_description, {**metadata, "layer.weight": "W8A8_DYNAMIC"})

    def test_inline_description_is_not_discarded(self):
        description = {"quant_method": "ascend", "layer.weight": "W8A8_DYNAMIC"}
        config = AscendModelSlimConfig.from_config(description)
        config.maybe_update_config("/nonexistent/unused-model")
        self.assertEqual(config.quant_description, description)
        unknown = {"quant_method": "ascend", "fa_quant_type": "C8"}
        self.assertEqual(AscendModelSlimConfig.from_config(unknown).quant_description, unknown)

    def test_metadata_only_requires_external_description(self):
        config = AscendModelSlimConfig.from_config({"quant_method": "ascend"})
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            config.maybe_update_config(directory)

    def test_deepseek_v41_quant_prefix_maps_terminal_projection(self):
        self.assertEqual(
            self.ascend_config.quant_prefix_mapper("deepseek_v41", "model.layers.0.mlp.shared_experts.down_proj"),
            "layers.0.ffn.shared_experts.w2",
        )

    @patch("vllm_ascend.quantization.configs.modelslim_config.torch.npu.is_available")
    def test_override_quantization_method(self, mock_is_available):
        # Test when NPU is available
        mock_is_available.return_value = True
        result = AscendModelSlimConfig.override_quantization_method(None, None)
        self.assertIsNone(result)
        hf_quant_cfg = {"quant_method": ""}
        result = AscendModelSlimConfig.override_quantization_method(hf_quant_cfg, None)
        self.assertEqual(result, "ascend")

        # Test when NPU is not available
        mock_is_available.return_value = False
        result = AscendModelSlimConfig.override_quantization_method(None, None)
        self.assertIsNone(result)
        hf_quant_cfg = {"quant_method": ""}
        result = AscendModelSlimConfig.override_quantization_method(hf_quant_cfg, None)
        self.assertIsNone(result)

    def test_get_quant_method_for_linear(self):
        mock_config = MagicMock()
        mock_config.model_config.hf_config.model_type = None
        mock_config.model_config.hf_config.text_config = None
        linear_layer = MagicMock(spec=LinearBase)
        # Test skipped layer (quant_type is None)
        with (
            patch(
                "vllm_ascend.quantization.configs.modelslim_config.get_current_vllm_config", return_value=mock_config
            ),
            patch("vllm_ascend.quantization.configs.modelslim_config.get_quant_type_for_layer", return_value=None),
        ):
            method = self.ascend_config.get_quant_method(linear_layer, ".attn")
            self.assertIsInstance(method, AscendUnquantizedLinearMethod)

        # Test quantized layer
        mock_scheme = MagicMock()
        with (
            patch(
                "vllm_ascend.quantization.configs.modelslim_config.get_current_vllm_config", return_value=mock_config
            ),
            patch("vllm_ascend.quantization.configs.modelslim_config.get_quant_type_for_layer", return_value="INT8"),
            patch(
                "vllm_ascend.quantization.configs.modelslim_config.create_scheme_for_layer", return_value=mock_scheme
            ) as mock_create,
            patch(
                "vllm_ascend.quantization.method_adapters.AscendLinearMethod", return_value=MagicMock()
            ) as mock_ascend_linear,
        ):
            method = self.ascend_config.get_quant_method(linear_layer, ".attn")
            self.assertIs(method, mock_ascend_linear.return_value)
            mock_ascend_linear.assert_called_once_with(mock_scheme)
            self.assertEqual(mock_create.call_args.args[2], "linear")

    def test_deepseek_v4_family_mxfp8_linear_uses_ds_linear(self):
        linear_layer = MagicMock(spec=LinearBase)
        mock_scheme = MagicMock()
        cases = (
            ("deepseek_v4", "W8A8_MXFP8", "ds_linear"),
            ("deepseek_v41", "W8A8_MXFP8", "ds_linear"),
            ("qwen3", "W8A8_MXFP8", "linear"),
            ("deepseek_v4", "W8A8_DYNAMIC", "linear"),
            ("deepseek_v41", "W8A8_DYNAMIC", "linear"),
        )
        for model_type, quant_type, layer_type in cases:
            mock_config = MagicMock()
            mock_config.model_config.hf_config.model_type = model_type
            mock_config.model_config.hf_config.text_config = None
            with (
                patch(
                    "vllm_ascend.quantization.configs.modelslim_config.get_current_vllm_config",
                    return_value=mock_config,
                ),
                patch(
                    "vllm_ascend.quantization.configs.modelslim_config.get_quant_type_for_layer",
                    return_value=quant_type,
                ),
                patch(
                    "vllm_ascend.quantization.configs.modelslim_config.create_scheme_for_layer",
                    return_value=mock_scheme,
                ) as mock_create,
                patch("vllm_ascend.quantization.method_adapters.AscendLinearMethod", return_value=MagicMock()),
            ):
                self.ascend_config.get_quant_method(linear_layer, "model.layers.0.attn.wo_a")
            self.assertEqual(mock_create.call_args.args[0], quant_type)
            self.assertEqual(mock_create.call_args.args[2], layer_type)

    def test_get_quant_method_for_attention(self):
        attention_layer = MagicMock(spec=Attention)
        mock_config = MagicMock()
        mock_config.model_config.hf_config.model_type = None
        mock_scheme = MagicMock()
        with (
            patch(
                "vllm_ascend.quantization.configs.modelslim_config.get_current_vllm_config", return_value=mock_config
            ),
            patch(
                "vllm_ascend.quantization.configs.modelslim_config.create_scheme_for_layer", return_value=mock_scheme
            ),
            patch(
                "vllm_ascend.quantization.method_adapters.AscendKVCacheMethod", return_value=MagicMock()
            ) as mock_ascend_kvcache,
        ):
            # Test with fa_quant_type
            method = self.ascend_config.get_quant_method(attention_layer, ".attn")
            self.assertIs(method, None)
            method = self.ascend_config.get_quant_method(attention_layer, "layers.1.attn")
            self.assertIs(method, mock_ascend_kvcache.return_value)

    def test_modelslim_moe_weight_loader_maps_scale_bias_to_scale_path(self):
        upstream_loader = MagicMock(return_value=True)
        weight_loader = _make_modelslim_moe_weight_loader(upstream_loader)
        param = torch.nn.Parameter(torch.empty(1))
        loaded_weight = torch.empty(1)

        result = weight_loader(
            param=param,
            loaded_weight=loaded_weight,
            weight_name="model.layers.0.mlp.experts.w2_scale_bias",
            shard_id="w2",
            expert_id=0,
            return_success=True,
        )

        self.assertTrue(result)
        upstream_loader.assert_called_once_with(
            param=param,
            loaded_weight=loaded_weight,
            weight_name="model.layers.0.mlp.experts.w2_scale",
            shard_id="w2",
            expert_id=0,
            return_success=True,
        )

    def test_get_quant_method_for_moe_installs_modelslim_weight_loader(self):
        layer = RoutedExperts.__new__(RoutedExperts)
        torch.nn.Module.__init__(layer)
        layer.moe_config = MagicMock()
        upstream_loader = MagicMock(return_value=True)
        layer.weight_loader = upstream_loader
        mock_config = MagicMock()
        mock_config.model_config.hf_config.model_type = "qwen3_5_moe"
        mock_scheme = MagicMock()

        with (
            patch(
                "vllm_ascend.quantization.configs.modelslim_config.get_current_vllm_config", return_value=mock_config
            ),
            patch(
                "vllm_ascend.quantization.configs.modelslim_config.get_quant_type_for_layer",
                return_value="W8A8_DYNAMIC",
            ),
            patch(
                "vllm_ascend.quantization.configs.modelslim_config.create_scheme_for_layer", return_value=mock_scheme
            ),
            patch(
                "vllm_ascend.quantization.method_adapters.AscendFusedMoEMethod",
                return_value=MagicMock(),
            ) as mock_ascend_fused_moe,
        ):
            method = self.ascend_config.get_quant_method(layer, "model.layers.0.mlp.experts")

        self.assertIs(method, mock_ascend_fused_moe.return_value)
        mock_ascend_fused_moe.assert_called_once_with(mock_scheme, layer.moe_config)

        param = torch.nn.Parameter(torch.empty(1))
        loaded_weight = torch.empty(1)
        layer.weight_loader(
            param=param,
            loaded_weight=loaded_weight,
            weight_name="model.layers.0.mlp.experts.w13_scale_bias",
            shard_id="w1",
            expert_id=0,
            return_success=True,
        )
        upstream_loader.assert_called_once_with(
            param=param,
            loaded_weight=loaded_weight,
            weight_name="model.layers.0.mlp.experts.w13_scale",
            shard_id="w1",
            expert_id=0,
            return_success=True,
        )

    def test_modelslim_moe_weight_loader_binds_to_owning_layer(self):
        class MoELayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []

            def weight_loader(self, param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):
                self.calls.append(weight_name)
                return True

        MoELayer.weight_loader.supports_moe_loading = True  # type: ignore[attr-defined]
        layer = MoELayer()
        mapped_loader = _make_modelslim_moe_weight_loader(layer.weight_loader)

        # vLLM's sanitize_layer_refs can only drop the layer reference when the
        # attribute is a bound method of that same layer.
        self.assertIsInstance(mapped_loader, MethodType)
        self.assertIs(mapped_loader.__self__, layer)
        self.assertIs(mapped_loader.supports_moe_loading, True)
        # The remaining `functools.wraps` metadata must also survive the copy.
        self.assertEqual(mapped_loader.__name__, "weight_loader")
        self.assertEqual(mapped_loader.__module__, MoELayer.weight_loader.__module__)
        # `functools.wraps` would store the bound method back in `__wrapped__`.
        self.assertFalse(hasattr(mapped_loader, "__wrapped__"))

        param = torch.nn.Parameter(torch.empty(1))
        result = mapped_loader(
            param=param,
            loaded_weight=torch.empty(1),
            weight_name="model.layers.0.mlp.experts.w2_scale_bias",
            shard_id="w2",
            expert_id=0,
            return_success=True,
        )

        self.assertTrue(result)
        self.assertEqual(layer.calls, ["model.layers.0.mlp.experts.w2_scale"])

    def test_modelslim_moe_weight_loader_does_not_retain_layer_via_reload_metadata(self):
        class Expert(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.empty(1024, dtype=torch.int8), requires_grad=False)
                self.weight_loader = _make_modelslim_moe_weight_loader(self._load_weight)
                self.weight.weight_loader = self.weight_loader

            def _load_weight(self, *args, **kwargs):
                return None

        layer = Expert()
        layer_ref = weakref.ref(layer)
        weight_ref = weakref.ref(layer.weight)
        layerwise.record_metadata_for_reloading(layer)

        del layer
        gc.collect()

        self.assertIsNone(layer_ref())
        self.assertIsNone(weight_ref())

    def test_get_quant_method_for_c8_kv_cache_attention(self):
        c8_config = AscendModelSlimConfig(
            {
                "kv_cache_type": "C8",
                "model.layers.0.k_proj.kv_cache_scale": "C8",
            }
        )
        attention_layer = MagicMock(spec=AttentionLayerBase)
        mock_vllm_config = MagicMock()
        mock_vllm_config.model_config.hf_config.model_type = None

        mock_vllm_config_for_kv_c8 = MagicMock()
        mock_vllm_config_for_kv_c8.kv_transfer_config = None

        with (
            patch(
                "vllm_ascend.quantization.configs.modelslim_config.get_current_vllm_config",
                return_value=mock_vllm_config,
            ),
            patch(
                "vllm_ascend.quantization.methods.kv_cache.kv_c8.get_current_vllm_config",
                return_value=mock_vllm_config_for_kv_c8,
            ),
            patch(
                "vllm_ascend.quantization.method_adapters.AscendKVCacheMethod", return_value=MagicMock()
            ) as mock_kvcache,
        ):
            method = c8_config.get_quant_method(attention_layer, "model.layers.0.self_attn.attn")
            self.assertIs(method, mock_kvcache.return_value)
            args, _ = mock_kvcache.call_args
            from vllm_ascend.quantization.methods.kv_cache.kv_c8 import AscendC8KVCacheAttentionMethod

            self.assertIsInstance(args[0], AscendC8KVCacheAttentionMethod)

    def test_missing_k_eq_v_v_proj_shard_uses_present_shards(self):
        prefix = "model.layers.5.self_attn.qkv_proj"
        fused_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
        for q_suffix in (".weight", ""):
            for k_suffix in (".weight", ""):
                for quant_type in ("W8A8_DYNAMIC", "FLOAT"):
                    with self.subTest(q_suffix=q_suffix, k_suffix=k_suffix, quant_type=quant_type):
                        quant_description = {
                            f"model.layers.5.self_attn.q_proj{q_suffix}": quant_type,
                            f"model.layers.5.self_attn.k_proj{k_suffix}": quant_type,
                        }
                        expected = None if quant_type == "FLOAT" else quant_type
                        self.assertEqual(
                            get_quant_type_for_layer(quant_description, prefix, fused_mapping, allow_missing_v=True),
                            expected,
                        )

    def test_quant_method_only_allows_missing_v_for_gemma4_layers_that_reuse_k(self):
        prefix = "language_model.model.layers.1.self_attn.qkv_proj"
        attn_prefix = prefix.removesuffix(".qkv_proj")
        linear_layer = MagicMock(spec=LinearBase)
        cases = (
            ("gemma4", True, "full_attention", True),
            ("gemma4_text", True, "full_attention", True),
            ("gemma4", True, "sliding_attention", False),
            ("gemma4", False, "full_attention", False),
            ("other_model", True, "full_attention", False),
        )
        for suffix in ("", ".weight"):
            quant_description = {f"{attn_prefix}.{proj}{suffix}": "W8A8_DYNAMIC" for proj in ("q_proj", "k_proj")}
            config = AscendModelSlimConfig(quant_description)
            config.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
            for model_type, k_eq_v, layer_type, allows_missing_v in cases:
                with self.subTest(suffix=suffix, model_type=model_type, k_eq_v=k_eq_v, layer_type=layer_type):
                    vllm_config = SimpleNamespace(
                        model_config=SimpleNamespace(
                            hf_config=SimpleNamespace(model_type=model_type),
                            hf_text_config=SimpleNamespace(
                                attention_k_eq_v=k_eq_v,
                                layer_types=["full_attention", layer_type],
                            ),
                        ),
                    )
                    with (
                        patch(
                            "vllm_ascend.quantization.configs.modelslim_config.get_current_vllm_config",
                            return_value=vllm_config,
                        ),
                        patch("vllm_ascend.quantization.configs.modelslim_config.create_scheme_for_layer") as scheme,
                        patch("vllm_ascend.quantization.method_adapters.AscendLinearMethod") as linear_method,
                    ):
                        if allows_missing_v:
                            self.assertIs(config.get_quant_method(linear_layer, prefix), linear_method.return_value)
                            scheme.assert_called_once_with("W8A8_DYNAMIC", prefix, "linear")
                        else:
                            with self.assertRaisesRegex(KeyError, "v_proj.weight"):
                                config.get_quant_method(linear_layer, prefix)

    def test_missing_k_eq_v_v_proj_still_rejects_mixed_quant_types(self):
        prefix = "model.layers.5.self_attn.qkv_proj"
        fused_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
        quant_description = {
            "model.layers.5.self_attn.q_proj": "W8A8_DYNAMIC",
            "model.layers.5.self_attn.k_proj.weight": "FLOAT",
        }

        with self.assertRaisesRegex(ValueError, "Not all shards"):
            get_quant_type_for_layer(quant_description, prefix, fused_mapping, allow_missing_v=True)

    def test_missing_required_bare_packed_shards_still_raise(self):
        prefix = "model.layers.5.self_attn.qkv_proj"
        fused_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
        for projection in ("q_proj", "k_proj"):
            with self.subTest(projection=projection):
                quant_description = {f"model.layers.5.self_attn.{projection}": "W8A8_DYNAMIC"}
                with self.assertRaises(KeyError):
                    get_quant_type_for_layer(quant_description, prefix, fused_mapping, allow_missing_v=True)

    def test_missing_required_packed_shard_still_raises(self):
        prefix = "model.layers.5.self_attn.qkv_proj"
        fused_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
        quant_description = {
            "model.layers.5.self_attn.k_proj.weight": "W8A8_DYNAMIC",
            "model.layers.5.self_attn.v_proj.weight": "W8A8_DYNAMIC",
        }

        with self.assertRaises(KeyError):
            get_quant_type_for_layer(quant_description, prefix, fused_mapping)

    def test_update_packed_modules_mapping_discovers_gate_up_down(self):
        """_update_packed_modules_mapping discovers gate/up/down shard names."""
        config = AscendModelSlimConfig(
            {
                "model.layers.3.mlp.experts.0.gate_proj.weight": "W8A8_DYNAMIC",
                "model.layers.3.mlp.experts.0.gate_proj.weight_scale": "W8A8_DYNAMIC",
                "model.layers.3.mlp.experts.0.up_proj.weight": "W8A8_DYNAMIC",
                "model.layers.3.mlp.experts.0.up_proj.weight_scale": "W8A8_DYNAMIC",
                "model.layers.3.mlp.experts.0.down_proj.weight": "W8A8_DYNAMIC",
                "model.layers.3.mlp.experts.0.down_proj.weight_scale": "W8A8_DYNAMIC",
                "model.layers.3.mlp.experts.1.gate_proj.weight": "W8A8_DYNAMIC",
                "model.layers.3.mlp.experts.1.up_proj.weight": "W8A8_DYNAMIC",
                "model.layers.3.mlp.experts.1.down_proj.weight": "W8A8_DYNAMIC",
            }
        )
        self.assertNotIn("experts", config.packed_modules_mapping)
        config._update_packed_modules_mapping("qwen3")
        self.assertIn("experts", config.packed_modules_mapping)
        # sorted: down_proj < gate_proj < up_proj
        self.assertEqual(
            config.packed_modules_mapping["experts"],
            ["experts.0.down_proj", "experts.0.gate_proj", "experts.0.up_proj"],
        )

    def test_update_packed_modules_mapping_keeps_existing_experts(self):
        """_update_packed_modules_mapping does not overwrite a custom experts mapping."""
        config = AscendModelSlimConfig(
            {
                "model.layers.0.mlp.experts.0.gate_proj.weight": "W8A8_DYNAMIC",
            }
        )
        # Pre-populate with a custom mapping
        config.packed_modules_mapping["experts"] = ["experts.0.custom"]
        config._update_packed_modules_mapping("qwen3")
        # Should not be overwritten
        self.assertEqual(config.packed_modules_mapping["experts"], ["experts.0.custom"])

    def test_update_packed_modules_mapping_no_experts(self):
        """_update_packed_modules_mapping does nothing when no expert weights exist."""
        config = AscendModelSlimConfig(
            {
                "model.layers.0.self_attn.q_proj.weight": "W8A8_DYNAMIC",
            }
        )
        self.assertNotIn("experts", config.packed_modules_mapping)
        config._update_packed_modules_mapping("qwen3")
        self.assertNotIn("experts", config.packed_modules_mapping)

    @patch("vllm_ascend.quantization.configs.modelslim_config.get_current_vllm_config")
    def test_bailing_text_uses_mapped_attention_names(self, current):
        from vllm.model_executor.model_loader.utils import configure_quant_config

        from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod

        if vllm_version_is("0.36.0"):
            from vllm.model_executor.models import bailing_moe_v3 as bailing_v3  # type: ignore[import-not-found]
        else:
            from vllm.models import bailing_v3

        current.return_value.model_config.hf_config.model_type = "bailing_hybrid"
        layer = MagicMock(spec=LinearBase)
        prefix = "model.layers.0.self_attn.o_proj"
        v3 = AscendModelSlimConfig({"model.layers.0.attention.o_proj.weight": "W8A8_DYNAMIC"})
        configure_quant_config(v3, bailing_v3.BailingMoeV3ForCausalLM)
        legacy = AscendModelSlimConfig({"model.layers.0.attention.dense.weight": "W8A8_DYNAMIC"})
        self.assertIsInstance(v3.get_quant_method(layer, prefix).quant_method, AscendW8A8DynamicLinearMethod)
        self.assertNotIn("o_proj", v3.packed_modules_mapping)
        self.assertIsInstance(legacy.get_quant_method(layer, prefix).quant_method, AscendW8A8DynamicLinearMethod)

    def test_update_packed_modules_mapping_applies_updated_entries(self):
        """_update_packed_modules_mapping merges UPDATED_PACKED_MODULES_MAPPING entries."""
        config = AscendModelSlimConfig()
        config._update_packed_modules_mapping("qwen3_vl_moe")
        self.assertEqual(config.packed_modules_mapping["gate_up_proj"], ["gate_proj", "up_proj"])

        config = AscendModelSlimConfig()
        config._update_packed_modules_mapping("bailing_moe_v3_vl")
        self.assertEqual(config.packed_modules_mapping["fused_qkv_a_proj"], ["q_a_proj", "kv_a_proj_with_mqa"])

    def test_init_with_default_config(self):
        config = AscendModelSlimConfig()
        self.assertEqual(config.quant_description, {})

    def test_maybe_update_config_already_populated(self):
        # When quant_description is already populated, should be a no-op
        self.assertTrue(len(self.ascend_config.quant_description) > 0)
        self.ascend_config.maybe_update_config("/some/model/path")
        # quant_description should remain unchanged
        self.assertEqual(self.ascend_config.quant_description, self.sample_config)

    def test_maybe_update_config_loads_from_file(self):
        config = AscendModelSlimConfig()
        self.assertEqual(config.quant_description, {})

        quant_data = {"layer1.weight": "INT8", "layer2.weight": "FLOAT"}
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = os.path.join(tmpdir, MODELSLIM_CONFIG_FILENAME)
            with open(config_path, "w") as f:
                json.dump(quant_data, f)

            config.maybe_update_config(tmpdir)

        self.assertEqual(config.quant_description, quant_data)

    def test_maybe_update_config_raises_when_file_missing(self):
        config = AscendModelSlimConfig()

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError) as ctx:
                config.maybe_update_config(tmpdir)

            error_msg = str(ctx.exception)
            self.assertIn("ModelSlim Quantization Config Not Found", error_msg)
            self.assertIn(MODELSLIM_CONFIG_FILENAME, error_msg)

    def test_maybe_update_config_raises_with_json_files_listed(self):
        config = AscendModelSlimConfig()

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a dummy json file that is NOT the config file
            dummy_path = os.path.join(tmpdir, "config.json")
            with open(dummy_path, "w") as f:
                json.dump({"dummy": True}, f)

            with self.assertRaises(ValueError) as ctx:
                config.maybe_update_config(tmpdir)

            error_msg = str(ctx.exception)
            self.assertIn("config.json", error_msg)

    @patch("vllm_ascend.quantization.utils.get_model_file", return_value=None)
    def test_maybe_update_config_non_directory_raises(self, _mock_get_model_file):
        config = AscendModelSlimConfig()

        with self.assertRaises(ValueError) as ctx:
            config.maybe_update_config("not_a_real_directory_path")

        error_msg = str(ctx.exception)
        self.assertIn("ModelSlim Quantization Config Not Found", error_msg)

    def test_apply_extra_quant_adaptations_shared_head(self):
        config = AscendModelSlimConfig()
        config.quant_description = {
            "model.layers.0.shared_head.weight": "INT8",
            "transformer.shared_head.output.weight": "INT8",
            "transformer.shared_head.norm.weight": "INT8",
        }
        config._apply_extra_quant_adaptations()
        self.assertIn("model.layers.0.weight", config.quant_description)
        self.assertEqual(config.quant_description["model.layers.0.weight"], "INT8")
        self.assertIn("shared_head.head.weight", config.quant_description)
        self.assertIn("shared_head.norm.weight", config.quant_description)

    def test_apply_extra_quant_adaptations_weight_packed(self):
        config = AscendModelSlimConfig()
        config.quant_description = {
            "model.layers.0.weight_packed": "INT8",
        }
        config._apply_extra_quant_adaptations()
        self.assertIn("model.layers.0.weight", config.quant_description)
        self.assertEqual(config.quant_description["model.layers.0.weight"], "INT8")

    def test_apply_extra_quant_adaptations_does_not_add_global_moe_expert_alias(self):
        config = AscendModelSlimConfig(
            {
                "model.layers.0.experts.0.gate_proj.weight": "INT8",
            }
        )

        self.assertNotIn("model.layers.0.moe.experts.0.gate_proj.weight", config.quant_description)

    def test_apply_extra_quant_adaptations_keeps_existing_moe_expert_keys(self):
        config = AscendModelSlimConfig(
            {
                "model.layers.0.moe.experts.0.gate_proj.weight": "INT8",
            }
        )

        self.assertEqual(config.quant_description["model.layers.0.moe.experts.0.gate_proj.weight"], "INT8")


class TestGetCacheScaleMapper(TestBase):
    def test_return_default_mapper(self):
        # From vllm upstream QuantizationConfig testcase.
        config = AscendModelSlimConfig({})
        mapper = config.get_cache_scale_mapper()
        self.assertIsNotNone(mapper)
        # deprecated fused kv_scale and bare scales
        self.assertEqual(
            mapper._map_name("model.layers.0.self_attn.kv_scale"),
            "model.layers.0.self_attn.attn.k_scale",
        )
        self.assertEqual(
            mapper._map_name("model.layers.0.self_attn.k_scale"),
            "model.layers.0.self_attn.attn.k_scale",
        )
        # Qwen3-MoE / llm-compressor fused qkv_proj
        self.assertEqual(
            mapper._map_name("model.layers.0.self_attn.qkv_proj.k_scale"),
            "model.layers.0.self_attn.attn.k_scale",
        )
        self.assertEqual(
            mapper._map_name("model.layers.0.self_attn.qkv_proj.v_scale"),
            "model.layers.0.self_attn.attn.v_scale",
        )
        # already in vLLM form -> unchanged (idempotent)
        self.assertEqual(
            mapper._map_name("model.layers.0.self_attn.attn.k_scale"),
            "model.layers.0.self_attn.attn.k_scale",
        )
        # non-kv scales must not be touched
        self.assertEqual(
            mapper._map_name("model.layers.0.self_attn.k_proj.weight_scale"),
            "model.layers.0.self_attn.k_proj.weight_scale",
        )
        # regular weights untouched
        self.assertEqual(
            mapper._map_name("model.layers.0.self_attn.q_proj.weight"),
            "model.layers.0.self_attn.q_proj.weight",
        )

    def test_c8_kv_cache_type_returns_mapper(self):
        config = AscendModelSlimConfig({"kv_cache_type": "C8"})
        mapper = config.get_cache_scale_mapper()
        self.assertIsNotNone(mapper)
        # C8 mappings: k_proj -> attn
        self.assertEqual(
            mapper._map_name("model.layers.0.k_proj.kv_cache_scale"),
            "model.layers.0.attn.k_cache_scale",
        )
        self.assertEqual(
            mapper._map_name("model.layers.0.k_proj.kv_cache_offset"),
            "model.layers.0.attn.k_cache_offset",
        )
        self.assertEqual(
            mapper._map_name("model.layers.0.v_proj.kv_cache_scale"),
            "model.layers.0.attn.v_cache_scale",
        )
        self.assertEqual(
            mapper._map_name("model.layers.0.v_proj.kv_cache_offset"),
            "model.layers.0.attn.v_cache_offset",
        )

    @staticmethod
    def _cache_dtype(dtype):
        return patch(
            "vllm_ascend.quantization.configs.modelslim_config.get_current_vllm_config_or_none",
            return_value=SimpleNamespace(cache_config=SimpleNamespace(cache_dtype=dtype)),
        )

    def test_static_mxfp4_v_mapping_depends_on_recipe_and_cache_dtype(self):
        static_v = "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL"
        prefix = "model.layers.0.self_attn."
        for dtype, recipe, enabled in (
            ("mxfp4", static_v, True),
            ("mxfp4", "QK_MXFP4_DYNAMIC", False),
            ("auto", static_v, False),
        ):
            with self.subTest(dtype=dtype, recipe=recipe), self._cache_dtype(dtype):
                config = AscendModelSlimConfig({"fa_quant_type": "FAKQuant", prefix + "quant_type": recipe})
                mapper = config.get_cache_scale_mapper()
                self.assertEqual(config.enable_fa_quant, not enabled)
                target = "attn.v_cache_scale" if enabled else "mla_attn.mla_attn.fa_v.scale"
                self.assertEqual(mapper._map_name(prefix + "fa_v.scale"), prefix + target)
                if enabled:
                    self.assertIsNone(mapper._map_name(prefix + "fa_k.scale"))
                    self.assertIsNone(mapper._map_name(prefix + "fa_v.offset"))

    def test_qfa_int8_quant_flag_detected_from_per_layer_quant_type(self):
        config = AscendModelSlimConfig(
            {
                "model.layers.3.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8",
                "model.layers.0.linear_attn.quant_type": "W8A8_DYNAMIC",
            }
        )
        self.assertTrue(config.enable_qfa_int8_quant)

    def test_qfa_int8_quant_flag_false_without_declaration(self):
        config = AscendModelSlimConfig(
            {
                "model.layers.0.linear_attn.quant_type": "W8A8_DYNAMIC",
                "kv_cache_type": "C8",
            }
        )
        self.assertFalse(config.enable_qfa_int8_quant)

    def test_qfa_int8_quant_flag_refreshes_on_reassignment(self):
        # External code (e.g. qwen4_exp/mtp.py) rebuilds quant_description
        # wholesale; the derived flag must follow without an explicit rescan.
        config = AscendModelSlimConfig({"model.layers.3.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8"})
        self.assertTrue(config.enable_qfa_int8_quant)
        config.quant_description = {"model.layers.3.self_attn.quant_type": "W8A8_DYNAMIC"}
        self.assertFalse(config.enable_qfa_int8_quant)
        config._update_quant_description({"mtp.layers.0.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8"})
        self.assertTrue(config.enable_qfa_int8_quant)

    def test_mxfp_c8_recipe_detected_from_per_layer_quant_type(self):
        # Newer ModelSlim checkpoints drop the model-wide kv_cache_type and
        # state the recipe per layer instead; only full-attention layers of a
        # hybrid model carry one. The recipe is detected, but the switch is
        # the dtype: without it the config stays off.
        config = AscendModelSlimConfig(
            {
                "model.layers.3.self_attn.quant_type": "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL",
                "model.layers.0.linear_attn.quant_type": "W8A8_DYNAMIC",
            }
        )
        self.assertTrue(config._has_mxfp_c8_recipe)
        self.assertFalse(config.enable_mxfp_c8_quant)

        with self._cache_dtype("mxfp8"):
            self.assertTrue(config.enable_mxfp_c8_quant)
            mapper = config.get_cache_scale_mapper()
        self.assertEqual(
            mapper._map_name("model.layers.3.self_attn.fa_v.scale"),
            "model.layers.3.self_attn.attn.v_cache_scale",
        )

    def test_mxfp_c8_stands_fa_quant_down(self):
        # Both recipes declared for the same layer: MXFP8 has to win, or the
        # FAKQuant regex renames fa_v.scale into an MLA submodule a dense model
        # does not have and the scale is silently dropped.
        config = AscendModelSlimConfig(
            {
                "kv_cache_type": "K_DYNAMIC_V_STATIC_MXFP8_PER_CHANNEL",
                "fa_quant_type": "FAKQuant",
                "model.layers.3.self_attn.fa_k.scale": "FAKQuant",
            }
        )
        self.assertTrue(config._has_mxfp_c8_recipe)

        with self._cache_dtype("mxfp8"):
            mapper = config.get_cache_scale_mapper()
            self.assertFalse(config.enable_fa_quant)
            self.assertEqual(
                mapper._map_name("model.layers.3.self_attn.fa_v.scale"),
                "model.layers.3.self_attn.attn.v_cache_scale",
            )
            # Q/K are quantized dynamically and V has no offset. Drop legacy
            # FAKQuant tensors at the mapper, before weight loading.
            for suffix in (".fa_k.scale", ".fa_q.scale", ".fa_k.offset", ".fa_q.offset", ".fa_v.offset"):
                with self.subTest(suffix=suffix):
                    self.assertIsNone(mapper._map_name(f"model.layers.3.self_attn{suffix}"))
            for suffix in (".fa_k.scale", ".fa_q.scale", ".fa_k.offset", ".fa_q.offset"):
                self.assertIn(suffix, config._ignore_unexpected_suffixes)

    def test_fa_quant_returns_mapper(self):
        config = AscendModelSlimConfig(
            {
                "fa_quant_type": "C8",
                "layers.1.fa_k.scale": "C8",
            }
        )
        mapper = config.get_cache_scale_mapper()
        self.assertIsNotNone(mapper)
        self.assertEqual(
            mapper._map_name("model.layers.1.fa_k.scale"),
            "model.layers.1.mla_attn.mla_attn.fa_k.scale",
        )
        self.assertEqual(
            mapper._map_name("model.layers.1.fa_q.scale"),
            "model.layers.1.mla_attn.mla_attn.fa_q.scale",
        )
        self.assertEqual(
            mapper._map_name("model.layers.1.fa_v.offset"),
            "model.layers.1.mla_attn.mla_attn.fa_v.offset",
        )

    def test_indexer_quant_returns_mapper(self):
        config = AscendModelSlimConfig(
            {
                "indexer_quant_type": "INT8",
                "layers.1.indexer.quant_type": "INT8",
            }
        )
        mapper = config.get_cache_scale_mapper()
        self.assertIsNotNone(mapper)
        self.assertEqual(
            mapper._map_name("model.layers.1.indexer.q_rot"),
            "model.layers.1.mla_attn.mla_attn.indexer.q_rot",
        )
        self.assertEqual(
            mapper._map_name("model.layers.1.indexer.k_rot"),
            "model.layers.1.mla_attn.mla_attn.indexer.k_rot",
        )


class TestGetRotationPath(TestBase):
    def test_get_rotation_path_without_quant_description(self):
        vllm_config = SimpleNamespace(
            quant_config=SimpleNamespace(),
            model_config=SimpleNamespace(model="/target"),
        )

        self.assertIsNone(get_rotation_path(vllm_config))

    def test_optional_safetensors_with_missing_rotation_map(self):
        with tempfile.TemporaryDirectory() as directory:
            optional_path = Path(directory) / "optional"
            rotation_dir = optional_path / "rotation"
            rotation_dir.mkdir(parents=True)
            vllm_config = SimpleNamespace(
                quant_config=SimpleNamespace(quant_description={}),
                model_config=SimpleNamespace(model=directory),
            )

            save_file({"rot.weight": torch.ones(1)}, optional_path / "mtp.safetensors")
            self.assertIsNone(get_rotation_path(vllm_config))

            save_file({"global_rotation": torch.eye(2)}, rotation_dir / "weights.safetensors")
            with self.assertRaisesRegex(ValueError, "Invalid model weights") as excinfo:
                get_rotation_path(vllm_config)
            self.assertIn(directory, str(excinfo.exception))
            self.assertIn("optional.quarot.rotation_map.global_rotation", str(excinfo.exception))


class TestApplyVllmMapper(TestBase):
    def test_apply_mapper_with_populated_quant_description(self):
        config = AscendModelSlimConfig({"old_key.weight": "INT8"})
        mock_mapper = MagicMock()
        mock_mapper.apply_dict.return_value = {"new_key.weight": "INT8"}

        config.apply_vllm_mapper(mock_mapper)

        self.assertEqual(config.quant_description, {"new_key.weight": "INT8"})
        mock_mapper.apply_dict.assert_called_once_with({"old_key.weight": "INT8"})

    def test_apply_mapper_preserves_optional_metadata(self):
        optional_metadata = {
            "quarot": {
                "rotation_map": {
                    "global_rotation": "optional/quarot.safetensors",
                }
            }
        }
        config = AscendModelSlimConfig(
            {
                "context_proj.weight": "W8A8",
                "optional": optional_metadata,
            }
        )
        draft_mapper = WeightsMapper(orig_to_new_prefix={"": "model."})

        config.apply_vllm_mapper(draft_mapper)

        self.assertEqual(config.quant_description["model.context_proj.weight"], "W8A8")
        self.assertEqual(config.quant_description["optional"], optional_metadata)
        self.assertNotIn("model.optional", config.quant_description)
        vllm_config = SimpleNamespace(
            quant_config=config,
            model_config=SimpleNamespace(model="/target"),
        )
        self.assertEqual(
            get_rotation_path(vllm_config),
            Path("/target/optional/quarot.safetensors"),
        )


class TestQuantPrefixMapper(TestBase):
    def test_deepseek_v4_vision_maps_wrapped_language_model_prefixes(self):
        config = AscendModelSlimConfig(
            {
                "model.embed_tokens.weight": "W8A8_DYNAMIC",
                "model.layers.0.self_attn.q_proj.weight": "W8A8_DYNAMIC",
                "lm_head.weight": "FLOAT",
            }
        )

        cases = {
            "language_model.model.embed_tokens": "model.embed_tokens",
            "language_model.model.layers.0.self_attn.q_proj": ("model.layers.0.self_attn.q_proj"),
            "language_model.lm_head": "lm_head",
        }
        for prefix, expected in cases.items():
            with self.subTest(prefix=prefix):
                self.assertEqual(
                    config.quant_prefix_mapper("deepseek_v4", prefix),
                    expected,
                )

    def test_deepseek_v41_vision_maps_wrapped_language_model_prefixes(self):
        config = AscendModelSlimConfig(
            {
                "embed.weight": "W8A8_DYNAMIC",
                "layers.0.attn.q_proj.weight": "W8A8_DYNAMIC",
                "head.weight": "FLOAT",
            }
        )

        cases = {
            "language_model.model.embed_tokens": "embed",
            "language_model.model.layers.0.self_attn.q_proj": ("layers.0.attn.q_proj"),
            "language_model.lm_head": "head",
        }
        for prefix, expected in cases.items():
            with self.subTest(prefix=prefix):
                self.assertEqual(
                    config.quant_prefix_mapper("deepseek_v41", prefix),
                    expected,
                )

    def test_lm_head_maps_to_language_model_lm_head_when_quant_key_exists(self):
        config = AscendModelSlimConfig({"language_model.lm_head.weight": "FLOAT"})

        prefix = config.quant_prefix_mapper("qwen3_5_moe", "lm_head")

        self.assertEqual(prefix, "language_model.lm_head")

    def test_lm_head_keeps_original_prefix_when_quant_key_exists(self):
        config = AscendModelSlimConfig(
            {
                "lm_head.weight": "FLOAT",
                "language_model.lm_head.weight": "FLOAT",
            }
        )

        prefix = config.quant_prefix_mapper("qwen3_5_moe", "lm_head")

        self.assertEqual(prefix, "lm_head")

    def test_step3p5_mtp_maps_direct_and_step3p7_wrapped_quant_keys(self):
        cases = [
            (
                "model.layers.45.self_attn",
                "model.layers.45.self_attn.qkv_proj",
            ),
            (
                "language_model.model.layers.45.self_attn",
                "language_model.model.layers.45.self_attn.qkv_proj",
            ),
        ]
        for quant_prefix, expected in cases:
            with self.subTest(quant_prefix=quant_prefix):
                config = AscendModelSlimConfig(
                    {
                        f"{quant_prefix}.q_proj.weight": "FLOAT",
                        f"{quant_prefix}.k_proj.weight": "FLOAT",
                        f"{quant_prefix}.v_proj.weight": "FLOAT",
                    }
                )
                config.packed_modules_mapping = {
                    "qkv_proj": [
                        "q_proj",
                        "k_proj",
                        "v_proj",
                    ],
                    "gate_up_proj": [
                        "gate_proj",
                        "up_proj",
                    ],
                    "experts": ["experts.0.gate_proj", "experts.0.up_proj", "experts.0.down_proj"],
                }

                prefix = config.quant_prefix_mapper(
                    "step3p5_mtp",
                    "model.layers.45.mtp_block.self_attn.qkv_proj",
                )

                self.assertEqual(prefix, expected)

    def test_gemma4_moe_experts_prefix_maps_to_quant_description_keys(self):
        quant_description = {
            "language_model.model.layers.0.experts.0.gate_proj.weight": "W8A8_DYNAMIC",
            "language_model.model.layers.0.experts.0.up_proj.weight": "W8A8_DYNAMIC",
            "language_model.model.layers.0.experts.0.down_proj.weight": "W8A8_DYNAMIC",
        }
        for model_type in ("gemma4", "gemma4_text"):
            with self.subTest(model_type=model_type):
                config = AscendModelSlimConfig(quant_description)

                prefix = config.quant_prefix_mapper(
                    model_type,
                    "language_model.model.layers.0.moe.experts",
                )
                packed_mapping = {
                    "qkv_proj": [
                        "q_proj",
                        "k_proj",
                        "v_proj",
                    ],
                    "gate_up_proj": [
                        "gate_proj",
                        "up_proj",
                    ],
                    "experts": ["experts.0.gate_proj", "experts.0.up_proj", "experts.0.down_proj"],
                }

                self.assertEqual(prefix, "language_model.model.layers.0.experts")
                self.assertEqual(get_quant_type_for_layer(quant_description, prefix, packed_mapping), "W8A8_DYNAMIC")

    def test_kimi_k3_modelslim_resolves_fused_kda_and_moe_types(self):
        layer_prefix = "language_model.model.layers.1"
        quant_description = {
            **{
                f"{layer_prefix}.self_attn.{name}.weight": "FLOAT"
                for name in ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj")
            },
            **{
                f"{layer_prefix}.block_sparse_moe.experts.0.{name}.weight": "W4A8_DYNAMIC"
                for name in ("w1", "w2", "w3")
            },
        }

        config = AscendModelSlimConfig({})
        config._update_packed_modules_mapping("kimi_k3")
        self.assertIsNone(
            get_quant_type_for_layer(
                quant_description,
                f"{layer_prefix}.self_attn.in_proj_qkvgfab",
                config.packed_modules_mapping,
            ),
        )
        self.assertEqual(
            get_quant_type_for_layer(
                quant_description,
                f"{layer_prefix}.block_sparse_moe.experts",
                config.packed_modules_mapping,
            ),
            "W4A8_DYNAMIC",
        )

    def test_kimi_k3_quarot_splits_mixed_kda_projection(self):
        attention_prefix = "language_model.model.layers.0.self_attn"
        quant_description = {
            **{f"{attention_prefix}.{name}.weight": "W8A8_DYNAMIC" for name in ("q_proj", "k_proj", "v_proj")},
            **{f"{attention_prefix}.{name}.weight": "FLOAT" for name in ("g_proj", "f_a_proj", "b_proj")},
        }
        config = AscendModelSlimConfig(quant_description)
        config._update_packed_modules_mapping("kimi_k3")
        fused_prefix = f"{attention_prefix}.in_proj_qkvgfab"

        self.assertTrue(config.uses_kimi_k3_mixed_kda_projection(fused_prefix))
        self.assertEqual(
            get_quant_type_for_layer(
                quant_description,
                f"{attention_prefix}.in_proj_qkv",
                config.packed_modules_mapping,
            ),
            "W8A8_DYNAMIC",
        )

        layer = MagicMock(spec=LinearBase)
        mock_vllm_config = MagicMock()
        mock_vllm_config.model_config.hf_config.model_type = "kimi_linear"
        with patch(
            "vllm_ascend.quantization.configs.modelslim_config.get_current_vllm_config",
            return_value=mock_vllm_config,
        ):
            method = config.get_quant_method(layer, fused_prefix)

        self.assertIsInstance(method, AscendUnquantizedLinearMethod)

    @staticmethod
    def _glm5_next_kda_description(prefix: str) -> dict[str, str]:
        """ModelSlim W8A8 description of one GLM-5.3-Flash KDA layer.

        Mirrors the real export: ``linear_quant`` covers only
        ``*self_attn.{q,k,v}_proj`` (each with its per-channel weight scale and
        offset), ``exclude: ['*gate']`` and the missing include entries leave the
        low-rank gates in floating point.
        """
        description: dict[str, str] = {}
        for name in ("q_proj", "k_proj", "v_proj"):
            for suffix in ("weight", "weight_offset", "weight_scale"):
                description[f"{prefix}.{name}.{suffix}"] = "W8A8_DYNAMIC"
        for name in ("b_proj", "g_a_proj", "g_b_proj", "forget_gate.f_a_proj", "forget_gate.f_b_proj"):
            description[f"{prefix}.{name}.weight"] = "FLOAT"
        return description

    def test_glm5_next_modelslim_splits_mixed_kda_projection(self):
        # ModelSlim W8A8 checkpoints quantize q/k/v and keep every KDA gate in
        # floating point. The f_a shard carries a ``forget_gate`` infix that the
        # runtime module flattens away, so resolution must try both spellings.
        attention_prefix = "model.layers.0.self_attn"
        quant_description = self._glm5_next_kda_description(attention_prefix)
        config = AscendModelSlimConfig(quant_description)
        config._update_packed_modules_mapping("glm5_next")
        fused_prefix = f"{attention_prefix}.in_proj_qkvbfg_a"

        self.assertTrue(config.uses_glm5_next_mixed_kda_projection(fused_prefix, "glm5_next"))
        # The quantized half resolves like get_quant_method() does, including the
        # glm5_next prefix mapper and shard-consistency validation.
        self.assertEqual(
            get_quant_type_for_layer(
                quant_description,
                f"{attention_prefix}.in_proj_qkv",
                config.packed_modules_mapping,
                prefix_mapper=lambda name: config.quant_prefix_mapper("glm5_next", name),
            ),
            "W8A8_DYNAMIC",
        )

    def _assert_mixed_kda_split(self, described: str, queried: str) -> None:
        quant_description = self._glm5_next_kda_description(described)
        config = AscendModelSlimConfig(quant_description)
        config._update_packed_modules_mapping("glm5_next")

        self.assertTrue(config.uses_glm5_next_mixed_kda_projection(f"{queried}.in_proj_qkvbfg_a", "glm5_next"))
        self.assertEqual(
            get_quant_type_for_layer(
                quant_description,
                f"{queried}.in_proj_qkv",
                config.packed_modules_mapping,
                prefix_mapper=lambda name: config.quant_prefix_mapper("glm5_next", name),
            ),
            "W8A8_DYNAMIC",
        )

    def test_glm5_next_mixed_kda_projection_resolves_wrapper_namespaces(self):
        # Checkpoints keep the text backbone under model.language_model.*, while
        # the multimodal wrapper exposes it as language_model.model.*, so the
        # shard lookup has to follow the glm5_next prefix mapper aliases.
        self._assert_mixed_kda_split(
            "model.language_model.layers.0.self_attn", "model.language_model.layers.0.self_attn"
        )
        self._assert_mixed_kda_split(
            "model.language_model.layers.0.self_attn", "language_model.model.layers.0.self_attn"
        )
        self._assert_mixed_kda_split("language_model.model.layers.0.self_attn", "model.layers.0.self_attn")

    def test_glm5_next_keeps_fused_kda_projection_without_mixed_layout(self):
        attention_prefix = "model.layers.0.self_attn"
        # The shipped FP8/BF16 asset leaves every KDA projection floating point.
        quant_description = {
            **{
                f"{attention_prefix}.{name}.weight": "FLOAT"
                for name in ("q_proj", "k_proj", "v_proj", "b_proj", "g_a_proj")
            },
            f"{attention_prefix}.forget_gate.f_a_proj.weight": "FLOAT",
        }
        config = AscendModelSlimConfig(quant_description)
        config._update_packed_modules_mapping("glm5_next")
        fused_prefix = f"{attention_prefix}.in_proj_qkvbfg_a"

        self.assertFalse(config.uses_glm5_next_mixed_kda_projection(fused_prefix, "glm5_next"))
        # A checkpoint that describes no KDA projection at all keeps the fused
        # projection too, instead of splitting on partial metadata.
        self.assertFalse(AscendModelSlimConfig({}).uses_glm5_next_mixed_kda_projection(fused_prefix, "glm5_next"))

        # A quantized gate is an unsupported layout: the fused half has no
        # quantization config, so refuse it instead of loading INT8 as BF16.
        mixed = self._glm5_next_kda_description(attention_prefix)
        mixed[f"{attention_prefix}.forget_gate.f_a_proj.weight"] = "W8A8_DYNAMIC"
        mixed_config = AscendModelSlimConfig(mixed)
        mixed_config._update_packed_modules_mapping("glm5_next")
        with self.assertRaisesRegex(ValueError, "b/f_a/g_a gates"):
            mixed_config.uses_glm5_next_mixed_kda_projection(fused_prefix, "glm5_next")

    def test_glm5_mtp_quant_prefix_strips_mtp_block(self):
        config = AscendModelSlimConfig()
        prefix = "model.layers.45.mtp_block.self_attn.fused_qkv_a_proj"
        expected = "model.layers.45.self_attn.fused_qkv_a_proj"

        self.assertEqual(
            config.quant_prefix_mapper("glm5_next_mtp", prefix),
            expected,
        )

    def test_glm5_mtp_resolves_real_fused_mlp_prefix(self):
        runtime_prefix = "model.layers.45.mtp_block.mlp"
        checkpoint_prefix = "model.language_model.layers.45.mlp"
        quant_description = {
            f"{checkpoint_prefix}.gate_proj.weight": "W8A8_DYNAMIC",
            f"{checkpoint_prefix}.up_proj.weight": "W8A8_DYNAMIC",
        }
        config = AscendModelSlimConfig(quant_description)
        config._update_packed_modules_mapping("glm5_next_mtp")
        prefix = config.quant_prefix_mapper(
            "glm5_next_mtp",
            f"{runtime_prefix}.gate_up_proj",
        )

        self.assertEqual(prefix, f"{checkpoint_prefix}.gate_up_proj")
        self.assertEqual(
            get_quant_type_for_layer(
                quant_description,
                prefix,
                config.packed_modules_mapping,
            ),
            "W8A8_DYNAMIC",
        )

    def test_glm5_mtp_float_experts_stay_unquantized(self):
        runtime_prefix = "model.layers.45.mtp_block.mlp.experts"
        checkpoint_prefix = "model.language_model.layers.45.mlp.experts"
        quant_description = {
            f"{checkpoint_prefix}.0.{name}.weight": "FLOAT" for name in ("gate_proj", "up_proj", "down_proj")
        }
        config = AscendModelSlimConfig(quant_description)
        config._update_packed_modules_mapping("glm5_next_mtp")
        prefix = config.quant_prefix_mapper(
            "glm5_next_mtp",
            runtime_prefix,
        )

        self.assertEqual(prefix, checkpoint_prefix)
        self.assertIsNone(
            get_quant_type_for_layer(
                quant_description,
                prefix,
                config.packed_modules_mapping,
            )
        )

    def test_glm5_quant_prefix_matches_modelslim_checkpoint(self):
        runtime_prefix = "language_model.model.layers.0.mlp.gate_up_proj"
        checkpoint_prefix = "model.language_model.layers.0.mlp.gate_up_proj"
        quant_description = {
            f"{checkpoint_prefix.replace('gate_up_proj', 'gate_proj')}.weight": "W8A8_DYNAMIC",
            f"{checkpoint_prefix.replace('gate_up_proj', 'up_proj')}.weight": "W8A8_DYNAMIC",
        }
        for model_type in ("glm5_next", "glm5_next_text"):
            with self.subTest(model_type=model_type):
                config = AscendModelSlimConfig(quant_description)
                config._update_packed_modules_mapping(model_type)

                prefix = config.quant_prefix_mapper(model_type, runtime_prefix)

                self.assertEqual(prefix, checkpoint_prefix)
                self.assertEqual(
                    get_quant_type_for_layer(
                        quant_description,
                        prefix,
                        config.packed_modules_mapping,
                    ),
                    "W8A8_DYNAMIC",
                )

    def test_glm5_multimodal_quant_prefix_uses_language_model_alias(self):
        quant_prefix = "language_model.model.layers.0.self_attn.fused_qkv_a_proj"
        config = AscendModelSlimConfig(
            {
                f"{quant_prefix.replace('fused_qkv_a_proj', 'q_a_proj')}.weight": "W8A8_DYNAMIC",
                f"{quant_prefix.replace('fused_qkv_a_proj', 'kv_a_proj_with_mqa')}.weight": "W8A8_DYNAMIC",
            }
        )
        config._update_packed_modules_mapping("glm5_next")

        prefix = config.quant_prefix_mapper(
            "glm5_next",
            "model.layers.0.self_attn.fused_qkv_a_proj",
        )

        self.assertEqual(prefix, quant_prefix)

    def test_non_gemma4_moe_experts_prefix_is_not_rewritten(self):
        config = AscendModelSlimConfig()

        prefix = config.quant_prefix_mapper("qwen3_5_moe", "model.layers.0.moe.experts")

        self.assertEqual(prefix, "model.layers.0.moe.experts")


class TestGetKvQuantDtype(TestBase):
    @patch("vllm_ascend.quantization.configs.modelslim_config.get_current_hardware_profile")
    def test_enable_fa_quant(self, mock_get_profile):
        config = AscendModelSlimConfig(
            {
                "fa_quant_type": "C8",
                "layers.1.fa_k.scale": "C8",
            }
        )
        model_config = MagicMock(dtype=torch.float16)
        supports = mock_get_profile.return_value.supports

        for fp8_supported, expected_dtype in [(False, torch.int8), (True, torch.float8_e4m3fn)]:
            with self.subTest(fp8_supported=fp8_supported):
                supports.return_value = fp8_supported
                model_config.use_mla = True
                self.assertEqual(
                    config.get_kv_quant_dtype("layers.1.attn", torch.float16, model_config),
                    (expected_dtype, torch.float16),
                )

                model_config.use_mla = False
                self.assertEqual(
                    config.get_kv_quant_dtype("layers.1.attn", torch.float16, model_config),
                    (expected_dtype, expected_dtype),
                )
                supports.assert_called_with(HardwareCapability.FP8_ATTENTION)

    def test_enable_fa_quant_false(self):
        config = AscendModelSlimConfig({})
        mock_model_config = MagicMock()
        mock_model_config.dtype = torch.float16
        k_dtype, v_dtype = config.get_kv_quant_dtype("layers.1.attn", torch.float16, mock_model_config)
        self.assertEqual(k_dtype, torch.float16)


class TestGetKvQuantSplitFactor(TestBase):
    @patch("vllm_ascend.quantization.configs.modelslim_config.calc_split_factor")
    def test_enable_fa_quant_true(self, mock_calc_split_factor):
        mock_calc_split_factor.return_value = 2.0
        config = AscendModelSlimConfig(
            {
                "fa_quant_type": "C8",
                "layers.1.fa_k.scale": "C8",
            }
        )
        kv_head_dim_list = [64, 64]

        result = config.get_kv_quant_split_factor("layers.1.attn", kv_head_dim_list)
        self.assertEqual(result, 2.0)
        mock_calc_split_factor.assert_called_once_with([64, 128])

    @patch("vllm_ascend.quantization.configs.modelslim_config.calc_split_factor")
    def test_enable_fa_quant_false(self, mock_calc_split_factor):
        mock_calc_split_factor.return_value = 1.0
        config = AscendModelSlimConfig({})
        kv_head_dim_list = [64, 64]

        result = config.get_kv_quant_split_factor("layers.1.attn", kv_head_dim_list)
        self.assertEqual(result, 1.0)
        mock_calc_split_factor.assert_called_once_with([64, 64])


class TestAddKvcacheQuantMetadata(TestBase):
    def test_with_fa_quant_type(self):
        config = AscendModelSlimConfig(
            {
                "fa_quant_type": "C8",
                "layers.1.fa_k.scale": "C8",
                "layers.2.fa_k.scale": "C8",
            }
        )
        config._add_kvcache_quant_metadata()

        self.assertTrue(config.enable_fa_quant)
        self.assertIn(1, config.kvcache_quant_layers)
        self.assertNotIn(5, config.kvcache_quant_layers)
        self.assertFalse(config.enable_indexer_quant)
        self.assertEqual(config.indexer_quant_layers, [])

    def test_with_indexer_quant_type(self):
        config = AscendModelSlimConfig(
            {
                "indexer_quant_type": "INT8",
                "layers.1.indexer.quant_type": "INT8",
                "layers.3.indexer.quant_type": "INT8",
            }
        )
        config._add_kvcache_quant_metadata()

        self.assertFalse(config.enable_fa_quant)
        self.assertEqual(config.kvcache_quant_layers, [])
        self.assertTrue(config.enable_indexer_quant)
        self.assertIn(1, config.indexer_quant_layers)
        self.assertNotIn(5, config.indexer_quant_layers)

    def test_with_neither_quant_type(self):
        config = AscendModelSlimConfig({})
        config._add_kvcache_quant_metadata()

        self.assertFalse(config.enable_fa_quant)
        self.assertEqual(config.kvcache_quant_layers, [])
        self.assertFalse(config.enable_indexer_quant)
        self.assertEqual(config.indexer_quant_layers, [])


class TestGetQuantTypeForLayer(TestBase):
    """Tests for the get_quant_type_for_layer function."""

    def test_fused_module_all_shards_same(self):
        """Fused module with all shards having same quant type returns it."""
        quant_desc = {
            "model.layers.0.self_attn.q_proj.weight": "W8A8_DYNAMIC",
            "model.layers.0.self_attn.q_proj.weight_scale": "W8A8_DYNAMIC",
            "model.layers.0.self_attn.k_proj.weight": "W8A8_DYNAMIC",
            "model.layers.0.self_attn.k_proj.weight_scale": "W8A8_DYNAMIC",
            "model.layers.0.self_attn.v_proj.weight": "W8A8_DYNAMIC",
            "model.layers.0.self_attn.v_proj.weight_scale": "W8A8_DYNAMIC",
        }
        mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
        result = get_quant_type_for_layer(quant_desc, "model.layers.0.self_attn.qkv_proj", mapping)
        self.assertEqual(result, "W8A8_DYNAMIC")

    def test_fused_module_accepts_modelslim_bare_shard_keys(self):
        quant_desc = {
            "model.layers.0.self_attn.q_proj": "W8A8_DYNAMIC",
            "model.layers.0.self_attn.k_proj": "W8A8_DYNAMIC",
            "model.layers.0.self_attn.v_proj": "W8A8_DYNAMIC",
        }
        mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

        result = get_quant_type_for_layer(
            quant_desc,
            "model.layers.0.self_attn.qkv_proj",
            mapping,
        )

        self.assertEqual(result, "W8A8_DYNAMIC")

    def test_packed_experts_accept_fused_float_description(self):
        quant_desc = {
            "mtp.layers.0.mlp.experts.gate_up_proj": "FLOAT",
            "mtp.layers.0.mlp.experts.down_proj": "FLOAT",
        }
        mapping = {
            "experts": [
                "experts.0.gate_proj",
                "experts.0.up_proj",
                "experts.0.down_proj",
            ]
        }

        result = get_quant_type_for_layer(
            quant_desc,
            "mtp.layers.0.mlp.experts",
            mapping,
        )

        self.assertIsNone(result)

    def test_packed_experts_reject_partial_split_and_fused_description(self):
        quant_desc = {
            "mtp.layers.0.mlp.experts.0.gate_proj.weight": "FLOAT",
            "mtp.layers.0.mlp.experts.gate_up_proj": "FLOAT",
            "mtp.layers.0.mlp.experts.down_proj": "FLOAT",
        }
        mapping = {
            "experts": [
                "experts.0.gate_proj",
                "experts.0.up_proj",
                "experts.0.down_proj",
            ]
        }

        with self.assertRaisesRegex(KeyError, "experts.0.up_proj.weight"):
            get_quant_type_for_layer(
                quant_desc,
                "mtp.layers.0.mlp.experts",
                mapping,
            )

    def test_packed_experts_reject_inconsistent_fused_description(self):
        quant_desc = {
            "mtp.layers.0.mlp.experts.gate_up_proj": "FLOAT",
            "mtp.layers.0.mlp.experts.down_proj": "W8A8_DYNAMIC",
        }
        mapping = {
            "experts": [
                "experts.0.gate_proj",
                "experts.0.up_proj",
                "experts.0.down_proj",
            ]
        }

        with self.assertRaisesRegex(ValueError, "Not all shards"):
            get_quant_type_for_layer(
                quant_desc,
                "mtp.layers.0.mlp.experts",
                mapping,
            )

    def test_packed_module_accepts_direct_fused_description(self):
        quant_desc = {"model.layers.0.mlp.gate_up_proj": "W8A8_DYNAMIC"}
        mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}

        result = get_quant_type_for_layer(
            quant_desc,
            "model.layers.0.mlp.gate_up_proj",
            mapping,
        )

        self.assertEqual(result, "W8A8_DYNAMIC")

    def test_non_packed_module_accepts_modelslim_bare_key(self):
        quant_desc = {"model.layers.0.mlp.down_proj": "W8A8_DYNAMIC"}

        result = get_quant_type_for_layer(
            quant_desc,
            "model.layers.0.mlp.down_proj",
        )

        self.assertEqual(result, "W8A8_DYNAMIC")

    def test_has_quant_weight_accepts_bare_fused_gate_up_key(self):
        config = AscendModelSlimConfig({"model.layers.0.mlp.gate_up_proj": "W8A8_DYNAMIC"})
        config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}

        self.assertTrue(config._has_quant_weight("model.layers.0.mlp.gate_up_proj"))

    def test_fused_module_inconsistent_shards_raises(self):
        """Fused module with inconsistent shard quant types raises ValueError."""
        quant_desc = {
            "model.layers.0.self_attn.q_proj.weight": "W8A8_DYNAMIC",
            "model.layers.0.self_attn.k_proj.weight": "W4A8_DYNAMIC",
            "model.layers.0.self_attn.v_proj.weight": "W8A8_DYNAMIC",
        }
        mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
        with self.assertRaises(ValueError):
            get_quant_type_for_layer(quant_desc, "model.layers.0.self_attn.qkv_proj", mapping)

    def test_experts_with_mapping_quantized(self):
        """Experts with Minimax-style w1/w2/w3 mapping."""
        quant_desc = {
            "model.layers.0.block_sparse_moe.experts.0.w1.weight": "W8A8_DYNAMIC",
            "model.layers.0.block_sparse_moe.experts.0.w1.weight_scale": "W8A8_DYNAMIC",
            "model.layers.0.block_sparse_moe.experts.0.w2.weight": "W8A8_DYNAMIC",
            "model.layers.0.block_sparse_moe.experts.0.w2.weight_scale": "W8A8_DYNAMIC",
            "model.layers.0.block_sparse_moe.experts.0.w3.weight": "W8A8_DYNAMIC",
            "model.layers.0.block_sparse_moe.experts.0.w3.weight_scale": "W8A8_DYNAMIC",
        }
        mapping = {"experts": ["experts.0.w1", "experts.0.w2", "experts.0.w3"]}
        result = get_quant_type_for_layer(quant_desc, "model.layers.0.block_sparse_moe.experts", mapping)
        self.assertEqual(result, "W8A8_DYNAMIC")

    def test_packed_modules_mapping_none_defaults_to_empty(self):
        """None packed_modules_mapping is treated as empty dict."""
        quant_desc = {
            "model.layers.0.mlp.gate_proj.weight": "W8A8_DYNAMIC",
            "model.layers.0.mlp.up_proj.weight": "W4A8_DYNAMIC",
        }
        result = get_quant_type_for_layer(quant_desc, "model.layers.0.mlp.gate_proj", None)
        self.assertEqual(result, "W8A8_DYNAMIC")


class TestModelSlimHif8Metadata(TestBase):
    """HIF8 C8 recipe parsing for ``--kv-cache-dtype hif8``.

    The quant config is constructed once per model load inside
    ``set_current_vllm_config``; the HIF8 metadata must also survive
    construction without a current config (bare UT configs, offline tools).
    """

    _MODELSLIM_MODULE = "vllm_ascend.quantization.configs.modelslim_config"
    _HIF8_C8_MODULE_REF = "vllm_ascend.quantization.methods.kv_cache.hif8_c8"

    @staticmethod
    def _hif8_description():
        return {
            "model.layers.3.self_attn.quant_type": "QK_HIF8_PER_TENSOR",
            "model.layers.5.self_attn.quant_type": "QK_HIF8_PER_TENSOR",
            "model.layers.4.self_attn.quant_type": "W8A8_DYNAMIC",
        }

    @staticmethod
    def _hif8_vllm_config(cache_dtype="hif8"):
        # validate_sparse_sfa_hif8 reads parallel_config for the PCP/DCP guard.
        return SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype=cache_dtype),
            parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        )

    @staticmethod
    def _hif8_profile():
        return SimpleNamespace(supports_weight_format=lambda fmt: True)

    def test_constructs_without_current_vllm_config(self):
        # Outside a set_current_vllm_config context the dtype is not enabled;
        # construction must not raise and the recipe stays dormant.
        with patch(f"{self._MODELSLIM_MODULE}.get_current_vllm_config_or_none", return_value=None):
            config = AscendModelSlimConfig(self._hif8_description())
        self.assertFalse(config.enable_hif8_c8_quant)
        self.assertEqual(config.hif8_quant_layers, [])

    def test_hif8_layers_parsed_when_enabled(self):
        with (
            patch(f"{self._MODELSLIM_MODULE}.get_current_vllm_config_or_none", return_value=self._hif8_vllm_config()),
            patch(f"{self._HIF8_C8_MODULE_REF}.get_current_hardware_profile", return_value=self._hif8_profile()),
        ):
            config = AscendModelSlimConfig(self._hif8_description())
        self.assertTrue(config.enable_hif8_c8_quant)
        # Only the QK_HIF8_PER_TENSOR recipes are HIF8 layers.
        self.assertEqual(config.hif8_quant_layers, [3, 5])

    def test_dtype_without_recipes_rejected(self):
        with (
            patch(f"{self._MODELSLIM_MODULE}.get_current_vllm_config_or_none", return_value=self._hif8_vllm_config()),
            patch(f"{self._HIF8_C8_MODULE_REF}.get_current_hardware_profile", return_value=self._hif8_profile()),
            self.assertRaises(ValueError) as ctx,
        ):
            AscendModelSlimConfig({"model_quant_type": "W8A8_DYNAMIC"})
        self.assertIn("recipes", str(ctx.exception))

    def test_fa_quant_stood_down_alongside_hif8(self):
        # The legacy FAKQuant loader is TP-sharded and cannot consume the
        # per-tensor HIF8 exports; the HIF8 recipe must own the dispatch.
        description = self._hif8_description()
        description["fa_quant_type"] = "FAKQuant"
        with (
            patch(f"{self._MODELSLIM_MODULE}.get_current_vllm_config_or_none", return_value=self._hif8_vllm_config()),
            patch(f"{self._HIF8_C8_MODULE_REF}.get_current_hardware_profile", return_value=self._hif8_profile()),
        ):
            config = AscendModelSlimConfig(description)
        self.assertFalse(config.enable_fa_quant)
        self.assertEqual(config.hif8_quant_layers, [3, 5])

    def test_is_hif8_quant_layer_membership(self):
        with (
            patch(f"{self._MODELSLIM_MODULE}.get_current_vllm_config_or_none", return_value=self._hif8_vllm_config()),
            patch(f"{self._HIF8_C8_MODULE_REF}.get_current_hardware_profile", return_value=self._hif8_profile()),
        ):
            config = AscendModelSlimConfig(self._hif8_description())
        self.assertTrue(config.is_hif8_quant_layer("model.layers.3.self_attn"))
        self.assertFalse(config.is_hif8_quant_layer("model.layers.4.self_attn"))

    def test_cache_scale_mapper_routes_hif8_fa_scales(self):
        # GLM-5.3-Flash nests the fa modules as
        # self_attn.mla_attn.mla_attn.fa_*; the checkpoint exports flat
        # names. With HIF8 recipes present the mapper must rename the
        # static scales onto the nested module path that create_weights
        # registered, or the scale lands on no parameter.
        with (
            patch(f"{self._MODELSLIM_MODULE}.get_current_vllm_config_or_none", return_value=self._hif8_vllm_config()),
            patch(f"{self._HIF8_C8_MODULE_REF}.get_current_hardware_profile", return_value=self._hif8_profile()),
        ):
            config = AscendModelSlimConfig(self._hif8_description())
        mapper = config.get_cache_scale_mapper()
        self.assertEqual(
            mapper.map_name("model.layers.3.self_attn.fa_q.scale"),
            "model.layers.3.self_attn.mla_attn.mla_attn.fa_q.scale",
        )
        self.assertEqual(
            mapper.map_name("model.layers.5.self_attn.fa_k.scale"),
            "model.layers.5.self_attn.mla_attn.mla_attn.fa_k.scale",
        )
        # Already-nested names pass through untouched (no double mapping).
        self.assertEqual(
            mapper.map_name("model.layers.3.self_attn.mla_attn.mla_attn.fa_q.scale"),
            "model.layers.3.self_attn.mla_attn.mla_attn.fa_q.scale",
        )
