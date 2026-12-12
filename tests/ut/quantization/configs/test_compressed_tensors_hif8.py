# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for the compressed-tensors HiF8 C8 KV cache integration.

Covers the compressed-tensors (llm-compressor) side of the HiF8 challenge:

* ``get_cache_scale_mapper`` remaps llm-compressor's flat ``fa_q/fa_k.scale``
  keys onto the nested ``self_attn.mla_attn.mla_attn`` path that the sparse-MLA
  attention registers.
* ``_read_hif8_scale_layers`` derives which decoder layers carry the HiF8 DSA
  recipe from the checkpoint's safetensors index, because compressed-tensors
  config.json has no per-layer HiF8 metadata.
"""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.ut.base import TestBase

_CT_MODULE = "vllm_ascend.quantization.configs.compressed_tensors_config"
_HIF8_MODULE = "vllm_ascend.quantization.methods.kv_cache.hif8_c8"


def _make_config():
    from vllm_ascend.quantization.configs.compressed_tensors_config import AscendCompressedTensorsConfig

    return AscendCompressedTensorsConfig(target_scheme_map={}, ignore=[], quant_format="")


class TestCompressedTensorsCacheScaleMapper(TestBase):
    """``get_cache_scale_mapper`` remaps HiF8 scale keys to the nested MLA."""

    def test_fa_scales_remapped_to_nested_mla(self):
        mapper = _make_config().get_cache_scale_mapper()
        self.assertEqual(
            mapper.map_name("model.layers.3.self_attn.fa_q.scale"),
            "model.layers.3.self_attn.mla_attn.mla_attn.fa_q.scale",
        )
        self.assertEqual(
            mapper.map_name("model.layers.3.self_attn.fa_k.scale"),
            "model.layers.3.self_attn.mla_attn.mla_attn.fa_k.scale",
        )

    def test_already_nested_names_untouched(self):
        # The negative lookbehind prevents a second mapping pass.
        mapper = _make_config().get_cache_scale_mapper()
        name = "model.layers.3.self_attn.mla_attn.mla_attn.fa_q.scale"
        self.assertEqual(mapper.map_name(name), name)

    def test_unrelated_weights_untouched(self):
        mapper = _make_config().get_cache_scale_mapper()
        name = "model.layers.3.self_attn.o_proj.weight"
        self.assertEqual(mapper.map_name(name), name)


class TestCompressedTensorsReadHif8ScaleLayers(TestBase):
    """``_read_hif8_scale_layers`` derives HiF8 layers from the checkpoint."""

    @staticmethod
    def _vllm_config(model: str) -> SimpleNamespace:
        return SimpleNamespace(model_config=SimpleNamespace(model=model, revision=None))

    def _write_index(self, weight_map: dict[str, str], tmp: str) -> str:
        path = Path(tmp) / "model.safetensors.index.json"
        path.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
        return str(path)

    def test_layers_detected_from_safetensors_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            weight_map = {
                "model.layers.0.self_attn.fa_q.scale": "shard0.safetensors",
                "model.layers.0.self_attn.fa_k.scale": "shard0.safetensors",
                "model.layers.1.self_attn.fa_q.scale": "shard0.safetensors",
                "model.layers.1.self_attn.o_proj.weight": "shard0.safetensors",
                # fa_v.scale is not a HiF8 DSA scale; must be ignored.
                "model.layers.2.self_attn.fa_v.scale": "shard0.safetensors",
            }
            self._write_index(weight_map, tmp)
            with patch(
                f"{_CT_MODULE}.get_current_vllm_config_or_none",
                return_value=self._vllm_config(tmp),
            ):
                flags = _make_config()._read_hif8_scale_layers()

        self.assertEqual(
            flags,
            {
                (0, False): {"fa_q": True, "fa_k": True},
                (1, False): {"fa_q": True, "fa_k": False},
            },
        )

    def test_empty_when_no_vllm_config(self):
        with patch(f"{_CT_MODULE}.get_current_vllm_config_or_none", return_value=None):
            flags = _make_config()._read_hif8_scale_layers()
        self.assertEqual(flags, {})

    def test_empty_when_no_hif8_scales(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_index({"model.layers.0.self_attn.o_proj.weight": "shard0.safetensors"}, tmp)
            with patch(
                f"{_CT_MODULE}.get_current_vllm_config_or_none",
                return_value=self._vllm_config(tmp),
            ):
                flags = _make_config()._read_hif8_scale_layers()
        self.assertEqual(flags, {})

    def test_mtp_block_layers_detected(self):
        # MTP layers carry the ``mtp_block.`` segment; the checkpoint key regex
        # must still match them or their HiF8 scales are silently dropped.
        with tempfile.TemporaryDirectory() as tmp:
            self._write_index(
                {
                    "model.layers.40.mtp_block.self_attn.fa_q.scale": "shard0.safetensors",
                    "model.layers.40.mtp_block.self_attn.fa_k.scale": "shard0.safetensors",
                },
                tmp,
            )
            with patch(
                f"{_CT_MODULE}.get_current_vllm_config_or_none",
                return_value=self._vllm_config(tmp),
            ):
                flags = _make_config()._read_hif8_scale_layers()
        self.assertEqual(flags, {(40, True): {"fa_q": True, "fa_k": True}})

    def test_namespaces_never_share_a_scale_pair(self):
        # Backbone and MTP layers can carry the same layer index. The scan keys
        # by namespace, so a Q scale from one must never pair with a K scale
        # from the other and enable HiF8 for a layer that has no full recipe.
        with tempfile.TemporaryDirectory() as tmp:
            self._write_index(
                {
                    "model.layers.7.self_attn.fa_q.scale": "shard0.safetensors",
                    "model.layers.7.mtp_block.self_attn.fa_k.scale": "shard0.safetensors",
                    # Control: layer 8 exports both scales in the backbone.
                    "model.layers.8.self_attn.fa_q.scale": "shard0.safetensors",
                    "model.layers.8.self_attn.fa_k.scale": "shard0.safetensors",
                },
                tmp,
            )
            config = _make_config()
            with patch(
                f"{_CT_MODULE}.get_current_vllm_config_or_none",
                return_value=self._vllm_config(tmp),
            ):
                config._hif8_scale_layers_cache = config._read_hif8_scale_layers()
        self.assertEqual(
            config._hif8_scale_layers_cache,
            {
                (7, False): {"fa_q": True, "fa_k": False},
                (7, True): {"fa_q": False, "fa_k": True},
                (8, False): {"fa_q": True, "fa_k": True},
            },
        )
        # The runtime prefix carries no ``mtp_block.`` marker, so both spellings
        # of layer 7 must stay off while layer 8 is selected.
        self.assertFalse(config._is_hif8_quant_layer("model.layers.7.self_attn"))
        self.assertFalse(config._is_hif8_quant_layer("model.layers.7.mtp_block.self_attn"))
        self.assertTrue(config._is_hif8_quant_layer("model.layers.8.self_attn"))

    def test_corrupted_index_returns_empty(self):
        # A corrupted index must not crash the load; it degrades to "no HiF8
        # layers" (logged) instead.
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "model.safetensors.index.json").write_text("{not valid json", encoding="utf-8")
            with patch(
                f"{_CT_MODULE}.get_current_vllm_config_or_none",
                return_value=self._vllm_config(tmp),
            ):
                flags = _make_config()._read_hif8_scale_layers()
        self.assertEqual(flags, {})

    def test_warns_when_checkpoint_is_not_safetensors(self):
        # Only safetensors exposes its key list without loading tensors. A .bin
        # checkpoint therefore disables HiF8 detection, which must be reported
        # instead of silently serving every layer at the model dtype.
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch(f"{_CT_MODULE}.get_current_vllm_config_or_none", return_value=self._vllm_config(tmp)),
                patch(f"{_CT_MODULE}.logger") as mock_logger,
            ):
                flags = _make_config()._read_hif8_scale_layers()
        self.assertEqual(flags, {})
        warned = " ".join(str(call.args[0]) for call in mock_logger.warning.call_args_list)
        self.assertIn("--kv-cache-dtype hif8", warned)
        self.assertIn("safetensors", warned)

    def test_warns_when_no_hif8_recipe_is_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_index({"model.layers.0.self_attn.o_proj.weight": "shard0.safetensors"}, tmp)
            with (
                patch(f"{_CT_MODULE}.get_current_vllm_config_or_none", return_value=self._vllm_config(tmp)),
                patch(f"{_CT_MODULE}.logger") as mock_logger,
            ):
                flags = _make_config()._read_hif8_scale_layers()
        self.assertEqual(flags, {})
        warned = " ".join(str(call.args[0]) for call in mock_logger.warning.call_args_list)
        self.assertIn("fa_q.scale/fa_k.scale", warned)


class TestCompressedTensorsHif8Validation(TestBase):
    """The HiF8 startup guards run once per config, not once per layer."""

    @staticmethod
    def _vllm_config() -> SimpleNamespace:
        return SimpleNamespace(
            model_config=SimpleNamespace(model="dummy", revision=None),
            cache_config=SimpleNamespace(cache_dtype="hif8"),
            parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        )

    def test_validation_runs_once_across_attention_layers(self):
        config = _make_config()
        # Pre-seed the checkpoint scan so the guard sees exactly one HiF8 layer.
        config._hif8_scale_layers_cache = {(0, False): {"fa_q": True, "fa_k": True}}
        vllm_config = self._vllm_config()
        with (
            patch(f"{_CT_MODULE}.get_current_vllm_config_or_none", return_value=vllm_config),
            patch(f"{_CT_MODULE}.is_hif8_c8_kv_quant", return_value=True),
            patch(f"{_HIF8_MODULE}.validate_sparse_sfa_hif8") as validate,
        ):
            # Layers 1..3 carry no HiF8 recipe, so each call resolves to None;
            # the guard must still have run exactly once, with the full list.
            for layer_idx in (1, 2, 3):
                self.assertIsNone(
                    config._get_attention_quant_method(None, f"model.layers.{layer_idx}.self_attn")
                )
        validate.assert_called_once_with(vllm_config, [0])
