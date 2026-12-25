import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.model_executor.layers.fused_moe import MoERunner, RoutedExperts
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

from tests.ut.base import TestBase
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.quantization.configs.fp8_config import (
    AscendDeepseekV4FP8Config,
    AscendFp8Config,
    _select_fp8_scheme,
    _use_native_fp8,
)
from vllm_ascend.utils import FP8_TO_W8A8_METHOD, NATIVE_FP8_METHOD


class TestAscendDeepseekV4FP8Config(TestBase):
    def setUp(self):
        self.config = AscendDeepseekV4FP8Config()
        self.config.weight_block_size = (128, 128)

    def test_get_quant_method_for_linear_base(self):
        """LinearBase layer returns AscendLinearMethod with ds_linear scheme."""
        linear_layer = MagicMock(spec=LinearBase)
        mock_scheme_instance = MagicMock()
        mock_scheme_class = MagicMock(return_value=mock_scheme_instance)
        mock_ascend_linear = MagicMock()

        with (
            patch(
                "vllm_ascend.quantization.configs.fp8_config.get_scheme_class",
                return_value=mock_scheme_class,
            ),
            patch(
                "vllm_ascend.quantization.method_adapters.AscendLinearMethod",
                return_value=mock_ascend_linear,
            ),
        ):
            method = self.config.get_quant_method(linear_layer, "model.layers.0.mlp.gate_proj")

        mock_scheme_class.assert_called_once_with((128, 128))
        self.assertIs(method, mock_ascend_linear)

    def test_get_quant_method_for_fp4_moe_layers(self):
        """MoE layers with fp4 expert_dtype return AscendFusedMoEMethod."""
        for layer_spec, prefix in (
            (MoERunner, "model.layers.0.mlp"),
            (RoutedExperts, "model.layers.0.mlp.experts"),
        ):
            with self.subTest(layer_spec=layer_spec):
                moe_config = MagicMock()
                moe_layer = MagicMock(spec=layer_spec)
                moe_layer.moe_config = moe_config

                mock_scheme_class = MagicMock()
                mock_ascend_moe = MagicMock()

                self.config._resolved_expert_dtype = "fp4"

                with (
                    patch(
                        "vllm_ascend.quantization.configs.fp8_config.get_scheme_class",
                        return_value=mock_scheme_class,
                    ),
                    patch(
                        "vllm_ascend.quantization.method_adapters.AscendFusedMoEMethod",
                        return_value=mock_ascend_moe,
                    ),
                ):
                    method = self.config.get_quant_method(moe_layer, prefix)

                mock_scheme_class.assert_called_once_with()
                self.assertIs(method, mock_ascend_moe)

    def test_get_quant_method_for_moe_non_fp4_raises(self):
        """MoE layer with non-fp4 expert_dtype raises NotImplementedError."""
        moe_config = MagicMock()
        moe_layer = MagicMock(spec=MoERunner)
        moe_layer.moe_config = moe_config

        self.config._resolved_expert_dtype = "fp8"

        with self.assertRaises(NotImplementedError):
            self.config.get_quant_method(moe_layer, "model.layers.0.mlp")

    def test_get_quant_method_for_other_layer_returns_none(self):
        """Non-LinearBase and non-MoE layers return None."""
        other_layer = torch.nn.Linear(10, 10)

        method = self.config.get_quant_method(other_layer, "some.prefix")
        self.assertIsNone(method)


class TestAscendFp8Config(TestBase):
    """Native block-wise FP8 checkpoints, e.g. Qwen/Qwen3.8-27B-FP8."""

    def setUp(self):
        # Only Ascend 950 has an FP8 matmul, so pin the hardware profile instead
        # of depending on the machine running the tests.
        self.hardware = MagicMock()
        self.hardware.supports_weight_format.return_value = True
        patcher = patch(
            "vllm_ascend.quantization.configs.fp8_config.get_current_hardware_profile",
            return_value=self.hardware,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def build_config(self, ignored_layers=None, weight_block_size=(128, 128), activation_scheme="dynamic"):
        config = AscendFp8Config()
        config.is_checkpoint_fp8_serialized = True
        config.activation_scheme = activation_scheme
        config.weight_block_size = weight_block_size
        config.ignored_layers = ignored_layers or []
        return config

    def test_ignored_linear_falls_back_to_unquantized(self):
        # visual.merger.linear_fc1 is the layer that used to crash: the
        # checkpoint keeps it in bfloat16 and lists it as not converted.
        config = self.build_config(ignored_layers=["visual.merger.linear_fc1"])
        method = config.get_quant_method(MagicMock(spec=LinearBase), "visual.merger.linear_fc1")
        self.assertIsInstance(method, AscendUnquantizedLinearMethod)

    def test_official_visual_layer_name_is_skipped(self):
        # Qwen/Qwen3.8-27B-FP8 stores exact names, not globs such as visual.merger.*.
        official_name = "visual.blocks.0.mlp.linear_fc1"
        config = self.build_config(ignored_layers=[official_name])
        method = config.get_quant_method(MagicMock(spec=LinearBase), official_name)
        self.assertIsInstance(method, AscendUnquantizedLinearMethod)
        quantized_prefix = "model.layers.0.mlp.gate_proj"
        with (
            patch(
                "vllm_ascend.quantization.configs.fp8_config.get_scheme_class",
                return_value=MagicMock(),
            ),
            patch(
                "vllm_ascend.quantization.method_adapters.AscendLinearMethod",
                return_value="block-fp8",
            ),
        ):
            self.assertEqual(
                config.get_quant_method(MagicMock(spec=LinearBase), quantized_prefix),
                "block-fp8",
            )

    def test_glm53_flash_kda_layer_stays_unquantized(self):
        # Official zai-org/GLM-5.3-Flash lists KDA projections in
        # modules_to_not_convert; they have no weight_scale_inv.
        kda_name = "model.layers.0.self_attn.q_proj"
        config = self.build_config(ignored_layers=[kda_name])
        method = config.get_quant_method(MagicMock(spec=LinearBase), kda_name)
        self.assertIsInstance(method, AscendUnquantizedLinearMethod)

    def test_glm53_flash_nested_prefix_mismatch_is_rescued_by_suffix_fallback(self):
        # GLM-5.3-Flash lists flat checkpoint prefixes under modules_to_not_convert.
        flat_entry = "model.layers.3.self_attn.indexer.wq_b"
        real_runtime_prefix = "language_model.model.layers.3.self_attn.indexer.wq_b"
        config = self.build_config(ignored_layers=[flat_entry])

        with patch("vllm_ascend.quantization.configs.fp8_config.logger") as mock_logger:
            method = config.get_quant_method(MagicMock(spec=LinearBase), real_runtime_prefix)
            mock_logger.warning_once.assert_called_once()
            self.assertIn(real_runtime_prefix, mock_logger.warning_once.call_args.args)

        self.assertIsInstance(method, AscendUnquantizedLinearMethod)

    def test_suffix_fallback_does_not_engage_when_exact_match_already_succeeds(self):
        real_runtime_prefix = "language_model.model.layers.3.self_attn.indexer.wq_b"
        config = self.build_config(ignored_layers=[real_runtime_prefix])

        with patch("vllm_ascend.quantization.configs.fp8_config.logger") as mock_logger:
            method = config.get_quant_method(MagicMock(spec=LinearBase), real_runtime_prefix)
            mock_logger.warning_once.assert_not_called()

        self.assertIsInstance(method, AscendUnquantizedLinearMethod)

    def test_suffix_fallback_does_not_over_match_a_genuinely_quantized_layer(self):
        config = self.build_config(ignored_layers=["model.layers.3.self_attn.indexer.wq_b"])
        quantized_prefix = "language_model.model.layers.3.self_attn.q_b_proj"

        with (
            patch(
                "vllm_ascend.quantization.configs.fp8_config.get_scheme_class",
                return_value=MagicMock(),
            ),
            patch(
                "vllm_ascend.quantization.method_adapters.AscendLinearMethod",
                return_value="block-fp8",
            ),
        ):
            method = config.get_quant_method(MagicMock(spec=LinearBase), quantized_prefix)

        self.assertEqual(method, "block-fp8")

    def test_ignored_moe_falls_back_to_unquantized(self):
        config = self.build_config(ignored_layers=["model.layers.0.mlp.experts"])
        moe_layer = MagicMock(spec=RoutedExperts)
        moe_layer.moe_config = MagicMock()
        unquantized_moe = MagicMock()

        with patch(
            "vllm_ascend.ops.fused_moe.routed_experts.AscendUnquantizedFusedMoEMethod",
            return_value=unquantized_moe,
        ):
            method = config.get_quant_method(moe_layer, "model.layers.0.mlp.experts")

        self.assertIs(method, unquantized_moe)

    def test_quantized_linear_uses_the_block_scheme(self):
        config = self.build_config()
        mock_scheme_instance = MagicMock()
        mock_scheme_class = MagicMock(return_value=mock_scheme_instance)
        mock_linear_method = MagicMock()

        with (
            patch(
                "vllm_ascend.quantization.configs.fp8_config.get_scheme_class",
                return_value=mock_scheme_class,
            ) as mock_get_scheme,
            patch(
                "vllm_ascend.quantization.method_adapters.AscendLinearMethod",
                return_value=mock_linear_method,
            ),
        ):
            method = config.get_quant_method(MagicMock(spec=LinearBase), "model.layers.0.mlp.gate_proj")

        mock_get_scheme.assert_called_once_with("fp8", "linear")
        mock_scheme_class.assert_called_once_with((128, 128))
        self.assertIs(method, mock_linear_method)

    def test_quantized_moe_uses_the_block_scheme(self):
        config = self.build_config()
        moe_config = MagicMock()
        moe_layer = MagicMock(spec=MoERunner)
        moe_layer.moe_config = moe_config
        mock_scheme_class = MagicMock()
        mock_moe_method = MagicMock()

        with (
            patch(
                "vllm_ascend.quantization.configs.fp8_config.get_scheme_class",
                return_value=mock_scheme_class,
            ) as mock_get_scheme,
            patch(
                "vllm_ascend.quantization.method_adapters.AscendFusedMoEMethod",
                return_value=mock_moe_method,
            ),
        ):
            method = config.get_quant_method(moe_layer, "model.layers.0.mlp.experts")

        mock_get_scheme.assert_called_once_with("fp8", "moe")
        mock_scheme_class.assert_called_once_with((128, 128), moe_config)
        self.assertIs(method, mock_moe_method)

    def test_native_mode_selects_the_gb_linear_scheme(self):
        config = self.build_config()
        mock_scheme_class = MagicMock()
        mock_linear_method = MagicMock()

        with (
            patch(
                "vllm_ascend.quantization.configs.fp8_config._use_native_fp8",
                return_value=True,
            ),
            patch(
                "vllm_ascend.quantization.configs.fp8_config.get_scheme_class",
                return_value=mock_scheme_class,
            ) as mock_get_scheme,
            patch(
                "vllm_ascend.quantization.method_adapters.AscendLinearMethod",
                return_value=mock_linear_method,
            ),
        ):
            method = config.get_quant_method(MagicMock(spec=LinearBase), "model.layers.0.mlp.gate_proj")

        mock_get_scheme.assert_called_once_with(NATIVE_FP8_METHOD, "linear")
        mock_scheme_class.assert_called_once_with((128, 128))
        # Falling through to None here would load the checkpoint unquantized.
        self.assertIs(method, mock_linear_method)

    def test_native_mode_selects_the_gb_moe_scheme(self):
        config = self.build_config()
        moe_config = MagicMock()
        moe_layer = MagicMock(spec=MoERunner)
        moe_layer.moe_config = moe_config
        mock_scheme_class = MagicMock()
        mock_moe_method = MagicMock()

        with (
            patch(
                "vllm_ascend.quantization.configs.fp8_config._use_native_fp8",
                return_value=True,
            ),
            patch(
                "vllm_ascend.quantization.configs.fp8_config.get_scheme_class",
                return_value=mock_scheme_class,
            ) as mock_get_scheme,
            patch(
                "vllm_ascend.quantization.method_adapters.AscendFusedMoEMethod",
                return_value=mock_moe_method,
            ),
        ):
            method = config.get_quant_method(moe_layer, "model.layers.0.mlp.experts")

        mock_get_scheme.assert_called_once_with(NATIVE_FP8_METHOD, "moe")
        mock_scheme_class.assert_called_once_with((128, 128), moe_config)
        self.assertIs(method, mock_moe_method)

    def test_embedding_is_left_to_the_default_method(self):
        # Returning None makes VocabParallelEmbedding fall back to
        # UnquantizedEmbeddingMethod on its own.
        config = self.build_config()
        method = config.get_quant_method(MagicMock(spec=VocabParallelEmbedding), "model.embed_tokens")
        self.assertIsNone(method)

    def test_per_tensor_checkpoint_reports_an_actionable_error(self):
        config = self.build_config(weight_block_size=None)
        with self.assertRaisesRegex(NotImplementedError, "weight_block_size"):
            config.get_quant_method(MagicMock(spec=LinearBase), "model.layers.0.mlp.gate_proj")

    def test_static_activation_scheme_reports_an_actionable_error(self):
        config = self.build_config(activation_scheme="static")
        with self.assertRaisesRegex(NotImplementedError, "activation_scheme"):
            config.get_quant_method(MagicMock(spec=LinearBase), "model.layers.0.mlp.gate_proj")

    def test_rejects_hardware_without_fp8_weight_matmul(self):
        # Dequantizing the checkpoint into the model dtype is not a fallback:
        # it doubles the weight footprint to run an unquantized GEMM, so the
        # checkpoint is refused instead of being served under the FP8 name.
        self.hardware.supports_weight_format.return_value = False
        config = self.build_config()
        with self.assertRaisesRegex(NotImplementedError, "FP8 matmul"):
            config.get_quant_method(MagicMock(spec=LinearBase), "model.layers.0.mlp.gate_proj")

    def test_unrelated_layer_returns_none(self):
        config = self.build_config()
        self.assertIsNone(config.get_quant_method(torch.nn.Linear(8, 8), "some.prefix"))


class TestNativeFp8Gate(TestBase):
    """`fp8_mode: "native"` is an explicit opt-in: unsupported setups are rejected."""

    @staticmethod
    def _build(ascend_config=None, vllm_config=None, block_size=(128, 128), is_moe=False):
        if ascend_config is None:
            ascend_config = SimpleNamespace(fp8_mode="native", enable_fused_mc2=0)
        if vllm_config is None:
            vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=False))
        with (
            patch("vllm_ascend.quantization.configs.fp8_config.get_ascend_config", return_value=ascend_config),
            patch("vllm_ascend.quantization.configs.fp8_config.get_current_vllm_config", return_value=vllm_config),
        ):
            return _use_native_fp8(block_size, is_moe=is_moe)

    def test_selected_for_a_128x128_checkpoint(self):
        self.assertTrue(self._build())

    def test_not_selected_unless_the_user_opts_in(self):
        mxfp8 = SimpleNamespace(fp8_mode="mxfp8")
        self.assertFalse(self._build(ascend_config=mxfp8))
        # No ascend config yet (e.g. probing during config construction).
        with patch("vllm_ascend.quantization.configs.fp8_config.get_ascend_config", side_effect=RuntimeError):
            self.assertFalse(_use_native_fp8((128, 128)))

    def test_rejects_a_block_size_the_gb_kernel_cannot_read(self):
        for block_size in ((128, 64), None):
            with self.assertRaisesRegex(ValueError, "weight_block_size"):
                self._build(block_size=block_size)

    def test_rejects_eplb(self):
        # Dynamic EPLB is only reachable through --enable-eplb, which sets
        # parallel_config.enable_eplb.
        enabled = SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=True))
        with self.assertRaisesRegex(ValueError, "EPLB"):
            self._build(vllm_config=enabled)

    def test_rejects_fused_mc2_before_it_crashes_on_the_experts(self):
        # The fused MC2 / MegaMoe quant map has no block-wise FP8 entry, so the
        # experts would fail at the first forward. Dense layers never reach it.
        ascend_config = SimpleNamespace(
            fp8_mode="native",
            enable_fused_mc2=1,
        )
        with self.assertRaisesRegex(ValueError, "fused MC2"):
            self._build(ascend_config=ascend_config, is_moe=True)
        self.assertTrue(self._build(ascend_config=ascend_config))


class TestW8A8Fp8Gate(TestBase):
    def test_w8a8_mode_requires_supported_hardware_and_unfused_moe(self):
        config = SimpleNamespace(fp8_mode="w8a8", enable_fused_mc2=0)
        hardware = MagicMock()
        with (
            patch("vllm_ascend.quantization.configs.fp8_config.get_ascend_config", return_value=config),
            patch("vllm_ascend.quantization.configs.fp8_config.get_current_hardware_profile", return_value=hardware),
        ):
            hardware.supports.return_value = True
            self.assertEqual(_select_fp8_scheme((128, 128), is_moe=True), FP8_TO_W8A8_METHOD)
            config.enable_fused_mc2 = 1
            with self.assertRaisesRegex(ValueError, "enable_fused_mc2"):
                _select_fp8_scheme((128, 128), is_moe=True)
            hardware.supports.return_value = False
            with self.assertRaisesRegex(ValueError, "Atlas A3"):
                _select_fp8_scheme((128, 128), is_moe=False)


if __name__ == "__main__":
    unittest.main()
