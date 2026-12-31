import json
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

from vllm.config import KVTransferConfig

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import FAKQUANT_CONFIG, W8A8_CONFIG
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.quantization import AscendCompressedTensorsConfig
from vllm_ascend.quantization.configs.modelslim_config import MODELSLIM_CONFIG_FILENAME, AscendModelSlimConfig
from vllm_ascend.quantization.utils import (
    detect_quantization_method,
    enable_fa_quant,
    get_dynamic_mx_quant_scale_alg,
    maybe_auto_detect_quantization,
)
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD, COMPRESSED_TENSORS_METHOD


class TestDynamicMxQuantScaleAlg(TestBase):
    @staticmethod
    def _config(architecture, model_type=None):
        return SimpleNamespace(
            model_config=SimpleNamespace(
                architectures=[architecture] if architecture else [],
                hf_text_config=SimpleNamespace(model_type=model_type),
            )
        )

    @patch("vllm_ascend.quantization.utils.get_current_hardware_profile")
    def test_uses_one_only_for_minimax_m3_on_a5(self, mock_profile):
        minimax_config = self._config("MiniMaxM3SparseForCausalLM")
        other_config = self._config("DeepseekV3ForCausalLM")

        mock_profile.return_value = get_hardware_profile(AscendDeviceType.A5)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(minimax_config), 1)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(other_config), 0)

        mock_profile.return_value = get_hardware_profile(AscendDeviceType.A3)
        self.assertEqual(get_dynamic_mx_quant_scale_alg(minimax_config), 0)

    @patch(
        "vllm_ascend.quantization.utils.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    @patch("vllm.config.get_current_vllm_config")
    def test_uses_current_vllm_config_when_config_is_omitted(self, mock_current_config, _mock_profile):
        minimax_config = self._config(None, model_type="minimax_m3")
        mock_current_config.return_value = minimax_config

        self.assertEqual(get_dynamic_mx_quant_scale_alg(), 1)

    @patch("vllm.forward_context.get_forward_context")
    @patch("vllm.forward_context.is_forward_context_available", return_value=True)
    @patch(
        "vllm_ascend.quantization.utils.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    def test_uses_forward_vllm_config_when_available(
        self,
        _mock_profile,
        _mock_forward_context_available,
        mock_forward_context,
    ):
        mock_forward_context.return_value.additional_kwargs = {"dynamic_mx_quant_scale_alg": 1}

        self.assertEqual(get_dynamic_mx_quant_scale_alg(), 1)

    @patch("vllm.config.get_current_vllm_config")
    @patch("vllm.forward_context.get_forward_context")
    @patch("vllm.forward_context.is_forward_context_available", return_value=True)
    @patch(
        "vllm_ascend.quantization.utils.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    def test_falls_back_to_current_config_when_forward_scale_is_missing(
        self,
        _mock_profile,
        _mock_forward_context_available,
        mock_forward_context,
        mock_current_config,
    ):
        minimax_config = self._config(None, model_type="minimax_m3")
        mock_forward_context.return_value.additional_kwargs = {}
        mock_current_config.return_value = minimax_config

        self.assertEqual(get_dynamic_mx_quant_scale_alg(), 1)


class TestDetectQuantizationMethod(TestBase):
    def test_returns_none_for_non_existent_path(self):
        result = detect_quantization_method("/non/existent/path")
        self.assertIsNone(result)

    def test_detects_modelslim(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = os.path.join(tmpdir, MODELSLIM_CONFIG_FILENAME)
            with open(config_path, "w") as f:
                json.dump({"layer.weight": "INT8"}, f)

            result = detect_quantization_method(tmpdir)
            self.assertEqual(result, ASCEND_QUANTIZATION_METHOD)

    def test_ignores_compressed_tensors_in_config_json(self):
        """Quantization methods declared in config.json are already
        auto-detected by upstream vLLM, so they must be ignored here."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = os.path.join(tmpdir, "config.json")
            with open(config_path, "w") as f:
                json.dump({"quantization_config": {"quant_method": "compressed-tensors"}}, f)

            result = detect_quantization_method(tmpdir)
            self.assertIsNone(result)


class TestMaybeAutoDetectQuantization(TestBase):
    def _make_vllm_config(self, model_path="/fake/model", quantization=None, revision=None):
        vllm_config = MagicMock()
        vllm_config.model_config.model = model_path
        vllm_config.model_config.quantization = quantization
        vllm_config.model_config.revision = revision
        return vllm_config

    @patch("vllm_ascend.quantization.utils.detect_quantization_method", return_value=None)
    def test_no_detection_with_quantization_already_set_stays_silent(self, mock_detect):
        """When quantization is already set (by the user or resolved from
        config.json by upstream vLLM) and no ModelSlim signature is found,
        nothing should be logged or changed."""
        vllm_config = self._make_vllm_config(quantization=COMPRESSED_TENSORS_METHOD)

        with patch("vllm_ascend.quantization.utils.logger") as mock_logger:
            maybe_auto_detect_quantization(vllm_config)

        self.assertEqual(vllm_config.model_config.quantization, COMPRESSED_TENSORS_METHOD)
        mock_logger.info_once.assert_not_called()
        mock_logger.warning_once.assert_not_called()

    @patch("vllm_ascend.quantization.utils.detect_quantization_method", return_value=ASCEND_QUANTIZATION_METHOD)
    def test_user_specified_same_method_no_change(self, mock_detect):
        vllm_config = self._make_vllm_config(quantization=ASCEND_QUANTIZATION_METHOD)
        maybe_auto_detect_quantization(vllm_config)
        self.assertEqual(vllm_config.model_config.quantization, ASCEND_QUANTIZATION_METHOD)

    @patch("vllm.config.VllmConfig._get_quantization_config", return_value=MagicMock())
    @patch("vllm_ascend.quantization.utils.detect_quantization_method", return_value=ASCEND_QUANTIZATION_METHOD)
    def test_auto_detect_sets_quantization_and_logs_info(self, mock_detect, mock_get_quant_config):
        """When no --quantization is specified but ModelSlim config is found,
        the method should auto-set quantization and emit an INFO log."""
        vllm_config = self._make_vllm_config(model_path="/fake/quant_model", quantization=None)

        with patch("vllm_ascend.quantization.utils.logger") as mock_logger:
            maybe_auto_detect_quantization(vllm_config)

        self.assertEqual(vllm_config.model_config.quantization, ASCEND_QUANTIZATION_METHOD)
        mock_logger.info_once.assert_called_once()
        call_args = mock_logger.info_once.call_args[0]
        self.assertIn("Auto-detected quantization method", call_args[0])
        self.assertIn(ASCEND_QUANTIZATION_METHOD, call_args)
        self.assertIn("/fake/quant_model", call_args)

    @patch("vllm_ascend.quantization.utils.detect_quantization_method", return_value=ASCEND_QUANTIZATION_METHOD)
    def test_user_mismatch_logs_warning(self, mock_detect):
        """When user specifies a different method than auto-detected,
        a WARNING should be emitted and user's choice should be respected."""
        vllm_config = self._make_vllm_config(model_path="/fake/quant_model", quantization=COMPRESSED_TENSORS_METHOD)

        with patch("vllm_ascend.quantization.utils.logger") as mock_logger:
            maybe_auto_detect_quantization(vllm_config)

        self.assertEqual(vllm_config.model_config.quantization, COMPRESSED_TENSORS_METHOD)
        mock_logger.warning_once.assert_called_once()
        call_args = mock_logger.warning_once.call_args[0]
        self.assertIn("Auto-detected quantization method", call_args[0])
        self.assertIn(ASCEND_QUANTIZATION_METHOD, call_args)
        self.assertIn(COMPRESSED_TENSORS_METHOD, call_args)

    @patch("vllm_ascend.quantization.utils.detect_quantization_method", return_value=None)
    def test_no_detection_emits_info_log(self, mock_detect):
        """When no quantization is set and none is detected, an info log
        hints how to force a quantization method."""
        vllm_config = self._make_vllm_config(quantization=None)

        with patch("vllm_ascend.quantization.utils.logger") as mock_logger:
            maybe_auto_detect_quantization(vllm_config)

        mock_logger.info_once.assert_called_once()
        call_args = mock_logger.info_once.call_args[0]
        self.assertIn("No ModelSlim quantization signature detected", call_args[0])
        self.assertIn("/fake/model", call_args)
        mock_logger.warning_once.assert_not_called()
        self.assertIsNone(vllm_config.model_config.quantization)

    @patch("vllm.config.VllmConfig._get_quantization_config", return_value=MagicMock())
    @patch("vllm_ascend.quantization.utils.detect_quantization_method", return_value=ASCEND_QUANTIZATION_METHOD)
    def test_passes_revision_to_detect(self, mock_detect, mock_get_quant):
        """Verify that model revision is forwarded to detect_quantization_method."""
        vllm_config = self._make_vllm_config(model_path="org/model-name", revision="v1.0", quantization=None)
        maybe_auto_detect_quantization(vllm_config)
        mock_detect.assert_called_once_with("org/model-name", revision="v1.0")

    # ------------------------------------------------------------------
    # Speculative draft model auto-detection
    # ------------------------------------------------------------------

    def _make_vllm_config_with_draft(self, model_path, draft_model, draft_quant=None, draft_revision=None, **kwargs):
        vllm_config = self._make_vllm_config(model_path=model_path, **kwargs)
        vllm_config.speculative_config = SimpleNamespace(
            draft_model_config=SimpleNamespace(
                model=draft_model, revision=draft_revision, quantization=draft_quant
            )
        )
        return vllm_config

    @patch("vllm.config.VllmConfig._get_quantization_config", return_value=MagicMock())
    @patch("vllm_ascend.quantization.utils.detect_quantization_method", return_value=ASCEND_QUANTIZATION_METHOD)
    def test_auto_detects_quantization_for_colocated_draft(self, mock_detect, mock_get_quant_config):
        """A quantized draft co-located in the target checkpoint (e.g.
        ModelSlim MTP layers) must pick up the same quantization signature,
        since its ModelConfig is built before the target auto-detection runs."""
        vllm_config = self._make_vllm_config_with_draft(
            "/fake/mtp_ckpt", draft_model="/fake/mtp_ckpt", quantization=None
        )

        maybe_auto_detect_quantization(vllm_config)

        draft = vllm_config.speculative_config.draft_model_config
        self.assertEqual(draft.quantization, ASCEND_QUANTIZATION_METHOD)
        self.assertEqual(mock_detect.call_count, 2)
        self.assertEqual(mock_detect.call_args_list[1], call("/fake/mtp_ckpt", revision=None))

    @patch("vllm.config.VllmConfig._get_quantization_config", return_value=MagicMock())
    @patch("vllm_ascend.quantization.utils.detect_quantization_method")
    def test_unquantized_separate_draft_stays_none(self, mock_detect, mock_get_quant_config):
        """A separate unquantized draft (e.g. a bf16 EAGLE head) resolves to
        None and must stay unquantized."""
        mock_detect.side_effect = (
            lambda model, revision=None: None if model == "/fake/eagle_head" else ASCEND_QUANTIZATION_METHOD
        )
        vllm_config = self._make_vllm_config_with_draft(
            "/fake/quant_model", draft_model="/fake/eagle_head", quantization=None
        )

        maybe_auto_detect_quantization(vllm_config)

        draft = vllm_config.speculative_config.draft_model_config
        self.assertIsNone(draft.quantization)

    @patch("vllm.config.VllmConfig._get_quantization_config", return_value=MagicMock())
    @patch("vllm_ascend.quantization.utils.detect_quantization_method", return_value=ASCEND_QUANTIZATION_METHOD)
    def test_draft_with_existing_quantization_is_not_rechecked(self, mock_detect, mock_get_quant_config):
        """A draft that already carries a quantization (inherited from an
        explicit --quantization at construction time) is left untouched."""
        vllm_config = self._make_vllm_config_with_draft(
            "/fake/quant_model",
            draft_model="/fake/mtp_ckpt",
            draft_quant=ASCEND_QUANTIZATION_METHOD,
            quantization=None,
        )

        maybe_auto_detect_quantization(vllm_config)

        self.assertEqual(mock_detect.call_count, 1)
        self.assertEqual(vllm_config.speculative_config.draft_model_config.quantization, ASCEND_QUANTIZATION_METHOD)

    @patch("vllm_ascend.quantization.utils.detect_quantization_method", return_value=ASCEND_QUANTIZATION_METHOD)
    def test_user_specified_quantization_skips_draft_detection(self, mock_detect):
        """With an explicit --quantization the draft inherits the target
        method at construction time, so the draft block is not reached."""
        vllm_config = self._make_vllm_config_with_draft(
            "/fake/quant_model", draft_model="/fake/mtp_ckpt", quantization=ASCEND_QUANTIZATION_METHOD
        )

        maybe_auto_detect_quantization(vllm_config)

        self.assertEqual(mock_detect.call_count, 1)
        self.assertIsNone(vllm_config.speculative_config.draft_model_config.quantization)

    @patch("vllm.config.VllmConfig._get_quantization_config", return_value=MagicMock())
    @patch("vllm_ascend.quantization.utils.detect_quantization_method", return_value=ASCEND_QUANTIZATION_METHOD)
    def test_missing_speculative_config_is_tolerated(self, mock_detect, mock_get_quant_config):
        """Without speculative decoding the draft block must be a no-op."""
        vllm_config = self._make_vllm_config(model_path="/fake/quant_model", quantization=None)
        vllm_config.speculative_config = None

        maybe_auto_detect_quantization(vllm_config)

        self.assertEqual(vllm_config.model_config.quantization, ASCEND_QUANTIZATION_METHOD)
        self.assertEqual(mock_detect.call_count, 1)


class TestEnableFaQuant(TestBase):
    def test_non_quantization_scenarios(self):
        # non quantization scene
        vllm_config = MagicMock()
        vllm_config.quant_config = None
        result = enable_fa_quant(vllm_config)
        self.assertFalse(result)

        # CompressedTensors scene
        vllm_config.quant_config = AscendCompressedTensorsConfig({}, [], "", {})
        result = enable_fa_quant(vllm_config)
        self.assertFalse(result)

        # non fa3 quant scene
        vllm_config.quant_config = AscendModelSlimConfig(W8A8_CONFIG)
        result = enable_fa_quant(vllm_config)
        self.assertFalse(result)

    def test_fa3_quantization_scenario(self):
        vllm_config = MagicMock()
        vllm_config.quant_config = AscendModelSlimConfig(FAKQUANT_CONFIG)
        vllm_config.kv_transfer_config = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={"connectors": [{"kv_connector": "MooncakeConnector", "kv_role": "kv_consumer"}]},
        )
        vllm_config.cache_config.cache_dtype = "fp8"
        result = enable_fa_quant(vllm_config)
        self.assertTrue(result)
        vllm_config.cache_config.cache_dtype = "auto"
        result = enable_fa_quant(vllm_config)
        self.assertFalse(result)
        result = enable_fa_quant(vllm_config, layer_name="test_layer")
        self.assertFalse(result)

    @patch("vllm.model_executor.models.utils.get_draft_quant_config")
    @patch("vllm_ascend.quantization.utils.get_current_hardware_profile")
    def test_dspark_draft_uses_own_fa_quant_recipe_with_sfa_target(self, mock_profile, mock_get_draft_quant):
        draft_quant_config = MagicMock(enable_fa_quant=True)
        draft_quant_config.enabling_fa_quant.return_value = True
        mock_get_draft_quant.return_value = draft_quant_config
        mock_profile.return_value.supports.return_value = True
        draft_model_config = SimpleNamespace(use_mla=True)
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                use_mla=True,
                hf_text_config=SimpleNamespace(index_topk=2048),
            ),
            speculative_config=SimpleNamespace(
                method="dspark",
                draft_model_config=draft_model_config,
            ),
            quant_config=MagicMock(enable_fa_quant=False),
            cache_config=SimpleNamespace(cache_dtype="fp8"),
            kv_transfer_config=None,
        )

        with patch("vllm.compilation.backends.model_tag", "dspark_head"):
            self.assertTrue(enable_fa_quant(vllm_config, layer_name="model.layers.93.self_attn.attn"))
        mock_get_draft_quant.assert_called_once_with(vllm_config)
        draft_quant_config.enabling_fa_quant.assert_called_once_with(
            vllm_config,
            "model.layers.93.self_attn.attn",
        )

        # Outside the draft loader scope, the same config remains a sparse
        # target and must not enable dense FA quantization.
        with patch("vllm.compilation.backends.model_tag", "backbone"):
            self.assertFalse(enable_fa_quant(vllm_config))

    @patch("vllm.model_executor.models.utils.get_draft_quant_config", return_value=None)
    @patch("vllm_ascend.quantization.utils.get_current_hardware_profile")
    def test_non_kimi_dspark_draft_keeps_fa_quant_validation(self, mock_profile, mock_get_draft_quant):
        mock_profile.return_value.supports.return_value = True
        draft = SimpleNamespace(
            use_mla=True, quantization=None, hf_config=SimpleNamespace(model_type="other_dspark_mla")
        )
        config = SimpleNamespace(
            model_config=SimpleNamespace(use_mla=True, hf_text_config=SimpleNamespace(index_topk=2048)),
            speculative_config=SimpleNamespace(method="dspark", draft_model_config=draft, kv_cache_dtype=None),
            quant_config=MagicMock(enable_fa_quant=False),
            cache_config=SimpleNamespace(cache_dtype="fp8"),
            kv_transfer_config=None,
        )
        with patch("vllm.compilation.backends.model_tag", "dspark_head"):
            self.assertFalse(enable_fa_quant(config, "model.layers.93.self_attn.attn"))
            # A declared quantization method must not silently become BF16 if
            # its config/recipe is missing. Preserve the existing ValueError.
            draft.quantization = "ascend"
            with self.assertRaises(ValueError):
                enable_fa_quant(config, "model.layers.93.self_attn.attn")
            mock_get_draft_quant.return_value = AscendModelSlimConfig(W8A8_CONFIG)
            with self.assertRaisesRegex(ValueError, "corresponding quantized weights are required"):
                enable_fa_quant(config, "model.layers.93.self_attn.attn")
