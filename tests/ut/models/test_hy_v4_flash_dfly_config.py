# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for the Ascend HY4 DFly speculator config.

Pins the KV-cache dtype gate, the fp8 layout rewrite and the ModelSlim
("ascend") draft-config adaptation, with the upstream base-class hooks
replaced by recording mocks.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vllm.models.hy_v4_flash.dfly_config import HYV4FlashDFlySpeculatorConfig

from vllm_ascend.models.hy_v4_flash.dfly_config import AscendFlashDFlyConfig


def _spec(**overrides):
    base = dict(
        kv_cache_dtype="auto",
        quantization=None,
        target_model_config=SimpleNamespace(quantization="ascend", model_weights=["target-w"]),
        draft_model_config=SimpleNamespace(quantization=None, model_weights=[]),
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class TestAscendFlashDFlyConfig(unittest.TestCase):
    def test_speculator_class_points_at_ascend_implementation(self):
        self.assertEqual(
            AscendFlashDFlyConfig.speculator_class,
            "vllm_ascend.worker.v2.spec_decode.dfly.speculator.AscendFlashDFlySpeculator",
        )

    def test_supported_kv_cache_dtypes_pass_through_untouched(self):
        for dtype in (None, "auto", "bfloat16"):
            with self.subTest(kv_cache_dtype=dtype):
                spec = _spec(kv_cache_dtype=dtype)
                with patch.object(HYV4FlashDFlySpeculatorConfig, "apply_options") as parent:
                    AscendFlashDFlyConfig.apply_options(spec)
                parent.assert_called_once_with(spec)
                # No rewrite happens for the supported dtypes.
                self.assertEqual(spec.kv_cache_dtype, dtype)

    def test_unsupported_kv_cache_dtype_is_rejected(self):
        spec = _spec(kv_cache_dtype="int8")
        with patch.object(HYV4FlashDFlySpeculatorConfig, "apply_options") as parent:
            with self.assertRaisesRegex(ValueError, "auto, bfloat16 or fp8"):
                AscendFlashDFlyConfig.apply_options(spec)
        parent.assert_not_called()

    def test_fp8_is_rewritten_on_a_copy(self):
        spec = _spec(kv_cache_dtype="fp8")
        with patch.object(HYV4FlashDFlySpeculatorConfig, "apply_options") as parent:
            AscendFlashDFlyConfig.apply_options(spec)
        forwarded = parent.call_args[0][0]
        # The upstream layout check runs on a copy with the dtype cleared.
        self.assertIsNot(forwarded, spec)
        self.assertIsNone(forwarded.kv_cache_dtype)
        # The caller's spec keeps its explicit fp8 request for the worker check.
        self.assertEqual(spec.kv_cache_dtype, "fp8")

    def test_non_ascend_target_delegates_to_upstream(self):
        spec = _spec(target_model_config=SimpleNamespace(quantization="gptq", model_weights=[]))
        with patch.object(HYV4FlashDFlySpeculatorConfig, "adapt_draft_model_config") as parent:
            AscendFlashDFlyConfig.adapt_draft_model_config(spec)
        parent.assert_called_once_with(spec)

    def test_modelslim_mismatch_is_rejected(self):
        bad_draft = _spec(draft_model_config=SimpleNamespace(quantization="gptq", model_weights=[]))
        with self.assertRaisesRegex(ValueError, "target ModelSlim checkpoint"):
            AscendFlashDFlyConfig.adapt_draft_model_config(bad_draft)
        bad_spec = _spec(quantization="gptq")
        with self.assertRaisesRegex(ValueError, "target ModelSlim checkpoint"):
            AscendFlashDFlyConfig.adapt_draft_model_config(bad_spec)

    def test_ascend_adaptation_validates_copies_then_rewrites_draft(self):
        spec = _spec()
        with patch.object(HYV4FlashDFlySpeculatorConfig, "adapt_draft_model_config") as parent:
            AscendFlashDFlyConfig.adapt_draft_model_config(spec)
        validation = parent.call_args[0][0]
        # Upstream checks run on shallow copies with quantization cleared.
        self.assertIsNot(validation, spec)
        self.assertIsNone(validation.quantization)
        self.assertIsNot(validation.target_model_config, spec.target_model_config)
        self.assertIsNot(validation.draft_model_config, spec.draft_model_config)
        self.assertIsNone(validation.target_model_config.quantization)
        self.assertIsNone(validation.draft_model_config.quantization)
        # The originals are untouched by the validation rewrite.
        self.assertEqual(spec.target_model_config.quantization, "ascend")
        # After validation, the draft inherits the target weights and marker.
        self.assertIs(spec.draft_model_config.model_weights, spec.target_model_config.model_weights)
        self.assertEqual(spec.draft_model_config.quantization, "ascend")

    def test_ascend_draft_marker_is_accepted(self):
        spec = _spec(
            quantization="ascend",
            draft_model_config=SimpleNamespace(quantization="ascend", model_weights=[]),
        )
        with patch.object(HYV4FlashDFlySpeculatorConfig, "adapt_draft_model_config") as parent:
            AscendFlashDFlyConfig.adapt_draft_model_config(spec)
        validation = parent.call_args[0][0]
        self.assertIsNone(validation.draft_model_config.quantization)
        self.assertEqual(spec.draft_model_config.quantization, "ascend")


if __name__ == "__main__":
    unittest.main()