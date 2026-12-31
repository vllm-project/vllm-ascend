# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Run actual typed tree configuration validation without constructing models."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/attention/tree_attention/common_tree.py"
SPEC = importlib.util.spec_from_file_location("dflash_tree_config_under_test", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class DFlashTreeConfigTest(unittest.TestCase):
    def test_batched_apc_accepts_explicit_dflash_state_and_rejects_skip_combination(self):
        self.assertFalse(MODULE.TreeSpecConfig().gdn_batched_apc_linearization)
        self.validate(
            self.runtime(prefix=True),
            {"supports_dflash_tree": True, "supports_dflash_tree_prefix_caching": True},
            gdn_batched_apc_linearization=True,
        )
        for mode in ("validate", "enabled"):
            with self.assertRaisesRegex(ValueError, "separately"):
                MODULE.TreeSpecConfig(gdn_batched_apc_linearization=True, gdn_apc_canonical_skip=mode).validate_runtime(
                    self.runtime(prefix=True)
                )

    def test_score_temperature_is_positive_finite_and_greedy_only(self):
        self.assertEqual(MODULE.TreeSpecConfig().score_temperature, 1.0)
        for value in (0, -1, float("inf"), float("nan"), True):
            with self.assertRaises(ValueError):
                MODULE.TreeSpecConfig(score_temperature=value)
        self.validate(self.runtime(), {"supports_dflash_tree": True}, score_temperature=2.0)
        runtime = self.runtime()
        runtime.speculative_config.method = "mtp"
        with self.assertRaisesRegex(ValueError, "DFlash conditional"):
            MODULE.TreeSpecConfig(score_temperature=2.0).validate_runtime(runtime)
        with self.assertRaisesRegex(MODULE.VLLMValidationError, "greedy"):
            MODULE.TreeSpecConfig(score_temperature=2.0).validate_sampling_params(SimpleNamespace(temperature=0.7))

    def test_gdn_apc_skip_is_default_off_and_requires_dflash_apc(self):
        self.assertEqual(MODULE.TreeSpecConfig().gdn_apc_canonical_skip, "off")
        with self.assertRaises(ValueError):
            MODULE.TreeSpecConfig(gdn_apc_canonical_skip="unknown")
        for mode in ("validate", "enabled"):
            with self.assertRaisesRegex(ValueError, "prefix caching"):
                MODULE.TreeSpecConfig(gdn_apc_canonical_skip=mode).validate_runtime(self.runtime())
            runtime = self.runtime(prefix=True)
            runtime.speculative_config.method = "mtp"
            with self.assertRaisesRegex(ValueError, "DFlash"):
                MODULE.TreeSpecConfig(gdn_apc_canonical_skip=mode).validate_runtime(runtime)
            self.validate(
                self.runtime(prefix=True),
                {"supports_dflash_tree": True, "supports_dflash_tree_prefix_caching": True},
                gdn_apc_canonical_skip=mode,
            )

    def test_request_groups_are_strict_default_off_and_require_canonical_mode(self):
        self.assertFalse(MODULE.TreeSpecConfig().qsa_canonical_request_groups)
        with self.assertRaises(ValueError):
            MODULE.TreeSpecConfig(qsa_canonical_request_groups=1)
        with self.assertRaisesRegex(ValueError, "require canonical"):
            MODULE.TreeSpecConfig(qsa_canonical_request_groups=True).validate_runtime(self.runtime())
        self.validate(
            self.runtime(),
            {"supports_dflash_tree": True, "supports_qsa_canonical_no_journal": True},
            qsa_canonical_request_groups=True,
            qsa_canonical_no_journal="validate",
        )

    def test_chain_mode_is_typed_default_off_and_requires_target_capability(self):
        for field, capability in (
            ("qsa_chain_segments", "supports_qsa_chain_segments"),
            ("qsa_canonical_no_journal", "supports_qsa_canonical_no_journal"),
        ):
            self.assertEqual(getattr(MODULE.TreeSpecConfig(), field), "off")
            with self.assertRaises(ValueError):
                MODULE.TreeSpecConfig(**{field: "unknown"})
            for mode in ("validate", "enabled"):
                flags = {"supports_dflash_tree": True}
                with self.subTest(field=field, mode=mode), self.assertRaisesRegex(ValueError, "QSA"):
                    self.validate(self.runtime(), flags, **{field: mode})
                self.validate(self.runtime(), {**flags, capability: True}, **{field: mode})

    def runtime(self, *, prefix=False, eager=True, draft_eager=None, dtype=torch.bfloat16, legacy=False):
        return SimpleNamespace(
            speculative_config=SimpleNamespace(
                method="dflash",
                draft_model_config=SimpleNamespace(architectures=["DFlash2DraftModel"]),
                enforce_eager=draft_eager,
                num_speculative_tokens=2,
                enable_adaptive_verification=False,
                uses_dynamic_speculative_decoding=lambda: False,
                prefill_context_kv_only=False,
                draft_decode_context_parallel_size=None,
            ),
            model_config=SimpleNamespace(
                dtype=dtype,
                enforce_eager=eager,
                architectures=["Qwen3_5ForConditionalGeneration" if legacy else "Qwen4ExpForCausalLM"],
            ),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
            ),
            cache_config=SimpleNamespace(enable_prefix_caching=prefix, use_replayssm=False),
        )

    def validate(self, runtime, capabilities=None, model_has_state=True, **options):
        state = type("State", (), capabilities or {})
        model = type("Model", (), {"get_model_state_cls": staticmethod(lambda: state)} if model_has_state else {})
        with patch("vllm.model_executor.model_loader.get_model_cls", return_value=model):
            MODULE.TreeSpecConfig(budget=4, **options).validate_runtime(runtime)

    def test_architecture_does_not_bypass_missing_or_false_general_tree_capability(self):
        for capabilities in ({}, {"supports_dflash_tree": False}, {"supports_mtp_tree": True}):
            with (
                self.subTest(capabilities=capabilities),
                self.assertRaisesRegex(ValueError, "general tree verification"),
            ):
                self.validate(self.runtime(), capabilities)
        with self.assertRaisesRegex(ValueError, "general tree verification"):
            self.validate(self.runtime(), model_has_state=False)

    def test_apc_requires_its_own_capability(self):
        for apc_capability in (None, False, True):
            flags = {"supports_dflash_tree": True}
            if apc_capability is not None:
                flags["supports_dflash_tree_prefix_caching"] = apc_capability
            self.validate(self.runtime(prefix=False), flags)
            if apc_capability:
                self.validate(self.runtime(prefix=True), flags)
            else:
                with self.assertRaisesRegex(ValueError, "prefix caching"):
                    self.validate(self.runtime(prefix=True), flags)

    def test_bf16_and_effective_target_draft_eager_boundaries(self):
        flags = {"supports_dflash_tree": True}
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "BF16"):
                self.validate(self.runtime(dtype=dtype), flags)
        for eager, draft in ((False, None), (False, True), (True, False)):
            with self.subTest(eager=eager, draft=draft), self.assertRaisesRegex(ValueError, "eager target and draft"):
                self.validate(self.runtime(eager=eager, draft_eager=draft), flags)
        for draft in (None, True):
            self.validate(self.runtime(draft_eager=draft), flags)

    def test_legacy_qwen35_graph_and_no_apc_behavior_is_preserved(self):
        with patch(
            "vllm.model_executor.model_loader.get_model_cls",
            side_effect=AssertionError("legacy path must not resolve capabilities"),
        ):
            MODULE.TreeSpecConfig(budget=4).validate_runtime(self.runtime(legacy=True, eager=False, draft_eager=False))
            with self.assertRaisesRegex(ValueError, "no-enable-prefix-caching"):
                MODULE.TreeSpecConfig(budget=4).validate_runtime(self.runtime(legacy=True, prefix=True))
        with self.assertRaisesRegex(ValueError, "BF16"):
            self.validate(self.runtime(legacy=True, dtype=torch.float16))

    def test_fused_options_require_separate_target_capabilities(self):
        base = {"supports_dflash_tree": True, "supports_dflash_tree_prefix_caching": True}
        for option, capability in (
            ("gdn_fused_preprocessing", "supports_fused_tree_gdn"),
            ("ple_fused_convolution", "supports_fused_tree_ple"),
        ):
            with self.subTest(option=option):
                with self.assertRaisesRegex(ValueError, "explicit target state support"):
                    self.validate(self.runtime(prefix=True), base, **{option: True})
                self.validate(self.runtime(prefix=True), {**base, capability: True}, **{option: True})
        self.validate(
            self.runtime(prefix=True),
            {**base, "supports_fused_tree_gdn": True, "supports_fused_tree_ple": True},
            gdn_fused_preprocessing=True,
            ple_fused_convolution=True,
        )

    def test_strided_qsa_requires_target_capability_and_strict_boolean(self):
        flags = {"supports_dflash_tree": True}
        self.assertFalse(MODULE.TreeSpecConfig().qsa_strided_row_copy)
        for value in (1, "true", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                MODULE.TreeSpecConfig(qsa_strided_row_copy=value)
        with self.assertRaisesRegex(ValueError, "explicit target state support"):
            self.validate(self.runtime(), flags, qsa_strided_row_copy=True)
        flags["supports_strided_tree_qsa_rows"] = True
        self.validate(self.runtime(), flags, qsa_strided_row_copy=True)
        with self.assertRaisesRegex(ValueError, "eager"):
            self.validate(self.runtime(eager=False), flags, qsa_strided_row_copy=True)

    def test_wrong_draft_architecture_still_fails_before_target_capability(self):
        runtime = self.runtime()
        runtime.speculative_config.draft_model_config.architectures = ["DFlashDraftModel"]
        with self.assertRaisesRegex(ValueError, "DFlash2 or supported MTP"):
            self.validate(runtime, {"supports_dflash_tree": True})


if __name__ == "__main__":
    unittest.main()
