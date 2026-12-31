# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Pure control-plane checks; no torch or device initialization."""

import ast
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


class TestMTPPrefixCapability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[4] / "vllm_ascend/attention/tree_attention/common_tree.py"
        tree = ast.parse(source.read_text())
        definition = next(node for node in tree.body if isinstance(node, ast.ClassDef))
        definition.decorator_list = []
        module = ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), definition],
            type_ignores=[],
        )
        namespace = {"Field": lambda **kwargs: kwargs.get("default"), "torch": SimpleNamespace(bfloat16="bf16")}
        exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
        cls.config_class = namespace["TreeSpecConfig"]

    @staticmethod
    def runtime(method="mtp", prefix=True, eager=True):
        return SimpleNamespace(
            speculative_config=SimpleNamespace(
                method=method,
                draft_model_config=SimpleNamespace(architectures=["DFlash2DraftModel"]),
                draft_sample_method="greedy",
                draft_early_exit=False,
                use_local_argmax_reduction=False,
                enforce_eager=None,
                num_speculative_tokens=2,
                enable_adaptive_verification=False,
                uses_dynamic_speculative_decoding=lambda: False,
                prefill_context_kv_only=False,
                draft_decode_context_parallel_size=None,
            ),
            model_config=SimpleNamespace(
                dtype="bf16", enforce_eager=eager, architectures=["Qwen3_5ForConditionalGeneration"]
            ),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
            ),
            cache_config=SimpleNamespace(enable_prefix_caching=prefix, use_replayssm=False),
        )

    def validate(self, runtime, capability):
        state = type("State", (), {"supports_mtp_tree": True, **capability})
        loader = ModuleType("vllm.model_executor.model_loader")
        loader.get_model_cls = lambda _: SimpleNamespace(get_model_state_cls=lambda: state)
        with patch.dict(sys.modules, {loader.__name__: loader}):
            self.config_class().validate_runtime(runtime)

    def test_mtp_requires_explicit_prefix_capability(self):
        for capability in ({}, {"supports_mtp_tree_prefix_caching": False}):
            with self.subTest(capability=capability):
                with self.assertRaisesRegex(ValueError, "explicit target state support for prefix caching"):
                    self.validate(self.runtime(), capability)
                self.validate(self.runtime(prefix=False), capability)
        self.validate(self.runtime(), {"supports_mtp_tree_prefix_caching": True})

    def test_dflash_remains_blocked_and_mtp_eager_guard_remains(self):
        with self.assertRaisesRegex(ValueError, "no-enable-prefix-caching"):
            self.validate(self.runtime(method="dflash"), {"supports_mtp_tree_prefix_caching": True})
        with self.assertRaisesRegex(ValueError, "eager target and draft"):
            self.validate(self.runtime(eager=False), {"supports_mtp_tree_prefix_caching": True})

    def test_batched_gdn_apc_is_opt_in_and_rejects_other_draft_methods(self):
        config = self.config_class()
        self.assertFalse(config.gdn_batched_apc_linearization)
        config.gdn_batched_apc_linearization = True
        with self.assertRaisesRegex(ValueError, "Batched GDN APC linearization currently requires MTP"):
            config.validate_runtime(self.runtime(method="dflash", prefix=False))


if __name__ == "__main__":
    unittest.main()
