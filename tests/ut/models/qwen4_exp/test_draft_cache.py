# SPDX-License-Identifier: Apache-2.0
import importlib.util
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS

SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/draft_cache.py"
SPEC = importlib.util.spec_from_file_location("qwen4_private_draft_grouping", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@dataclass
class Group:
    layer_names: tuple
    enable_kv_transfer: bool = True
    manager_config: object = None
    block_size: int = 16


class DraftGroupingPolicyTest(unittest.TestCase):
    def config(self, method="mtp", model="qwen4_exp"):
        return NS(model_config=NS(hf_config=NS(model_type=model)), speculative_config=NS(method=method))

    def test_target_and_draft_do_not_merge_even_with_equal_manager_policy(self):
        for method in ("mtp", "dflash"):
            calls = []
            policy = object()
            configs = {
                "target.0": NS(is_draft=False, manager_config=policy),
                "draft.0": NS(is_draft=True, manager_config=policy),
                "draft.1": NS(is_draft=True, manager_config=policy),
            }

            def group_layers(config, layers, calls=calls, policy=policy):
                calls.append(tuple(layers))
                return [Group(tuple(layers), manager_config=policy)]

            groups = MODULE.get_qwen4_target_and_draft_groups(self.config(method), configs, group_layers)
            self.assertEqual(calls, [("target.0",), ("draft.0", "draft.1")])
            self.assertEqual([g.enable_kv_transfer for g in groups], [True, method == "mtp"])
            self.assertTrue(all(g.manager_config is policy for g in groups))
            self.assertEqual([g.block_size for g in groups], [16, 16])

    def test_target_only_other_models_and_other_methods_decline(self):
        def unused(*args):
            self.fail("Disabled paths must not invoke grouping")

        for config, layers in (
            (self.config(), {"target.0": NS(is_draft=False)}),
            (self.config(model="qwen3"), {"draft.0": NS(is_draft=True)}),
            (self.config(method="dspark"), {"draft.0": NS(is_draft=True)}),
        ):
            self.assertIsNone(MODULE.get_qwen4_target_and_draft_groups(config, layers, unused))

    def test_mtp_preserves_both_original_transfer_policies_while_dflash_remains_private(self):
        configs = {"draft.0": NS(is_draft=True)}
        for method in ("mtp", "dflash"):
            for enabled in (False, True):
                group = Group(("draft.0",), enable_kv_transfer=enabled)
                actual = MODULE.get_qwen4_target_and_draft_groups(
                    self.config(method), configs, lambda *args, group=group: [group]
                )
                self.assertEqual(actual[0].enable_kv_transfer, enabled if method == "mtp" else False)
                self.assertEqual(group.enable_kv_transfer, enabled)

    def test_invalid_ownership_is_rejected(self):
        configs = {"draft.0": NS(is_draft=True)}
        for invalid in ([Group(("target.0",))], [], [Group(("draft.0",)), Group(("draft.0",))]):
            with self.assertRaises(ValueError):
                MODULE.get_qwen4_target_and_draft_groups(self.config(), configs, lambda *args, result=invalid: result)


if __name__ == "__main__":
    unittest.main()
