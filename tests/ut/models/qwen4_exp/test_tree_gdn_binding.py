# SPDX-License-Identifier: Apache-2.0
"""CPU binding regression for method-patched upstream GDN instances.

Execute the production initializer and worker patch assignments with lightweight
class/constructor stubs. No attention kernel or device initialization is run.
"""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[4]


class TreeGDNBindingTest(unittest.TestCase):
    def setUp(self):
        class GDNBase:
            pass

        class QwenGDN(GDNBase):
            def _forward_core(self):
                pass

            def get_attn_backend(self):
                pass

        class AscendGDN(GDNBase):
            def _forward_core(self):
                pass

            def get_attn_backend(self):
                pass

        # Execute actual production method assignments, preserving the sibling
        # class relationship that the old Ascend-only isinstance test missed.
        patch = ast.parse((ROOT / "vllm_ascend/patch/worker/patch_qwen3_5.py").read_text())
        assignments = [
            node
            for node in ast.walk(patch)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Attribute)
            and isinstance(node.targets[0].value, ast.Name)
            and node.targets[0].value.id == "_GDN_PATCH_TARGET"
            and node.targets[0].attr in ("_forward_core", "get_attn_backend")
        ]
        namespace = dict(_GDN_PATCH_TARGET=QwenGDN, AscendGatedDeltaNetAttention=AscendGDN)
        exec(compile(ast.Module(body=assignments, type_ignores=[]), "<worker patch>", "exec"), namespace)

        class PLEBase:
            pass

        class AscendPLE(PLEBase):
            pass

        class QSA:
            pass

        class Tree:
            def __init__(self, *args):
                self.gdn_layers = []
                self.ple_transactions = []

        module = ast.parse((ROOT / "vllm_ascend/models/qwen4_exp/model_state.py").read_text())
        state = next(
            node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "AscendQwen4ExpModelState"
        )
        method = next(
            node for node in state.body if isinstance(node, ast.FunctionDef) and node.name == "_initialize_qwen4_tree"
        )
        method.body = [node for node in method.body if not isinstance(node, ast.ImportFrom)]
        namespace.update(
            QwenGatedDeltaNetAttention=QwenGDN,
            Qwen4ExpPLELayer=PLEBase,
            AscendPLELayer=AscendPLE,
            AscendQwen4ExpQSAAttention=QSA,
            Qwen4TreeState=Tree,
            Qwen4PLETreeTransaction=lambda tree, **kwargs: SimpleNamespace(tree=tree, **kwargs),
        )
        exec(compile(ast.Module(body=[method], type_ignores=[]), "<tree initializer>", "exec"), namespace)
        self.initialize = namespace["_initialize_qwen4_tree"]
        self.qwen, self.ascend, self.ple = QwenGDN, AscendGDN, AscendPLE

    @staticmethod
    def layer(cls, prefix):
        layer = cls()
        layer.prefix = prefix
        return layer

    def bind(self, layers, ple_fused=False):
        state = SimpleNamespace(uses_ngram_embedding=False)
        config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True),
            speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=1),
            num_speculative_tokens=1,
        )
        self.initialize(
            state,
            config,
            SimpleNamespace(modules=lambda: iter(layers)),
            None,
            SimpleNamespace(ple_fused_convolution=ple_fused),
        )
        return state.tree

    def test_patched_upstream_and_ascend_bind_same_target_tree(self):
        for cls in (self.qwen, self.ascend):
            with self.subTest(cls=cls.__name__):
                layer = self.layer(cls, "target.linear_attn")
                ple = self.layer(self.ple, "target.ple")
                tree = self.bind([layer, ple])
                self.assertEqual(tree.gdn_layers, [layer])
                self.assertIs(layer.tree_state, tree)
                self.assertIs(ple.tree_transaction.tree, tree)
                self.assertEqual(len(tree.ple_transactions), 1)

    def test_wrong_methods_and_foreign_duck_type_do_not_bind(self):
        class WrongCore(self.qwen):
            def _forward_core(self):
                pass

        class WrongBackend(self.qwen):
            def get_attn_backend(self):
                pass

        class Foreign:
            _forward_core = self.ascend._forward_core
            get_attn_backend = self.ascend.get_attn_backend

        for cls in (WrongCore, WrongBackend, Foreign):
            with self.subTest(cls=cls.__name__):
                layer = self.layer(cls, "target.linear_attn")
                with self.assertRaises(ValueError):
                    self.bind([layer])
                self.assertFalse(hasattr(layer, "tree_state"))

    def test_fused_ple_opt_in_is_forwarded_and_static_contract_rejected(self):
        for taps, dilation, valid in ((4, 3, True), (1, 3, False), (5, 3, False), (4, 0, False), (4, 4, False)):
            with self.subTest(taps=taps, dilation=dilation):
                gdn = self.layer(self.qwen, "target.linear_attn")
                ple = self.layer(self.ple, "target.ple")
                ple.conv1d = SimpleNamespace(weight=SimpleNamespace(shape=(8192, 1, taps)))
                ple.short_conv_dilation = dilation
                if valid:
                    tree = self.bind([gdn, ple], ple_fused=True)
                    self.assertTrue(tree.ple_transactions[0].use_fused_convolution)
                else:
                    with self.assertRaisesRegex(ValueError, "kernel2..4"):
                        self.bind([gdn, ple], ple_fused=True)

    def test_duplicate_prefix_rejected(self):
        with self.assertRaisesRegex(ValueError, "prefixes must be unique"):
            self.bind([self.layer(self.qwen, "same"), self.layer(self.ascend, "same")])


if __name__ == "__main__":
    unittest.main()
