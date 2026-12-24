# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import runpy
import unittest
from pathlib import Path

guard = runpy.run_path(str(Path(__file__).resolve().parents[3] / "tools/audit_tree_attention_parity.py"))


class TestParity(unittest.TestCase):
    def test_worktree(self):
        self.assertEqual(list(guard["audit"]()), [])

    def test_negative_fixtures(self):
        self.assertEqual(len(set(guard["RETIRED"])), 33)
        for source in (
            "ops.mixed_quant_sparse_flash_mla = f",
            "setattr(cann_ops_transformer.ops, 'quant_lightning_indexer', f)",
            "patch('ops.quant_sparse_lightning_indexer_dsl')",
            "monkeypatch.setattr(ops, 'mixed_quant_' + 'sparse_flash_mla', f)",
            "import tree_race",
            "import_module('mqsmla_' + 'wrap')",
            *(f"getenv({name!r})" for name in guard["RETIRED"]),
        ):
            with self.subTest(source=source):
                self.assertTrue(list(guard["violations"](source, "fork.py")))
        self.assertFalse(list(guard["violations"]("ops.quant_lightning_indexer(q)", "caller.py")))
