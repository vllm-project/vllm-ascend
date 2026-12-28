# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only dispatch boundary checks without importing the NPU runtime."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/ops/triton/qwen4_exp/hc_small_rows.py"


def load_policy():
    tree = ast.parse(SOURCE.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "eligible_small_hc")
    namespace = {"torch": SimpleNamespace(bfloat16="bf16")}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["eligible_small_hc"]


class TestSmallHCPolicy(unittest.TestCase):
    def test_rows_and_strides(self):
        eligible = load_policy()
        for rows in range(8):
            for stride in ((8192, 1), (8208, 1), (8192, 2), (4096, 1)):
                with self.subTest(rows=rows, stride=stride):
                    expected = 1 <= rows <= 4 and stride[1] == 1 and stride[0] >= 8192
                    self.assertEqual(eligible((rows, 8192), "bf16", stride, 4), expected)

    def test_other_layouts_fall_back(self):
        eligible = load_policy()
        self.assertFalse(eligible((1, 8192), "fp16", (8192, 1), 4))
        self.assertFalse(eligible((1, 4096), "bf16", (4096, 1), 4))
        self.assertFalse(eligible((1, 8192), "bf16", (8192, 1), 8))
        self.assertFalse(eligible((8192,), "bf16", (1,), 4))


if __name__ == "__main__":
    unittest.main()
