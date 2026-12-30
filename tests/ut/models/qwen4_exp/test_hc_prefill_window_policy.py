# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only phase/shape rejection and padding boundary checks."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/ops/triton/qwen4_exp/hc_prefill_window.py"


def load_policies():
    names = {"pure_prefill_metadata", "eligible_prefill_window"}
    nodes = [n for n in ast.parse(SOURCE.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = {"torch": SimpleNamespace(bfloat16="bf16")}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace


class TestHCPrefillWindowPolicy(unittest.TestCase):
    def test_pure_prefill_required(self):
        check = load_policies()["pure_prefill_metadata"]
        pure = SimpleNamespace(num_prefills=1, num_decode_tokens=0)
        self.assertTrue(check({"gdn": pure, "qsa": pure}))
        for other in [
            None,
            {},
            object(),
            SimpleNamespace(num_prefills=0, num_decode_tokens=1),
            SimpleNamespace(num_prefills=1, num_decode_tokens=1),
            SimpleNamespace(num_prefills=True, num_decode_tokens=0),
        ]:
            with self.subTest(other=other):
                self.assertFalse(check(other))
        self.assertFalse(check({"gdn": pure, "unknown": object()}))

    def test_rows_and_capture(self):
        check = load_policies()["eligible_prefill_window"]
        pure = SimpleNamespace(num_prefills=1, num_decode_tokens=0)
        for rows in [0, 1, 2048, 2049, 2304, 4095, 4096, 4097, 8192]:
            for capture in [False, True]:
                with self.subTest(rows=rows, capture=capture):
                    self.assertEqual(
                        check((rows, 8192), "bf16", True, pure, capture), 2048 < rows <= 4096 and not capture
                    )
        self.assertFalse(check((2304, 8192), "fp16", True, pure, False))
        self.assertFalse(check((2304, 8192), "bf16", False, pure, False))
        self.assertFalse(check((2304, 4096), "bf16", True, pure, False))

    def test_padded_window_bounds(self):
        for rows in range(2049, 4097):
            padded = ((rows + 255) // 256) * 256
            self.assertTrue(rows <= padded <= 4096)
            self.assertEqual(padded % 256, 0)


if __name__ == "__main__":
    unittest.main()
