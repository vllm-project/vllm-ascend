# SPDX-License-Identifier: Apache-2.0
"""Execute production integer rounding formula under a CPU scalar TL mock."""

import ast
import math
import struct
import unittest
from pathlib import Path
from types import SimpleNamespace


def fp32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def bits_fp32(value):
    return struct.unpack("<f", struct.pack("<I", value & 0xFFFFFFFF))[0]


class Scalar:
    def __init__(self, value, kind="uint32"):
        self.value, self.kind = value, kind

    @staticmethod
    def raw(other):
        return other.value if isinstance(other, Scalar) else other

    def to(self, kind, bitcast=False):
        if bitcast:
            return Scalar(fp32_bits(self.value), kind) if kind == "uint32" else Scalar(bits_fp32(self.value), kind)
        return Scalar(int(self.value) & 0xFFFFFFFF, kind)

    def __and__(self, other):
        return Scalar(self.value & self.raw(other))

    def __or__(self, other):
        return Scalar(self.value | self.raw(other))

    def __rshift__(self, other):
        return Scalar(self.value >> self.raw(other))

    def __add__(self, other):
        return Scalar((self.value + self.raw(other)) & 0xFFFFFFFF)

    def __radd__(self, other):
        return self + other

    def __eq__(self, other):
        return self.value == self.raw(other)

    def __ne__(self, other):
        return self.value != self.raw(other)


class Tests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).parents[3]
        source = self.root / "vllm_ascend/ops/triton/bf16_rounding.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        function = next(x for x in tree.body if isinstance(x, ast.FunctionDef))
        function.decorator_list = []
        tl = SimpleNamespace(
            uint32="uint32", float32="float32", where=lambda condition, yes, no: yes if condition else no
        )
        namespace = {"tl": tl}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
        self.round = lambda value: namespace["round_bf16_rne_fp32"](Scalar(value, "float32")).value

    def test_source_normative_even_odd_ties_and_negative_mirrors(self):
        values = (1.0, 1.0 + 1 / 128, -1.0, -1.0 - 1 / 128)
        increments = (1 / 256, 1 / 256, -1 / 256, -1 / 256)
        expected = (0.0, 1 / 128, 0.0, -1 / 128)
        self.assertEqual(tuple(-a + self.round(a + b) for a, b in zip(values, increments)), expected)

    def test_round_preserves_inf_nan_and_signed_zero(self):
        for value in (0.0, -0.0, float("inf"), float("-inf")):
            actual = self.round(value)
            self.assertEqual(actual, value)
            self.assertEqual(math.copysign(1, actual), math.copysign(1, value))
        self.assertTrue(math.isnan(self.round(float("nan"))))
        for value in (bits_fp32(0x7F800001), bits_fp32(0xFF800001)):
            self.assertTrue(math.isnan(self.round(value)))

    def test_only_bf16_first_add_changes_in_native_and_candidate(self):
        for file, target, expected in (
            ("triton_ple.py", "ple_output", "(residual + conv_output).to(residual_ptr.dtype.element_ty)"),
            ("ple_tree_triton.py", "output", "(residual + activated).to(out_ptr.dtype.element_ty)"),
        ):
            source = self.root / "vllm_ascend/ops" / file
            tree = ast.parse(source.read_text(encoding="utf-8"))
            condition = next(
                n for n in ast.walk(tree) if isinstance(n, ast.If) and "tl.bfloat16" in ast.unparse(n.test)
            )
            self.assertEqual(ast.unparse(condition.orelse[0].value), expected)
            assignment = condition.body[-1]
            self.assertEqual(assignment.targets[0].id, target)
            self.assertEqual(assignment.value.func.id, "round_bf16_rne_fp32")
        # No additional compiler flag changes the convolution accumulator/FMA.
        for file in ("triton_ple.py", "ple_tree_triton.py"):
            self.assertNotIn("enable_fp_fusion", (self.root / "vllm_ascend/ops" / file).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
