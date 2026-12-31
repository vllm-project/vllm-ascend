# SPDX-License-Identifier: Apache-2.0
"""CPU caller contracts; no torch import or Triton execution."""

import ast
import sys
import unittest
from copy import copy
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]


class Value:
    adds = []
    dtype = "bf16"

    def __init__(self, name):
        self.name = name

    def __getitem__(self, key):
        return self

    def unsqueeze(self, dim):
        return NS(batch=self)

    def __add__(self, other):
        self.adds.append((self.name, other.name))
        return Value(f"({self.name}+{other.name})")

    def to(self, dtype):
        return Value(f"{self.name}:{dtype}")


class TreePLEFusedDispatchTest(unittest.TestCase):
    def setUp(self):
        source = ROOT / "vllm_ascend/models/qwen4_exp/tree_ple_state.py"
        cls = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef))
        self.torch_calls = []
        self.kernel_calls = []
        Value.adds = []

        def reference(*args):
            self.torch_calls.append(args)
            return Value("conv")

        self.module = ModuleType("vllm_ascend.ops.ple_tree_triton")

        def kernel(*args, **kwargs):
            self.kernel_calls.append((args, kwargs))
            if args[3] == "unsupported":
                raise ValueError("unsupported shape")
            return Value("fused")

        self.module.tree_ple_fused = kernel
        namespace = dict(copy=copy, tree_ple_convolution=reference)
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), "exec"), namespace)
        self.transaction = namespace["Qwen4PLETreeTransaction"]

    def output(self, enabled, outer=True, weights="weights"):
        transaction = self.transaction(NS(), use_fused_convolution=enabled)
        with patch.dict(sys.modules, {"vllm_ascend.ops.ple_tree_triton": self.module}):
            return transaction._tree_output(
                NS(short_conv_dilation=3),
                "inputs",
                "parents",
                "prefix",
                weights,
                Value("residual"),
                Value("outer") if outer else None,
            )

    def test_default_reference_preserves_optional_two_add_semantics(self):
        for outer, expected, adds in ((False, "conv", 0), (True, "(outer+(residual+conv):bf16)", 2)):
            with self.subTest(outer=outer):
                Value.adds = []
                self.assertEqual(self.output(False, outer).name, expected)
                self.assertEqual(len(Value.adds), adds)
        self.assertEqual(len(self.torch_calls), 2)
        self.assertEqual(self.kernel_calls, [])

    def test_fused_result_is_not_added_again(self):
        for outer in (False, True):
            with self.subTest(outer=outer):
                self.assertEqual(self.output(True, outer).name, "fused")
                args, kwargs = self.kernel_calls[-1]
                self.assertEqual(args, ("inputs", "parents", "prefix", "weights", 3))
                if outer:
                    self.assertEqual(kwargs["residual"].batch.name, "residual")
                    self.assertEqual(kwargs["outer_residual"].batch.name, "outer")
                else:
                    self.assertIsNone(kwargs["residual"])
                    self.assertIsNone(kwargs["outer_residual"])
                self.assertEqual(Value.adds, [])
        self.assertEqual(self.torch_calls, [])

    def test_unsupported_fused_shape_propagates_without_torch_fallback(self):
        with self.assertRaisesRegex(ValueError, "unsupported shape"):
            self.output(True, weights="unsupported")
        self.assertEqual(self.torch_calls, [])
        self.assertEqual(Value.adds, [])

    def test_constructor_requires_explicit_boolean(self):
        self.assertFalse(self.transaction(NS()).use_fused_convolution)
        for value in (1, "true", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.transaction(NS(), use_fused_convolution=value)

    def test_typed_config_default_invalid_bool_and_unsupported_draft_gate(self):
        from typing import Literal

        from pydantic import ConfigDict, Field, TypeAdapter, ValidationError
        from pydantic.dataclasses import dataclass

        source = ROOT / "vllm_ascend/attention/tree_attention/common_tree.py"
        cls = next(
            n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "TreeSpecConfig"
        )
        namespace = dict(
            config=lambda **kwargs: lambda c: dataclass(c, config=ConfigDict(extra="forbid", **kwargs["config"])),
            ConfigDict=ConfigDict,
            Field=Field,
            Literal=Literal,
            VllmConfig=object,
            SamplingParams=object,
            copy=copy,
        )
        module = ast.Module(body=[ast.parse("from __future__ import annotations").body[0], cls], type_ignores=[])
        exec(compile(module, str(source), "exec"), namespace)
        adapter = TypeAdapter(namespace["TreeSpecConfig"])
        self.assertFalse(adapter.validate_python({}).ple_fused_convolution)
        for value in (1, "true", None):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                adapter.validate_python({"ple_fused_convolution": value})
        enabled = adapter.validate_python({"ple_fused_convolution": True})
        self.assertTrue(enabled.ple_fused_convolution)
        for spec in (None, NS(method="ngram", draft_model_config=None), NS(method="dflash", draft_model_config=None)):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, "DFlash2 or supported MTP"):
                enabled.validate_runtime(NS(speculative_config=spec))


if __name__ == "__main__":
    unittest.main()
