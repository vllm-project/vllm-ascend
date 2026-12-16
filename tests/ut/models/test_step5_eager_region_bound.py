# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the production eager INT8 history bound and its handoff.

Execute source AST with metadata stubs; no model or device module is loaded.
"""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/models/step5/sparse_attention.py"


class CPUValues:
    def __init__(self, values, device="cpu"):
        self.values = list(values)
        self.device = SimpleNamespace(type=device)

    def numel(self):
        return len(self.values)

    def __getitem__(self, key):
        if self.device.type != "cpu":
            raise AssertionError("Device values must not be touched")
        return CPUValues(self.values[key])

    def max(self):
        return max(self.values)

    def cpu(self):
        raise AssertionError("No new device-to-host copy is permitted")


class TestStep5EagerRegionBound(unittest.TestCase):
    def setUp(self):
        self.tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        node = next(
            node
            for node in self.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_eager_decode_region_bound"
        )
        scope: dict[str, Any] = {"CommonAttentionMetadata": object}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), scope)
        self.bound = scope[node.name]

    @staticmethod
    def _metadata(values=None, maximum=1048576, device="cpu"):
        return SimpleNamespace(
            seq_lens_cpu_upper_bound=None if values is None else CPUValues(values, device),
            max_seq_len=maximum,
        )

    def test_ignores_padding_and_prefill_rows(self):
        self.assertEqual(self.bound(self._metadata([4097, 4105, 1048576]), 2, 8), 513)

    def test_region_edges_and_empty(self):
        for length, expected in [(0, 0), (1, 0), (8, 0), (9, 1), (4096, 511), (4097, 512), (4105, 513)]:
            with self.subTest(length=length):
                self.assertEqual(self.bound(self._metadata([length]), 1, 8), expected)
        self.assertEqual(self.bound(self._metadata([], maximum=1048576), 0, 8), 0)

    def test_host_fallback_never_reads_device(self):
        self.assertEqual(self.bound(self._metadata(None, maximum=8193), 2, 8), 1024)
        self.assertEqual(self.bound(self._metadata([7], maximum=8193), 2, 8), 1024)
        self.assertEqual(self.bound(self._metadata([7, 8], maximum=8193, device="npu"), 2, 8), 1024)

    def test_async_upper_bound_preserves_all_causal_candidates(self):
        for actual in (1, 8, 9, 4096, 4104, 4105, 8192, 65536):
            for query_len in (1, 2, 5):
                if query_len > actual:
                    continue
                for lag in (0, 1, 4):
                    width = self.bound(self._metadata([actual + lag]), 1, 8)
                    for position in range(actual - query_len, actual):
                        causal_regions = max(0, position // 8)
                        self.assertGreaterEqual(width, causal_regions)
                        self.assertEqual(min(causal_regions, width), causal_regions)

    def test_only_eager_int8_enables_dynamic_python_loop(self):
        builder = next(
            node
            for node in self.tree.body
            if isinstance(node, ast.ClassDef) and node.name == "AscendStep5DSAMetadataBuilder"
        )
        init = next(node for node in builder.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        value = next(
            node.value
            for node in ast.walk(init)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Attribute) and target.attr == "_use_eager_indexer_bound"
                for target in node.targets
            )
        )
        expression = compile(ast.Expression(value), str(SOURCE), "eval")
        for eager in (True, False):
            for dtype in ("int8", "fp8"):
                actual = eval(
                    expression,
                    {
                        "vllm_config": SimpleNamespace(model_config=SimpleNamespace(enforce_eager=eager)),
                        "get_current_hardware_profile": lambda dtype=dtype: SimpleNamespace(step5_indexer_dtype=dtype),
                    },
                )
                self.assertEqual(actual, eager and dtype == "int8")

    def test_decode_and_verify_pass_bound_or_original_fixed_width(self):
        implementation = next(
            node for node in self.tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendStep5DSAImpl"
        )
        for name, parameter in (("_forward_decode", "d"), ("_forward_verify", "decode_md")):
            method = next(
                node for node in implementation.body if isinstance(node, ast.FunctionDef) and node.name == name
            )
            call = next(
                node
                for node in ast.walk(method)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "indexer_score_topk"
            )
            value = next(keyword.value for keyword in call.keywords if keyword.arg == "max_region_len")
            expression = compile(ast.Expression(value), str(SOURCE), "eval")
            for metadata_bound in (None, 0, 513):
                actual = eval(
                    expression,
                    {
                        parameter: SimpleNamespace(indexer_max_region_len=metadata_bound),
                        "self": SimpleNamespace(_max_regions=131072),
                    },
                )
                self.assertEqual(actual, 131072 if metadata_bound is None else metadata_bound)
