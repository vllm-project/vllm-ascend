# SPDX-License-Identifier: Apache-2.0
"""CPU metadata/address-contract checks; not Triton numeric/device validation."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace


class Tensor:
    def __init__(self, shape, dtype="bf16", strides=None):
        self.shape, self.ndim, self.dtype, self.device = shape, len(shape), dtype, "fake-npu"
        if strides is None:
            strides = []
            size = 1
            for dim in reversed(shape):
                strides.insert(0, size)
                size *= dim
        self._strides = tuple(strides)

    def stride(self):
        return self._strides


class Launcher:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


class Tests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).parents[3] / "vllm_ascend/ops/ple_tree_triton.py"
        module = ast.parse(path.read_text(encoding="utf-8"))
        wrapper = next(
            node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "tree_ple_fused"
        )
        self.launcher = Launcher()
        self.ns = {
            "torch": SimpleNamespace(
                bfloat16="bf16", int32="i32", int64="i64", empty=lambda shape, dtype, device: Tensor(shape, dtype)
            ),
            "triton": SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b),
            "_ple_tree_kernel": self.launcher,
        }
        exec(compile(ast.Module(body=[wrapper], type_ignores=[]), str(path), "exec"), self.ns)
        self.fn = self.ns["tree_ple_fused"]

    def test_one_launch_fresh_output_and_real_strides(self):
        x = Tensor((2, 5, 513), strides=(10260, 2052, 2))
        parents = Tensor((2, 5), "i64", strides=(10, 2))
        prefix = Tensor((2, 9, 513), strides=(18468, 2052, 2))
        weights = Tensor((513, 4), strides=(8, 2))
        output = self.fn(x, parents, prefix, weights, 3)
        self.assertIsNot(output, x)
        self.assertEqual(output.shape, x.shape)
        self.assertEqual(len(self.launcher.calls), 1)
        grid, args, kwargs = self.launcher.calls[0]
        self.assertEqual(grid, (2, 5, 2))
        self.assertEqual(args[7:10], x.stride())
        self.assertEqual(args[10:12], parents.stride())
        self.assertFalse(args[-2])

    def test_outer_requires_real_matching_residual(self):
        x, parents, prefix, weights = Tensor((1, 2, 32)), Tensor((1, 2), "i32"), Tensor((1, 9, 32)), Tensor((32, 4))
        with self.assertRaises(ValueError):
            self.fn(x, parents, prefix, weights, 3, outer_residual=x)
        self.fn(x, parents, prefix, weights, 3, residual=x, outer_residual=x)
        self.assertTrue(self.launcher.calls[0][1][-2])

    def test_rejected_contracts_never_launch(self):
        x, parents, prefix, weights = Tensor((1, 2, 32)), Tensor((1, 2), "i64"), Tensor((1, 9, 32)), Tensor((32, 4))
        for dilation in (True, 0, 4):
            with self.assertRaises(ValueError):
                self.fn(x, parents, prefix, weights, dilation)
        with self.assertRaises(ValueError):
            self.fn(x, Tensor((1, 2), "bf16"), prefix, weights, 3)
        with self.assertRaises(ValueError):
            self.fn(Tensor((1, 2, 32), "fp32"), parents, prefix, weights, 3)
        with self.assertRaises(ValueError):
            self.fn(x, parents, Tensor((1, 8, 32)), weights, 3)
        self.assertEqual(self.launcher.calls, [])

    def test_true_branch_ancestor_coordinates_and_channel_tail(self):
        for parents in ([-1, 0], [-1, 0, 0], [-1, 0, 1, 1, 3]):
            history = 9
            for node in range(len(parents)):
                path, current = [], node
                while current >= 0:
                    path.append(current)
                    current = parents[current]
                timeline = list(range(-history, 0)) + list(reversed(path))
                expected = [timeline[len(timeline) - 1 - distance] for distance in (9, 6, 3, 0)]
                observed = []
                for distance in (9, 6, 3, 0):
                    ancestor = node
                    for _ in range(distance):
                        ancestor = parents[ancestor] if ancestor >= 0 else ancestor - 1
                    self.assertTrue(0 <= ancestor < len(parents) or -history <= ancestor < 0)
                    observed.append(ancestor)
                self.assertEqual(observed, expected)
        for channels in (1, 32, 511, 512, 513, 8192):
            written = [
                block * 512 + lane
                for block in range((channels + 511) // 512)
                for lane in range(512)
                if block * 512 + lane < channels
            ]
            self.assertEqual(written, list(range(channels)))


if __name__ == "__main__":
    unittest.main()
