# SPDX-License-Identifier: Apache-2.0
"""CPU scoring/heap contract, not an execution test of the Triton tree kernel."""

import ast
import heapq
import math
import struct
import unittest
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parents[4]


def add_score(prefix, edge):
    try:
        value = struct.unpack("f", struct.pack("f", prefix + edge))[0]
    except OverflowError:
        value = -math.inf
    return max(value, -3.4028234663852886e38) if not math.isnan(value) else -3.4028234663852886e38


def heap_tree(ids, scores, slots, budget):
    """Independent exhaustive frontier; no production lane/cursor logic."""
    result = []
    for request in range(len(ids)):
        frontier, tokens, parents = [], [], [-1]

        def expand(parent, depth, slot, prefix, request=request, frontier=frontier):
            for rank, edge in enumerate(scores[request][depth][slot]):
                child = slots[request][depth][slot][rank]
                heapq.heappush(frontier, (-add_score(prefix, edge), parent, rank, depth, child))

        expand(0, 0, 0, 0)
        for node in range(1, budget + 1):
            negative, parent, _, depth, slot = heapq.heappop(frontier)
            tokens.append(ids[request][depth][slot])
            parents.append(parent)
            if depth + 1 < len(ids[request]):
                expand(node, depth + 1, slot, -negative)
        result.append((tokens, parents))
    return result


class OperationTrace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.operations = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.operations.append(str(func))
        return func(*args, **(kwargs or {}))


class TreeScoreTemperatureCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = ROOT / "vllm_ascend/ops/triton/spec_decode/tree/mega_tree.py"
        node = next(
            n
            for n in ast.parse(source.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == "build_dflash2_tree"
        )
        cls.namespace = {"torch": torch, "math": math}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), cls.namespace)
        cls.build = staticmethod(cls.namespace["build_dflash2_tree"])

    def execute(self, unary, correction, temperature, budget=7):
        n, depth, candidates = unary.shape
        ids = torch.arange(n * depth * candidates, dtype=torch.int64).reshape(n, depth, candidates) + 1
        backing = torch.full((n, budget + 3), -31337, dtype=torch.int64)
        tokens = backing[:, :budget]
        parents = torch.empty(n, budget + 1, dtype=torch.int32)
        captured = {}

        def capture(ids, values, slots, tokens, parents):
            captured.update(values=values.clone(), slots=slots.clone())
            results = heap_tree(ids.tolist(), values.tolist(), slots.tolist(), budget)
            for request, (row, ancestor) in enumerate(results):
                tokens[request].copy_(torch.tensor(row))
                parents[request].copy_(torch.tensor(ancestor))

        self.namespace["_compute_dflash2_transition_bias"] = lambda *args: correction
        self.namespace["build_tree_from_sorted_child_scores"] = capture
        with OperationTrace() as trace:
            self.build(ids, unary, None, None, None, None, tokens, parents, score_temperature=temperature)
        self.assertTrue(bool((backing[:, budget:] == -31337).all()))
        for row in parents.tolist():
            depths = [0]
            self.assertEqual(row[0], -1)
            for node, parent in enumerate(row[1:], 1):
                self.assertTrue(0 <= parent < node)
                depths.append(depths[parent] + 1)
            self.assertLessEqual(max(depths), depth)
        return ids, tokens, parents, captured, trace.operations

    def logits(self, n=1):
        # Fixed analytic distribution, not selected by trial-and-error seeds.
        # First two candidates dominate; the long low-probability tail makes
        # increasing T redistribute a fixed B7 budget away from a deep chain.
        unary = torch.full((n, 7, 64), -12.0)
        unary[..., 0], unary[..., 1] = 0, -2
        unary[..., 2:] -= torch.arange(62) / 100
        correction = torch.zeros(n, 7, 64, 64)
        return unary, correction

    def test_default_one_uses_original_operations_and_identical_heap_tree(self):
        for batch in (1, 2, 64):
            unary, correction = self.logits(batch)
            ids, tokens, parents, captured, operations = self.execute(unary, correction, 1.0)
            baseline, slots = torch.topk(
                torch.log_softmax(correction.float() + unary.float().unsqueeze(2), -1), 7, dim=-1, sorted=True
            )
            torch.testing.assert_close(captured["values"], baseline, rtol=0, atol=0)
            self.assertTrue(torch.equal(captured["slots"], slots))
            expected = heap_tree(ids.tolist(), baseline.tolist(), slots.tolist(), 7)
            self.assertEqual(tokens.tolist(), [row[0] for row in expected])
            self.assertEqual(parents.tolist(), [row[1] for row in expected])
            self.assertFalse(any("div." in op or "amax." in op for op in operations))

    def test_conditionally_renormalized_temperature_changes_depth_width(self):
        unary, correction = self.logits(2)
        baseline = self.execute(unary, correction, 1.0)
        changed = self.execute(unary, correction, 2.0)
        self.assertNotEqual(baseline[2].tolist(), changed[2].tolist())
        ineffective = heap_tree(
            baseline[0].tolist(), (baseline[3]["values"] / 2).tolist(), baseline[3]["slots"].tolist(), 7
        )
        self.assertEqual(baseline[2].tolist(), [row[1] for row in ineffective])
        # Independent binary64 per-row logsumexp and exhaustive heap.
        row = unary[0, 0].tolist()
        scaled = [value / 2 for value in row]
        normalizer = math.log(sum(math.exp(value) for value in scaled))
        normalized = [value - normalizer for value in scaled]
        expected_scores = [[[[normalized[c] for c in range(7)] for _ in range(64)] for _ in range(7)] for _ in range(2)]
        expected_slots = [[[[c for c in range(7)] for _ in range(64)] for _ in range(7)] for _ in range(2)]
        expected = heap_tree(changed[0].tolist(), expected_scores, expected_slots, 7)
        self.assertEqual(changed[1].tolist(), [row[0] for row in expected])
        self.assertEqual(changed[2].tolist(), [row[1] for row in expected])

    def test_finite_overflow_and_masked_padding(self):
        unary, correction = self.logits()
        unary[..., 0], unary[..., 1], unary[..., 2] = 3e38, 2e38, -3e38
        unary[..., 3:] = -math.inf
        for temperature in (0.5, 1.0, 2.0):
            _, _, _, captured, _ = self.execute(unary, correction, temperature)
            values = captured["values"]
            self.assertFalse(bool(values.isnan().any()))
            self.assertTrue(bool(torch.isneginf(values[..., 3:]).all()))
        for temperature in (0, -1, math.inf, math.nan):
            with self.assertRaisesRegex(ValueError, "positive"):
                self.execute(unary, correction, temperature)


if __name__ == "__main__":
    unittest.main()
