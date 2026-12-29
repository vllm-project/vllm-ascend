# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import ast
import itertools
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace


class TestMTPTreeContract(unittest.TestCase):
    def test_sample_then_walk_preserves_target_joint_distribution(self):
        # Exact enumeration includes off-spine selection and a fresh step after
        # a miss. Siblings reuse the same depth draw; different depths do not.
        probabilities = {(): 3, (0,): 6, (1,): 2, (0, 0): 4, (0, 1): 7, (1, 0): 8, (1, 1): 1}
        children = {(): {0}, (0,): {0, 1}}
        observed = Counter()
        for draws in itertools.product(range(10), repeat=3):
            node_samples = {node: int(draws[len(node)] >= probabilities[node]) for node in ((), (0,), (0, 0), (0, 1))}
            prefix = ()
            while len(prefix) < 3:
                token = node_samples[prefix]
                parent = prefix
                prefix += (token,)
                if token not in children.get(parent, set()):
                    break
            # Resume ordinary target generation after a missed edge or leaf.
            while len(prefix) < 3:
                prefix += (int(draws[len(prefix)] >= probabilities[prefix]),)
            observed[prefix] += Fraction(1, 1000)
        for tokens in itertools.product(range(2), repeat=3):
            probability = Fraction(1)
            for depth, token in enumerate(tokens):
                zero = Fraction(probabilities[tokens[:depth]], 10)
                probability *= zero if token == 0 else 1 - zero
            self.assertEqual(observed[tokens], probability)

    def test_degenerate_chain_skips_candidate_selection_and_packing(self):
        source = Path(__file__).resolve().parents[6] / "vllm_ascend/worker/v2/spec_decode/tree/mtp_speculator.py"
        tree = ast.parse(source.read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
        module = ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls],
            type_ignores=[],
        )
        sentinel = object()

        class Base:
            def sample_draft(self, *args, **kwargs):
                return sentinel

            def propose(self, *args, **kwargs):
                return sentinel

        namespace = {"AscendMTPSpeculator": Base}
        exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
        proposer = object.__new__(namespace["AscendMTPTreeSpeculator"])
        proposer.tree_budget = proposer.num_speculative_steps = 3
        # No compute_draft_logits, candidate buffers or pack helper is supplied:
        # touching any of them makes this test fail.
        self.assertIs(proposer.sample_draft(None, None, None, None, None, None, None), sentinel)
        self.assertIs(
            proposer.propose(SimpleNamespace(), {}, {}, None, None, None, None, None, None, None, None, dummy_run=True),
            sentinel,
        )


if __name__ == "__main__":
    unittest.main()
