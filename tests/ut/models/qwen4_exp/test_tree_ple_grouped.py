# SPDX-License-Identifier: Apache-2.0
"""Real CPU Torch lifecycle helpers; fused device math is a recording stub.

Run under TORCH_DEVICE_BACKEND_AUTOLOAD=0; this does not execute Triton/NPU.
"""

import ast
import importlib.util
import sys
import unittest
from copy import copy, deepcopy
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

ROOT = Path(__file__).parents[4]
SOURCE = ROOT / "vllm_ascend/models/qwen4_exp/tree_ple_state.py"


def load_helper(name):
    path = SOURCE.with_name(name + ".py")
    spec = importlib.util.spec_from_file_location("grouped_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PLE = load_helper("tree_ple")
APC = load_helper("tree_apc")


def load_transaction(scalar=False):
    cls = next(x for x in ast.parse(SOURCE.read_text(encoding="utf-8")).body if isinstance(x, ast.ClassDef))
    if scalar:
        verify = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "verify")
        verify.body = [
            x
            for x in verify.body
            if not (
                isinstance(x, ast.If)
                and any(isinstance(n, ast.Attribute) and n.attr == "_verify_grouped" for n in ast.walk(x))
            )
        ]
    namespace = dict(
        torch=torch,
        copy=copy,
        ple_prefix_window=APC.ple_prefix_window,
        ple_linear_timeline=APC.ple_linear_timeline,
        accepted_ple_prefix=PLE.accepted_ple_prefix,
        tree_ple_convolution=PLE.tree_ple_convolution,
    )
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["Qwen4PLETreeTransaction"]


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.grouped, self.scalar = (load_transaction(), load_transaction(True))
        self.calls = []
        self.kernel = ModuleType("vllm_ascend.ops.ple_tree_triton")

        def fused(x, parents, prefix, weights, dilation, residual=None, outer_residual=None):
            self.calls.append(tuple(x.shape))
            value = PLE.tree_ple_convolution(x, parents, prefix, weights, dilation)
            return value if outer_residual is None else outer_residual + (residual + value).to(residual.dtype)

        self.kernel.tree_ple_fused = fused
        self.modules = patch.dict(sys.modules, {"vllm_ascend.ops.ple_tree_triton": self.kernel})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.layer = NS(conv_state_len=9, short_conv_dilation=3)

    def fixture(self, widths, counts=None, apc=True, outer=True, dummy=False, padding=5):
        counts = tuple(w - 1 for w in widths) if counts is None else tuple(counts)
        n, qmax, channels = (len(widths), max(widths, default=1), 8)
        offsets = [0]
        for width in widths:
            offsets.append(offsets[-1] + width)
        parents = torch.full((n, qmax), -1, dtype=torch.long)
        path = torch.zeros((n, qmax), dtype=torch.long)
        sampled = []
        for row, width in enumerate(widths):
            if width > 1:
                parents[row, 1] = 0
            for node in range(2, width):
                parents[row, node] = node - 2 if node % 2 == 0 else node - 1
            leaf = 1 if width > 2 and row % 2 else width - 1
            selected = []
            while leaf >= 0:
                selected.append(leaf)
                leaf = int(parents[row, leaf])
            selected.reverse()
            path[row, : len(selected)] = torch.tensor(selected)
            sampled.append(1 + row % len(selected))
        spec_rows = [r for r, count in enumerate(counts) if count >= 0]
        slots = torch.randperm(n + 4)[: len(spec_rows)] + 1
        accepted = torch.tensor([1 + row % qmax for row in spec_rows], dtype=torch.int32)
        ordinary_tokens = [
            t for row, count in enumerate(counts) if count < 0 for t in range(offsets[row], offsets[row + 1])
        ]
        metadata = NS(
            spec_state_indices_tensor=slots.int(),
            num_accepted_tokens=accepted,
            non_spec_query_start_loc=torch.tensor([0, len(ordinary_tokens)], dtype=torch.int32),
            non_spec_token_indx=torch.tensor(ordinary_tokens, dtype=torch.int32),
            spec_sequence_masks=torch.ones(len(spec_rows), dtype=torch.bool),
            num_spec_decodes=len(spec_rows),
            num_actual_tokens=offsets[-1],
            checkpoint="original-checkpoint",
        )
        batch = NS(
            query_start_loc_np=offsets,
            spec_tree_parents=parents,
            is_dummy=dummy,
            idx_mapping=torch.arange(n - 1, -1, -1) * 3 + 11,
            num_reqs=n,
        )
        tree = NS(batch=batch, counts_host=counts, prefix_caching=apc)
        tokens = offsets[-1] + padding
        return NS(
            tree=tree,
            metadata=metadata,
            inputs=torch.randn(tokens, channels).bfloat16(),
            residual=torch.randn(tokens, channels).bfloat16(),
            outer=torch.randn(tokens, channels).bfloat16() if outer else None,
            cache=torch.randn(n + 6, 9 + qmax - 1, channels).bfloat16(),
            weights=torch.randn(channels, 4).bfloat16(),
            path=path,
            sampled=torch.tensor(sampled, dtype=torch.int32),
            actual_tokens=offsets[-1],
        )

    def verify(self, transaction, fixture):
        dispatch_calls = []

        def dispatch(**kwargs):
            dispatch_calls.append((kwargs["metadata"].num_actual_tokens, kwargs["metadata"].checkpoint))
            kwargs["residual"].add_(0.125)

        transaction.verify(
            self.layer,
            dispatch,
            inputs=fixture.inputs,
            residual=fixture.residual,
            outer_residual=fixture.outer,
            metadata=fixture.metadata,
            conv_state=fixture.cache,
            conv_weights=fixture.weights,
        )
        return dispatch_calls

    def pair(self, fixture, enabled=True):
        a, b = (deepcopy(fixture), deepcopy(fixture))
        fast, slow = (
            self.grouped(a.tree, use_fused_convolution=enabled),
            self.scalar(b.tree, use_fused_convolution=enabled),
        )
        before = a.cache.clone()
        self.calls.clear()
        dispatch_a = self.verify(fast, a)
        fast_calls = self.calls[:]
        self.calls.clear()
        dispatch_b = self.verify(slow, b)
        slow_calls = self.calls[:]
        self.assertTrue(torch.equal(a.residual, b.residual))
        self.assertTrue(torch.equal(a.cache, before))
        self.assertEqual(dispatch_a, dispatch_b)
        self.assertTrue(torch.equal(a.metadata.num_accepted_tokens, fixture.metadata.num_accepted_tokens))
        self.assertTrue(torch.equal(a.metadata.spec_state_indices_tensor, fixture.metadata.spec_state_indices_tensor))
        self.assertEqual(a.metadata.checkpoint, fixture.metadata.checkpoint)
        self.assertTrue(torch.equal(a.residual[a.actual_tokens :], fixture.residual[a.actual_tokens :]))
        return (a, b, fast, slow, fast_calls, slow_calls)

    def commit_pair(self, a, b, fast, slow):
        fast.commit(a.path, a.sampled)
        slow.commit(b.path, b.sampled)
        self.assertTrue(torch.equal(a.cache, b.cache))
        self.assertEqual(fast.pending, [])
        self.assertEqual(fast.pending_groups, [])

    def test_uniform64_one_batched_kernel_and_distinct_accept_counts(self):
        fixture = self.fixture([2] * 64)
        a, b, fast, slow, fc, sc = self.pair(fixture)
        self.assertEqual(fc, [(64, 2, 8)])
        self.assertEqual(len(sc), 64)
        self.assertEqual(len(fast.pending_groups), 1)
        a.inputs.fill_(99)
        b.inputs.fill_(99)
        self.commit_pair(a, b, fast, slow)
        self.assertTrue(torch.equal(a.cache[0], fixture.cache[0]))

    def test_noncontiguous_rows_slots_different_widths_apc_multistep(self):
        fixture = self.fixture([2, 4, 2, 3, 4])
        a, b, fast, slow, fc, sc = self.pair(fixture)
        self.assertEqual(fc, [(2, 2, 8), (2, 4, 8), (1, 3, 8)])
        self.assertEqual(len(sc), 5)
        self.assertFalse(torch.equal(a.path[1], a.path[4]))
        self.assertFalse(torch.equal(a.tree.batch.idx_mapping, a.metadata.spec_state_indices_tensor.long()))
        self.commit_pair(a, b, fast, slow)
        for state in (a, b):
            state.metadata.num_accepted_tokens = state.sampled.clone()
            state.inputs.copy_(fixture.inputs + 0.25)
            state.residual.copy_(fixture.residual)
        self.verify(fast, a)
        self.verify(slow, b)
        self.assertTrue(torch.equal(a.residual, b.residual))
        self.commit_pair(a, b, fast, slow)

    def test_no_apc_and_no_outer_path_commit(self):
        a, b, fast, slow, _fc, _sc = self.pair(self.fixture([4, 2, 4], apc=False, outer=False))
        self.commit_pair(a, b, fast, slow)

    def test_mixed_ordinary_and_root_only_use_original_whole_batch(self):
        for widths, counts in (([3, 2, 1, 3], [-1, 1, 0, 2]), ([3, 4], [-1, -1]), ([1, 1], [0, 0])):
            with self.subTest(counts=counts):
                a, b, fast, slow, fc, sc = self.pair(self.fixture(widths, counts=counts))
                self.assertEqual(fast.pending_groups, [])
                self.assertEqual(fc, sc)
                self.commit_pair(a, b, fast, slow)

    def test_dummy_and_disabled_retain_scalar_path(self):
        for dummy, enabled in ((True, True), (False, False)):
            with self.subTest(dummy=dummy, enabled=enabled):
                a, b, fast, slow, fc, sc = self.pair(self.fixture([2, 2, 2], dummy=dummy), enabled=enabled)
                self.assertEqual(fc, sc)
                self.assertEqual(fast.pending_groups, [])
                self.commit_pair(a, b, fast, slow)

    def test_empty_next_batch_drops_pending_groups_without_stale_commit(self):
        fixture = self.fixture([2, 2])
        a, _b, fast, _slow, _fc, _sc = self.pair(fixture)
        before = a.cache.clone()
        a.tree.counts_host = ()
        a.tree.batch.query_start_loc_np = [0]
        self.verify(fast, a)
        fast.commit(torch.empty((0, 2), dtype=torch.long), torch.empty(0, dtype=torch.int32))
        self.assertTrue(torch.equal(a.cache, before))
        self.assertEqual(fast.pending_groups, [])


if __name__ == "__main__":
    unittest.main()
