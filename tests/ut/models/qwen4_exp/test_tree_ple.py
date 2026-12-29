# SPDX-License-Identifier: Apache-2.0
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

_SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/tree_ple.py"
_spec = importlib.util.spec_from_file_location("tree_ple", _SOURCE)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
_package = types.ModuleType("ple_tree_test")
_package.__path__ = [str(_SOURCE.parent)]
sys.modules["ple_tree_test"] = _package
sys.modules["ple_tree_test.tree_ple"] = _module
_state_spec = importlib.util.spec_from_file_location(
    "ple_tree_test.tree_ple_state", _SOURCE.with_name("tree_ple_state.py")
)
_state = importlib.util.module_from_spec(_state_spec)
_state_spec.loader.exec_module(_state)


class TreePLETest(unittest.TestCase):
    def test_branches_match_independent_causal_convolutions(self):
        torch.manual_seed(12)
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn(2, 5, 3).to(dtype)
            prefix = torch.randn(2, 6, 3).to(dtype)
            weights = torch.randn(3, 4).to(dtype)
            parents = torch.tensor([[-1, 0, 1, 1, 1]]).expand(2, -1)
            actual = _module.tree_ple_convolution(x, parents, prefix, weights, 2)
            for request in range(2):
                for node in range(5):
                    branch = []
                    cursor = node
                    while cursor >= 0:
                        branch.append(cursor)
                        cursor = int(parents[request, cursor])
                    branch.reverse()
                    causal = torch.cat((prefix[request], x[request, branch]), dim=0)
                    # Explicit scalar taps are independent of the tree gather.
                    acc = sum(causal[-7 + 2 * tap].float() * weights[:, tap].float() for tap in range(4))
                    expected = F.silu(acc.to(dtype))
                    torch.testing.assert_close(actual[request, node], expected)

    def test_commit_each_sibling_and_early_rejection(self):
        x = torch.arange(10).reshape(1, 5, 2).float()
        prefix = torch.arange(-12, 0).reshape(1, 6, 2).float()
        for leaf in (2, 3, 4):
            path = torch.tensor([[0, 1, leaf, 0, 0]])
            for count in (1, 2, 3):
                actual = _module.accepted_ple_prefix(x, prefix, path, torch.tensor([count]))
                expected = torch.cat((prefix, x[:, path[0, :count]]), dim=1)[:, -6:]
                torch.testing.assert_close(actual, expected)

    def test_mixed_transaction_restores_prefix_and_commits_selected_leaf(self):
        torch.manual_seed(8)
        x = torch.randn(7, 2)
        residual = torch.randn_like(x)
        original = residual.clone()
        outer = torch.randn_like(x)
        cache = torch.randn(2, 10, 2)
        before = cache.clone()
        parents = torch.tensor([[-1, 0, 1, 1, 1], [-1, 0, 1, 1, 1]])
        batch = SimpleNamespace(query_start_loc_np=[0, 2, 7], spec_tree_parents=parents)
        tree = SimpleNamespace(batch=batch, counts_host=(-1, 4))
        transaction = _state.Qwen4PLETreeTransaction(tree)
        metadata = SimpleNamespace(spec_state_indices_tensor=torch.tensor([1]))
        weights = torch.randn(2, 4)

        def ordinary_dispatch(**kwargs):
            kwargs["residual"].fill_(123)
            kwargs["conv_state"].fill_(321)

        transaction.verify_reference(
            SimpleNamespace(conv_state_len=6, short_conv_dilation=2),
            ordinary_dispatch,
            inputs=x,
            residual=residual,
            outer_residual=outer,
            metadata=metadata,
            conv_state=cache,
            conv_weights=weights,
        )
        expected = outer[2:] + (
            original[2:] + _module.tree_ple_convolution(x[2:].unsqueeze(0), parents[1:], before[1:2, :6], weights, 2)[0]
        )
        torch.testing.assert_close(residual[2:], expected)
        torch.testing.assert_close(residual[:2], torch.full_like(residual[:2], 123))
        torch.testing.assert_close(cache[1, :6], before[1, :6])
        path = torch.tensor([[0, 1, 2, 0, 0], [0, 1, 4, 0, 0]])
        transaction.commit(path, torch.tensor([1, 3]))
        expected_state = torch.cat((before[1:2, :6], x[[2, 3, 6]].unsqueeze(0)), dim=1)[:, -6:]
        torch.testing.assert_close(cache[1:2, :6], expected_state)
        self.assertEqual(transaction.pending, [])

    def test_optimized_dispatch_excludes_tree_and_preserves_other_groups(self):
        # Physical order is prefill, tree, root-only spec, ordinary decode.
        # Metadata groups ordinary decode before prefill, independent of order.
        torch.manual_seed(14)
        for dtype in (torch.float32, torch.bfloat16):
            for fused in (False, True):
                x = torch.randn(10, 2).to(dtype)
                initial_residual = torch.randn_like(x)
                outer = torch.randn_like(x) if fused else None
                initial_cache = torch.randn(4, 10, 2).to(dtype)
                weights = torch.randn(2, 4).to(dtype)
                parents = torch.tensor([[-1, 0, 1, 1, 1]]).expand(4, -1)
                batch = SimpleNamespace(query_start_loc_np=[0, 3, 8, 9, 10], spec_tree_parents=parents)
                tree = SimpleNamespace(batch=batch, counts_host=(-1, 4, 0, -1))
                checkpoint = object()
                metadata = SimpleNamespace(
                    num_prefills=1,
                    num_decodes=1,
                    num_prefill_tokens=3,
                    num_decode_tokens=1,
                    num_actual_tokens=10,
                    num_spec_decodes=2,
                    num_spec_decode_tokens=6,
                    spec_sequence_masks=torch.tensor([False, True, True, False]),
                    spec_query_start_loc=torch.tensor([0, 5, 6]),
                    spec_query_len=5,
                    spec_state_indices_tensor=torch.tensor([1, 2]),
                    num_accepted_tokens=torch.ones(2, dtype=torch.int32),
                    state_indices_tensor=torch.tensor([3, 0]),
                    non_spec_query_start_loc=torch.tensor([0, 1, 4]),
                    query_start_loc_p=torch.tensor([0, 3]),
                    has_initial_states_p=torch.tensor([True]),
                    has_initial_states_d=torch.tensor([True]),
                    checkpoint=checkpoint,
                    spec_token_indx=torch.tensor([3, 4, 5, 6, 7, 8]),
                    non_spec_token_indx=torch.tensor([9, 0, 1, 2]),
                )

                def run(
                    reference,
                    *,
                    initial_cache=initial_cache,
                    initial_residual=initial_residual,
                    weights=weights,
                    dtype=dtype,
                    tree=tree,
                    x=x,
                    outer=outer,
                    metadata=metadata,
                ):
                    cache = initial_cache.clone()
                    residual = initial_residual.clone()
                    calls = []

                    def dispatch(**kwargs):
                        view = kwargs["metadata"]
                        inp, out = kwargs["inputs"], kwargs["residual"]
                        calls.append((inp.shape[0], view.spec_sequence_masks is not None, view.checkpoint))
                        groups = []
                        if view.spec_sequence_masks is not None:
                            indices = (
                                view.spec_token_indx
                                if view.num_prefills or view.num_decodes
                                else torch.arange(inp.shape[0])
                            )
                            for i, slot in enumerate(view.spec_state_indices_tensor):
                                groups.append(
                                    (
                                        indices[view.spec_query_start_loc[i] : view.spec_query_start_loc[i + 1]],
                                        int(slot),
                                    )
                                )
                        if view.num_prefills or view.num_decodes:
                            indices = (
                                view.non_spec_token_indx
                                if view.spec_sequence_masks is not None
                                else torch.arange(inp.shape[0])
                            )
                            for i, slot in enumerate(view.state_indices_tensor):
                                lo, hi = view.non_spec_query_start_loc[i : i + 2]
                                groups.append((indices[lo:hi], int(slot)))
                        for indices, slot in groups:
                            chain = torch.arange(-1, len(indices) - 1).unsqueeze(0)
                            prefix = cache[slot : slot + 1, :6].clone()
                            activated = _module.tree_ple_convolution(
                                inp[indices].unsqueeze(0), chain, prefix, weights, 2
                            )[0]
                            value = (
                                activated
                                if kwargs["outer_residual"] is None
                                else kwargs["outer_residual"][indices] + (out[indices] + activated).to(dtype)
                            )
                            out[indices] = value
                            cache[slot, :6] = torch.cat((prefix[0], inp[indices]))[-6:]

                    transaction = _state.Qwen4PLETreeTransaction(tree)
                    function = transaction.verify_reference if reference else transaction.verify
                    function(
                        SimpleNamespace(conv_state_len=6, short_conv_dilation=2),
                        dispatch,
                        inputs=x,
                        residual=residual,
                        outer_residual=outer,
                        metadata=metadata,
                        conv_state=cache,
                        conv_weights=weights,
                    )
                    path = torch.tensor([[0, 1, 2, 0, 0], [0, 1, 4, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
                    transaction.commit(path, torch.tensor([1, 3, 1, 1]))
                    return residual, cache[:, :6], calls

                reference, reference_cache, _ = run(True)
                actual, actual_cache, calls = run(False)
                torch.testing.assert_close(actual, reference)
                torch.testing.assert_close(actual_cache, reference_cache)
                self.assertEqual([(size, spec) for size, spec, _ in calls], [(4, False), (1, True)])
                self.assertIs(calls[0][2], checkpoint)
                self.assertIsNone(calls[1][2])
                self.assertEqual(metadata.num_spec_decodes, 2)

    def test_apc_transaction_reads_shifted_prefix_and_commits_linear_timeline(self):
        x = torch.arange(10).reshape(5, 2).float()
        cache = torch.arange(-28, 0).reshape(1, 14, 2).float()
        prefix = cache[:, 1:10].clone()
        tree = SimpleNamespace(
            prefix_caching=True,
            counts_host=(4,),
            batch=SimpleNamespace(query_start_loc_np=[0, 5], spec_tree_parents=torch.tensor([[-1, 0, 1, 1, 1]])),
        )
        weights = torch.ones(2, 4)
        residual = torch.zeros_like(x)

        def dispatch(**kwargs):
            self.fail("APC tree nodes must not enter stock speculative convolution")

        transaction = _state.Qwen4PLETreeTransaction(tree)
        transaction.verify(
            SimpleNamespace(conv_state_len=9, short_conv_dilation=3),
            dispatch,
            inputs=x,
            residual=residual,
            outer_residual=None,
            metadata=SimpleNamespace(
                spec_state_indices_tensor=torch.tensor([0]), num_accepted_tokens=torch.tensor([2])
            ),
            conv_state=cache,
            conv_weights=weights,
        )
        expected = _module.tree_ple_convolution(x.unsqueeze(0), tree.batch.spec_tree_parents, prefix, weights, 3)[0]
        torch.testing.assert_close(residual, expected)
        path = torch.tensor([[0, 1, 4, -1, -1]])
        transaction.commit(path, torch.tensor([3]))
        causal = torch.cat((prefix, x[[0, 1, 4]].unsqueeze(0)), dim=1)[:, -9:]
        torch.testing.assert_close(cache[:, 2:11], causal)

    def test_apc_root_only_keeps_original_speculative_offset_bound(self):
        tree = SimpleNamespace(
            prefix_caching=True,
            counts_host=(0, 4),
            batch=SimpleNamespace(
                query_start_loc_np=[0, 1, 6], spec_tree_parents=torch.tensor([[-1, 0, 1, 1, 1]]).expand(2, -1)
            ),
        )
        calls = []

        def dispatch(**kwargs):
            view = kwargs["metadata"]
            calls.append((view.spec_query_len, view.num_accepted_tokens.tolist()))

        transaction = _state.Qwen4PLETreeTransaction(tree)
        transaction.verify(
            SimpleNamespace(conv_state_len=9, short_conv_dilation=3),
            dispatch,
            inputs=torch.randn(6, 2),
            residual=torch.zeros(6, 2),
            outer_residual=None,
            metadata=SimpleNamespace(
                spec_state_indices_tensor=torch.tensor([0, 1]),
                num_accepted_tokens=torch.tensor([3, 1]),
                spec_query_len=5,
            ),
            conv_state=torch.randn(2, 14, 2),
            conv_weights=torch.ones(2, 4),
        )
        self.assertEqual(calls, [(5, [3])])

    def test_pure_tree_bypasses_stock_dispatch(self):
        tree = SimpleNamespace(
            counts_host=(4,),
            batch=SimpleNamespace(query_start_loc_np=[0, 5], spec_tree_parents=torch.tensor([[-1, 0, 1, 1, 1]])),
        )
        x, cache = torch.randn(5, 2), torch.randn(1, 10, 2)
        before = cache.clone()

        def dispatch(**kwargs):
            self.fail("pure tree rows must not enter the stock dispatcher")

        transaction = _state.Qwen4PLETreeTransaction(tree)
        transaction.verify(
            SimpleNamespace(conv_state_len=6, short_conv_dilation=2),
            dispatch,
            inputs=x,
            residual=torch.zeros_like(x),
            outer_residual=None,
            metadata=SimpleNamespace(spec_state_indices_tensor=torch.tensor([0])),
            conv_state=cache,
            conv_weights=torch.randn(2, 4),
        )
        torch.testing.assert_close(cache, before)

    def test_verification_preserves_committed_state(self):
        x = torch.randn(1, 3, 2)
        prefix = torch.randn(1, 6, 2)
        before = prefix.clone()
        _module.tree_ple_convolution(x, torch.tensor([[-1, 0, 0]]), prefix, torch.ones(2, 4), 2)
        torch.testing.assert_close(prefix, before)


if __name__ == "__main__":
    unittest.main()
