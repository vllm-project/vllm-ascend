# SPDX-License-Identifier: Apache-2.0
"""CPU state contracts; this does not validate native GDN/NPU numerics."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from tests.ut.models.qwen4_exp import test_general_tree_state as fixtures

branch = fixtures.branch


class TestGDNAPCCanonicalSkip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.TestGeneralTreeState.setUpClass()

    def state(self, mode, dim_first):
        tree = fixtures.TestGeneralTreeState().state(prefix=True)
        tree.gdn_apc_canonical_mode = mode
        tree.gdn_batched_apc = False
        conv = torch.zeros((24, 11, 2), dtype=torch.bfloat16)
        conv = conv.transpose(1, 2).contiguous() if dim_first else conv
        temporal = torch.zeros((24, 2, 2))
        tree.gdn_layers = [NS(prefix="gdn", kv_cache=(conv, temporal))]
        tree.gdn_metadata = {
            "gdn": NS(
                spec_state_indices_tensor=torch.tensor(
                    [
                        [8, 3, 11, 1, 6, 4, 10, 2, 9],
                        [20, 15, 23, 13, 18, 16, 22, 14, 21],
                    ]
                )
            )
        }
        return tree

    def canonical(self, tree, dim_first, request):
        conv = tree.gdn_layers[0].kv_cache[0]
        page = int(tree.gdn_metadata["gdn"].spec_state_indices_tensor[request, 0])
        return conv[page].transpose(0, 1) if dim_first else conv[page]

    def produce(self, tree, dim_first, parents, seeds, round_index):
        """Independent ancestor-only convolution and recurrent state writer."""
        _, temporal = tree.gdn_layers[0].kv_cache
        pages = tree.gdn_metadata["gdn"].spec_state_indices_tensor
        outputs = []
        for request, row in enumerate(parents):
            window, initial = seeds[request]
            page = self.canonical(tree, dim_first, request)
            page[:3].copy_(window)
            raw = torch.arange(18).reshape(9, 2).to(torch.bfloat16) / 8 + 10 * round_index + request
            # Root input is the final entry of the retained history; node 0
            # occupies width-2 and therefore overlaps that same root column.
            raw[0].copy_(window[-1])
            page[2:11].copy_(raw)
            states, local_outputs = [], []
            for node, parent in enumerate(row):
                path = branch(row, node)
                selected = torch.cat((window[:2], raw[path]))[-3:].float()
                activation = selected.sum(0)
                prior = initial if parent < 0 else states[parent]
                value = prior * 0.5 + torch.outer(activation, activation) / 16
                states.append(value)
                local_outputs.append(value.sum())
            temporal.index_copy_(0, pages[request], torch.stack(states))
            outputs.append(torch.stack(local_outputs))
        return torch.stack(outputs)

    def observe_and_copy(self, tree, dim_first, accepted):
        from vllm.model_executor.layers.mamba import mamba_utils

        conv, temporal = tree.gdn_layers[0].kv_cache
        pages = tree.gdn_metadata["gdn"].spec_state_indices_tensor
        observed = []
        for request, count in enumerate(accepted):
            count = max(count, 1)  # Native scatter clamps num_sampled to one.
            ids = pages[request].tolist()
            spec = mamba_utils.get_temporal_copy_spec(temporal, ids, 0, count)
            self.assertEqual(spec.start_addr, temporal[ids[count - 1]].data_ptr())
            page = self.canonical(tree, dim_first, request)
            offset = count - 1
            if not dim_first:
                with patch.object(mamba_utils, "is_conv_state_dim_first", return_value=False):
                    conv_spec = mamba_utils.get_conv_copy_spec(conv, ids, 0, count)
                self.assertEqual(conv_spec.start_addr, page[offset:].data_ptr())
                self.assertEqual(conv_spec.num_elements, page[offset:].numel())
            observed.append((page[offset : offset + 3].clone(), temporal[ids[count - 1]].clone()))
            # Mirror the native APC full-suffix copy, including future padding;
            # only its first history window is a logical next-forward input.
            copied = page[offset:].clone()
            page[: copied.shape[0]].copy_(copied)
        return observed

    def test_mixed_three_rounds_rejection_and_apc_observer(self):
        chain = list(range(-1, 8))
        fork = [-1, 0, 0, 1, 2, 2, 4, 5, 3]
        for dim_first in (False, True):
            for candidate_mode in ("validate", "enabled"):
                with self.subTest(dim_first=dim_first, mode=candidate_mode):
                    baseline = self.state("off", dim_first)
                    candidate = self.state(candidate_mode, dim_first)
                    seeds = [
                        (torch.arange(6).reshape(3, 2).to(torch.bfloat16) / 8, torch.eye(2) * (r + 1)) for r in range(2)
                    ]
                    actual_seeds = [(a.clone(), b.clone()) for a, b in seeds]
                    for round_index, parents in enumerate(([fork, chain], [chain, fork], [fork, chain])):
                        batch = fixtures.TestGeneralTreeState().batch()
                        batch.spec_tree_parents[:2].copy_(torch.tensor(parents))
                        for state in (baseline, candidate):
                            state.record(batch, [False, False], 2, False, None)
                        expected = self.produce(baseline, dim_first, parents, seeds, round_index)
                        actual = self.produce(candidate, dim_first, parents, actual_seeds, round_index)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        tips = [7, 8]
                        accepted_paths = [branch(row, tip) for row, tip in zip(parents, tips)]
                        if round_index == 0:
                            accepted_paths[0] = []
                            accepted_paths[1] = []
                        else:
                            accepted_paths = [path[:3] for path in accepted_paths]
                        accepted = list(map(len, accepted_paths))
                        path = torch.full((2, 9), -1, dtype=torch.long)
                        for r, nodes in enumerate(accepted_paths):
                            path[r, : len(nodes)] = torch.tensor(nodes)
                        with patch(
                            "vllm.model_executor.layers.mamba.mamba_utils.is_conv_state_dim_first",
                            return_value=dim_first,
                        ):
                            for state in (baseline, candidate):
                                state._linearize_gdn_state(batch, path, torch.tensor(accepted))
                        seeds = self.observe_and_copy(baseline, dim_first, accepted)
                        actual_seeds = self.observe_and_copy(candidate, dim_first, accepted)
                        for (a, b), (c, d) in zip(seeds, actual_seeds):
                            torch.testing.assert_close(a, c, rtol=0, atol=0)
                            torch.testing.assert_close(b, d, rtol=0, atol=0)
                        if candidate_mode == "validate":
                            self.assertEqual(len(candidate.gdn_apc_results), sum(candidate.gdn_apc_identity_rows))
                            self.assertTrue(all(result["status"] == "passed" for result in candidate.gdn_apc_results))
                    # A later ordinary/prefill frame must clear cached eligibility.
                    candidate.record(batch, [True, False], 2, False, None)
                    self.assertEqual(candidate.gdn_apc_canonical_rows, ())

    def test_branched_identity_prefixes_and_nonidentity_reference(self):
        from vllm_ascend.models.qwen4_exp.tree_apc import gdn_identity_prefix_rows

        self.assertEqual(
            gdn_identity_prefix_rows(
                (8,) * 7,
                [
                    [0, -1, -1, -1],
                    [1, 0, -1, -1],
                    [2, 0, 1, -1],
                    [3, 0, 1, 2],
                    [3, 0, 1, 3],
                    [2, 0, 2, -1],
                    [0, 2, -1, -1],
                ],
            ),
            (True, True, True, True, False, False, False),
        )
        spine_fork = [-1, 0, 1, 1, 3, 0, 5, 6, 3]
        fork = [-1, 0, 0, 1, 2, 2, 4, 5, 3]
        for dim_first in (False, True):
            for mode in ("validate", "enabled"):
                baseline, candidate = self.state("off", dim_first), self.state(mode, dim_first)
                seeds = [
                    (torch.arange(6).reshape(3, 2).to(torch.bfloat16) / 8, torch.eye(2) * (r + 1)) for r in range(2)
                ]
                actual_seeds = [(a.clone(), b.clone()) for a, b in seeds]
                cases = [
                    ([fork, spine_fork], [[], [0]], (True, True)),
                    ([spine_fork, fork], [[0, 1, 2], [0, 2, 4]], (True, False)),
                    ([fork, spine_fork], [[0, 1], [0, 1, 3]], (True, False)),
                ]
                for round_index, (parents, paths, eligible) in enumerate(cases):
                    batch = fixtures.TestGeneralTreeState().batch()
                    batch.spec_tree_parents[:2].copy_(torch.tensor(parents))
                    for state in (baseline, candidate):
                        state.record(batch, [False, False], 2, False, None)
                    expected = self.produce(baseline, dim_first, parents, seeds, round_index)
                    actual = self.produce(candidate, dim_first, parents, actual_seeds, round_index)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    path = torch.full((2, 9), -1, dtype=torch.long)
                    counts = list(map(len, paths))
                    for request, nodes in enumerate(paths):
                        path[request, : len(nodes)] = torch.tensor(nodes)
                    with patch(
                        "vllm.model_executor.layers.mamba.mamba_utils.is_conv_state_dim_first", return_value=dim_first
                    ):
                        for state in (baseline, candidate):
                            state._linearize_gdn_state(batch, path, torch.tensor(counts))
                    self.assertEqual(candidate.gdn_apc_identity_rows, eligible)
                    if mode == "validate":
                        self.assertEqual(len(candidate.gdn_apc_results), sum(eligible))
                        self.assertTrue(all(r["status"] == "passed" for r in candidate.gdn_apc_results))
                    # Nonidentity requests must retain every original reorder,
                    # not merely the accepted-window equality used for skips.
                    for request, skip in enumerate(eligible):
                        if not skip:
                            torch.testing.assert_close(
                                self.canonical(candidate, dim_first, request),
                                self.canonical(baseline, dim_first, request),
                                rtol=0,
                                atol=0,
                            )
                            pages = candidate.gdn_metadata["gdn"].spec_state_indices_tensor[request]
                            torch.testing.assert_close(
                                candidate.gdn_layers[0].kv_cache[1][pages],
                                baseline.gdn_layers[0].kv_cache[1][pages],
                                rtol=0,
                                atol=0,
                            )
                    seeds = self.observe_and_copy(baseline, dim_first, counts)
                    actual_seeds = self.observe_and_copy(candidate, dim_first, counts)
                    for (a, b), (c, d) in zip(seeds, actual_seeds):
                        torch.testing.assert_close(a, c, rtol=0, atol=0)
                        torch.testing.assert_close(b, d, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
