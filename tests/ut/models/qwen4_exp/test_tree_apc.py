# SPDX-License-Identifier: Apache-2.0
import importlib.util
import unittest
from pathlib import Path

import torch

_SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/tree_apc.py"
_spec = importlib.util.spec_from_file_location("tree_apc", _SOURCE)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


class TreeAPCTest(unittest.TestCase):
    def test_acceptance_follows_request_mapping_and_stable_spec_rows(self):
        by_request = torch.tensor([1, 5, 1, 1, 3, 1, 1, 2], dtype=torch.int32)
        # Trailing padding is excluded; root-only is spec, prefill is not.
        mapping = torch.tensor([4, 1, 7, -1], dtype=torch.int32)
        batch, spec = _module.gather_tree_accepted(by_request, mapping, (-1, 0, 4))
        torch.testing.assert_close(batch, torch.tensor([3, 5, 2], dtype=torch.int32))
        torch.testing.assert_close(spec, torch.tensor([5, 2], dtype=torch.int32))
        _, empty = _module.gather_tree_accepted(by_request, mapping, (-1, -1, -1))
        self.assertEqual(empty.numel(), 0)
        _, idle = _module.gather_tree_accepted(by_request, mapping[:0], ())
        self.assertEqual(idle.numel(), 0)
        with self.assertRaises(ValueError):
            _module.gather_tree_accepted(by_request, mapping[:1], (-1, 0))
        with self.assertRaises(ValueError):
            _module.gather_tree_accepted(by_request, mapping, (-2,))

    def test_ple_every_accepted_window_and_prefix_reuse(self):
        for dtype in (torch.float32, torch.bfloat16):
            prefix = torch.arange(-18, 0).reshape(1, 9, 2).to(dtype)
            inputs = torch.arange(10).reshape(1, 5, 2).to(dtype)
            for leaf in (2, 3, 4):
                path = torch.tensor([[0, 1, leaf, -1, -1]])
                timeline = _module.ple_linear_timeline(inputs, prefix, path)
                for accepted in (1, 2, 3):
                    window = _module.ple_prefix_window(timeline, 9, torch.tensor([accepted]))
                    causal = torch.cat((prefix, inputs[:, path[0, :accepted]]), dim=1)[:, -9:]
                    torch.testing.assert_close(window, causal)
                    # A migrated / detached cached page reads at neutral offset.
                    restored = window.clone()
                    torch.testing.assert_close(_module.ple_prefix_window(restored, 9, torch.ones(1)), causal)

    def test_gdn_conv_and_ssm_linearization_is_alias_safe(self):
        for transposed in (False, True):
            for leaf in (2, 3, 4):
                storage = torch.arange(14).reshape(7, 2).float()
                conv = storage.T.contiguous().T if transposed else storage.clone()
                original = conv.clone()
                temporal = torch.arange(40).reshape(10, 2, 2).float()
                initial_temporal = temporal.clone()
                pages = torch.tensor([7, 3, 8, 2, 5])
                path = torch.tensor([0, 1, leaf, -1, -1])
                _module.linearize_gdn_tree_state(conv, temporal, pages, path, 4)
                for accepted in (1, 2, 3):
                    # Standard APC conv token bias is accepted - 1.
                    actual = conv[accepted - 1 : accepted + 2]
                    causal = torch.cat((original[:2], original[2 + path[:accepted]]))[-3:]
                    torch.testing.assert_close(actual, causal)
                    torch.testing.assert_close(
                        temporal[pages[accepted - 1]], initial_temporal[pages[path[accepted - 1]]]
                    )

    def test_crossed_block_checkpoint_selects_accepted_ancestor(self):
        prefix = torch.arange(-18, 0).reshape(1, 9, 2).float()
        inputs = torch.arange(10).reshape(1, 5, 2).float()
        path = torch.tensor([[0, 1, 4, -1, -1]])
        timeline = _module.ple_linear_timeline(inputs, prefix, path)
        # The upstream boundary rule uses running=root position and exports
        # at floor(post-step position / block_size) * block_size.
        for computed_before in range(5, 10):
            for accepted in (1, 2, 3):
                running = computed_before + 1
                after = computed_before + accepted
                boundary = after // 8 * 8
                if boundary < running:
                    continue
                boundary_accepted = boundary - computed_before
                checkpoint = timeline[:, boundary_accepted - 1 : boundary_accepted + 8].clone()
                expected = torch.cat((prefix, inputs[:, path[0, :boundary_accepted]]), dim=1)[:, -9:]
                torch.testing.assert_close(checkpoint, expected)
                torch.testing.assert_close(_module.ple_prefix_window(checkpoint, 9, torch.ones(1)), expected)


if __name__ == "__main__":
    unittest.main()
