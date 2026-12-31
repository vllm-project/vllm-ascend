# SPDX-License-Identifier: Apache-2.0
"""Real caller/CPU state comparison; copy backend is an explicit CPU reference.

This covers dispatch/fallback and full-cache semantics, not an NPU launch.
"""

import importlib
import sys
import types
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from tests.ut.models.qwen4_exp.test_dflash_batched_apc import TestDFlashBatchedAPC


class TestGDNPageCopyWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TestDFlashBatchedAPC.setUpClass()

    def test_forwarding_supported_reference_and_fallback(self):
        fixture = TestDFlashBatchedAPC()
        apc = importlib.import_module("general_tree_cpu.tree_apc")
        backend = types.ModuleType("vllm_ascend.ops.triton.strided_page_copy")
        events = []

        def gather(cache, indices):
            events.append(("gather", id(cache)))
            return cache.index_select(0, indices).clone()

        def scatter(cache, indices, values):
            events.append(("scatter", id(cache)))
            cache.index_copy_(0, indices, values)

        backend.gather_strided_pages = gather
        backend.scatter_strided_pages = scatter
        for dim_first in (False, True):
            for batched in (False, True):
                for supported in (False, True):
                    backend.can_copy_strided_pages = lambda *args, _supported=supported: _supported
                    for counts in ((7,), (7,) * 64, (7, -1, 0, 2)):
                        with self.subTest(dim_first=dim_first, batched=batched, supported=supported, counts=counts):
                            baseline, before = fixture.state(batched, dim_first, counts, 91)
                            candidate, after = fixture.state(batched, dim_first, counts, 91)
                            self.assertFalse(baseline.gdn_strided_page_copy)
                            candidate.gdn_strided_page_copy = True
                            events.clear()
                            for current in (counts, tuple(min(c, 3) if c > 0 else c for c in counts)):
                                baseline.counts_host = candidate.counts_host = current
                                path = fixture.paths(current)
                                with patch(
                                    "vllm.model_executor.layers.mamba.mamba_utils.is_conv_state_dim_first",
                                    return_value=dim_first,
                                ):
                                    baseline._linearize_gdn_state(NS(), path)
                                    with (
                                        patch.dict(sys.modules, {backend.__name__: backend}),
                                        patch.object(
                                            apc, "linearize_gdn_tree_batch", wraps=apc.linearize_gdn_tree_batch
                                        ) as batch_calls,
                                        patch.object(
                                            apc, "linearize_gdn_tree_state", wraps=apc.linearize_gdn_tree_state
                                        ) as single_calls,
                                    ):
                                        candidate._linearize_gdn_state(NS(), path)
                                    calls = batch_calls.call_args_list + single_calls.call_args_list
                                    self.assertTrue(calls)
                                    self.assertTrue(all(call.kwargs["use_strided_page_copy"] for call in calls))
                                for expected, actual in zip(before, after):
                                    # Includes padding/future rows, not only accepted-visible slices.
                                    self.assertTrue(
                                        torch.equal(
                                            expected.contiguous().view(torch.uint8),
                                            actual.contiguous().view(torch.uint8),
                                        )
                                    )
                            self.assertEqual(bool(events), supported)
                            if supported:
                                # Every transaction gathers all relevant sources before writes.
                                self.assertEqual(
                                    sum(kind == "gather" for kind, _ in events),
                                    sum(kind == "scatter" for kind, _ in events),
                                )
                                # Also covers N1 / mixed single-request dispatch,
                                # not merely the temporal copies inside its helper.
                                conv = candidate.gdn_layers[0].kv_cache[0]
                                self.assertIn(("gather", id(conv)), events)
                                self.assertIn(("scatter", id(conv)), events)


if __name__ == "__main__":
    unittest.main()
