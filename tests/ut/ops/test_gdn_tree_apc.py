# SPDX-License-Identifier: Apache-2.0
"""Real CPU tensor state tests; the opt-in backend is an explicit CPU oracle.

These tests validate transaction semantics/dispatch, not Triton execution.
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/gdn_tree_apc.py"
SPEC = importlib.util.spec_from_file_location("gdn_tree_apc_cpu", SOURCE)
APC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(APC)


def cache(shape, strides, dtype):
    offset, size = 9, strides[0] * shape[0] + 18
    backing = ((torch.arange(size) % 127 - 63).float() / 16).to(dtype)
    return backing, backing.as_strided(shape, strides, offset)


def fixture(dim_first):
    shape, strides = ((12, 7, 10), (400, 13, 1)) if dim_first else ((12, 10, 7), (400, 10, 1))
    conv_storage, conv = cache(shape, strides, torch.bfloat16)
    temporal_storage, temporal = cache((12, 2, 3, 4), (128, 24, 6, 1), torch.float32)
    # Special payloads travel as data, never through floating-point arithmetic.
    temporal_storage.view(torch.int32)[137:141] = torch.tensor(
        [0x7FC01234, 0x7F800000, -0x800000, -0x80000000], dtype=torch.int32
    )
    return (conv_storage, temporal_storage), (conv, temporal)


def independent_reference(conv, temporal, pages, paths, dim_first):
    """Snapshot every source before any destination, using scalar page writes."""
    old_conv, old_temporal = conv.clone(), temporal.clone()
    for row in range(pages.shape[0]):
        node_count = paths.shape[1]
        nodes = paths[row].long().clamp(0, node_count - 1)
        root = int(pages[row, 0])
        source_conv = old_conv[root].transpose(0, 1) if dim_first else old_conv[root]
        target_conv = conv[root].transpose(0, 1) if dim_first else conv[root]
        for output, node in enumerate(nodes.tolist()):
            target_conv[2 + output].copy_(source_conv[2 + node])
            temporal[int(pages[row, output])].copy_(old_temporal[int(pages[row, node])])


class TestGDNTreeAPC(unittest.TestCase):
    def test_single_request_conv_and_temporal_fallback_independently(self):
        for dim_first in (False, True):
            for conv_eligible in (False, True):
                with self.subTest(dim_first=dim_first, conv_eligible=conv_eligible):
                    expected_storage, (expected_conv, expected_state) = fixture(dim_first)
                    actual_storage, (conv, state) = fixture(dim_first)
                    pages = torch.tensor([1, 3, 2, 4], dtype=torch.int32)
                    path = torch.tensor([0, 3, 1, 3], dtype=torch.int32)
                    independent_reference(expected_conv, expected_state, pages[None], path[None], dim_first)
                    backend = types.ModuleType("vllm_ascend.ops.triton.strided_page_copy")
                    used = []

                    def eligible(value, _indices, _conv=conv, _enabled=conv_eligible):
                        return _enabled if value is _conv else not _enabled

                    def gather(value, selected, _used=used):
                        _used.append(value)
                        return value.index_select(0, selected).clone()

                    def scatter(value, selected, snapshot):
                        value.index_copy_(0, selected, snapshot)

                    backend.can_copy_strided_pages = eligible
                    backend.gather_strided_pages, backend.scatter_strided_pages = gather, scatter
                    with patch.dict(sys.modules, {backend.__name__: backend}):
                        APC.linearize_gdn_tree_request(
                            conv, state, pages, path, 4, dim_first, use_strided_page_copy=True
                        )
                    self.assertEqual(len(used), 1)
                    self.assertIs(used[0], conv if conv_eligible else state)
                    for actual, expected in zip(actual_storage, expected_storage):
                        integer = torch.int16 if actual.dtype == torch.bfloat16 else torch.int32
                        self.assertTrue(torch.equal(actual.view(integer), expected.view(integer)))

    def test_whole_backing_permutation_repeated_sources_and_next_call(self):
        for dim_first in (False, True):
            for batched in (False, True):
                for enabled, eligible in ((False, False), (True, False), (True, True)):
                    with self.subTest(dim_first=dim_first, batched=batched, enabled=enabled, eligible=eligible):
                        expected_storage, (expected_conv, expected_state) = fixture(dim_first)
                        actual_storage, (conv, state) = fixture(dim_first)
                        pages = torch.tensor([[1, 3, 2, 4], [5, 7, 6, 8]], dtype=torch.int32)
                        backend = types.ModuleType("vllm_ascend.ops.triton.strided_page_copy")
                        events = []

                        def gather(value, indices, _events=events):
                            _events.append("gather")
                            return value.index_select(0, indices).clone()

                        def scatter(value, indices, snapshot, _events=events):
                            # Distinct destinations are an ownership precondition,
                            # not a promise that metadata checks read device IDs.
                            self.assertEqual(len(set(indices.tolist())), indices.numel())
                            _events.append("scatter")
                            value.index_copy_(0, indices, snapshot)

                        backend.can_copy_strided_pages = lambda *args, _eligible=eligible: _eligible
                        backend.gather_strided_pages, backend.scatter_strided_pages = gather, scatter
                        for paths in (
                            torch.tensor([[0, 3, 1, 3], [0, 2, 2, 1]]),
                            torch.tensor([[0, 1, 0, 2], [0, 3, 1, 2]]),
                        ):
                            independent_reference(expected_conv, expected_state, pages, paths, dim_first)
                            events.clear()
                            with patch.dict(sys.modules, {backend.__name__: backend}):
                                if batched:
                                    APC.linearize_gdn_tree_batch(
                                        conv, state, pages, paths, 4, dim_first, use_strided_page_copy=enabled
                                    )
                                else:
                                    for row in range(2):
                                        APC.linearize_gdn_tree_request(
                                            conv,
                                            state,
                                            pages[row],
                                            paths[row],
                                            4,
                                            dim_first,
                                            use_strided_page_copy=enabled,
                                        )
                            for actual, expected in zip(actual_storage, expected_storage):
                                integer = torch.int16 if actual.dtype == torch.bfloat16 else torch.int32
                                self.assertTrue(torch.equal(actual.view(integer), expected.view(integer)))
                            if enabled and eligible:
                                self.assertEqual(
                                    events, ["gather", "gather", "scatter", "scatter"] * (1 if batched else 2)
                                )
                            else:
                                self.assertEqual(events, [])

    def test_empty_batch_and_invalid_metadata_do_not_write(self):
        storage, (conv, state) = fixture(False)
        before = [value.clone() for value in storage]
        APC.linearize_gdn_tree_batch(conv, state, torch.empty((0, 4), dtype=torch.int32), torch.empty((0, 4)), 4, False)
        with self.assertRaises(ValueError):
            APC.linearize_gdn_tree_batch(conv, state, torch.ones((1, 3)), torch.ones((1, 4)), 4, False)
        with self.assertRaises(ValueError):
            APC.linearize_gdn_tree_request(
                conv, state, torch.tensor([1]), torch.tensor([0]), 4, False, use_strided_page_copy=1
            )
        for actual, expected in zip(storage, before):
            dtype = torch.int16 if actual.dtype == torch.bfloat16 else torch.int32
            self.assertTrue(torch.equal(actual.view(dtype), expected.view(dtype)))


if __name__ == "__main__":
    unittest.main()
