# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for the Qwen4-Exp BF16 union page layout helpers.

Pins the dense page-budget gate, the page-count arithmetic, the active
superset bounds derived from CPU sequence lengths, and the step-level
layout caching in :func:`prepare_union_layout` (the heavy page preparation
is replaced by a recording stand-in).
"""

import unittest
from unittest.mock import patch

import torch

from vllm_ascend.models.qwen4_exp import union_layout as ul
from vllm_ascend.models.qwen4_exp.attention_dispatch import QSARequest, QSARequestPlan, QSAUnionPreparedBatch

_PAGE = ul.GBSA_PAGE_SIZE


class TestFitsDensePageBudget(unittest.TestCase):
    def test_basic_ratio_budget(self):
        # Budget is 4x the query tokens for wider batches.
        self.assertTrue(ul.fits_dense_page_budget(3, 100, 400))
        self.assertFalse(ul.fits_dense_page_budget(3, 100, 401))
        # Empty history never fits.
        self.assertFalse(ul.fits_dense_page_budget(3, 100, 0))
        self.assertFalse(ul.fits_dense_page_budget(3, 100, -5))

    def test_long_prompt_expands_budget_for_at_most_two_requests(self):
        long_prompt = ul._LONG_PROMPT_TOKENS + ul._FULL_CHUNK_TOKENS
        for num_requests in (1, 2):
            with self.subTest(num_requests=num_requests):
                self.assertTrue(ul.fits_dense_page_budget(num_requests, ul._FULL_CHUNK_TOKENS, long_prompt))
                self.assertFalse(
                    ul.fits_dense_page_budget(num_requests, ul._FULL_CHUNK_TOKENS, long_prompt + 1)
                )

    def test_long_prompt_requires_full_chunk_and_few_requests(self):
        # Three requests keep the plain 4x budget even for a full chunk.
        self.assertFalse(ul.fits_dense_page_budget(3, ul._FULL_CHUNK_TOKENS, long_prompt := 60000))
        self.assertTrue(ul.fits_dense_page_budget(3, ul._FULL_CHUNK_TOKENS, 4 * ul._FULL_CHUNK_TOKENS))
        # One token below the full-chunk threshold also keeps the plain budget.
        self.assertFalse(
            ul.fits_dense_page_budget(1, ul._FULL_CHUNK_TOKENS - 1, long_prompt)
        )
        self.assertTrue(
            ul.fits_dense_page_budget(1, ul._FULL_CHUNK_TOKENS - 1, 4 * (ul._FULL_CHUNK_TOKENS - 1))
        )

    def test_zero_query_tokens_never_fit(self):
        self.assertFalse(ul.fits_dense_page_budget(1, 0, 0))
        self.assertFalse(ul.fits_dense_page_budget(2, 0, 10))


class TestPageCount(unittest.TestCase):
    def test_rounds_up_to_whole_pages(self):
        cases = {0: 0, 1: 1, _PAGE - 1: 1, _PAGE: 1, _PAGE + 1: 2, 2 * _PAGE: 2, 2 * _PAGE + 1: 3}
        for tokens, expected in cases.items():
            with self.subTest(tokens=tokens):
                self.assertEqual(ul._page_count(tokens), expected)


class TestActiveSupersetPageBounds(unittest.TestCase):
    def test_invalid_inputs_report_no_budget(self):
        self.assertEqual(ul.active_superset_page_bounds(None, 1, 4), (0, False))
        cuda_like = torch.tensor([128], dtype=torch.int64, device="meta")
        self.assertEqual(ul.active_superset_page_bounds(cuda_like, 1, 4), (0, False))
        self.assertEqual(ul.active_superset_page_bounds(torch.tensor([128]), 0, 4), (0, False))
        self.assertEqual(ul.active_superset_page_bounds(torch.tensor([128]), 1, 0), (0, False))

    def test_bounds_track_active_requests_and_table_width(self):
        lengths = torch.tensor([_PAGE, 2 * _PAGE, 3 * _PAGE], dtype=torch.int32)
        # Only the first two requests are active: pages 1 + 2, widest is 2.
        self.assertEqual(ul.active_superset_page_bounds(lengths, 2, 10), (2, True))
        # The table width clamps the reported maximum.
        self.assertEqual(ul.active_superset_page_bounds(lengths, 2, 1), (1, True))

    def test_negative_lengths_are_clamped_to_zero_pages(self):
        lengths = torch.tensor([-_PAGE, _PAGE], dtype=torch.int64)
        # The invalid row contributes no pages; the total stays within budget.
        self.assertEqual(ul.active_superset_page_bounds(lengths, 2, 4), (1, True))

    def test_total_page_limit_disables_superset_budget(self):
        lengths = torch.tensor([_PAGE, _PAGE, _PAGE], dtype=torch.int64)
        with patch.object(ul, "_ACTIVE_SUPERSET_LOGICAL_PAGE_LIMIT", 2):
            self.assertEqual(ul.active_superset_page_bounds(lengths, 2, 4), (1, True))
            # Three active pages exceed the reduced limit.
            self.assertEqual(ul.active_superset_page_bounds(lengths, 3, 4), (1, False))


def _plan_with_one_prepared_batch():
    request = QSARequest(request_index=0, query_start=0, query_end=64, is_prefill=True)
    batch = QSAUnionPreparedBatch(
        cu_q=torch.zeros(2, dtype=torch.int32),
        seq_lens=torch.zeros(1, dtype=torch.int32),
        block_table=torch.tensor([[3, 5, 7, -1]]),
        cu_q_cpu=torch.zeros(2, dtype=torch.int32),
        seq_lens_cpu=torch.zeros(1, dtype=torch.int32),
        max_query_length=64,
        fixed_q_length=None,
        fixed_kv_length=None,
        sparse_counts=torch.zeros(1, dtype=torch.int32),
    )
    return QSARequestPlan(requests=(request,), union_batches=(), decode_spans=(), prepared_union_batches=(batch,))


class TestPrepareUnionLayoutCaching(unittest.TestCase):
    def setUp(self):
        self.num_pages = 8
        self.slots = torch.zeros(4, dtype=torch.int32)
        self.indices = torch.zeros(1, dtype=torch.int32)
        self.positions = torch.zeros(1, dtype=torch.int32)
        self.lengths = torch.tensor([256], dtype=torch.int32)
        self.requests = torch.tensor([0], dtype=torch.int32)
        self.table = torch.tensor([[3, 5, 7, -1]])
        self.plan = _plan_with_one_prepared_batch()

    def _call(self, dense_layouts=None, step_layouts=None, **kwargs):
        return ul.prepare_union_layout(
            self.num_pages,
            self.slots,
            self.indices,
            self.positions,
            self.lengths,
            self.requests,
            self.table,
            self.plan,
            dense_layouts,
            step_layouts=step_layouts,
            **kwargs,
        )

    def test_dense_cache_hit_returns_stored_layout(self):
        dense_layouts = {}
        marker = ul.UnionPageLayout(
            pages=torch.full((1,), 9),
            current_destinations=torch.zeros(1, dtype=torch.int32),
            block_table=self.table,
            request_plan=self.plan,
        )
        dense_layouts[(self.num_pages, self.lengths.data_ptr(), self.lengths.stride())] = marker
        with patch.object(ul, "prepare_union_pages") as prepare:
            result = self._call(dense_layouts=dense_layouts)
        self.assertIs(result, marker)
        prepare.assert_not_called()

    def test_dense_miss_prepares_remapped_layout_and_publishes(self):
        # page_map maps physical page -> compact slot; page 5 is invalid.
        page_map = torch.tensor([0, 1, 2, 3, 4, -1, 6, 7], dtype=torch.int32)
        pages = torch.tensor([3, 5, 7], dtype=torch.int32)
        destinations = torch.tensor([0, 1, 2], dtype=torch.int32)
        restore = torch.tensor([0, 1], dtype=torch.int32)
        dense_layouts = {}
        with patch.object(
            ul, "prepare_union_pages", return_value=(pages, destinations, page_map, restore)
        ) as prepare:
            layout = self._call(dense_layouts=dense_layouts)

        prepare.assert_called_once()
        # remap(): clamp to [0, num_pages-1] then clamp_min(0).
        # table [3, 5, 7, -1] -> page_map [3, -1->0, 7, page_map[0]=0].
        expected_block_table = torch.tensor([[3, 0, 7, 0]])
        self.assertTrue(torch.equal(layout.block_table, expected_block_table))
        self.assertTrue(torch.equal(layout.pages, pages))
        self.assertTrue(torch.equal(layout.current_destinations, destinations))
        self.assertTrue(torch.equal(layout.restore_indices, restore))
        # The prepared batch keeps its fields but gets the remapped table.
        remapped_batch = layout.request_plan.prepared_union_batches[0]
        self.assertTrue(torch.equal(remapped_batch.block_table, expected_block_table))
        self.assertIs(remapped_batch.cu_q, self.plan.prepared_union_batches[0].cu_q)
        # The layout is published under the step signature.
        signature = (self.num_pages, self.lengths.data_ptr(), self.lengths.stride())
        self.assertIs(dense_layouts[signature], layout)
        # A second call with the same lengths buffer hits the cache.
        with patch.object(ul, "prepare_union_pages") as prepare_again:
            cached = self._call(dense_layouts=dense_layouts)
        self.assertIs(cached, layout)
        prepare_again.assert_not_called()

    def test_superset_step_layout_cache_round_trip(self):
        page_map = torch.arange(self.num_pages, dtype=torch.int32)
        prepared_return = (
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            page_map,
            None,
        )
        step_layouts = {}
        with patch.object(ul, "uses_request_superset_pages", return_value=True), patch.object(
            ul, "prepare_union_pages", return_value=prepared_return
        ) as prepare:
            first = self._call(step_layouts=step_layouts)
            second = self._call(step_layouts=step_layouts)
        prepare.assert_called_once()
        self.assertIs(first, second)
        self.assertEqual(len(step_layouts), 1)

    def test_superset_disabled_falls_through_without_caching(self):
        prepared_return = (
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.arange(self.num_pages, dtype=torch.int32),
            None,
        )
        step_layouts = {}
        with patch.object(ul, "uses_request_superset_pages", return_value=False), patch.object(
            ul, "prepare_union_pages", return_value=prepared_return
        ):
            self._call(step_layouts=step_layouts)
        # Without the superset page path, no step signature exists to cache.
        self.assertEqual(step_layouts, {})

    def test_dense_cache_key_tracks_lengths_buffer_identity(self):
        dense_layouts = {}
        prepared_return = (
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.arange(self.num_pages, dtype=torch.int32),
            None,
        )
        with patch.object(ul, "prepare_union_pages", return_value=prepared_return):
            self._call(dense_layouts=dense_layouts)
        self.assertEqual(len(dense_layouts), 1)
        # A different lengths tensor produces a different signature.
        other_lengths = torch.tensor([512], dtype=torch.int32)
        with patch.object(ul, "prepare_union_pages", return_value=prepared_return):
            ul.prepare_union_layout(
                self.num_pages,
                self.slots,
                self.indices,
                self.positions,
                other_lengths,
                self.requests,
                self.table,
                self.plan,
                dense_layouts,
            )
        self.assertEqual(len(dense_layouts), 2)


if __name__ == "__main__":
    unittest.main()