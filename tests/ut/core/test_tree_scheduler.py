# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest import TestCase, skipIf, skipUnless

from vllm_ascend.core.tree_scheduler import TreeScheduler
from vllm_ascend.utils import vllm_version_is


class TestTreeSchedulerStats(TestCase):
    @skipIf(vllm_version_is("0.34.0"), "vLLM 0.34 uses the legacy speculative statistics API")
    def test_verified_totals_are_independent_of_draft_depth(self):
        scheduler = object.__new__(TreeScheduler)
        scheduler.collect_stats = True
        scheduler.num_spec_tokens = 15

        stats = scheduler.make_spec_decoding_stats(
            None, num_draft_tokens=32, num_accepted_tokens=3, num_verified_tokens=20
        )
        assert stats is not None
        scheduler.make_spec_decoding_stats(stats, num_draft_tokens=4, num_accepted_tokens=0, num_verified_tokens=0)

        self.assertEqual(stats.num_drafts, 2)
        self.assertEqual(stats.num_draft_tokens, 36)
        self.assertEqual(stats.num_verified_tokens, 20)
        self.assertEqual(stats.num_accepted_tokens, 3)
        self.assertEqual(stats.num_draft_tokens_per_pos, [2] * 4 + [1] * 11)
        self.assertEqual(stats.num_verified_tokens_per_pos, [1] * 15)
        self.assertEqual(stats.num_accepted_tokens_per_pos, [1] * 3 + [0] * 12)

    @skipUnless(vllm_version_is("0.34.0"), "Only the legacy API takes invalid draft counts")
    def test_legacy_invalid_drafts_are_excluded_from_the_total(self):
        scheduler = object.__new__(TreeScheduler)
        scheduler.log_stats = True
        scheduler.num_spec_tokens = 15

        stats = scheduler.make_spec_decoding_stats(
            None, num_draft_tokens=32, num_accepted_tokens=3, num_invalid_spec_tokens={"req": 2}, request_id="req"
        )

        assert stats is not None
        self.assertEqual(stats.num_draft_tokens, 30)
        self.assertEqual(stats.num_accepted_tokens_per_pos, [1] * 3 + [0] * 12)
