# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from math import ceil
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.metrics.stats import RequestSpecDecodeMetrics

from vllm_ascend.attention.tree_attention.common_tree import TreeShape
from vllm_ascend.core.tree_scheduler import TreeAsyncScheduler, TreeScheduler


class TestTreeSchedulerStats(TestCase):
    def test_scheduler_reserves_target_nodes_and_sends_only_depth_to_worker(self):
        for budget in (8, 32):
            with self.subTest(budget=budget):
                scheduler = object.__new__(TreeScheduler)
                scheduler.vllm_config = SimpleNamespace(
                    additional_config={"tree_spec_config": {"budget": budget}},
                    speculative_config=SimpleNamespace(num_speculative_tokens=15),
                )
                scheduler.num_lookahead_tokens = 16
                managers = [SimpleNamespace(block_size=16)]
                scheduler.kv_cache_manager = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=managers))
                with patch.object(Scheduler, "__init__", return_value=None):
                    scheduler.__init__()
                self.assertEqual(scheduler._spec_decode_step_blocks, ceil((budget + 1 + 16) / 16))
                self.assertEqual(scheduler.num_spec_tokens, budget)
                output = SimpleNamespace(num_spec_tokens_to_schedule=budget)
                with patch.object(Scheduler, "schedule", return_value=output):
                    self.assertEqual(scheduler.schedule().num_spec_tokens_to_schedule, 15)
                self.assertEqual(scheduler.num_spec_tokens, budget)
                request = SimpleNamespace(spec_decode_metrics=RequestSpecDecodeMetrics.new(budget))
                with patch.object(Scheduler, "add_request"):
                    scheduler.add_request(request)
                self.assertEqual(len(request.spec_decode_metrics.histogram), 16)

    def test_async_placeholders_use_node_budget_before_worker_handoff(self):
        scheduler = object.__new__(TreeAsyncScheduler)
        scheduler.tree_shape = TreeShape(15, 32)
        scheduler.num_spec_tokens = 32
        scheduler.current_step = 0
        scheduler.decode_stagger = scheduler.num_sampled_tokens_per_step = 1
        request = SimpleNamespace(is_prefill_chunk=False, num_output_placeholders=0, num_output_placeholder_steps=0)
        scheduler.requests = {"r": request}
        output = SimpleNamespace(
            num_spec_tokens_to_schedule=32,
            scheduled_spec_decode_tokens={},
            num_scheduled_tokens={"r": 1},
            pending_structured_output_tokens=False,
            has_structured_output_spec_decode=False,
            has_structured_output_requests=False,
        )

        def schedule(*args, **kwargs):
            scheduler._update_after_schedule(output)
            return output

        with patch.object(Scheduler, "schedule", schedule), patch.object(Scheduler, "_update_after_schedule"):
            self.assertEqual(scheduler.schedule().num_spec_tokens_to_schedule, 15)
        self.assertEqual(len(request.spec_token_ids), 32)

    def test_verified_totals_are_independent_of_draft_depth(self):
        scheduler = object.__new__(TreeScheduler)
        scheduler.collect_stats = True
        scheduler.tree_shape = TreeShape(15, 32)
        scheduler.num_spec_tokens = scheduler.tree_shape.draft_node_budget

        stats = scheduler.make_spec_decoding_stats(
            None, num_draft_tokens=32, num_accepted_tokens=3, num_verified_tokens=20
        )
        assert stats is not None
        self.assertEqual(stats.num_draft_tokens, 32)
        self.assertEqual(stats.num_draft_tokens_per_pos, [1] * 15)
        scheduler.make_spec_decoding_stats(stats, num_draft_tokens=4, num_accepted_tokens=0, num_verified_tokens=0)

        self.assertEqual(stats.num_drafts, 2)
        self.assertEqual(stats.num_draft_tokens, 36)
        self.assertEqual(stats.num_verified_tokens, 20)
        self.assertEqual(stats.num_accepted_tokens, 3)
        self.assertEqual(stats.num_draft_tokens_per_pos, [2] * 4 + [1] * 11)
        self.assertEqual(stats.num_verified_tokens_per_pos, [1] * 15)
        self.assertEqual(stats.num_accepted_tokens_per_pos, [1] * 3 + [0] * 12)

    def test_disabled_stats_accept_positional_verified_count(self):
        scheduler = object.__new__(TreeScheduler)
        scheduler.collect_stats = False
        scheduler.tree_shape = TreeShape(15, 32)
        scheduler.num_spec_tokens = scheduler.tree_shape.draft_node_budget
        self.assertIsNone(scheduler.make_spec_decoding_stats(None, 32, 3, 20))
