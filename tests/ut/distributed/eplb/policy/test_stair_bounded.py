# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import itertools
import unittest
from typing import Any
from unittest import mock

import numpy as np
from numpy import typing as npt

from vllm_ascend import ascend_config
from vllm_ascend.distributed.eplb.policy import stair


class TestStairBoundedPlanning(unittest.TestCase):
    def _ratios(self, plan: stair.StairPlan) -> np.ndarray:
        """Require the before/after mean and p95 ratios for every layer."""
        if plan.imbalance_ratios is None:
            self.fail("The planner did not report imbalance ratios")
        return plan.imbalance_ratios

    def _plan(
        self,
        current: np.ndarray,
        loads: npt.ArrayLike,
        limit: int = 1,
        cross_limit: int = 0,
        counts: np.ndarray | None = None,
        nodes: np.ndarray | None = None,
        **config: Any,
    ) -> tuple[stair.StairPlan, np.ndarray]:
        """Check sources, transfer limits and ratios. Return the plan and its remote-slot mask."""
        if nodes is None:
            nodes = np.full(len(current), 3, dtype=np.int64)
        samples = np.atleast_2d(loads)[:, None, :]
        original = current.copy()
        plan = stair.StairEplbPolicy.plan_rebalance(
            samples,
            current[None],
            np.array([np.nan]),
            nodes,
            ascend_config.StairConfig(rank_transfer_limit=limit, cross_node_transfer_limit=cross_limit, **config),
            sample_counts=counts,
        )
        np.testing.assert_array_equal(current, original)
        stair.StairEplbPolicy.validate_plan(original[None], plan, samples.shape[-1], nodes, limit, cross_limit)
        src, slots = plan.source_rank_ids[0], plan.source_slot_ids[0]
        np.testing.assert_array_equal(original[src, slots], plan.rank_expert_ids[0])
        remote = src != np.arange(len(current))[:, None]
        self.assertLessEqual(remote.sum(axis=1).max(), limit)
        sent = np.bincount(src[remote], minlength=len(current))
        self.assertLessEqual(sent.max(), limit)
        before, p95, after, predicted_p95 = self._ratios(plan)[0]
        self.assertLessEqual(after, before + 1e-12)
        self.assertLessEqual(predicted_p95, p95 + 1e-12)
        return plan, remote

    def test_perfect_balance_is_a_valid_anchor_for_the_next_window(self):
        current = np.arange(9).reshape(3, 3)
        loads = np.array([1, 1, 1, 1, 0, 0, 1, 1, 0])
        counts = np.array([20])
        plan, _ = self._plan(current, loads, counts=counts)
        # Three equal rank loads of 0.1 can round below one after normalization.
        self.assertEqual(plan.predicted_mean_ratios[0], 1.0)
        next_plan = stair.StairEplbPolicy.plan_rebalance(
            loads[None, None],
            plan.rank_expert_ids,
            plan.predicted_mean_ratios,
            np.zeros(3, dtype=np.int64),
            ascend_config.StairConfig(rank_transfer_limit=1, cross_node_transfer_limit=0),
            sample_counts=counts,
        )
        np.testing.assert_array_equal(next_plan.rank_expert_ids, plan.rank_expert_ids)

    def test_only_improving_layers_with_non_regressing_p95_move(self):
        loads = np.tile([[0, 0, 0, 0], [1, 1, 1, 1], [4, 3, 2, 1], [1, 1, 1, 1], [1, 1, 2, 2]], (3, 1, 1))
        # Either swap improves the last layer's mean but makes its worst step worse.
        loads[-1, -1] = [1, 5, 2, 2]
        current = np.tile([[0, 1], [2, 3]], (5, 1, 1))
        anchors = np.array([np.nan, 1.0, 1.0, np.nan, np.nan])
        plan = stair.StairEplbPolicy.plan_rebalance(
            loads, current, anchors, np.array([0, 0]), ascend_config.StairConfig(rank_transfer_limit=1)
        )

        changed = np.isfinite(plan.predicted_mean_ratios)
        np.testing.assert_array_equal(changed, [False, False, True, False, False])
        np.testing.assert_array_equal(plan.rank_expert_ids[~changed], current[~changed])
        ratios = self._ratios(plan)
        np.testing.assert_array_equal(ratios[~changed, :2], ratios[~changed, 2:])
        self.assertLess(ratios[2, 2], ratios[2, 0])

    def test_small_rank_budget_skips_global_search(self):
        current = np.arange(8).reshape(4, 2)
        for nodes in (None, np.array([3, 3, 9, 9])):
            with (
                self.subTest(nodes=nodes),
                mock.patch.object(stair.StairEplbPolicy, "incremental_replica_candidates", side_effect=AssertionError),
            ):
                plan, _ = self._plan(current, np.arange(8), limit=1, cross_limit=1, nodes=nodes)
                ratios = self._ratios(plan)[0]
                self.assertLess(ratios[2], ratios[0])

    def test_incremental_swaps_use_weighted_rank_risk(self):
        current = np.array([[0, 1], [2, 3]])
        # With three quiet steps and one spike, grouping 0 with 2 gives a peak
        # risk of 22 + 4*z, but p95 rises to 1.40 and vetoes that swap.
        # Grouping 0 with 3 cancels the fluctuations and keeps the peak at 25.
        for quiet_steps, spike_scale, quantile, expected in (
            (3, 1, 0.75, 1.35),
            (3, 1, 0.95, 1.25),
            (2, 1, 0.72, 1.25),  # Sample std gives 25.36, population std only 24.86.
            (3, 2, 0.75, 1.25),  # Scaling one bin changes risk even though its load ratios stay the same.
        ):
            with self.subTest(quiet_steps=quiet_steps, spike_scale=spike_scale, quantile=quantile):
                counts = np.array([quiet_steps, 1])
                sums = np.array([[16, 11, 4, 9], [20, 7, 8, 5]]) * np.array([[quiet_steps], [spike_scale]])
                plan, _ = self._plan(current, sums, counts=counts, load_risk_quantile=quantile)
                np.testing.assert_allclose(self._ratios(plan)[0], [1.35, 1.35, expected, expected])

    def test_incremental_swap_scores_each_rank_before_taking_the_maximum(self):
        current = np.array([[0, 1], [2, 3]])
        # Grouping 0 with 2 alternates rank loads between 24 and 16.
        # Each rank's risk is 20 + z * sqrt(32), even though the peak stays
        # at 24. At the higher quantile, grouping 0 with 3 wins at a steady 26.
        loads = [[19, 9, 5, 7], [15, 13, 1, 11]]
        for quantile, expected in ((0.75, 1.2), (0.95, 1.3)):
            with self.subTest(quantile=quantile):
                plan, _ = self._plan(current, loads, load_risk_quantile=quantile)
                np.testing.assert_allclose(self._ratios(plan)[0], [1.4, 1.4, expected, expected])

    def test_incremental_replica_choice_uses_rank_risk(self):
        current = np.array([[0, 1], [0, 2]])
        # Retiring a copy of 0 lets us split either 2 or 1. Splitting 2 gives
        # peak risk 4.25 + z * 1.061. Splitting 1 keeps the busiest rank at 5.5.
        for quantile, split in ((0.75, 2), (0.95, 1)):
            with self.subTest(quantile=quantile):
                plan, _ = self._plan(current, [[2, 1, 5], [2, 3, 4]], load_risk_quantile=quantile)
                counts = np.bincount(plan.rank_expert_ids.ravel())
                self.assertEqual(counts[split], 2)
                self.assertEqual(counts[0], 1)

    def test_incremental_risk_handles_empty_bins(self):
        current = np.array([[0, 1], [2, 3]])
        # Two idle steps count as balanced. The active step goes from 1.4 to 1.
        with np.errstate(divide="raise", invalid="raise"):
            plan, _ = self._plan(current, [[0, 0, 0, 0], [4, 3, 2, 1]], counts=np.array([2, 1]))
        np.testing.assert_allclose(self._ratios(plan)[0], [(2 + 1.4) / 3, 1.4, 1.0, 1.0])

    def test_retry_unprofitable_pair_when_neither_pair_can_move(self):
        current = np.arange(8).reshape(4, 2)
        loads = np.array([5, 0, 5, 1, 9, 2, 2, 2])
        # Neither (2, 3) nor (0, 1) can improve. Pairing 2 with 0 lowers the peak.
        plan, remote = self._plan(current, loads, limit=1)
        self.assertEqual(loads[plan.rank_expert_ids[0]].sum(axis=1).max(), 9)
        self.assertEqual(remote.sum(), 2)
        np.testing.assert_allclose(self._ratios(plan)[0, 2:], 9 / 6.5)

    def test_retry_unprofitable_pair_before_another_pair_claims_a_better_partner(self):
        current = np.arange(8).reshape(4, 2)
        loads = np.array([5, 0, 6, 1, 9, 2, 2, 2])
        # After (2, 3) fails, try (2, 0) before (0, 1) can use rank 0 and the
        # shared transfer allowance. Balancing (0, 1) at 6 each leaves the peak at 11.
        for nodes in (None, np.array([0, 1, 1, 0])):
            with self.subTest(nodes=nodes):
                plan, remote = self._plan(current, loads, limit=1, cross_limit=1, nodes=nodes)
                self.assertEqual(loads[plan.rank_expert_ids[0]].sum(axis=1).max(), 9)
                self.assertEqual(remote.sum(), 2)
                np.testing.assert_allclose(self._ratios(plan)[0, 2:], 9 / 6.75)

    def test_cross_node_budget_is_shared_across_pairs_and_passes(self):
        current = np.arange(16).reshape(4, 4)
        nodes = np.array([3, 3, 9, 9])
        loads: np.ndarray = np.repeat([10, 8, 2, 0], 4)
        # Each pass could swap both pairs across nodes. Once the budget runs
        # out, the remaining passes can still improve the balance locally.
        for cross_limit, peak in ((0, 36), (1, 32), (2, 28), (-1, 20)):
            with self.subTest(cross_limit=cross_limit):
                plan, _ = self._plan(current, loads, limit=2, cross_limit=cross_limit, nodes=nodes)
                self.assertAlmostEqual(plan.predicted_mean_ratios[0], peak / 20)

    def test_one_way_copies_use_directional_node_budgets(self):
        # Rank 0 copies to 1. Rank 3 can then copy to 2 in the reverse direction,
        # but cannot send from node 3 again or send to node 9 again.
        current = np.array([[0, 1, 2], [6, 7, 8], [6, 7, 9], [3, 4, 5]])
        loads = [14, 0, 0, 10, 0, 0, 0, 0, 0, 1]
        for nodes, senders in (([3, 9, 3, 9], [0, 3]), ([3, 9, 11, 3], [0]), ([3, 9, 9, 11], [0])):
            with self.subTest(nodes=nodes):
                plan, remote = self._plan(current, loads, cross_limit=1, nodes=np.array(nodes))
                np.testing.assert_array_equal(plan.source_rank_ids[0][remote], senders)

    def test_tied_swaps_keep_pair_and_slot_order_across_passes(self):
        current = np.arange(20).reshape(5, 4)
        loads: np.ndarray = np.repeat([8, 8, 0, 0, 4], 4)
        plan, _ = self._plan(current, loads, limit=2)

        # Pair 0 with 2 and 1 with 3. The second pass must skip the exchanged first slot.
        expected = current.copy()
        expected[:4, :2] = current[[2, 3, 0, 1], :2]
        np.testing.assert_array_equal(plan.rank_expert_ids[0], expected)
        self.assertEqual(self._ratios(plan)[0, 2], 1.0)

    def test_full_width_stops_only_after_an_accepted_plan_meets_the_target(self):
        current = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [6, 7, 8]])
        loads = np.array([[78, 12, 5, 30, 46, 45, 40, 27, 16], [45, 15, 27, 33, 29, 47, 44, 16, 36]])
        spiky = np.array([[14, 20, 32, 29, 21, 29, 30, 42, 38], [23, 40, 6, 6, 30, 5, 38, 17, 44]])
        for samples, counts, threshold, attempts, expected in (
            # The first LPT attempt exceeds rank 0's send budget. Exchanges alone reach 0.892 balance.
            (loads, [1, 1], 0.88, 1, 1.12073),
            (loads, [1, 1], 0.90, 3, 1.09708),
            (loads, [1, 1], 0.91, 3, 1.09708),
            (loads, [1, 1], 0.94, 12, 1.09039),  # Exhaust the beam.
            (spiky, [9, 1], 0.85, 3, 1.09014),  # Earlier candidates improve the mean but regress p95.
        ):
            config = ascend_config.StairConfig(
                rank_transfer_limit=3, absolute_balance_threshold=threshold, replica_search_beam_size=12
            )
            with (
                self.subTest(threshold=threshold),
                mock.patch.object(
                    stair.StairEplbPolicy, "lpt_placement", wraps=stair.StairEplbPolicy.lpt_placement
                ) as lpt,
            ):
                plan = stair.StairEplbPolicy.plan_layer(
                    samples, np.array(counts), current, np.zeros(4, dtype=int), config
                )
                if plan is None:
                    self.fail("Expected an accepted layer plan")
                self.assertAlmostEqual(plan.predicted_imbalance.mean_ratio, expected, places=5)
                self.assertEqual(lpt.call_count, attempts)

    def test_recompute_other_holders_after_retiring_a_copy(self):
        # The first pair changes the share at rank 3. Ranks 1 and 3
        # initially had equal loads but can now benefit from a swap.
        current = np.array([[0, 1], [2, 3], [4, 5], [0, 1]])
        plan, _ = self._plan(current, [7, 11, 6, 3, 11, 6])
        self.assertAlmostEqual(self._ratios(plan)[0, 2], 23 / 22)

    def test_retire_alternative_replica_when_coldest_overloads_holder(self):
        current = np.array([[0, 1], [2, 3], [0, 4], [1, 5]])
        # Retiring 0 would push rank 2 from 9.5 to 10.5, above the old peak of 10.
        # Retiring 1 instead lets rank 0 split expert 2 without overloading rank 3.
        plan, _ = self._plan(current, [2, 4, 10, 0, 8.5, 5.5], nodes=np.array([0, 0, 1, 1]))
        np.testing.assert_array_equal(plan.rank_expert_ids[0], [[0, 2], [2, 3], [0, 4], [1, 5]])
        np.testing.assert_allclose(self._ratios(plan)[0, 2:], 9.5 / 7.5)

    def test_choose_best_retirement_even_when_coldest_has_gain(self):
        current = np.array([[0, 1], [2, 3], [0, 4], [1, 5]])
        # Retiring 0 lowers the affected peak from 10 to 9. Retiring 1 lowers
        # it to 8 and lets the second pair bring the final peak down to 7.
        plan, _ = self._plan(current, [2, 8, 10, 0, 3, 0], nodes=np.array([0, 0, 1, 1]))
        np.testing.assert_array_equal(plan.rank_expert_ids[0], [[0, 2], [2, 3], [1, 4], [1, 5]])
        np.testing.assert_allclose(self._ratios(plan)[0, 2:], 7 / 5.75)

    def test_retirement_batches_keep_the_best_gain_and_first_tied_slot(self):
        # Rank 0 can retire any of ten replicas to take half of expert 10's load.
        # Slots 8 and 9 can win in a later batch. A tie across batches keeps slot 0.
        current = np.array([np.arange(10), np.arange(10, 20), np.arange(10)])
        for replicas, slot in (([2] * 8 + [4, 4], 8), ([2] * 10, 0)):
            with self.subTest(replicas=replicas):
                loads = replicas + [100] + [0] * 9
                plan, _ = self._plan(current, loads, nodes=np.array([0, 0, 1]))
                expected = current.copy()
                expected[0, slot] = 10
                np.testing.assert_array_equal(plan.rank_expert_ids[0], expected)

    def test_batched_risk_preserves_small_residuals_after_cancellation(self):
        # Squaring before adding loses the unit residual in two different batch rows.
        left = np.array([[[3, 1e8, 1], [4, 0, 3]], [[5, 0, 2], [6, -1e8, 1]]])
        right = np.array([[1, 1e8, 0], [2, -1e8, 0]])
        combined = left[:, :, None, :] + right
        expected = combined[..., 0] + np.linalg.norm(combined[..., 1:], axis=-1)
        np.testing.assert_allclose(stair.StairEplbPolicy._combined_risk(left, right), expected, rtol=1e-14)

    def test_equal_load_pair_can_reduce_other_holders_peak(self):
        current = np.array([[0, 1], [0, 2], [2, 3], [2, 4]])
        # Both local pairs have zero distance. Copying 2 from rank 1 to rank 0
        # changes [8, 8, 12, 12] to [10.5, 8.5, 10.5, 10.5] without crossing nodes.
        plan, _ = self._plan(current, [4, 6, 18, 6, 6], nodes=np.array([0, 0, 1, 1]))
        np.testing.assert_array_equal(plan.rank_expert_ids[0], [[2, 1], [0, 2], [2, 3], [2, 4]])
        np.testing.assert_allclose(self._ratios(plan)[0], [1.2, 1.2, 1.05, 1.05])

    def test_skip_replica_search_when_all_rank_traces_are_equal(self):
        current = np.array([[0, 1], [0, 2], [0, 3], [0, 4]])
        # Loads vary across bins, but every rank has the same trace and a spare copy.
        loads = [[4, 1, 1, 1, 1], [8, 3, 3, 3, 3]]
        policy = stair.StairEplbPolicy
        with mock.patch.object(policy, "_best_exchange", wraps=policy._best_exchange) as best:
            plan, _ = self._plan(current, loads)
        np.testing.assert_array_equal(plan.rank_expert_ids[0], current)
        best.assert_not_called()

    def test_split_hot_expert_and_return_a_different_expert(self):
        # Each hot rank has a 12 and a spare. Each cold rank has two 3s.
        # Splitting 12 alone yields 6:12. Returning a 3 in place of the
        # spare yields 9:9. With R=1 each pair can do both in this round.
        for pairs in (4, 8):
            with self.subTest(pairs=pairs):
                hot, zero, spare, first, second = np.arange(5 * pairs).reshape(5, pairs)
                hot_ranks = np.column_stack((hot, zero, spare))
                cold_ranks = np.column_stack((first, second, spare))
                current = np.vstack((hot_ranks, cold_ranks))
                loads: np.ndarray = np.repeat([12, 0, 0, 3, 3], pairs)
                plan, remote = self._plan(current, loads)
                copies = np.bincount(plan.rank_expert_ids.ravel())
                np.testing.assert_array_equal(copies[hot], 2)
                np.testing.assert_array_equal(copies[spare], 1)
                np.testing.assert_array_equal(remote.sum(axis=1), 1)
                self.assertAlmostEqual(self._ratios(plan)[0, 2], 1.0)

    def test_multiple_one_way_copies_when_hot_senders_have_no_spares(self):
        # The only extras are on the receiving half of the node. A source
        # cannot retire either of its two unique experts to accept a return.
        for pairs in (4, 8):
            with self.subTest(pairs=pairs):
                hot, zero = np.arange(2 * pairs).reshape(2, pairs)
                cold = np.tile([2 * pairs, 2 * pairs + 1], (pairs, 1))
                current = np.vstack((np.column_stack((hot, zero)), cold))
                loads = np.zeros(2 * pairs + 2)
                loads[hot] = 12
                plan, remote = self._plan(current, loads)
                np.testing.assert_array_equal(np.bincount(plan.rank_expert_ids.ravel())[hot], 2)
                self.assertFalse(remote[:pairs].any())
                np.testing.assert_array_equal(remote[pairs:].sum(axis=1), 1)
                self.assertAlmostEqual(self._ratios(plan)[0, 2], 1.0)

    def test_random_weighted_windows_preserve_limits_and_prior_candidates(self):
        rng = np.random.default_rng(6381)
        for ranks, width, extras in ((5, 6, 3), (8, 7, 16), (4, 6, 8)):
            experts = ranks * width - extras
            for case in range(3):
                current: np.ndarray = np.arange(ranks * width).reshape(ranks, width) % experts
                for rank in current:
                    rng.shuffle(rank)
                counts = rng.integers(1, 9, size=9)
                sums = rng.integers(0, 20, size=(len(counts), experts)) * counts[:, None]
                sums[:, rng.choice(experts, size=3, replace=False)] *= 20
                sums[0] = 0
                previous = np.inf
                for limit in (1, 2, 3, 5):
                    with self.subTest(ranks=ranks, case=case, limit=limit):
                        reference, _ = self._plan(current, sums, limit, cross_limit=0, counts=counts)
                        for cross_limit in (2, -1):
                            plan, _ = self._plan(current, sums, limit, cross_limit, counts)
                            for name in ("rank_expert_ids", "source_rank_ids", "source_slot_ids", "imbalance_ratios"):
                                np.testing.assert_array_equal(getattr(plan, name), getattr(reference, name))
                        score = float(self._ratios(reference)[0, 2])
                        self.assertLessEqual(score, previous + 1.01e-9)
                        previous = score

    def test_batched_lpt_requires_both_transfer_limits_to_be_unlimited(self):
        current = np.array([[0, 1, 2], [3, 4, 0]])
        samples = np.array([[0.0, 1.0, 0.0, 3.0, 16.0]])
        # A finite cross-node limit alone still requires checking migration sources.
        for rank_limit, cross_limit, threshold, attempts in (
            (-1, 0, 0.9, 4),
            (-1, 1, 0.9, 4),
            (3, -1, 0.9, 1),
            (3, 1, 0.9, 1),
            (3, 1, 1 / 1.1, 4),  # Equality still triggers rebalancing, so keep searching.
        ):
            config = ascend_config.StairConfig(
                rank_transfer_limit=rank_limit,
                cross_node_transfer_limit=cross_limit,
                absolute_balance_threshold=threshold,
            )
            with (
                self.subTest(rank_limit=rank_limit, cross_limit=cross_limit, threshold=threshold),
                mock.patch.object(stair.StairEplbPolicy, "_batched_lpt_placements_unlimited") as batch,
                mock.patch.object(
                    stair.StairEplbPolicy, "lpt_placement", wraps=stair.StairEplbPolicy.lpt_placement
                ) as scalar,
            ):
                stair.StairEplbPolicy.plan_layer(samples, np.array([1]), current, np.array([0, 1]), config)
                self.assertEqual(scalar.call_count, attempts)
                batch.assert_not_called()

    def test_weighted_p95_roundoff_does_not_block_mean_improvement(self):
        # Four bins out of 64 determine p95. Summing per-rank means in a
        # different order used to overstate a tied p95 by one float64 ULP.
        counts = np.diff(np.arange(65) * 1000 // 64)
        sums = counts[:, None] * np.array([4, 10, 4, 1, 14, 11, 7, 7, 13])
        sums[[0, 2, 5, 8]] = [66, 121, 63, 182, 240, 216, 108, 147, 240]
        current = np.arange(9).reshape(3, 3)
        plan, _ = self._plan(current, sums, 1, counts=counts)
        before, p95, after, predicted_p95 = self._ratios(plan)[0]
        self.assertLess(after, before)
        self.assertLessEqual(predicted_p95, p95 + 1e-12)


class TestStairSingleNodeSources(unittest.TestCase):
    @staticmethod
    def _assign(current: np.ndarray, target: np.ndarray, limit: int, cross_limit: int = 0) -> np.ndarray | None:
        """Reverse the replica lists to test independence from input order."""
        sources = [np.where(current == expert)[0].tolist()[::-1] for expert in range(int(current.max()) + 1)]
        return stair.StairEplbPolicy._migration_sources(
            current, target, limit, cross_limit, sources, np.full(len(current), 7)
        )

    def test_earliest_demand_gets_lowest_feasible_rank(self):
        current = np.array([[0, 1, 2], [0, 3, 4], [1, 2, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14]])
        target = np.full_like(current, -1)
        target[3:, 0] = [0, 1, 2]
        # Sender 0 must be saved for the two later demands with choices {0, 2}.
        sources = self._assign(current, target, 1)
        if sources is None:
            self.fail("Expected a feasible sender for every demand")
        np.testing.assert_array_equal(sources[3:, 0], [1, 0, 2])

    def test_missing_source_and_sender_or_receiver_overflow(self):
        current = np.array([[0, 1], [2, 3], [4, 6]])
        for demands in ([(0, 0, 5)], [(1, 0, 0), (2, 0, 1)], [(1, 0, 0), (1, 1, 4)]):
            with self.subTest(demands=demands):
                target = np.full_like(current, -1)
                for dst, slot, expert in demands:
                    target[dst, slot] = expert
                self.assertIsNone(self._assign(current, target, 1))

    def test_many_demands_do_not_need_one_stack_frame_each(self):
        for distinct in (8, 16):
            with self.subTest(distinct=distinct):
                current: np.ndarray = np.arange(16 * 70).reshape(16, 70) % (distinct * 70)
                sources = self._assign(current, np.roll(current, 1, axis=0), 70)
                # Send from each lower-numbered rank until it has exhausted its budget.
                expected = np.roll(np.arange(16).reshape(-1, distinct), 1, axis=1).ravel()
                np.testing.assert_array_equal(sources, expected[:, None].repeat(70, axis=1))

    def test_small_random_assignments_match_first_feasible_product(self):
        rng = np.random.default_rng(503)
        for _ in range(64):
            current = np.array([rng.choice(5, 2, replace=False) for _ in range(4)])
            experts = np.unique(current)
            target = np.array([rng.choice(experts, 2, replace=False) for _ in range(4)])
            limit = int(rng.integers(1, 3))
            retained = (target[:, :, None] == current[:, None, :]).any(axis=2)
            demands = np.argwhere(~retained)
            options = [np.where(current == target[dst, slot])[0] for dst, slot in demands]
            expected = None
            if np.all((~retained).sum(axis=1) <= limit):
                for assignment in itertools.product(*options):
                    if all(assignment.count(rank) <= limit for rank in range(4)):
                        expected = np.broadcast_to(np.arange(4)[:, None], target.shape).copy()
                        expected[~retained] = assignment
                        break
            actual = self._assign(current, target, limit)
            if expected is None:
                self.assertIsNone(actual)
            else:
                np.testing.assert_array_equal(actual, expected)

    def test_unlimited_and_multi_node_paths_bypass_local_matching(self):
        current = np.array([[0], [0], [1], [2]])
        target = np.array([[-1], [-1], [0], [0]])
        with mock.patch.object(stair.StairEplbPolicy, "_match_local_sources", side_effect=AssertionError):
            unlimited = self._assign(current, target, -1, -1)
            local = self._assign(current, target, -1, 0)
            if unlimited is None or local is None:
                self.fail("Expected sources for both unlimited rank cases")
            np.testing.assert_array_equal(unlimited[:, 0], [-1, -1, 0, 1])
            np.testing.assert_array_equal(local[:, 0], [-1, -1, 0, 0])
            result = stair.StairEplbPolicy._migration_sources(
                current, target, 1, 0, [[0, 1], [2], [3]], np.array([0, 1, 1, 0])
            )
            if result is None:
                self.fail("Expected a feasible multi-node assignment")
            np.testing.assert_array_equal(result[:, 0], [-1, -1, 1, 0])

    def test_lpt_placement_discards_infeasible_incoming_demand(self):
        # Rejecting one source-infeasible choice must undo its demand even under python -O.
        placement = stair.StairEplbPolicy.lpt_placement(
            np.array([10, 3, 11, 19, 7, 3]),
            np.zeros(6),
            np.zeros((6, 6)),
            np.ones(6, dtype=np.int64),
            num_ranks=3,
            z_score=0.0,
            current_rank_expert_ids=np.arange(6).reshape(3, 2),
            rank_node_ids=np.zeros(3, dtype=np.int64),
            rank_transfer_limit=1,
            cross_node_transfer_limit=-1,
            backtrack_limit=0,
        )

        if placement is None:
            self.fail("Expected LPT to recover from an infeasible demand")
        np.testing.assert_array_equal(placement.rank_expert_ids, [[3, 1], [2, 5], [4, 0]])
