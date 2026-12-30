# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cloudpickle
import numpy as np
import torch
from vllm.distributed.eplb.policy import AbstractEplbPolicy
from vllm.distributed.eplb.policy_process import EplbPolicyProcess

from vllm_ascend.ascend_config import StairConfig
from vllm_ascend.distributed.eplb.policy import AscendEplbStats, PreparedLoadStats
from vllm_ascend.distributed.eplb.policy.stair import (
    PlacementImbalance,
    PlacementPlan,
    StairEplbPolicy,
    StairPlan,
    StairTarget,
)


def _complete_stair_plan():
    return StairPlan(
        rank_expert_ids=np.array([[[0, 3], [2, 1]]]),
        source_rank_ids=np.array([[[0, 1], [1, 0]]]),
        source_slot_ids=np.array([[[0, 1], [0, 1]]]),
        predicted_mean_ratios=np.array([1.0]),
        imbalance_ratios=np.array([[1.4, 1.5, 1.1, 1.2]]),
    )


def _worker_stats():
    return AscendEplbStats(
        torch.tensor([[[8.0, 7.0, 6.0, 5.0]]]),
        4,
        1,
        2,
        2,
        np.array([1]),
        0,
        None,
        np.array([0, 1]),
    )


class TestStairLoadStatistics(unittest.TestCase):
    def test_policy_implements_upstream_abstract_contract(self):
        self.assertTrue(issubclass(StairEplbPolicy, AbstractEplbPolicy))
        self.assertFalse(StairEplbPolicy.__abstractmethods__)

    @patch("vllm_ascend.distributed.eplb.policy.stair.get_eplb_group")
    def test_upstream_contract_flattens_complete_plan(self, get_eplb_group):
        policy = StairEplbPolicy(StairConfig())
        get_eplb_group.return_value.cpu_group.size.return_value = 2
        plan = _complete_stair_plan()
        with (
            patch.object(policy, "plan_sharded_rebalance", return_value=plan),
            patch.object(policy, "placement_imbalance", side_effect=AssertionError("parent recomputed metrics")),
        ):
            result = policy.rebalance_experts(
                torch.tensor([[8.0, 7.0, 6.0, 5.0]]),
                4,
                1,
                1,
                2,
                torch.tensor([[0, 1, 2, 3]]),
            )

        torch.testing.assert_close(result, torch.tensor([[0, 3, 2, 1]]))
        self.assertIsInstance(result, torch.Tensor)

    @patch("vllm_ascend.distributed.eplb.policy.stair.get_eplb_group")
    def test_worker_plan_prepare_and_execute_are_separate(self, get_eplb_group):
        policy = StairEplbPolicy(StairConfig())
        get_eplb_group.return_value.cpu_group.size.return_value = 2
        plan = _complete_stair_plan()
        stats = _worker_stats()
        with patch.object(policy, "plan_sharded_rebalance", return_value=plan) as planner:
            prepared = policy.prepare_worker_plan(stats, torch.tensor([[0, 1, 2, 3]]))
            planner.assert_not_called()
            result = policy.execute_worker_plan(prepared)

        planner.assert_called_once()
        self.assertIsInstance(result, StairTarget)
        torch.testing.assert_close(result.mapping, torch.tensor([[0, 3, 2, 1]]))
        self.assertIs(result.plan, plan)

    @patch("vllm_ascend.distributed.eplb.policy.stair.get_eplb_group")
    def test_prepare_worker_plan_rejects_invalid_input_locally(self, get_eplb_group):
        policy = StairEplbPolicy(StairConfig())
        get_eplb_group.return_value.cpu_group.size.return_value = 2
        stats = _worker_stats()
        with (
            patch.object(policy, "plan_sharded_rebalance") as planner,
            self.assertRaises(ValueError),
        ):
            policy.prepare_worker_plan(stats, torch.tensor([[0, 1, 2]]))
        planner.assert_not_called()

    @patch("vllm_ascend.distributed.eplb.policy.stair.get_eplb_group")
    def test_rebalance_forwards_prepared_stats(self, get_eplb_group):
        policy = StairEplbPolicy(StairConfig())
        get_eplb_group.return_value.cpu_group.size.return_value = 2
        current = np.array([[[0], [1]]])
        plan = StairPlan(
            rank_expert_ids=current.copy(),
            source_rank_ids=np.array([[[0], [1]]]),
            source_slot_ids=np.zeros_like(current),
            predicted_mean_ratios=np.array([np.nan]),
            imbalance_ratios=np.ones((1, 4)),
        )
        prepared = PreparedLoadStats(torch.tensor([[[4, 6]], [[9, 3]]]), np.array([2, 3]))
        with patch.object(policy, "plan_sharded_rebalance", return_value=plan) as planner:
            policy.rebalance_experts(prepared, 2, 1, 1, 2, torch.tensor([[0, 1]]))

        np.testing.assert_array_equal(planner.call_args.kwargs["sample_counts"], prepared.sample_counts)

    def test_compression_preserves_all_steps_as_weighted_bins(self):
        samples = np.arange(20).reshape(5, 2, 2)

        compressed, weights = StairEplbPolicy.compress_load_window(samples, 2)

        np.testing.assert_array_equal(weights, [2, 3])
        np.testing.assert_allclose(compressed[0], samples[:2].mean(axis=0))
        np.testing.assert_allclose(compressed[1], samples[2:].mean(axis=0))
        np.testing.assert_allclose(np.average(compressed, axis=0, weights=weights), samples.mean(axis=0))

    def test_policy_prepares_weighted_load_sums(self):
        policy = SimpleNamespace(
            config=StairConfig(load_window_bins=2),
            _load_bin_boundaries=StairEplbPolicy._load_bin_boundaries,
        )
        samples = torch.arange(20, dtype=torch.int32).reshape(5, 2, 2)

        prepared = StairEplbPolicy.prepare_local_load_stats(policy, samples)

        np.testing.assert_array_equal(prepared.sample_counts, [2, 3])
        torch.testing.assert_close(prepared.values[0], samples[:2].sum(dim=0, dtype=samples.dtype))
        torch.testing.assert_close(prepared.values[1], samples[2:].sum(dim=0, dtype=samples.dtype))

    @patch.object(StairEplbPolicy, "gated_layer_imbalance", return_value=None)
    def test_prepared_bin_sums_are_converted_to_weighted_means(self, gated_layer_imbalance):
        StairEplbPolicy.plan_rebalance(
            np.array([[[2.0, 4.0]], [[9.0, 3.0]]]),
            np.array([[[0], [1]]]),
            np.array([np.nan]),
            np.array([0, 0]),
            StairConfig(),
            sample_counts=np.array([2, 3]),
        )

        np.testing.assert_allclose(gated_layer_imbalance.call_args.args[0], [[1.0, 2.0], [3.0, 1.0]])
        np.testing.assert_array_equal(gated_layer_imbalance.call_args.args[1], [2, 3])

    def test_weighted_moments_use_covariance(self):
        samples = np.array([[1.0, 4.0], [3.0, 2.0]])
        weights = np.array([2, 1])
        expanded = np.repeat(samples, weights, axis=0)

        mean, variance, covariance = StairEplbPolicy.weighted_moments(samples, weights)

        np.testing.assert_allclose(mean, expanded.mean(axis=0))
        np.testing.assert_allclose(variance, expanded.var(axis=0, ddof=1))
        np.testing.assert_allclose(covariance, np.cov(expanded, rowvar=False))
        self.assertFalse(np.shares_memory(variance, covariance))

    def test_single_sample_has_zero_covariance(self):
        mean, variance, covariance = StairEplbPolicy.weighted_moments(np.array([[2.0, 3.0]]), np.array([1]))

        np.testing.assert_array_equal(mean, [2.0, 3.0])
        np.testing.assert_array_equal(variance, np.zeros(2))
        np.testing.assert_array_equal(covariance, np.zeros((2, 2)))

    def test_score_uses_mean_and_weighted_nearest_rank_p95(self):
        samples = np.array([[8.0, 0.0], [4.0, 4.0]])
        weights = np.array([1, 19])

        imbalance = StairEplbPolicy.placement_imbalance(samples, weights, np.array([[0], [1]]))

        self.assertEqual(imbalance.mean_ratio, 1.05)
        self.assertEqual(imbalance.p95_ratio, 1.0)

    def test_replica_counts_reject_invalid_placements(self):
        for placement in (np.array([[0, 0], [1, 2]]), np.array([[0], [1]])):
            with self.subTest(placement=placement), self.assertRaises(ValueError):
                StairEplbPolicy.placement_replica_counts(placement, 3)

    def test_expert_risk_uses_mean_and_variance(self):
        risk = StairEplbPolicy.expert_risk(np.array([1.0, 2.0]), np.array([4.0, 0.0]), 0.5)

        np.testing.assert_array_equal(risk, [2.0, 2.0])

    def test_layer_gate_skips_zero_load(self):
        result = StairEplbPolicy.gated_layer_imbalance(
            np.zeros((1, 2)), np.ones(1, dtype=np.int64), np.array([[0], [1]]), None, StairConfig()
        )

        self.assertIsNone(result)

    def test_layer_gate_accepts_first_nonzero_window(self):
        for anchor in (None, np.nan):
            with self.subTest(anchor=anchor):
                imbalance = StairEplbPolicy.gated_layer_imbalance(
                    np.array([[11.0, 9.0]]),
                    np.ones(1, dtype=np.int64),
                    np.array([[0], [1]]),
                    anchor,
                    StairConfig(),
                )

                self.assertIsNotNone(imbalance)
                self.assertEqual(imbalance.mean_ratio, 1.1)

    def test_layer_gate_accepts_relative_deterioration(self):
        imbalance = StairEplbPolicy.gated_layer_imbalance(
            np.array([[3.0, 2.0]]),
            np.ones(1, dtype=np.int64),
            np.array([[0], [1]]),
            1.1,
            StairConfig(absolute_balance_threshold=0.5),
        )

        self.assertIsNotNone(imbalance)
        self.assertEqual(imbalance.mean_ratio, 1.2)

    def test_layer_gate_accepts_absolute_imbalance(self):
        imbalance = StairEplbPolicy.gated_layer_imbalance(
            np.array([[3.0, 2.0]]),
            np.ones(1, dtype=np.int64),
            np.array([[0], [1]]),
            1.3,
            StairConfig(),
        )

        self.assertIsNotNone(imbalance)
        self.assertEqual(imbalance.mean_ratio, 1.2)

    def test_layer_gate_rejects_stable_balanced_layer(self):
        result = StairEplbPolicy.gated_layer_imbalance(
            np.array([[11.0, 9.0]]),
            np.ones(1, dtype=np.int64),
            np.array([[0], [1]]),
            1.1,
            StairConfig(),
        )

        self.assertIsNone(result)

    def test_replica_search_is_bounded_and_deterministic(self):
        kwargs = dict(
            num_stages=3,
            budget_radius=2,
            beam_size=4,
            candidate_score=lambda value: float(np.square(value - 2).sum()),
        )

        first = StairEplbPolicy.replica_candidates(np.array([8.0, 4.0, 2.0]), 6, 3, **kwargs)
        second = StairEplbPolicy.replica_candidates(np.array([8.0, 4.0, 2.0]), 6, 3, **kwargs)

        self.assertTrue(first)
        self.assertLessEqual(len(first), 4)
        self.assertEqual([item.tolist() for item in first], [item.tolist() for item in second])
        self.assertEqual(len({tuple(item) for item in first}), len(first))
        self.assertTrue(all(item.sum() == 6 and np.all((item >= 1) & (item <= 3)) for item in first))

    def test_replica_search_supports_zero_redundancy(self):
        candidates = StairEplbPolicy.replica_candidates(
            np.array([8.0, 4.0, 2.0]),
            3,
            3,
            num_stages=3,
            budget_radius=2,
            beam_size=4,
            candidate_score=lambda value: float(value.sum()),
        )

        self.assertEqual(len(candidates), 1)
        np.testing.assert_array_equal(candidates[0], [1, 1, 1])

    def test_replica_search_caps_each_expert_at_one_copy_per_rank(self):
        candidates = StairEplbPolicy.replica_candidates(
            np.array([8.0, 3.0]),
            6,
            3,
            num_stages=1,
            budget_radius=0,
            beam_size=1,
            candidate_score=lambda value: float(value.max()),
        )

        np.testing.assert_array_equal(candidates[0], [3, 3])

    def test_replica_search_covers_small_valid_topologies(self):
        for num_experts in range(1, 6):
            for num_ranks in range(1, 4):
                for total_slots in range(num_ranks, num_experts * num_ranks + 1, num_ranks):
                    if total_slots < num_experts:
                        continue
                    with self.subTest(
                        num_experts=num_experts,
                        num_ranks=num_ranks,
                        total_slots=total_slots,
                    ):
                        candidates = StairEplbPolicy.replica_candidates(
                            np.arange(num_experts, 0, -1),
                            total_slots,
                            num_ranks,
                            num_stages=4,
                            budget_radius=2,
                            beam_size=8,
                            candidate_score=lambda value: float(np.square(value).sum()),
                        )
                        self.assertTrue(candidates)
                        self.assertTrue(
                            all(
                                candidate.sum() == total_slots and np.all((candidate >= 1) & (candidate <= num_ranks))
                                for candidate in candidates
                            )
                        )

    def test_replica_search_scores_only_final_candidates(self):
        calls: list[tuple[object, ...]] = []

        def record_score(value: np.ndarray) -> float:
            calls.append(tuple(value))
            return float(np.square(value).sum())

        candidates = StairEplbPolicy.replica_candidates(
            np.arange(8.0, 0.0, -1.0),
            16,
            4,
            num_stages=4,
            budget_radius=4,
            beam_size=8,
            candidate_score=record_score,
        )

        self.assertEqual(len(calls), len(candidates))
        self.assertLessEqual(len(calls), 8)

    def test_replica_search_rejects_invalid_topology_and_controls(self):
        kwargs = dict(
            num_stages=2,
            budget_radius=1,
            beam_size=4,
            candidate_score=lambda value: float(value.sum()),
        )
        with self.assertRaises(ValueError):
            StairEplbPolicy.replica_candidates(np.ones(3), 4, 3, **kwargs)
        with self.assertRaises(ValueError):
            StairEplbPolicy.replica_candidates(np.ones(3), 6, 3, **(kwargs | {"budget_radius": 1.0}))

    def test_zero_radius_matches_greedy_replica_allocation(self):
        risk = np.array([8.0, 4.0, 2.0])
        expected = StairEplbPolicy._allocate_extra_replicas(risk, np.ones(3, dtype=np.int64), 3, 3, (0, 1, 2))

        candidates = StairEplbPolicy.replica_candidates(
            risk,
            6,
            3,
            num_stages=3,
            budget_radius=0,
            beam_size=4,
            candidate_score=lambda value: float(value.max()),
        )

        self.assertEqual(len(candidates), 1)
        np.testing.assert_array_equal(candidates[0], expected)

    def test_incremental_replica_candidates_start_from_current_counts(self):
        current = np.array([[0, 1], [0, 2]])
        candidates = StairEplbPolicy.incremental_replica_candidates(
            np.array([1.0, 8.0, 2.0]),
            current,
            num_ranks=2,
            max_replica_changes=1,
            num_stages=3,
            budget_radius=2,
            beam_size=8,
        )

        current_counts = np.array([2, 1, 1])
        self.assertTrue(any(np.array_equal(candidate, current_counts) for candidate in candidates))
        self.assertTrue(all(np.abs(candidate - current_counts).sum() <= 2 for candidate in candidates))

    def test_incremental_replica_candidates_keep_zero_redundancy_counts(self):
        current = np.array([[0, 1], [2, 3]])
        candidates = StairEplbPolicy.incremental_replica_candidates(
            np.array([8.0, 4.0, 2.0, 1.0]),
            current,
            num_ranks=2,
            max_replica_changes=2,
            num_stages=4,
            budget_radius=2,
            beam_size=8,
        )

        self.assertEqual(len(candidates), 1)
        np.testing.assert_array_equal(candidates[0], np.ones(4, dtype=np.int64))

    def test_lpt_placement_co_locates_negatively_correlated_experts(self):
        means = np.zeros(4)
        variances = np.ones(4)
        covariance = np.eye(4)
        covariance[0, 1] = covariance[1, 0] = -0.9

        placement = StairEplbPolicy.lpt_placement(
            means,
            variances,
            covariance,
            np.ones(4, dtype=np.int64),
            num_ranks=2,
            z_score=1.0,
            current_rank_expert_ids=np.array([[0, 1], [2, 3]]),
            rank_node_ids=np.zeros(2, dtype=np.int64),
            rank_transfer_limit=1,
            cross_node_transfer_limit=1,
            backtrack_limit=0,
        )

        np.testing.assert_array_equal(placement.rank_expert_ids, [[0, 1], [2, 3]])

    def test_lpt_placement_is_deterministic_and_preserves_replica_constraints(self):
        kwargs = dict(
            expert_means=np.array([8.0, 3.0, 1.0]),
            expert_variances=np.array([2.0, 1.0, 0.5]),
            expert_covariance=np.diag([2.0, 1.0, 0.5]),
            replica_counts=np.array([2, 1, 1]),
            num_ranks=2,
            z_score=0.5,
            current_rank_expert_ids=np.array([[0, 1], [0, 2]]),
            rank_node_ids=np.zeros(2, dtype=np.int64),
            rank_transfer_limit=1,
            cross_node_transfer_limit=1,
            backtrack_limit=0,
        )

        first = StairEplbPolicy.lpt_placement(**kwargs)
        second = StairEplbPolicy.lpt_placement(**kwargs)

        np.testing.assert_array_equal(first.rank_expert_ids, second.rank_expert_ids)
        np.testing.assert_array_equal(first.source_rank_ids, second.source_rank_ids)
        np.testing.assert_array_equal(first.source_slot_ids, second.source_slot_ids)
        self.assertTrue(all(len(set(rank)) == len(rank) for rank in first.rank_expert_ids.tolist()))
        np.testing.assert_array_equal(StairEplbPolicy.placement_replica_counts(first.rank_expert_ids, 3), [2, 1, 1])

    def test_lpt_placement_rejects_invalid_covariance_shape(self):
        with self.assertRaises(ValueError):
            StairEplbPolicy.lpt_placement(
                np.ones(2),
                np.ones(2),
                np.ones((2, 3)),
                np.ones(2, dtype=np.int64),
                2,
                0.5,
                current_rank_expert_ids=np.array([[0], [1]]),
                rank_node_ids=np.zeros(2, dtype=np.int64),
                rank_transfer_limit=1,
                cross_node_transfer_limit=1,
                backtrack_limit=0,
            )

    def test_lpt_placement_rejects_uneven_rank_capacity(self):
        with self.assertRaises(ValueError):
            StairEplbPolicy.lpt_placement(
                np.ones(2),
                np.ones(2),
                np.eye(2),
                np.array([1, 2]),
                2,
                0.5,
                current_rank_expert_ids=np.array([[0], [1]]),
                rank_node_ids=np.zeros(2, dtype=np.int64),
                rank_transfer_limit=1,
                cross_node_transfer_limit=1,
                backtrack_limit=0,
            )

    def test_lpt_placement_rejects_invalid_rank_nodes(self):
        with self.assertRaisesRegex(ValueError, "rank_node_ids"):
            StairEplbPolicy.lpt_placement(
                np.ones(2),
                np.ones(2),
                np.eye(2),
                np.ones(2, dtype=np.int64),
                2,
                0.5,
                current_rank_expert_ids=np.array([[0], [1]]),
                rank_node_ids=np.array([0]),
                rank_transfer_limit=1,
                cross_node_transfer_limit=1,
                backtrack_limit=0,
            )

    def test_plan_layer_rejects_invalid_rank_nodes_with_unlimited_transfers(self):
        with self.assertRaisesRegex(ValueError, "rank_node_ids"):
            StairEplbPolicy.plan_layer(
                np.ones((1, 3)), np.array([1]), np.array([[0, 2], [0, 1]]), np.array([0, -1]), StairConfig()
            )

    def test_migration_sources_enforce_rank_transfer_limit(self):
        current = np.array([[0, 1], [2, 3], [4, 5]])
        target = np.array([[2, 3], [0, 4], [1, 5]])
        expert_sources = [np.flatnonzero(np.any(current == expert, axis=1)).tolist() for expert in range(6)]
        node_ids: np.ndarray = np.zeros(3, dtype=np.int64)

        self.assertIsNone(StairEplbPolicy._migration_sources(current, target, 1, 1, expert_sources, node_ids))
        sources = StairEplbPolicy._migration_sources(current, target, 2, 1, expert_sources, node_ids)

        np.testing.assert_array_equal(sources, [[1, 1], [0, 2], [0, 2]])
        np.testing.assert_array_equal(
            StairEplbPolicy._migration_sources(current, target, -1, 1, expert_sources, node_ids),
            sources,
        )

    def test_migration_sources_reassign_earlier_demand(self):
        current = np.array([[2, 4], [3, 5], [0, 1], [0, 6]])
        partial_target = np.full_like(current, -1)
        partial_target[0, 0] = 0
        partial_target[1, 0] = 1
        expert_sources = [np.flatnonzero(np.any(current == expert, axis=1)).tolist() for expert in range(7)]

        sources = StairEplbPolicy._migration_sources(
            current, partial_target, 1, 1, expert_sources, np.zeros(4, dtype=np.int64)
        )

        self.assertEqual(sources[0, 0], 3)
        self.assertEqual(sources[1, 0], 2)

    def test_migration_sources_enforce_cross_node_limit(self):
        current = np.array([[0], [1], [2], [3]])
        target = np.array([[2], [3], [0], [1]])
        expert_sources = [[expert] for expert in range(4)]
        node_ids = np.array([0, 0, 1, 1])

        self.assertIsNone(StairEplbPolicy._migration_sources(current, target, 1, 1, expert_sources, node_ids))
        sources = StairEplbPolicy._migration_sources(current, target, 1, 2, expert_sources, node_ids)

        np.testing.assert_array_equal(sources, [[2], [3], [0], [1]])
        np.testing.assert_array_equal(
            StairEplbPolicy._migration_sources(current, target, 1, -1, expert_sources, node_ids),
            sources,
        )

    def test_migration_sources_allow_disabling_cross_node_transfers(self):
        current = np.array([[0], [1]])
        target = np.array([[1], [0]])
        expert_sources = [[0], [1]]

        self.assertIsNone(StairEplbPolicy._migration_sources(current, target, 1, 0, expert_sources, np.array([0, 1])))

    def test_migration_sources_scale_with_unlimited_budgets(self):
        current = np.arange(42).reshape(42, 1)
        current[33:41] = 0
        current[0] = 1
        target = np.full_like(current, -1)
        target[:32] = 0
        target[41] = 1
        expert_sources = [np.where(current == expert)[0].tolist() for expert in range(42)]
        node_ids: np.ndarray = np.zeros(42, dtype=np.int64)
        node_ids[41] = 1

        sources = StairEplbPolicy._migration_sources(current, target, -1, -1, expert_sources, node_ids)

        np.testing.assert_array_equal(sources[:32, 0], np.tile(np.arange(33, 41), 4))
        self.assertEqual(sources[41, 0], 0)

    def test_migration_sources_follow_multi_hop_augmenting_path(self):
        current = np.array([[3, 4, 5], [0, 2, 6], [0, 1, 7], [1, 8, 9]])
        partial_target = np.full_like(current, -1)
        partial_target[0, 0] = 0
        partial_target[1, 0] = 1
        partial_target[2, 0] = 2
        expert_sources = [np.where(current == expert)[0].tolist() for expert in range(10)]

        sources = StairEplbPolicy._migration_sources(
            current, partial_target, 1, 1, expert_sources, np.zeros(4, dtype=np.int64)
        )

        np.testing.assert_array_equal(sources[:3, 0], [2, 3, 1])

    def test_minimum_cost_sources_prefer_same_node_then_lowest_rank(self):
        current = np.array([[1], [0], [0]])
        target = np.array([[0], [-1], [-1]])
        expert_sources = [[1, 2], [0]]

        same_node = StairEplbPolicy._migration_sources(current, target, 1, 1, expert_sources, np.array([0, 1, 0]))
        tied = StairEplbPolicy._migration_sources(current, target, 1, 1, expert_sources, np.zeros(3, dtype=np.int64))

        self.assertEqual(same_node[0, 0], 2)
        self.assertEqual(tied[0, 0], 1)

    def test_minimum_cost_sources_preserve_global_topology_optimum(self):
        current = np.array([[2, 6], [3, 7], [0, 1], [0, 4], [1, 5]])
        target = np.full_like(current, -1)
        target[0, 0] = 0
        target[1, 0] = 1
        expert_sources = [np.where(current == expert)[0].tolist() for expert in range(8)]

        sources = StairEplbPolicy._migration_sources(current, target, 1, 1, expert_sources, np.array([0, 0, 0, 0, 1]))

        # Taking rank 2 for expert 0 would force expert 1 to cross nodes.
        np.testing.assert_array_equal(sources[:2, 0], [3, 2])

    def test_lpt_placement_aligns_slots_with_topology_aware_sources(self):
        current = np.array([[2, 0], [1, 0], [3, 1]])
        placement = StairEplbPolicy.lpt_placement(
            np.zeros(4),
            np.zeros(4),
            np.zeros((4, 4)),
            np.array([2, 2, 1, 1]),
            num_ranks=3,
            z_score=0.0,
            current_rank_expert_ids=current,
            rank_node_ids=np.array([0, 1, 0]),
            rank_transfer_limit=1,
            cross_node_transfer_limit=1,
            backtrack_limit=0,
        )

        self.assertIsNotNone(placement)
        np.testing.assert_array_equal(placement.rank_expert_ids, [[1, 0], [1, 0], [3, 2]])
        np.testing.assert_array_equal(placement.source_rank_ids, [[2, 0], [1, 1], [2, 0]])
        np.testing.assert_array_equal(placement.source_slot_ids, [[1, 1], [0, 1], [0, 0]])

    def test_lpt_variance_scales_by_replica_count(self):
        variance, scale = StairEplbPolicy._updated_rank_variance(
            expert=1,
            rank_experts=np.array([0]),
            current_variance=1.0,
            current_scale=1.0,
            expert_variances=np.array([4.0, 9.0]),
            expert_covariance=np.array([[4.0, 6.0], [6.0, 9.0]]),
            replica_counts=np.array([2, 3]),
        )

        self.assertEqual(variance, 4.0)
        self.assertEqual(scale, 4.0)

    def test_lpt_placement_backtracks_from_greedy_dead_end(self):
        means = np.array([100.0, 6.0, 5.0, 4.0, 3.0, 2.0, 3.0])
        current = np.array([[0, 1, 6], [2, 3, 6], [4, 5, 6]])
        kwargs = dict(
            expert_means=means,
            expert_variances=np.zeros(7),
            expert_covariance=np.zeros((7, 7)),
            replica_counts=np.array([1, 1, 1, 1, 1, 1, 3]),
            num_ranks=3,
            z_score=0.0,
            current_rank_expert_ids=current,
            rank_node_ids=np.zeros(3, dtype=np.int64),
            rank_transfer_limit=1,
            cross_node_transfer_limit=1,
        )

        # Greedy choices fill one rank too early, leaving no three distinct
        # ranks for the final expert even though a valid placement exists.
        self.assertIsNone(StairEplbPolicy.lpt_placement(**kwargs, backtrack_limit=1))
        placement = StairEplbPolicy.lpt_placement(**kwargs, backtrack_limit=2)

        self.assertIsNotNone(placement)
        for dst_rank, target_experts in enumerate(placement.rank_expert_ids):
            for slot, expert in enumerate(target_experts):
                self.assertIn(expert, current[placement.source_rank_ids[dst_rank, slot]])
            for src_rank in range(3):
                if src_rank != dst_rank:
                    self.assertLessEqual(np.sum(placement.source_rank_ids[dst_rank] == src_rank), 1)

    def test_lpt_placement_accepts_valid_covariance_with_strong_cancellation(self):
        deviations = np.array([-0.04, -0.01, 0.03, -0.15, 0.20, 43.74, 0.18, -43.95])
        center = np.full(8, 44.95)
        samples = np.stack([center + deviations, center - deviations])
        means, variances, covariance = StairEplbPolicy.weighted_moments(samples, np.ones(2, dtype=np.int64))

        placement = StairEplbPolicy.lpt_placement(
            means,
            variances,
            covariance,
            np.ones(8, dtype=np.int64),
            num_ranks=1,
            z_score=1.0,
            current_rank_expert_ids=np.arange(8).reshape(1, 8),
            rank_node_ids=np.zeros(1, dtype=np.int64),
            rank_transfer_limit=1,
            cross_node_transfer_limit=1,
            backtrack_limit=0,
        )

        self.assertIsNotNone(placement)

    def test_lpt_placement_rejects_small_indefinite_covariance(self):
        with self.assertRaises(ValueError):
            StairEplbPolicy.lpt_placement(
                np.zeros(2),
                np.full(2, 1e-30),
                np.array([[1e-30, -1e-15], [-1e-15, 1e-30]]),
                np.ones(2, dtype=np.int64),
                num_ranks=1,
                z_score=1.0,
                current_rank_expert_ids=np.array([[0, 1]]),
                rank_node_ids=np.zeros(1, dtype=np.int64),
                rank_transfer_limit=1,
                cross_node_transfer_limit=1,
                backtrack_limit=0,
            )

    def test_plan_layer_accepts_mean_improvement(self):
        samples = np.array([[8.0, 7.0, 6.0, 5.0]])
        current = np.array([[0, 1], [2, 3]])

        plan = StairEplbPolicy.plan_layer(
            samples,
            np.ones(1, dtype=np.int64),
            current,
            np.array([0, 1]),
            StairConfig(),
        )

        self.assertIsNotNone(plan)
        np.testing.assert_array_equal(plan.placement.rank_expert_ids, [[0, 3], [2, 1]])
        self.assertEqual(plan.predicted_imbalance.mean_ratio, 1.0)

    def test_plan_layer_can_disable_cross_node_improvement(self):
        plan = StairEplbPolicy.plan_layer(
            np.array([[8.0, 7.0, 6.0, 5.0]]),
            np.ones(1, dtype=np.int64),
            np.array([[0, 1], [2, 3]]),
            np.array([0, 1]),
            StairConfig(cross_node_transfer_limit=0),
        )

        self.assertIsNone(plan)

    def test_plan_layer_caps_unlimited_replica_changes_at_redundancy(self):
        current = np.array([[0, 1], [0, 2]])
        with (
            patch.object(
                StairEplbPolicy,
                "incremental_replica_candidates",
                return_value=[np.array([2, 1, 1])],
            ) as candidates,
            patch.object(StairEplbPolicy, "lpt_placement", return_value=None),
        ):
            StairEplbPolicy.plan_layer(
                np.array([[8.0, 7.0, 6.0]]),
                np.ones(1, dtype=np.int64),
                current,
                np.array([0, 1]),
                StairConfig(rank_transfer_limit=-1, cross_node_transfer_limit=-1),
            )

        self.assertEqual(candidates.call_args.args[3], 1)

    def test_plan_layer_skips_noop(self):
        self.assertIsNone(
            StairEplbPolicy.plan_layer(
                np.array([[8.0, 7.0, 6.0, 5.0]]),
                np.ones(1, dtype=np.int64),
                np.array([[0, 3], [2, 1]]),
                np.array([0, 1]),
                StairConfig(),
            )
        )

    def test_plan_layer_resolves_sources_only_within_mean_tolerance(self):
        # Replicating expert 2 gives the best mean but costs two moves. Expert 4
        # is 0.8e-9 worse with one move. Keeping expert 3 is 1.2e-9 worse, outside the tie.
        samples = 1e9 + np.array([[0, 0, 0, 6, 8]])
        current = np.array([[4, 2, 3], [0, 1, 3]])
        with patch.object(StairEplbPolicy, "_migration_sources", wraps=StairEplbPolicy._migration_sources) as sources:
            plan = StairEplbPolicy.plan_layer(
                samples, np.array([1]), current, np.array([0, 1]), StairConfig(replica_search_beam_size=3)
            )

        self.assertIsNotNone(plan)
        assert plan is not None
        np.testing.assert_array_equal(plan.placement.rank_expert_ids, [[4, 2, 3], [0, 1, 4]])
        self.assertEqual(sources.call_count, 2)

    def test_plan_layer_breaks_mean_tie_by_migration_count(self):
        plan = StairEplbPolicy.plan_layer(
            np.ones((1, 3)),
            np.ones(1, dtype=np.int64),
            np.array([[0, 2], [0, 1]]),
            np.array([0, 1]),
            StairConfig(),
        )

        self.assertIsNotNone(plan)
        self.assertEqual(plan.predicted_imbalance.mean_ratio, 1.0)
        np.testing.assert_array_equal(plan.placement.rank_expert_ids, [[0, 2], [2, 1]])
        self.assertEqual(np.sum(plan.placement.source_rank_ids != np.arange(2)[:, None]), 1)

    def test_plan_layer_rejects_mean_regression(self):
        samples = np.array(
            [
                [21, 28, 26, 15],
                [28, 29, 29, 2],
                [13, 18, 8, 11],
                [18, 24, 17, 5],
                [20, 26, 6, 16],
            ]
        )

        plan = StairEplbPolicy.plan_layer(
            samples,
            np.array([2, 5, 1, 3, 5]),
            np.array([[0, 3], [1, 2]]),
            np.array([0, 1]),
            StairConfig(),
        )

        self.assertIsNone(plan)

    def test_plan_layer_rejects_p95_regression(self):
        placement = PlacementPlan(
            rank_expert_ids=np.array([[0, 2], [1, 3]]),
            source_rank_ids=np.array([[0, 1], [0, 1]]),
            source_slot_ids=np.array([[0, 0], [1, 1]]),
        )
        with (
            patch.object(StairEplbPolicy, "replica_candidates", return_value=[np.ones(4, dtype=np.int64)]),
            patch.object(StairEplbPolicy, "lpt_placement", return_value=placement),
            patch.object(
                StairEplbPolicy,
                "placement_imbalance",
                side_effect=[PlacementImbalance(1.1, 1.0), PlacementImbalance(1.0, 1.1)],
            ),
        ):
            plan = StairEplbPolicy.plan_layer(
                np.ones((1, 4)),
                np.ones(1, dtype=np.int64),
                np.array([[0, 1], [2, 3]]),
                np.array([0, 1]),
                StairConfig(),
            )

        self.assertIsNone(plan)

    def test_plan_rebalance_preserves_filtered_layers(self):
        samples = np.array(
            [
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0, 1.0],
                    [8.0, 7.0, 6.0, 5.0],
                ]
            ]
        )
        current = np.array(
            [
                [[0, 1], [2, 3]],
                [[0, 3], [2, 1]],
                [[0, 1], [2, 3]],
            ]
        )

        plan = StairEplbPolicy.plan_rebalance(
            samples,
            current,
            np.array([np.nan, 1.0, np.nan]),
            np.array([0, 1]),
            StairConfig(),
        )

        np.testing.assert_array_equal(plan.rank_expert_ids[:2], current[:2])
        np.testing.assert_array_equal(plan.source_rank_ids[:2], [[[0, 0], [1, 1]]] * 2)
        np.testing.assert_array_equal(plan.source_slot_ids[:2], [[[0, 1], [0, 1]]] * 2)
        np.testing.assert_array_equal(plan.rank_expert_ids[2], [[0, 3], [2, 1]])
        np.testing.assert_array_equal(np.isnan(plan.predicted_mean_ratios), [True, True, False])
        self.assertEqual(plan.predicted_mean_ratios[2], 1.0)

    def test_plan_rebalance_orders_equal_mean_ratios_by_relative_deterioration(self):
        samples = np.array([[[3.0, 1.0], [6.0, 2.0]]])
        current = np.array([[[0], [1]], [[0], [1]]])
        planned_load_totals = []

        # Both layers have ratio 1.5; layer 0 deteriorated further from its anchor.
        with patch.object(
            StairEplbPolicy,
            "plan_layer",
            side_effect=lambda load, *_: planned_load_totals.append(float(load.sum())),
        ):
            StairEplbPolicy.plan_rebalance(
                samples,
                current,
                np.array([1.1, 1.3]),
                np.array([0, 1]),
                StairConfig(),
            )

        self.assertEqual(planned_load_totals, [4.0, 8.0])

    @patch("vllm_ascend.distributed.eplb.policy.stair.torch.distributed.all_reduce")
    @patch.object(StairEplbPolicy, "_plan_in_subprocess")
    @patch.object(StairEplbPolicy, "_gather_layer_shard")
    def test_plan_sharded_rebalance_gathers_complete_plan(self, gather_shard, planner, all_reduce):
        current = np.array([[[0], [1]]] * 3)
        source_ranks = np.array([[[1], [0]]] * 3)
        source_slots = np.zeros_like(current)
        complete_plan = StairPlan(
            rank_expert_ids=np.array([[[1], [0]]] * 3),
            source_rank_ids=source_ranks,
            source_slot_ids=source_slots,
            predicted_mean_ratios=np.ones(3),
            imbalance_ratios=np.ones((3, 4)),
        )
        local_plan = StairPlan(
            rank_expert_ids=np.array([[[1], [0]]]),
            source_rank_ids=np.array([[[1], [0]]]),
            source_slot_ids=np.zeros((1, 2, 1), dtype=np.int64),
            predicted_mean_ratios=np.ones(1),
            imbalance_ratios=np.ones((1, 4)),
        )
        planner.return_value = local_plan
        local_integer_fields = np.stack(
            (local_plan.rank_expert_ids, local_plan.source_rank_ids, local_plan.source_slot_ids),
            axis=1,
        )
        complete_integer_fields = np.stack(
            (complete_plan.rank_expert_ids, complete_plan.source_rank_ids, complete_plan.source_slot_ids),
            axis=1,
        )
        pending_field_gathers = [
            (local_integer_fields, complete_integer_fields),
            (
                np.column_stack((local_plan.predicted_mean_ratios, local_plan.imbalance_ratios)),
                np.column_stack((complete_plan.predicted_mean_ratios, complete_plan.imbalance_ratios)),
            ),
        ]

        def gather(local_values, num_layers, cpu_group):
            expected_local, complete = pending_field_gathers.pop(0)
            self.assertEqual(num_layers, 3)
            self.assertIs(cpu_group, group)
            torch.testing.assert_close(local_values, torch.from_numpy(expected_local), equal_nan=True)
            return torch.from_numpy(complete.copy())

        group = Mock()
        group.rank.return_value = 1
        group.size.return_value = 2
        gather_shard.side_effect = gather

        plan = StairEplbPolicy(StairConfig()).plan_sharded_rebalance(
            np.ones((1, 3, 2)),
            current,
            np.full(3, np.nan),
            np.array([0, 1]),
            StairConfig(),
            group,
        )

        self.assertFalse(pending_field_gathers)
        self.assertEqual(all_reduce.call_args.args[0].item(), 1)
        np.testing.assert_array_equal(planner.call_args.args[0], np.ones((1, 1, 2)))
        np.testing.assert_array_equal(planner.call_args.args[1], current[1:2])
        np.testing.assert_array_equal(planner.call_args.args[2], [np.nan])
        np.testing.assert_array_equal(plan.rank_expert_ids, complete_plan.rank_expert_ids)
        np.testing.assert_array_equal(plan.source_rank_ids, complete_plan.source_rank_ids)
        np.testing.assert_array_equal(plan.source_slot_ids, complete_plan.source_slot_ids)
        np.testing.assert_array_equal(plan.predicted_mean_ratios, complete_plan.predicted_mean_ratios)
        np.testing.assert_array_equal(plan.imbalance_ratios, complete_plan.imbalance_ratios)

    @patch("vllm_ascend.distributed.eplb.policy.stair.torch.distributed.all_reduce")
    @patch.object(StairEplbPolicy, "_plan_in_subprocess", side_effect=ValueError("invalid local shard"))
    @patch.object(StairEplbPolicy, "_gather_layer_shard")
    def test_plan_sharded_rebalance_synchronizes_local_failure(self, gather, _, all_reduce):
        group = Mock()
        group.rank.return_value = 0
        group.size.return_value = 2

        with self.assertRaisesRegex(ValueError, "invalid local shard"):
            StairEplbPolicy(StairConfig()).plan_sharded_rebalance(
                np.ones((1, 2, 2)),
                np.array([[[0], [1]]] * 2),
                np.full(2, np.nan),
                np.array([0, 1]),
                StairConfig(),
                group,
            )

        self.assertEqual(all_reduce.call_args.args[0].item(), 0)
        gather.assert_not_called()

    @patch("vllm_ascend.distributed.eplb.policy.stair.torch.distributed.all_reduce")
    @patch.object(StairEplbPolicy, "_plan_in_subprocess")
    @patch.object(StairEplbPolicy, "_gather_layer_shard")
    def test_plan_sharded_rebalance_stops_for_remote_failure(self, gather, planner, all_reduce):
        current = np.array([[[0], [1]]] * 2)
        planner.return_value = StairPlan(
            rank_expert_ids=current.copy(),
            source_rank_ids=np.array([[[0], [1]]] * 2),
            source_slot_ids=np.zeros_like(current),
            predicted_mean_ratios=np.full(2, np.nan),
            imbalance_ratios=np.ones((2, 4)),
        )
        all_reduce.side_effect = lambda status, **_: status.zero_()
        group = Mock()
        group.rank.return_value = 0
        group.size.return_value = 2

        with self.assertRaisesRegex(RuntimeError, "another EPLB rank"):
            StairEplbPolicy(StairConfig()).plan_sharded_rebalance(
                np.ones((1, 2, 2)),
                current,
                np.full(2, np.nan),
                np.array([0, 1]),
                StairConfig(),
                group,
            )

        gather.assert_not_called()

    @patch("vllm_ascend.distributed.eplb.policy.stair.torch.distributed.all_gather")
    def test_layer_shards_are_reconstructed_in_round_robin_order(self, all_gather):
        shards = [
            torch.tensor([[0], [3], [6]]),
            torch.tensor([[1], [4], [7]]),
            torch.tensor([[2], [5], [0]]),
        ]

        def gather(outputs, local, *, group):
            torch.testing.assert_close(local, shards[2])
            for output, shard in zip(outputs, shards):
                output.copy_(shard)

        all_gather.side_effect = gather
        group = Mock()
        group.size.return_value = 3

        result = StairEplbPolicy._gather_layer_shard(shards[2][:2], 8, group)

        torch.testing.assert_close(result[:, 0], torch.arange(8))

    def test_validate_plan_accepts_explicit_sources(self):
        current = np.array([[[0, 1], [2, 3]]])
        plan = StairPlan(
            rank_expert_ids=np.array([[[0, 2], [1, 3]]]),
            source_rank_ids=np.array([[[0, 1], [0, 1]]]),
            source_slot_ids=np.array([[[0, 0], [1, 1]]]),
            predicted_mean_ratios=np.array([1.0]),
        )

        StairEplbPolicy.validate_plan(current, plan, 4, np.zeros(2, dtype=np.int64), 1, 1)

    def test_validate_plan_accepts_zero_redundancy_three_rank_cycle(self):
        current = np.array([[[0], [1], [2]]])
        plan = StairPlan(
            rank_expert_ids=np.array([[[1], [2], [0]]]),
            source_rank_ids=np.array([[[1], [2], [0]]]),
            source_slot_ids=np.zeros_like(current),
            predicted_mean_ratios=np.array([1.0]),
        )

        StairEplbPolicy.validate_plan(current, plan, 3, np.zeros(3, dtype=np.int64), 1, 1)

    def test_validate_plan_rejects_false_source_ownership(self):
        current = np.array([[[0, 1], [2, 3]]])
        plan = StairPlan(
            rank_expert_ids=np.array([[[0, 2], [1, 3]]]),
            source_rank_ids=np.array([[[0, 1], [0, 1]]]),
            source_slot_ids=np.array([[[0, 1], [1, 1]]]),
            predicted_mean_ratios=np.array([1.0]),
        )

        with self.assertRaisesRegex(ValueError, "does not own"):
            StairEplbPolicy.validate_plan(current, plan, 4, np.zeros(2, dtype=np.int64), 1, 1)

    def test_validate_plan_accepts_unlimited_transfer_budgets(self):
        current = np.array([[[0, 1], [2, 3], [4, 5]]])
        plan = StairPlan(
            rank_expert_ids=np.array([[[2, 3], [0, 1], [4, 5]]]),
            source_rank_ids=np.array([[[1, 1], [0, 0], [2, 2]]]),
            source_slot_ids=np.array([[[0, 1], [0, 1], [0, 1]]]),
            predicted_mean_ratios=np.array([1.0]),
        )

        StairEplbPolicy.validate_plan(current, plan, 6, np.arange(3), -1, -1)

    def test_validate_plan_rejects_invalid_controls(self):
        current = np.array([[[0, 1], [2, 3], [4, 5]]])
        plan = StairPlan(
            rank_expert_ids=np.array([[[2, 3], [0, 1], [4, 5]]]),
            source_rank_ids=np.array([[[1, 1], [0, 0], [2, 2]]]),
            source_slot_ids=np.array([[[0, 1], [0, 1], [0, 1]]]),
            predicted_mean_ratios=np.array([1.0]),
        )

        invalid_controls = ((6.0, 1, 1), (6, 0, 1), (6, 1.5, 1), (6, 1, -2), (6, 1, True))
        for num_experts, rank_limit, node_limit in invalid_controls:
            with self.subTest(controls=(num_experts, rank_limit, node_limit)), self.assertRaises(ValueError):
                StairEplbPolicy.validate_plan(
                    current,
                    plan,
                    num_experts,
                    np.zeros(3, dtype=np.int64),
                    rank_limit,
                    node_limit,
                )

    def test_validate_plan_rejects_prediction_for_unchanged_layer(self):
        current = np.array([[[0], [1]]])
        plan = StairPlan(
            rank_expert_ids=current.copy(),
            source_rank_ids=np.array([[[0], [1]]]),
            source_slot_ids=np.zeros_like(current),
            predicted_mean_ratios=np.array([1.0]),
        )

        with self.assertRaisesRegex(ValueError, "finite for changed layers"):
            StairEplbPolicy.validate_plan(current, plan, 2, np.zeros(2, dtype=np.int64), 1, 1)

    def test_validate_plan_rejects_non_float_predictions(self):
        current = np.array([[[0], [1]]])
        plan = StairPlan(
            rank_expert_ids=current.copy(),
            source_rank_ids=np.array([[[0], [1]]]),
            source_slot_ids=np.zeros_like(current),
            predicted_mean_ratios=np.array([True]),
        )

        with self.assertRaisesRegex(ValueError, "floating-point"):
            StairEplbPolicy.validate_plan(current, plan, 2, np.zeros(2, dtype=np.int64), 1, 1)

    def test_statistics_reject_invalid_inputs(self):
        invalid_samples = np.array([[[1.0, -1.0]]])
        with self.assertRaises(ValueError):
            StairEplbPolicy.compress_load_window(invalid_samples, 2)
        with self.assertRaises(ValueError):
            StairEplbPolicy.weighted_moments(np.ones((2, 2)), np.array([1.0, 1.0]))
        with self.assertRaises(ValueError):
            StairEplbPolicy.placement_imbalance(np.ones((1, 2)), np.array([0]), np.array([[0], [1]]))

    def test_unlimited_lpt_placement_skips_feasibility_helper(self):
        current = np.array([[0, 1, 4], [0, 2, 3]])
        samples = np.array([[10.0, 8.0, 2.0, 1.0, 9.0], [9.0, 7.0, 3.0, 2.0, 8.0]])
        means, variances, covariance = StairEplbPolicy.weighted_moments(samples, np.array([1, 1]))
        with patch.object(
            StairEplbPolicy,
            "_has_feasible_migration_sources",
            side_effect=AssertionError("unlimited path should not run feasibility search"),
        ):
            placement = StairEplbPolicy.lpt_placement(
                means,
                variances,
                covariance,
                np.array([2, 1, 1, 1, 1]),
                num_ranks=2,
                z_score=1.0,
                current_rank_expert_ids=current,
                rank_node_ids=np.array([0, 1]),
                rank_transfer_limit=-1,
                cross_node_transfer_limit=-1,
                backtrack_limit=4,
            )
            plan = StairEplbPolicy.plan_layer(
                samples,
                np.array([1, 1]),
                current,
                np.array([0, 1]),
                StairConfig(rank_transfer_limit=-1, cross_node_transfer_limit=-1),
            )

        self.assertIsNotNone(placement)
        self.assertIsNotNone(plan)

    def test_batched_unlimited_plan_layer_matches_scalar_exact(self):
        def scalar_plan_layer(load_samples, sample_counts, current, node_ids, cfg):
            with patch.object(StairEplbPolicy, "_batched_lpt_placements_unlimited", return_value=None):
                return StairEplbPolicy.plan_layer(load_samples, sample_counts, current, node_ids, cfg)

        # Includes tie-heavy integer load cases sensitive to NumPy reduction order,
        # plus skewed multi-node workloads with redundant experts.
        rng_tie = np.random.default_rng(83)
        tie_samples = rng_tie.integers(0, 4, (2, 3, 128))[1]
        cases: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for num_ranks, redundant, node_ids in (
            (4, 8, np.zeros(4, dtype=np.int64)),
            (4, 8, np.array([0, 0, 1, 1], dtype=np.int64)),
            (8, 8, np.zeros(8, dtype=np.int64)),
        ):
            total_slots = 128 + redundant
            slots_per_rank = total_slots // num_ranks
            ranks_list: list[list[int]] = [[] for _ in range(num_ranks)]
            for expert in range(128):
                ranks_list[expert % num_ranks].append(expert)
            for idx in range(redundant):
                extra = 127 - idx
                for offset in range(num_ranks):
                    rank = (extra + 1 + offset) % num_ranks
                    if len(ranks_list[rank]) < slots_per_rank and extra not in ranks_list[rank]:
                        ranks_list[rank].append(extra)
                        break
            current = np.array(ranks_list, dtype=np.int64)
            cases.append((tie_samples, np.ones(3, dtype=np.int64), current, node_ids))

        cfg = StairConfig(replica_search_beam_size=16, rank_transfer_limit=-1, cross_node_transfer_limit=-1)
        for idx, (samples, counts, current, node_ids) in enumerate(cases):
            with self.subTest(case=idx):
                batched = StairEplbPolicy.plan_layer(samples, counts, current, node_ids, cfg)
                scalar = scalar_plan_layer(samples, counts, current, node_ids, cfg)
                self.assertEqual(batched is None, scalar is None)
                if batched is not None and scalar is not None:
                    np.testing.assert_array_equal(batched.placement.rank_expert_ids, scalar.placement.rank_expert_ids)
                    np.testing.assert_array_equal(batched.placement.source_rank_ids, scalar.placement.source_rank_ids)
                    np.testing.assert_array_equal(batched.placement.source_slot_ids, scalar.placement.source_slot_ids)
                    self.assertEqual(batched.predicted_imbalance, scalar.predicted_imbalance)

    def test_batched_unlimited_falls_back_on_greedy_dead_end(self):
        current = np.array([[0, 1, 2], [3, 4, 0]])
        samples = np.array([[0.0, 1.0, 0.0, 3.0, 16.0]])
        counts: np.ndarray = np.ones(1, dtype=np.int64)
        node_ids: np.ndarray = np.zeros(2, dtype=np.int64)
        dead_end_replicas = np.array([1, 1, 2, 1, 1], dtype=np.int64)
        normal_replicas = np.array([1, 1, 1, 2, 1], dtype=np.int64)

        means, variances, covariance = StairEplbPolicy.weighted_moments(samples, counts)
        batched = StairEplbPolicy._batched_lpt_placements_unlimited(
            means,
            variances,
            covariance,
            [dead_end_replicas, normal_replicas],
            num_ranks=2,
            z_score=StairConfig().z_score,
            slots_per_rank=current.shape[1],
        )
        self.assertIsNotNone(batched)
        assert batched is not None
        _, dead_end_mask = batched
        self.assertTrue(dead_end_mask[0])
        self.assertFalse(dead_end_mask[1])

        cfg_rescued = StairConfig(
            rank_transfer_limit=-1,
            cross_node_transfer_limit=-1,
            placement_search_backtrack_limit=2,
        )
        cfg_no_backtrack = StairConfig(
            rank_transfer_limit=-1,
            cross_node_transfer_limit=-1,
            placement_search_backtrack_limit=0,
        )
        with patch.object(
            StairEplbPolicy,
            "incremental_replica_candidates",
            return_value=[dead_end_replicas, normal_replicas],
        ):
            plan_batched = StairEplbPolicy.plan_layer(samples, counts, current, node_ids, cfg_rescued)
            plan_no_bt = StairEplbPolicy.plan_layer(samples, counts, current, node_ids, cfg_no_backtrack)
            with patch.object(StairEplbPolicy, "_batched_lpt_placements_unlimited", return_value=None):
                plan_scalar = StairEplbPolicy.plan_layer(samples, counts, current, node_ids, cfg_rescued)

        self.assertIsNotNone(plan_batched)
        self.assertIsNotNone(plan_scalar)
        self.assertIsNotNone(plan_no_bt)
        assert plan_batched is not None and plan_scalar is not None and plan_no_bt is not None
        # Verifies dead-end candidate is genuinely rescued (mean 1.6) rather than dropped (mean 1.75).
        self.assertAlmostEqual(plan_batched.predicted_imbalance.mean_ratio, 1.6)
        self.assertGreater(plan_no_bt.predicted_imbalance.mean_ratio, plan_batched.predicted_imbalance.mean_ratio)
        np.testing.assert_array_equal(plan_batched.placement.rank_expert_ids, plan_scalar.placement.rank_expert_ids)
        np.testing.assert_array_equal(plan_batched.placement.source_rank_ids, plan_scalar.placement.source_rank_ids)
        np.testing.assert_array_equal(plan_batched.placement.source_slot_ids, plan_scalar.placement.source_slot_ids)
        self.assertEqual(plan_batched.predicted_imbalance, plan_scalar.predicted_imbalance)

    def test_batched_unlimited_returns_none_on_indefinite_covariance(self):
        result = StairEplbPolicy._batched_lpt_placements_unlimited(
            np.zeros(2),
            np.full(2, 1e-30),
            np.array([[1e-30, -1e-15], [-1e-15, 1e-30]]),
            [np.ones(2, dtype=np.int64), np.ones(2, dtype=np.int64)],
            num_ranks=1,
            z_score=1.0,
            slots_per_rank=2,
        )
        self.assertIsNone(result)

    def test_batched_unlimited_falls_back_on_risk_overflow(self):
        samples = np.array([np.zeros(7), np.full(7, 1e154)])
        counts: np.ndarray = np.ones(2, dtype=np.int64)
        current = np.array([[0, 1, 2, 3], [4, 5, 6, 0]])
        node_ids: np.ndarray = np.zeros(2, dtype=np.int64)
        cfg = StairConfig(rank_transfer_limit=-1, cross_node_transfer_limit=-1, replica_search_beam_size=8)

        with np.errstate(over="ignore"):
            batched = StairEplbPolicy.plan_layer(samples, counts, current, node_ids, cfg)
            with patch.object(StairEplbPolicy, "_batched_lpt_placements_unlimited", return_value=None):
                scalar = StairEplbPolicy.plan_layer(samples, counts, current, node_ids, cfg)

        self.assertEqual(batched is None, scalar is None)
        if batched is not None and scalar is not None:
            np.testing.assert_array_equal(batched.placement.rank_expert_ids, scalar.placement.rank_expert_ids)
            np.testing.assert_array_equal(batched.placement.source_rank_ids, scalar.placement.source_rank_ids)
            np.testing.assert_array_equal(batched.placement.source_slot_ids, scalar.placement.source_slot_ids)
            self.assertEqual(batched.predicted_imbalance, scalar.predicted_imbalance)


# --- validate_plan vectorization: equivalence + regression tests ---


def _ref_placement_counts(rank_expert_ids, num_experts):
    placement = np.asarray(rank_expert_ids).astype(np.int64, copy=False)
    counts = np.bincount(placement.ravel(), minlength=num_experts)
    if np.any(counts == 0) or any(len(set(r)) != len(r) for r in placement.tolist()):
        raise ValueError("rank_expert_ids must cover every expert without rank-local duplicates")
    return counts


def _ref_validate_plan(
    current_rank_expert_ids, plan, num_experts, rank_node_ids, rank_transfer_limit, cross_node_transfer_limit
):
    # Minimal reference: only the per-layer/per-slot transfer-counting loop.
    # Structural validation is guaranteed by the input generator and validate_plan's
    # own pre-loop block, so the reference does not repeat those checks.
    current = np.asarray(current_rank_expert_ids)
    target = np.asarray(plan.rank_expert_ids)
    source_ranks = np.asarray(plan.source_rank_ids)
    source_slots = np.asarray(plan.source_slot_ids)
    node_ids = np.asarray(rank_node_ids)
    ratios = np.asarray(plan.predicted_mean_ratios).astype(np.float64, copy=False)
    for layer_id, target_layer in enumerate(target):
        current_layer = current[layer_id]
        _ref_placement_counts(current_layer, num_experts)
        _ref_placement_counts(target_layer, num_experts)
        changed = not np.array_equal(target_layer, current_layer)
        if changed != (not np.isnan(ratios[layer_id])):
            raise ValueError("predicted_mean_ratios must be finite for changed layers and NaN for unchanged layers")
        if not np.isnan(ratios[layer_id]) and ratios[layer_id] < 1:
            raise ValueError("predicted mean ratios must be NaN or finite values no smaller than one")
        outgoing, incoming = np.zeros(current.shape[1], dtype=np.int64), np.zeros(current.shape[1], dtype=np.int64)
        cross_out: dict[int, int] = {}
        cross_in: dict[int, int] = {}
        for dst_rank, target_experts in enumerate(target_layer):
            cur_slots = {int(e): s for s, e in enumerate(current_layer[dst_rank])}
            for dst_slot, expert in enumerate(target_experts):
                src_rank = int(source_ranks[layer_id, dst_rank, dst_slot])
                src_slot = int(source_slots[layer_id, dst_rank, dst_slot])
                if not (0 <= src_rank < current.shape[1] and 0 <= src_slot < current.shape[2]):
                    raise ValueError("STAIR plan contains an out-of-range source coordinate")
                if current_layer[src_rank, src_slot] != expert:
                    raise ValueError("STAIR source does not own the target expert")
                retained = cur_slots.get(int(expert))
                if retained is not None:
                    if (src_rank, src_slot, dst_slot) != (dst_rank, retained, retained):
                        raise ValueError("retained experts must keep their current rank and slot")
                    continue
                outgoing[src_rank] += 1
                incoming[dst_rank] += 1
                if rank_transfer_limit != -1 and (
                    outgoing[src_rank] > rank_transfer_limit or incoming[dst_rank] > rank_transfer_limit
                ):
                    raise ValueError("STAIR plan exceeds a per-rank transfer limit")
                src_node, dst_node = int(node_ids[src_rank]), int(node_ids[dst_rank])
                if src_node != dst_node:
                    cross_out[src_node] = cross_out.get(src_node, 0) + 1
                    cross_in[dst_node] = cross_in.get(dst_node, 0) + 1
                    if cross_node_transfer_limit != -1 and (
                        cross_out[src_node] > cross_node_transfer_limit
                        or cross_in[dst_node] > cross_node_transfer_limit
                    ):
                        raise ValueError("STAIR plan exceeds a per-node cross-node transfer limit")


class TestStairValidatePlan(unittest.TestCase):
    @staticmethod
    def _identity(L, R, S):
        E = R * S
        cur = np.broadcast_to(np.arange(E).reshape(R, S), (L, R, S)).copy()
        sr = np.broadcast_to(np.arange(R)[None, :, None], (L, R, S)).copy()
        ss = np.broadcast_to(np.arange(S)[None, None, :], (L, R, S)).copy()
        plan = StairPlan(
            rank_expert_ids=cur.copy(), source_rank_ids=sr, source_slot_ids=ss, predicted_mean_ratios=np.full(L, np.nan)
        )
        return cur, plan, E

    @staticmethod
    def _swap(plan, L, R, S, r1=0, r2=1, s1=0, s2=0):
        for layer in range(L):
            plan.rank_expert_ids[layer, r1, s1], plan.rank_expert_ids[layer, r2, s2] = (
                plan.rank_expert_ids[layer, r2, s2],
                plan.rank_expert_ids[layer, r1, s1],
            )
            plan.source_rank_ids[layer, r1, s1], plan.source_slot_ids[layer, r1, s1] = r2, s2
            plan.source_rank_ids[layer, r2, s2], plan.source_slot_ids[layer, r2, s2] = r1, s1
            plan.predicted_mean_ratios[layer] = 1.5
        return plan

    def _call(self, cur, plan, E, nodes, rtl=-1, cntl=-1):
        StairEplbPolicy.validate_plan(cur, plan, E, np.asarray(nodes, dtype=np.int64), rtl, cntl)

    def test_valid_identity_and_swap_across_topologies(self):
        for L, R, S in [(1, 2, 2), (2, 4, 3), (3, 6, 5)]:
            for nodes in [np.arange(R) // max(1, R // 2), np.arange(R) * 3 + 5, np.array([2, 2, 4, 4, 7, 7][:R])]:
                with self.subTest(L=L, R=R, S=S, nodes=np.asarray(nodes[:R]).tolist()):
                    cur, plan, E = self._identity(L, R, S)
                    self._call(cur, plan, E, nodes[:R])
                    cur, plan, E = self._identity(L, R, S)
                    self._swap(plan, L, R, S)
                    self._call(cur, plan, E, nodes[:R], rtl=1, cntl=1)

    def test_non_contiguous_node_ids_cross_node_regression(self):
        # Swap ranks 0<->2 and 1<->3 (one slot each), node IDs [2, 2, 4, 4], rtl=1.
        # Each node gets 2 cross-node transfers: cntl=1 rejects, cntl=2 accepts.
        cur, plan, E = self._identity(1, 4, 2)
        self._swap(plan, 1, 4, 2, r1=0, r2=2)
        self._swap(plan, 1, 4, 2, r1=1, r2=3)
        nodes = np.array([2, 2, 4, 4])
        with self.assertRaisesRegex(ValueError, "per-node cross-node transfer limit"):
            self._call(cur, plan, E, nodes, rtl=1, cntl=1)
        self._call(cur, plan, E, nodes, rtl=1, cntl=2)

    def test_matches_reference_loop_on_random_plans(self):
        import random as _random

        py = _random.Random(7)

        def rand_placement(R, S, E):
            ids = list(range(E))
            py.shuffle(ids)
            slots: list[list[int]] = [[] for _ in range(R)]
            for i, e in enumerate(ids):
                slots[i % R].append(e)
            for r in range(R):
                need = S - len(slots[r])
                if need > 0:
                    pool = [e for e in ids if e not in slots[r]]
                    py.shuffle(pool)
                    slots[r].extend(pool[:need])
            return np.array(slots, dtype=np.int64)

        for it in range(500):
            R = py.randint(2, 5)
            S = py.randint(2, 5)
            E = py.randint(max(R, S), R * S)
            L = py.randint(1, 3)
            cur = np.broadcast_to(rand_placement(R, S, E), (L, R, S)).copy()
            target, sr = cur.copy(), np.broadcast_to(np.arange(R)[None, :, None], (L, R, S)).copy()
            ss = np.broadcast_to(np.arange(S)[None, None, :], (L, R, S)).copy()
            ra = np.full(L, np.nan)
            for layer in range(L):
                for _ in range(py.randint(0, 3)):
                    k = py.randrange(4)
                    if k == 0:
                        r1, r2, s1, s2 = py.randrange(R), py.randrange(R), py.randrange(S), py.randrange(S)
                        target[layer, r1, s1], target[layer, r2, s2] = target[layer, r2, s2], target[layer, r1, s1]
                        sr[layer, r1, s1], ss[layer, r1, s1], sr[layer, r2, s2], ss[layer, r2, s2] = r2, s2, r1, s1
                        ra[layer] = 1.5
                    elif k == 1:
                        target[layer, py.randrange(R), py.randrange(S)] = py.randrange(E + 1)
                    elif k == 2:
                        sr[layer, py.randrange(R), py.randrange(S)] = py.randrange(R + 1)
                    else:
                        ss[layer, py.randrange(R), py.randrange(S)] = py.randrange(S + 1)
                if py.random() < 0.3:
                    ra[layer] = py.choice([np.nan, 0.5, 1.0, 2.0])
            plan = StairPlan(rank_expert_ids=target, source_rank_ids=sr, source_slot_ids=ss, predicted_mean_ratios=ra)
            nodes = np.array([py.choice([0, 1, 2, 4, 7]) for _ in range(R)], dtype=np.int64)
            rtl, cntl = py.choice([-1, 1, 2]), py.choice([-1, 1, 2])
            a, b = "OK", "OK"
            try:
                StairEplbPolicy.validate_plan(cur, plan, E, nodes, rtl, cntl)
            except ValueError:
                a = "REJ"
            try:
                _ref_validate_plan(cur, plan, E, nodes, rtl, cntl)
            except ValueError:
                b = "REJ"
            self.assertEqual(a, b, f"decision mismatch at iter {it}: vec={a} ref={b}")

    def test_integer_dtype_variants_accepted(self):
        cur, plan, E = self._identity(1, 2, 2)
        for dtype in (np.int16, np.int32, np.uint8, np.uint64):
            with self.subTest(dtype=dtype):
                p = StairPlan(
                    rank_expert_ids=plan.rank_expert_ids.astype(dtype),
                    source_rank_ids=plan.source_rank_ids.astype(dtype),
                    source_slot_ids=plan.source_slot_ids.astype(dtype),
                    predicted_mean_ratios=plan.predicted_mean_ratios,
                )
                StairEplbPolicy.validate_plan(cur.astype(dtype), p, E, np.array([0, 1]), -1, -1)


class TestStairPlannerLifecycle(unittest.TestCase):
    def test_policy_round_trips_through_cloudpickle_without_runtime_state(self):
        policy = StairEplbPolicy(StairConfig())
        original_process = Mock()
        original_process.stderr = Mock()
        original_connection = Mock()
        original_generation = 4
        original_token = object()
        policy._planner_process = original_process
        policy._planner_connection = original_connection
        policy._planner_generation = original_generation
        policy._active_request = original_token

        restored = cloudpickle.loads(cloudpickle.dumps(policy))

        self.assertIsInstance(restored, StairEplbPolicy)
        self.assertEqual(restored.config, policy.config)
        self.assertIsNone(restored._planner_process)
        self.assertIsNone(restored._planner_connection)
        self.assertEqual(restored._planner_generation, 0)
        self.assertIsNone(restored._active_request)
        self.assertIsNot(restored._planner_lock, policy._planner_lock)
        self.assertTrue(restored._planner_lock.acquire(timeout=0.1))
        try:
            self.assertTrue(restored._planner_lock.acquire(timeout=0.1))
            restored._planner_lock.release()
        finally:
            restored._planner_lock.release()
        self.assertIs(policy._planner_process, original_process)
        self.assertIs(policy._planner_connection, original_connection)
        self.assertEqual(policy._planner_generation, original_generation)
        self.assertIs(policy._active_request, original_token)

        restored.close()
        original_process.wait.assert_not_called()
        original_connection.close.assert_not_called()

        process = Mock()
        process.poll.return_value = None
        process.stderr = Mock()
        connection = Mock()
        parent_socket = Mock()
        child_socket = Mock()
        parent_socket.detach.return_value = object()
        plan = _complete_stair_plan()
        plan_fields = (
            plan.rank_expert_ids,
            plan.source_rank_ids,
            plan.source_slot_ids,
            plan.predicted_mean_ratios,
            plan.imbalance_ratios,
        )
        with (
            patch(
                "vllm_ascend.distributed.eplb.policy.stair.socket.socketpair",
                return_value=(parent_socket, child_socket),
            ),
            patch("vllm_ascend.distributed.eplb.policy.stair.subprocess.Popen", return_value=process),
            patch("vllm_ascend.distributed.eplb.policy.stair.Connection", return_value=connection),
            patch("vllm_ascend.distributed.eplb.policy.stair.send_planner_request"),
            patch(
                "vllm_ascend.distributed.eplb.policy.stair.receive_planner_response",
                return_value=(None, None, plan_fields),
            ),
        ):
            result = restored._plan_in_subprocess(
                np.ones((2, 1, 3)),
                np.array([[[0, 1, 2]]]),
                np.array([1.2]),
                np.array([0, 1]),
                StairConfig(),
                sample_counts=np.array([1, 1]),
            )
        np.testing.assert_array_equal(result.rank_expert_ids, plan.rank_expert_ids)
        self.assertEqual(result.source_rank_ids.tolist(), plan.source_rank_ids.tolist())
        restored.close()
        process.wait.assert_called_once_with(timeout=1.0)
        connection.close.assert_called_once_with()
        original_process.wait.assert_not_called()
        original_connection.close.assert_not_called()

    @unittest.skipIf(sys.platform == "win32", "EplbPolicyProcess uses pass_fds, which Windows does not support")
    def test_policy_can_be_constructed_by_upstream_policy_process(self):
        policy_process = None
        try:
            policy_process = EplbPolicyProcess(StairEplbPolicy(StairConfig()))
        finally:
            if policy_process is not None:
                policy_process.close()

    def test_close_stops_private_planner_process(self):
        policy = StairEplbPolicy(StairConfig())
        connection = Mock()
        process = Mock()
        process.stderr = Mock()
        policy._planner_connection = connection
        policy._planner_process = process

        policy.close()

        connection.close.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=1.0)
        process.stderr.close.assert_called_once_with()
        self.assertIsNone(policy._planner_connection)
        self.assertIsNone(policy._planner_process)

    def test_planner_response_timeout_stops_process(self):
        policy = StairEplbPolicy(StairConfig())
        connection = Mock()
        connection.poll.return_value = False
        process = Mock()
        process.poll.return_value = None
        process.stderr = Mock()
        policy._planner_connection = connection
        policy._planner_process = process

        with self.assertRaisesRegex(RuntimeError, "timed out"):
            policy._plan_in_subprocess(
                np.ones((2, 1, 3)),
                np.array([[[0, 1, 2]]]),
                np.array([1.2]),
                np.array([0]),
                StairConfig(),
                sample_counts=np.array([1, 1]),
            )

        connection.close.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=1.0)
        self.assertIsNone(policy._planner_connection)
        self.assertIsNone(policy._planner_process)

    def test_planner_watchdog_unblocks_a_stalled_send(self):
        policy = StairEplbPolicy(StairConfig())
        released = threading.Event()

        class BlockingConnection:
            def send_bytes(self, data):
                released.wait(2)
                raise OSError("closed by watchdog")

            def close(self):
                released.set()

            def poll(self, timeout=None):
                return True

        connection = BlockingConnection()
        process = Mock()
        process.poll.return_value = None
        process.stderr = Mock()
        policy._planner_connection = connection
        policy._planner_process = process

        with (
            patch("vllm_ascend.distributed.eplb.policy.stair._PLANNER_RESPONSE_TIMEOUT_SECONDS", 0.05),
            self.assertRaisesRegex(RuntimeError, "timed out"),
        ):
            policy._plan_in_subprocess(
                np.ones((2, 1, 3)),
                np.array([[[0, 1, 2]]]),
                np.array([1.2]),
                np.array([0]),
                StairConfig(),
                sample_counts=np.array([1, 1]),
            )

        process.wait.assert_called_once_with(timeout=1.0)
        self.assertIsNone(policy._planner_connection)
        self.assertIsNone(policy._planner_process)

    def test_stale_planner_expire_does_not_stop_new_request(self):
        policy = StairEplbPolicy(StairConfig())
        process = Mock()
        process.stderr = Mock()
        connection = Mock()
        policy._planner_process = process
        policy._planner_connection = connection
        policy._planner_generation = 4
        old_token = object()
        new_token = object()

        policy._active_request = new_token
        policy._stop_planner_if_active(old_token, 4)
        self.assertIs(policy._planner_process, process)
        self.assertIs(policy._planner_connection, connection)

        policy._active_request = old_token
        policy._stop_planner_if_active(old_token, 3)
        self.assertIs(policy._planner_process, process)
        self.assertIs(policy._planner_connection, connection)
        process.wait.assert_not_called()
        connection.close.assert_not_called()

        policy._active_request = new_token
        policy._stop_planner_if_active(new_token, 4)
        self.assertIsNone(policy._planner_process)
        self.assertIsNone(policy._planner_connection)
        process.wait.assert_called_once_with(timeout=1.0)
        connection.close.assert_called_once_with()

    def test_close_waits_for_starting_planner_and_stops_it(self):
        policy = StairEplbPolicy(StairConfig())
        started = threading.Event()
        release = threading.Event()
        process = Mock()
        process.poll.return_value = None
        process.stderr = Mock()
        parent_socket = Mock()
        child_socket = Mock()
        parent_socket.detach.return_value = object()

        def popen(*args, **kwargs):
            started.set()
            if not release.wait(2):
                raise RuntimeError("test Popen timed out")
            return process

        with (
            patch(
                "vllm_ascend.distributed.eplb.policy.stair.socket.socketpair",
                return_value=(parent_socket, child_socket),
            ),
            patch("vllm_ascend.distributed.eplb.policy.stair.subprocess.Popen", side_effect=popen),
            patch("vllm_ascend.distributed.eplb.policy.stair.Connection", Mock()),
        ):
            start_thread = threading.Thread(target=policy._start_planner_process)
            start_thread.start()
            self.assertTrue(started.wait(2))
            close_thread = threading.Thread(target=policy.close)
            close_thread.start()
            time.sleep(0.05)
            self.assertTrue(close_thread.is_alive())
            release.set()
            start_thread.join(2)
            close_thread.join(2)

        self.assertFalse(start_thread.is_alive())
        self.assertFalse(close_thread.is_alive())
        process.wait.assert_called_once_with(timeout=1.0)
        child_socket.close.assert_called_once_with()
        self.assertIsNone(policy._planner_connection)
        self.assertIsNone(policy._planner_process)
