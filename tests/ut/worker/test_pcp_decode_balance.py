# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.pcp_manager import PCPManager

from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.patch.worker import patch_model_runner as dispatch_module
from vllm_ascend.worker.v2 import model_runner as runner_module
from vllm_ascend.worker.v2 import pcp_manager as pcp_module
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager


class _MockParallelConfig(SimpleNamespace):
    """Carries the pcp_shard_decode_requests property like ParallelConfig."""

    @property
    def pcp_shard_decode_requests(self) -> bool:
        return self.prefill_context_parallel_size > 1 and self.decode_context_parallel_size == 1


def make_gather_batch_state(n=4, *, has_prefill=False):
    """A BatchReqState-shaped stub for prepare_pcp_batch_req_state."""
    return SimpleNamespace(
        has_prefill=has_prefill,
        num_scheduled_tokens=np.ones(n, dtype=np.int32),
        is_prefilling_np=np.zeros(n, dtype=np.bool_),
        num_computed_prefill_tokens_np=np.array([0] * n, dtype=np.int64),
        prefill_runs_as_decode_np=None,
    )


def make_manager(world=2, *, rank=0, rows=64, tokens=256):
    manager = AscendPCPManager.__new__(AscendPCPManager)
    manager.pcp_world_size = world
    manager.pcp_rank = rank
    manager.dcp_world_size = 1
    manager.shard_decode_requests = True
    manager.decode_balance_policy = "load_balance"
    manager.decode_balance_flatten_guard_tau = 0.10
    parallel_config = _MockParallelConfig(
        pipeline_parallel_size=1, prefill_context_parallel_size=world, decode_context_parallel_size=1
    )
    manager.vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        speculative_config=None,
        model_config=None,
    )
    manager._input_buffers = SimpleNamespace(max_num_reqs=rows, max_num_tokens=tokens)
    manager._local_block_tables = (np.empty((rows, 1)),)
    manager.global_input_buffers = SimpleNamespace(max_num_reqs=rows, max_num_tokens=tokens)
    manager.clear_decode_partition_plan()
    return manager


def prepare(manager, contexts, counts=None, prefilling=None):
    n = len(contexts)
    batch = SimpleNamespace(
        req_ids=[f"r{i}" for i in range(n)],
        num_scheduled_tokens=np.array([1] * n if counts is None else counts, dtype=np.int32),
        is_prefilling_np=np.array([False] * n if prefilling is None else prefilling, dtype=np.bool_),
        num_computed_tokens_np=np.array(contexts, dtype=np.int64),
    )
    manager.prepare_decode_partition(
        batch.req_ids, batch.num_scheduled_tokens, batch.is_prefilling_np, batch.num_computed_tokens_np
    )
    return batch


class TestDecodeBalance(TestCase):
    def test_hot_half_balances_all_sixteen_ranks(self):
        manager = make_manager(16)
        manager.decode_balance_flatten_guard_tau = 0.0
        contexts = ([32768] * 8 + [512] * 8) * 2
        prepare(manager, contexts)
        plan = manager._decode_partition_plan
        np.testing.assert_array_equal(np.bincount(plan.owner_ranks, minlength=16), np.full(16, 2))
        work = [0] * 16
        for context, owner in zip(contexts, plan.owner_ranks, strict=True):
            work[owner] += context
        self.assertEqual(work, [33280] * 16)
        self.assertEqual(plan.max_num_tokens, 2)
        self.assertEqual(plan.max_num_local_rows, 2)

    def test_uniform_contexts_keep_round_robin(self):
        manager = make_manager()
        with patch.object(pcp_module, "sorted", create=True) as sort_requests:
            prepare(manager, [512] * 6)
        sort_requests.assert_not_called()
        np.testing.assert_array_equal(manager._decode_partition_plan.owner_ranks, [0, 1, 0, 1, 0, 1])

    def test_flatten_guard_rejects_unshavable_single_hot(self):
        # A single long request costs more than the default guard allows on
        # any rank. A wider guard still lets the greedy search spread them.
        contexts = [50, 1, 1, 1] * 3
        rr_owners = np.arange(12) % 4
        manager = make_manager(4)
        with patch.object(pcp_module, "sorted", create=True) as sort_requests:
            prepare(manager, contexts)
        sort_requests.assert_not_called()
        np.testing.assert_array_equal(manager._decode_partition_plan.owner_ranks, rr_owners)
        manager = make_manager(4)
        manager.decode_balance_flatten_guard_tau = 10.0
        prepare(manager, contexts)
        self.assertFalse(np.array_equal(manager._decode_partition_plan.owner_ranks, rr_owners))

    def test_mixed_query_capacity_counts_all_scheduled_tokens(self):
        manager = make_manager()
        batch = prepare(manager, [2048, 2048, 1, 1], [1, 1, 64, 64])
        plan = manager._decode_partition_plan
        np.testing.assert_array_equal(np.bincount(plan.owner_ranks), [2, 2])
        for rank in range(manager.pcp_world_size):
            self.assertEqual(batch.num_scheduled_tokens[plan.owner_ranks == rank].sum(), 65)
        self.assertEqual(plan.max_num_tokens, 65)

    def test_uniform_query_length_preserves_plain_decode_placement(self):
        # Multiplying every q by the same factor (the MTP verify step, q=k+1)
        # scales all costs equally, preserving the greedy order and guard ratio.
        contexts = [1000, 1, 1000, 1, 500, 500, 2, 3]
        manager = make_manager()
        prepare(manager, contexts, [1] * len(contexts))
        plain = manager._decode_partition_plan.owner_ranks.copy()
        manager = make_manager()
        prepare(manager, contexts, [4] * len(contexts))
        np.testing.assert_array_equal(manager._decode_partition_plan.owner_ranks, plain)

    def test_mixed_query_lengths_drive_placement_by_true_work(self):
        # With mixed q the true per-request cost is q*c. Round-robin pairs
        # (req0, req2)/(req1, req3) here give true work 2250 vs 6000—the big
        # q=8 sits on the small context, so only the q-weighted proxy sees
        # the imbalance. The c-only proxy reads this batch as nearly flat and
        # keeps the greedy spread, which the old guard would have accepted.
        manager = make_manager()
        # req0: q=1, c=250 -> work 250; req1: q=4, c=500 -> work 2000;
        # req2: q=8, c=250 -> work 2000; req3: q=8, c=500 -> work 4000.
        # RR owners (0,1,0,1): true work 2250 vs 6000 — badly imbalanced.
        contexts = [250, 500, 250, 500]
        prepare(manager, contexts, [1, 4, 8, 8])
        plan = manager._decode_partition_plan
        work = [0, 0]
        for c, q, owner in zip(contexts, plan.num_scheduled_tokens, plan.owner_ranks, strict=True):
            work[owner] += int(c) * int(q)
        # Rank 0 takes req3 and req0, while rank 1 takes req1 and req2.
        self.assertEqual(sorted(work), [4000, 4250])
        rr_work = [
            1 * 250 + 8 * 250,  # rr owners 0,2
            4 * 500 + 8 * 500,  # rr owners 1,3
        ]
        self.assertLess(max(work), rr_work[1])
        # The kept layout is near-flat: max within the guard fraction of mean.
        self.assertLessEqual(max(work), 1.1 * sum(work) / 2)

    def test_round_robin_budget_allows_partial_decode_group(self):
        manager = make_manager()
        batch = prepare(manager, [5, 4, 4])
        plan = manager._decode_partition_plan
        self.assertEqual(sorted(np.bincount(plan.owner_ranks)), [1, 2])
        self.assertEqual(plan.max_num_local_rows, 2)
        self.assertEqual(manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np), 2)
        manager.validate_decode_dispatch(BatchExecutionDescriptor(CUDAGraphMode.FULL, 2, 2, 1))

    def test_old_graph_bucket_is_rejected(self):
        manager = make_manager()
        prepare(manager, [5, 4, 4])
        with self.assertRaisesRegex(RuntimeError, "token capacity"):
            manager.validate_decode_dispatch(BatchExecutionDescriptor(CUDAGraphMode.FULL, 1, 1, 1))
        self.assertIsNone(manager._decode_partition_plan)

    def test_round_robin_budget_blocks_larger_mixed_decode_layout(self):
        manager = make_manager()
        # Greedy could lower peak work from 127 to 119 by assigning 14 tokens
        # to one rank. The round-robin layout fits within 10 tokens per rank.
        batch = prepare(manager, [10, 20, 19, 7], [7, 3, 3, 7])
        np.testing.assert_array_equal(manager._decode_partition_plan.owner_ranks, [0, 1, 0, 1])
        self.assertEqual(manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np), 10)

    def test_round_robin_budget_allows_fixed_mtp_with_partial_group(self):
        manager = make_manager(world=8)
        # Nine requests of width four need eight tokens on one rank. Greedy
        # pairs the two cheaper requests and fits the same dispatch shape.
        batch = prepare(manager, [100] * 7 + [50, 50], [4] * 9)
        np.testing.assert_array_equal(manager._decode_partition_plan.owner_ranks, [0, 1, 2, 3, 4, 5, 6, 7, 7])
        self.assertEqual(manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np), 8)
        manager.validate_decode_dispatch(BatchExecutionDescriptor(CUDAGraphMode.FULL, 8, 2, 4))

    def test_physical_row_and_token_limits_constrain_candidates(self):
        for rows, tokens in ((2, 16), (16, 2)):
            with self.subTest(rows=rows, tokens=tokens):
                manager = make_manager(rows=rows, tokens=tokens)
                prepare(manager, [5, 4, 4, 4])
                plan = manager._decode_partition_plan
                np.testing.assert_array_equal(np.bincount(plan.owner_ranks), [2, 2])
                self.assertEqual(plan.max_num_local_rows, 2)
        manager = make_manager(rows=16)
        manager._local_block_tables = (np.empty((2, 1)),)
        prepare(manager, [5, 4, 4, 4])
        self.assertEqual(manager._decode_partition_plan.max_num_local_rows, 2)

    def test_prefill_reserves_segments_and_tokens(self):
        manager = make_manager()
        batch = prepare(manager, [99999, 4, 1, 4, 1], [8, 1, 1, 1, 1], [True, False, False, False, False])
        plan = manager._decode_partition_plan
        manager._decode_owner_ranks = plan.owner_ranks
        for rank in range(manager.pcp_world_size):
            chunks = list(manager._iter_rank_chunks(rank, batch.num_scheduled_tokens, batch.is_prefilling_np))
            self.assertEqual(sum(bool(batch.is_prefilling_np[i]) for i, _, _ in chunks), 2)
            self.assertEqual(len(chunks), 4)
            self.assertEqual(sum(q for _, _, q in chunks), 6)
        self.assertEqual((plan.max_num_tokens, plan.max_num_local_rows), (6, 4))
        manager.validate_decode_dispatch(BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 8, None))

    def test_round_robin_budget_counts_uneven_prefill_chunks(self):
        # The nine-token prefill contributes five tokens to rank 0 and four to
        # rank 1. The budget includes those chunks and the decode queries.
        phases = [True, False, False, False, False]
        cases = [
            ([10, 20, 19, 7], [7, 3, 3, 7], [0, 1, 0, 1], 15),
            ([100, 80, 80, 60], [4, 4, 4, 4], [0, 1, 1, 0], 13),
        ]
        for contexts, queries, owners, peak in cases:
            with self.subTest(queries=queries):
                manager = make_manager()
                batch = prepare(manager, [99999, *contexts], [9, *queries], phases)
                np.testing.assert_array_equal(manager._decode_partition_plan.owner_ranks, [-1, *owners])
                self.assertEqual(
                    manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np), peak
                )

    def test_empty_ranks_have_placeholder_rows(self):
        for num_tokens, expected_owner in ((1, 0), (0, -1)):
            with self.subTest(num_tokens=num_tokens):
                manager = make_manager(world=4)
                prepare(manager, [9, 9], [num_tokens, 0])
                plan = manager._decode_partition_plan
                self.assertEqual(plan.max_num_local_rows, 1)
                self.assertEqual(plan.max_num_tokens, num_tokens)
                np.testing.assert_array_equal(plan.owner_ranks, [expected_owner, -1])

    def test_plan_does_not_alias_mutable_inputs(self):
        manager = make_manager()
        batch = prepare(manager, [1000, 1000, 1, 1])
        plan = manager._decode_partition_plan
        batch.req_ids[0] = "changed"
        batch.num_scheduled_tokens[0] = 2
        batch.is_prefilling_np[0] = True
        batch.num_computed_tokens_np[:] = 0
        self.assertEqual(plan.req_ids[0], "r0")
        self.assertEqual(plan.num_scheduled_tokens[0], 1)
        self.assertFalse(plan.is_prefilling_np[0])
        for array in (plan.num_scheduled_tokens, plan.owner_ranks, plan.is_prefilling_np):
            with self.assertRaises(ValueError):
                array[0] = 0

    def test_changed_dispatch_metadata_invalidates_plan(self):
        for field in ("num_scheduled_tokens", "is_prefilling_np"):
            manager = make_manager()
            batch = prepare(manager, [1000, 1, 1000, 1])
            getattr(batch, field)[0] += 1
            with self.assertRaisesRegex(RuntimeError, "metadata changed"):
                manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np)
            self.assertIsNone(manager._decode_partition_plan)

    def test_dispatch_checks_rows_uniformity_and_physical_padding(self):
        invalid = [
            BatchExecutionDescriptor(CUDAGraphMode.FULL, 2, 1, 1),
            BatchExecutionDescriptor(CUDAGraphMode.FULL, 3, 2, 1),
            BatchExecutionDescriptor(CUDAGraphMode.FULL, 2, 2, None),
            BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 512, None),
        ]
        for desc in invalid:
            manager = make_manager()
            prepare(manager, [1000, 1, 1000, 1])
            with self.assertRaises(RuntimeError):
                manager.validate_decode_dispatch(desc)
        manager = make_manager()
        prepare(manager, [1000, 1, 1000, 1])
        manager.global_input_buffers.max_num_reqs = 3
        with self.assertRaisesRegex(RuntimeError, "global request capacity"):
            manager.validate_decode_dispatch(BatchExecutionDescriptor(CUDAGraphMode.FULL, 2, 2, 1))

    def test_disabled_p1_and_dcp_keep_original_policy(self):
        for policy, world, dcp in (("round_robin", 2, 1), ("load_balance", 1, 1), ("load_balance", 2, 2)):
            manager = make_manager(world)
            manager.decode_balance_policy = policy
            manager.vllm_config.parallel_config.decode_context_parallel_size = dcp
            prepare(manager, [1000, 1, 1000, 1])
            self.assertIsNone(manager._decode_partition_plan)

    def test_pp2_speculation_applies_load_balance(self):
        # The PP+speculation gate is removed: ownership only depends on the
        # scheduled counts, never on PP or speculation. MTP-like verify rows
        # (q = 1 + k > 1) place exactly like plain decodes.
        manager = make_manager()
        manager.vllm_config.parallel_config.pipeline_parallel_size = 2
        manager.vllm_config.speculative_config = object()
        batch = prepare(manager, [1000, 1, 1000, 1], [4, 1, 4, 1])
        plan = manager._decode_partition_plan
        self.assertIsNotNone(plan)
        # Rows lead the rank key: after the two long requests spread (one per
        # rank), the two short ones keep row counts tied and take rank order.
        np.testing.assert_array_equal(plan.owner_ranks, [0, 0, 1, 1])
        work = [0, 0]
        for c, q, owner in zip(batch.num_computed_tokens_np, plan.num_scheduled_tokens, plan.owner_ranks, strict=True):
            work[owner] += int(c) * int(q)
        self.assertEqual(work, [4001, 4001])
        # Verify rows (q = 1 + k) also pass dispatch validation as a decode
        # batch: five tokens land on each rank.
        manager._decode_owner_ranks = plan.owner_ranks
        manager.validate_decode_dispatch(BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 10, None))

    def test_partition_fail_loud_when_plan_lost_under_pp_speculation(self):
        # A stage that lost its plan would silently dispatch its decode rows
        # round-robin while other stages still gather by the planned owners.
        manager = make_manager()
        manager.vllm_config.parallel_config.pipeline_parallel_size = 2
        manager.vllm_config.speculative_config = object()
        batch = prepare(manager, [1000, 1, 1000, 1])
        manager.clear_decode_partition_plan()
        with (
            patch.object(PCPManager, "partition_batch", side_effect=AssertionError("parent must not run")),
            patch.object(pcp_module, "AscendInputBatch", SimpleNamespace),
            self.assertRaisesRegex(RuntimeError, "plan lost under PP\\+speculation"),
        ):
            manager.partition_batch(batch, BatchExecutionDescriptor(CUDAGraphMode.NONE, 2, 2))
        self.assertIsNone(manager._decode_partition_plan)
        self.assertIsNone(manager._decode_owner_ranks)

    def test_partition_plan_loss_is_tolerated_without_pp_or_speculation(self):
        # Outside the dangerous PP+speculation combination the historical
        # silent round-robin fallback stays available (DP-only replicas, or a
        # single-PP deployment where every stage sees the whole batch).
        for pp, spec in ((1, object()), (2, None)):
            manager = make_manager()
            manager.vllm_config.parallel_config.pipeline_parallel_size = pp
            manager.vllm_config.speculative_config = spec
            batch = prepare(manager, [1000, 1, 1000, 1])
            manager.clear_decode_partition_plan()
            with (
                patch.object(PCPManager, "partition_batch", return_value=SimpleNamespace()),
                patch.object(pcp_module, "AscendInputBatch", SimpleNamespace),
                patch.object(manager, "_finalize_partition", return_value=SimpleNamespace()),
            ):
                manager.partition_batch(batch, BatchExecutionDescriptor(CUDAGraphMode.NONE, 2, 2))
            self.assertIsNone(manager._decode_partition_plan)

    def test_seeded_batches_preserve_coverage_and_never_worsen_objective(self):
        rng = np.random.default_rng(17803)
        for case in range(240):
            n = int(rng.integers(1, 33))
            world = int(rng.choice([2, 4, 8, 16]))
            q = rng.integers(0, 9, n)
            c = rng.integers(0, 65536, n)
            prefill = rng.random(n) < (0.25 if case % 2 else 0.0)
            manager = make_manager(world, tokens=1024)
            batch = prepare(manager, c, q, prefill)
            plan = manager._decode_partition_plan
            decode = np.flatnonzero((q > 0) & ~prefill)
            work, rr = [0] * world, [0] * world
            for ordinal, i in enumerate(decode):
                cost = int(c[i]) * int(q[i])
                work[plan.owner_ranks[i]] += cost
                rr[ordinal % world] += cost
            self.assertLessEqual(max(work), max(rr))
            manager._decode_owner_ranks = plan.owner_ranks
            chunks = [list(manager._iter_rank_chunks(r, q, prefill)) for r in range(world)]
            coverage = np.zeros(n, dtype=np.int64)
            for rank_chunks in chunks:
                for i, _, length in rank_chunks:
                    coverage[i] += length
            np.testing.assert_array_equal(coverage, q)
            expected_tokens = max(sum(q for _, _, q in rank_chunks) for rank_chunks in chunks)
            expected_rows = max(max(1, len(rank_chunks)) for rank_chunks in chunks)
            self.assertEqual(plan.max_num_tokens, expected_tokens)
            self.assertEqual(plan.max_num_local_rows, expected_rows)
            self.assertEqual(
                manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, prefill),
                expected_tokens,
            )

    def test_partition_checks_structure_but_allows_corrected_execution_lengths(self):
        manager = make_manager()
        batch = prepare(manager, [1000, 1, 1000, 1])
        expected = manager._decode_partition_plan.owner_ranks.copy()
        batch.num_computed_tokens_np -= 1
        local = SimpleNamespace()
        desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 2, 2, 1)

        def parent(instance, actual, descriptor):
            self.assertIs(actual, batch)
            self.assertIs(descriptor, desc)
            np.testing.assert_array_equal(instance._decode_owner_ranks, expected)
            return local

        with (
            patch.object(PCPManager, "partition_batch", parent),
            patch.object(pcp_module, "AscendInputBatch", SimpleNamespace),
            patch.object(manager, "_finalize_partition", return_value=local),
        ):
            self.assertIs(manager.partition_batch(batch, desc), local)
        self.assertIs(manager._local_batch, local)
        self.assertIsNone(manager._decode_partition_plan)
        self.assertIsNone(manager._decode_owner_ranks)

    def test_partition_cleans_up_on_failure_and_rejects_changed_order(self):
        for changed in (False, True):
            manager = make_manager()
            batch = prepare(manager, [1000, 1, 1000, 1])
            if changed:
                batch.req_ids.reverse()
            with (
                patch.object(PCPManager, "partition_batch", side_effect=RuntimeError("parent failed")) as parent,
                self.assertRaisesRegex(RuntimeError, "metadata changed" if changed else "parent failed"),
            ):
                manager.partition_batch(batch, BatchExecutionDescriptor(CUDAGraphMode.NONE, 2, 2))
            self.assertEqual(parent.call_count, int(not changed))
            self.assertIsNone(manager._decode_partition_plan)
            self.assertIsNone(manager._decode_owner_ranks)


class TestBalanceRunner(TestCase):
    def test_gather_indexes_cpu_counts_after_reorder_without_device_sync(self):
        for speculative in (False, True):
            for skip_sync in (False, True):
                manager = make_manager()
                manager.vllm_config.speculative_config = object() if speculative else None
                runner = NPUModelRunner.__new__(NPUModelRunner)
                runner.pcp_manager = manager
                runner._target_uses_flashmla = True
                runner.adaptive_verification = None
                runner._update_seq_lens_cpu = Mock(side_effect=AssertionError("cost must not sync device lengths"))
                runner._can_skip_spec_cpu_length_sync = Mock(return_value=skip_sync)
                runner.num_computed_tokens_event = Mock()
                cpu_counts = [10, 0, 42, 1000, 0, 20]
                runner.req_states = SimpleNamespace(num_computed_tokens_np=np.array(cpu_counts, dtype=np.int32))
                original_batch = make_gather_batch_state(4, has_prefill=True)
                original_batch.req_ids = ["a", "b", "c", "new"]
                original_batch.idx_mapping_np = np.array([0, 3, 5, 2], dtype=np.intp)
                batch = SimpleNamespace(
                    req_ids=["new", "c", "b", "a"],
                    idx_mapping_np=np.array([2, 5, 3, 0], dtype=np.intp),
                    num_scheduled_tokens=np.ones(4, dtype=np.int32),
                    is_prefilling_np=np.zeros(4, dtype=np.bool_),
                )
                scheduler = SimpleNamespace(
                    scheduled_spec_decode_tokens={"b": [1]} if speculative else {},
                )
                with (
                    patch.object(
                        GPUModelRunner,
                        "gather_batch_req_state",
                        return_value=(original_batch, None),
                    ),
                    patch.object(runner_module, "prepare_flashmla_batch_req_state", return_value=(batch, 1)),
                    patch.object(
                        manager, "prepare_decode_partition", wraps=manager.prepare_decode_partition
                    ) as plan_mock,
                ):
                    self.assertEqual(runner.gather_batch_req_state(scheduler, False), (batch, 1))
                plan = manager._decode_partition_plan
                self.assertEqual(plan.req_ids, tuple(batch.req_ids))
                cost_context_lens = plan_mock.call_args.args[3]
                np.testing.assert_array_equal(cost_context_lens, [42, 20, 1000, 10])
                self.assertEqual(cost_context_lens.dtype, np.int64)
                runner._update_seq_lens_cpu.assert_not_called()
                runner._can_skip_spec_cpu_length_sync.assert_not_called()
                runner.num_computed_tokens_event.synchronize.assert_not_called()
                np.testing.assert_array_equal(runner.req_states.num_computed_tokens_np, cpu_counts)

    def test_dummy_adaptive_and_disabled_paths_do_not_plan(self):
        for dummy, adaptive, policy in (
            (True, False, "load_balance"),
            (False, True, "load_balance"),
            (False, False, "round_robin"),
        ):
            manager = make_manager()
            prepare(manager, [1000, 1, 1000, 1])
            manager.decode_balance_policy = policy
            runner = NPUModelRunner.__new__(NPUModelRunner)
            runner.pcp_manager = manager
            runner._target_uses_flashmla = False
            runner.adaptive_verification = object() if adaptive else None
            with patch.object(
                GPUModelRunner,
                "gather_batch_req_state",
                return_value=(make_gather_batch_state(4, has_prefill=True), None),
            ):
                runner.gather_batch_req_state(SimpleNamespace(scheduled_spec_decode_tokens={"a": [1]}), dummy)
            self.assertIsNone(manager._decode_partition_plan)

    def test_unplanned_dispatch_keeps_existing_uniform_and_profile_behavior(self):
        for graph, rows, tokens, q, expected_rows in (
            (SimpleNamespace(vllm_config=make_manager().vllm_config), 4, 2, 1, 2),
            (None, 3, 8, None, 3),
        ):
            with patch.object(dispatch_module, "_dispatch_cg_and_sync_dp", return_value=(object(), None)) as dispatch:
                dispatch_module.dispatch_cg_and_sync_dp(graph, rows, tokens, q, 1, 0)
                self.assertEqual(dispatch.call_args.args[1], expected_rows)


class TestBalanceConfig(TestCase):
    def test_defaults_and_valid_values(self):
        cfg = AscendConfig(sparse_kv_offload_config=SimpleNamespace(enabled=False))
        self.assertEqual(cfg.pcp_decode_balance_policy, "round_robin")
        self.assertEqual(cfg.pcp_decode_balance_flatten_guard_tau, 0.10)
        for tau in (0.0, 0.5):
            cfg = AscendConfig(
                sparse_kv_offload_config=SimpleNamespace(enabled=False),
                pcp_decode_balance_policy="load_balance",
                pcp_decode_balance_flatten_guard_tau=tau,
            )
            self.assertEqual(cfg.pcp_decode_balance_flatten_guard_tau, tau)

    def test_invalid_policy_and_tau(self):
        for value in ("context", "balanced", None):
            with self.assertRaisesRegex(ValueError, "pcp_decode_balance_policy"):
                AscendConfig(sparse_kv_offload_config=SimpleNamespace(enabled=False), pcp_decode_balance_policy=value)
        for value in (-0.1, float("nan"), float("inf"), True, "0.1"):
            with self.assertRaisesRegex(ValueError, "pcp_decode_balance_flatten_guard_tau"):
                AscendConfig(
                    sparse_kv_offload_config=SimpleNamespace(enabled=False),
                    pcp_decode_balance_flatten_guard_tau=value,
                )
