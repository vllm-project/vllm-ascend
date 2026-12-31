# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu import pcp_manager as vllm_pcp_manager
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.pcp_manager import PCPManager

from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.worker.v2 import model_runner as runner_module
from vllm_ascend.worker.v2 import pcp_manager as pcp_module
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.pcp_manager import AscendPCPDecodeBalanceManager, AscendPCPManager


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


def make_manager(world=2, manager_cls=AscendPCPDecodeBalanceManager):
    manager = manager_cls.__new__(manager_cls)
    manager.pcp_world_size = world
    manager.pcp_rank = 0
    manager.dcp_world_size = 1
    manager.shard_decode_requests = True
    parallel_config = _MockParallelConfig(
        pipeline_parallel_size=1, prefill_context_parallel_size=world, decode_context_parallel_size=1
    )
    manager.vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        speculative_config=None,
        model_config=None,
    )
    manager._input_buffers = SimpleNamespace(max_num_reqs=64, max_num_tokens=256)
    manager._local_block_tables = (np.empty((64, 1)),)
    manager.global_input_buffers = SimpleNamespace(max_num_reqs=64, max_num_tokens=256)
    if manager_cls is AscendPCPDecodeBalanceManager:
        manager.decode_balance_flatten_guard_tau = 0.10
        manager.clear_decode_partition_plan()
    return manager


def prepare(manager, contexts, counts=None, prefilling=None):
    n = len(contexts)
    batch = SimpleNamespace(
        req_ids=[f"r{i}" for i in range(n)],
        num_scheduled_tokens=np.array([1] * n if counts is None else counts, dtype=np.int32),
        is_prefilling_np=np.array([False] * n if prefilling is None else prefilling, dtype=np.bool_),
        num_computed_tokens_np=np.array(contexts, dtype=np.int32),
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

    def test_flatten_guard_can_reject_greedy_placement(self):
        contexts = [50, 1, 1, 1] * 3
        round_robin = [0, 1, 2, 3] * 3
        manager = make_manager(4)
        prepare(manager, contexts)
        np.testing.assert_array_equal(manager._decode_partition_plan.owner_ranks, round_robin)

        manager.decode_balance_flatten_guard_tau = 10.0
        prepare(manager, contexts)
        self.assertFalse(np.array_equal(manager._decode_partition_plan.owner_ranks, round_robin))

    def test_mixed_query_lengths_drive_placement_by_true_work(self):
        manager = make_manager()
        # Query-weighted work is [250, 2000, 2000, 4000]. LB reduces the peak
        # from 6000 to 4250 within the same 12-token rank-local budget.
        prepare(manager, [250, 500, 250, 500], [1, 4, 8, 8])
        plan = manager._decode_partition_plan
        np.testing.assert_array_equal(plan.owner_ranks, [0, 1, 1, 0])
        self.assertEqual(plan.max_num_tokens, 12)

    def test_int32_contexts_do_not_overflow_decode_work(self):
        manager = make_manager()
        # Each long request costs 4 * 2**29, just beyond signed int32.
        with np.errstate(over="raise"):
            prepare(manager, [2**29, 1] * 2, [4] * 4)
        np.testing.assert_array_equal(manager._decode_partition_plan.owner_ranks, [0, 0, 1, 1])

    def test_round_robin_budget_blocks_larger_mixed_decode_layout(self):
        manager = make_manager()
        # Greedy could lower peak work from 127 to 119 by assigning 14 tokens
        # to one rank. The round-robin layout fits within 10 tokens per rank.
        batch = prepare(manager, [10, 20, 19, 7], [7, 3, 3, 7])
        np.testing.assert_array_equal(manager._decode_partition_plan.owner_ranks, [0, 1, 0, 1])
        self.assertEqual(manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np), 10)

    def test_fixed_mtp_with_partial_group_under_pp(self):
        manager = make_manager(world=8)
        manager.vllm_config.parallel_config.pipeline_parallel_size = 2
        manager.vllm_config.speculative_config = object()
        # Nine four-token requests need eight tokens on one rank. Pairing the
        # two cheaper requests balances work at the same graph size.
        batch = prepare(manager, [100] * 7 + [50, 50], [4] * 9)
        np.testing.assert_array_equal(manager._decode_partition_plan.owner_ranks, [0, 1, 2, 3, 4, 5, 6, 7, 7])
        self.assertEqual(manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np), 8)
        manager.validate_decode_dispatch(BatchExecutionDescriptor(CUDAGraphMode.FULL, 8, 2, 4))

    def test_round_robin_budget_counts_uneven_prefill_chunks(self):
        manager = make_manager()
        # Upstream PCP places three prefill tokens on rank 0 and six on rank 1.
        batch = prepare(manager, [99999, 100, 80, 80, 60], [9, 4, 4, 4, 4], [True, False, False, False, False])
        plan = manager._decode_partition_plan
        np.testing.assert_array_equal(plan.owner_ranks, [-1, 0, 1, 1, 0])
        self.assertEqual(plan.max_num_local_rows, 4)
        self.assertEqual(manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np), 14)
        manager.validate_decode_dispatch(BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 16, None))

    def test_short_prefill_only_uses_upstream_without_plan(self):
        manager = make_manager(4)
        batch = prepare(manager, [0, 0], [1, 3], [True, True])
        self.assertIsNone(manager._decode_partition_plan)
        self.assertEqual(manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np), 2)

    def test_short_prefill_is_preserved_with_a_decode_plan(self):
        for contexts, owners in (
            ([100, 80, 80, 60], [-1, 0, 1, 1, 0]),
            ([80, 80, 80, 80], [-1, 0, 1, 0, 1]),
        ):
            with self.subTest(owners=owners):
                manager = make_manager()
                batch = prepare(manager, [0, *contexts], [1, 4, 4, 4, 4], [True, False, False, False, False])
                plan = manager._decode_partition_plan
                assert plan is not None
                np.testing.assert_array_equal(plan.owner_ranks, owners)
                has_query_segment = hasattr(vllm_pcp_manager, "QuerySegment")
                with patch.object(manager, "_decode_owner_ranks", plan.owner_ranks):
                    if has_query_segment:
                        rank_chunks = manager._partition_queries(batch.num_scheduled_tokens, batch.is_prefilling_np)
                    else:
                        rank_chunks = [
                            list(manager._iter_rank_chunks(rank, batch.num_scheduled_tokens, batch.is_prefilling_np))
                            for rank in range(manager.pcp_world_size)
                        ]
                    prefill_chunks = [
                        [(offset, length) for req_idx, offset, length in chunks if req_idx == 0]
                        for chunks in rank_chunks
                    ]
                    decode_owners = [[req_idx for req_idx, _, _ in chunks if req_idx > 0] for chunks in rank_chunks]
                self.assertEqual(prefill_chunks, [[(0, 1)], []])
                self.assertEqual(
                    decode_owners,
                    [np.flatnonzero(plan.owner_ranks == rank).tolist() for rank in range(manager.pcp_world_size)],
                )
                if has_query_segment:
                    # Upstream vLLM main partitions decodes before prefills on each rank.
                    self.assertEqual(rank_chunks[0][-1], (0, 0, 1))
                self.assertEqual((plan.max_num_tokens, plan.max_num_local_rows), (9, 3))

    def test_changed_phase_mask_invalidates_the_snapshot(self):
        manager = make_manager()
        batch = prepare(manager, [1000, 1, 1000, 1])
        plan = manager._decode_partition_plan
        batch.is_prefilling_np[0] = True
        self.assertFalse(plan.is_prefilling_np[0])
        with self.assertRaisesRegex(RuntimeError, "metadata changed"):
            manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np)
        self.assertIsNone(manager._decode_partition_plan)

    def test_dispatch_rejects_incompatible_graph_sizes(self):
        manager = make_manager()
        for desc, message in (
            (BatchExecutionDescriptor(CUDAGraphMode.FULL, 1, 1, 1), "token capacity"),
            (BatchExecutionDescriptor(CUDAGraphMode.FULL, 2, 1, 1), "request capacity"),
            (BatchExecutionDescriptor(CUDAGraphMode.FULL, 2, 2, None), "uniform decode plan"),
            (BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 512, None), "input buffer capacity"),
        ):
            with self.subTest(desc=desc):
                prepare(manager, [1000, 1, 1000, 1])
                with self.assertRaisesRegex(RuntimeError, message):
                    manager.validate_decode_dispatch(desc)
                self.assertIsNone(manager._decode_partition_plan)
        manager.global_input_buffers.max_num_reqs = 3
        prepare(manager, [1000, 1, 1000, 1])
        with self.assertRaisesRegex(RuntimeError, "global request capacity"):
            manager.validate_decode_dispatch(BatchExecutionDescriptor(CUDAGraphMode.FULL, 2, 2, 1))

    def test_partition_rejects_missing_plan_under_pp_speculation(self):
        for cached_tail in (False, True):
            with self.subTest(cached_tail=cached_tail):
                manager = make_manager()
                manager.vllm_config.parallel_config.pipeline_parallel_size = 2
                manager.vllm_config.speculative_config = object()
                batch = prepare(manager, [1000, 1, 1000, 1])
                manager.clear_decode_partition_plan()
                if cached_tail:
                    batch.is_prefilling_np[:] = True
                    batch.prefill_runs_as_decode_np = batch.is_prefilling_np.copy()
                with (
                    patch.object(PCPManager, "partition_batch") as parent,
                    patch.object(
                        pcp_module,
                        "replace",
                        side_effect=lambda batch, **kwargs: SimpleNamespace(**(vars(batch) | kwargs)),
                    ),
                    self.assertRaisesRegex(RuntimeError, r"plan lost under PP\+speculation"),
                ):
                    manager.partition_batch(batch, BatchExecutionDescriptor(CUDAGraphMode.NONE, 2, 2))
                parent.assert_not_called()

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
        manager = make_manager()
        manager.vllm_config.speculative_config = object()
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.pcp_manager = manager
        runner.vllm_config = manager.vllm_config
        runner._target_uses_flashmla = True
        runner.adaptive_verification = None
        runner._update_seq_lens_cpu = Mock()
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
        scheduler = SimpleNamespace(scheduled_spec_decode_tokens={"b": [1]})
        with (
            patch.object(GPUModelRunner, "gather_batch_req_state", return_value=(original_batch, None)),
            patch.object(runner_module, "prepare_flashmla_batch_req_state", return_value=(batch, 1)),
            patch.object(manager, "prepare_decode_partition", wraps=manager.prepare_decode_partition) as plan_mock,
        ):
            self.assertEqual(runner.gather_batch_req_state(scheduler, False), (batch, 1))
        self.assertEqual(manager._decode_partition_plan.req_ids, tuple(batch.req_ids))
        cost_context_lens = plan_mock.call_args.args[3]
        np.testing.assert_array_equal(cost_context_lens, [42, 20, 1000, 10])
        self.assertEqual(cost_context_lens.dtype, runner.req_states.num_computed_tokens_np.dtype)
        runner._update_seq_lens_cpu.assert_not_called()
        runner.num_computed_tokens_event.synchronize.assert_not_called()
        np.testing.assert_array_equal(runner.req_states.num_computed_tokens_np, cpu_counts)

    def test_dummy_adaptive_and_disabled_paths_do_not_plan(self):
        for dummy, adaptive, manager_cls in (
            (True, False, AscendPCPDecodeBalanceManager),
            (False, True, AscendPCPDecodeBalanceManager),
            (False, False, AscendPCPManager),
        ):
            manager = make_manager(manager_cls=manager_cls)
            if manager_cls is AscendPCPDecodeBalanceManager:
                prepare(manager, [1000, 1, 1000, 1])
            runner = NPUModelRunner.__new__(NPUModelRunner)
            runner.pcp_manager = manager
            runner.vllm_config = manager.vllm_config
            runner._target_uses_flashmla = False
            runner.adaptive_verification = object() if adaptive else None
            with (
                patch.object(
                    GPUModelRunner,
                    "gather_batch_req_state",
                    return_value=(make_gather_batch_state(4, has_prefill=True), None),
                ),
                patch.object(AscendPCPDecodeBalanceManager, "prepare_decode_partition") as plan_mock,
            ):
                runner.gather_batch_req_state(SimpleNamespace(scheduled_spec_decode_tokens={"a": [1]}), dummy)
            plan_mock.assert_not_called()
            if manager_cls is AscendPCPDecodeBalanceManager:
                self.assertIsNone(manager._decode_partition_plan)


class TestBalanceConfig(TestCase):
    def test_policy_and_tau_defaults(self):
        cfg = AscendConfig(sparse_kv_offload_config=SimpleNamespace(enabled=False))
        self.assertEqual(cfg.pcp_decode_balance_policy, "round_robin")
        self.assertEqual(cfg.pcp_decode_balance_flatten_guard_tau, 0.10)

    def test_tau_accepts_integer_zero(self):
        cfg = AscendConfig(
            sparse_kv_offload_config=SimpleNamespace(enabled=False), pcp_decode_balance_flatten_guard_tau=0
        )
        self.assertIs(type(cfg.pcp_decode_balance_flatten_guard_tau), float)
        self.assertEqual(cfg.pcp_decode_balance_flatten_guard_tau, 0.0)

    def test_invalid_policy_and_tau(self):
        for key, value in (
            ("pcp_decode_balance_policy", "balanced"),
            ("pcp_decode_balance_flatten_guard_tau", -0.1),
            ("pcp_decode_balance_flatten_guard_tau", float("inf")),
            ("pcp_decode_balance_flatten_guard_tau", True),
            ("pcp_decode_balance_flatten_guard_tau", "0.0"),
        ):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                AscendConfig(sparse_kv_offload_config=SimpleNamespace(enabled=False), **{key: value})
