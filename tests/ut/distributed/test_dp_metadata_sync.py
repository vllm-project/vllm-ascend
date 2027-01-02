# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests. The native tests also run directly with just NumPy and the built .so."""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

_HAS_TORCH = find_spec("torch") is not None
if _HAS_TORCH:
    import torch
    import torch.distributed as dist

    from vllm_ascend.distributed import dp_metadata_sync as sync
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "vllm_ascend" / "distributed"))
    import _shm_dp_sync


def _native():
    return sync._load_shm_ext() if _HAS_TORCH else _shm_dp_sync


def _run_processes(worker, size, *args):
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as directory:
        processes = [ctx.Process(target=worker, args=(r, size, directory, *args)) for r in range(size)]
        try:
            for process in processes:
                process.start()
            deadline = time.monotonic() + 120
            for process in processes:
                process.join(max(0, deadline - time.monotonic()))
            assert [p.exitcode for p in processes] == [0] * size, [(p.pid, p.exitcode) for p in processes]
            assert not list(Path(directory).iterdir()), "SHM name leaked after close"
        finally:
            for process in processes:
                if process.is_alive():
                    process.kill()
                    process.join()


def _native_worker(rank, world, directory, nodes, epochs):
    size = world // nodes
    node, local_rank = divmod(rank, size)
    factory = _native().ShmCollective.create_or_attach
    path = os.path.join(directory, f"cohort-{node}")
    with ExitStack() as stack:
        local = factory(path, local_rank, size, local_rank == 0, unlink_after_attach=True)
        stack.callback(local.close)
        leader = None
        if nodes > 1 and local_rank == 0:
            leader = factory(os.path.join(directory, "leaders"), node, nodes, node == 0, True)
            stack.callback(leader.close)
        for dtype, suffix in ((np.int32, "i32"), (np.int64, "i64"), (np.float32, "f32")):
            for op, fn in enumerate((sum, max, min)):
                data = np.full(1024, rank - 5, dtype=dtype)
                data[0] = 0.25 * rank if dtype == np.float32 else 12 - rank
                if nodes == 1:
                    getattr(local, f"all_reduce_{suffix}")(data, data.size, op)
                else:
                    is_leader = getattr(local, f"reduce_to_leader_{suffix}")(data, data.size, op)
                    assert is_leader == (local_rank == 0)
                    if is_leader:
                        getattr(leader, f"all_reduce_{suffix}")(data, data.size, op)
                    getattr(local, f"broadcast_from_leader_{suffix}")(data, data.size)
                assert data[0] == fn((0.25 * r if dtype == np.float32 else 12 - r) for r in range(world))
                assert (data[1:] == fn(r - 5 for r in range(world))).all()
                assert not os.path.exists(path), "SHM must already be unlinked while mapped"

        values = np.array([rank, 0, -rank, 2**57 + rank], dtype=np.int64)
        result = np.empty((world, 4), dtype=np.int64)
        partial = np.empty((size, 4), dtype=np.int64) if local_rank == 0 else None
        expected = np.array([[r, 0, -r, 2**57 + r] for r in range(world)], dtype=np.int64)
        # Deliberately straggle on rotating ranks while the fastest peers
        # start writing the next slot. Check every row on every epoch.
        for epoch in range(epochs):
            if epoch % 499 == 0 and rank == epoch % world:
                time.sleep(0.0005)
            values[1] = epoch
            if nodes == 1:
                local.all_gather_i64(values, result, 4)
            else:
                if local.gather_to_leader_i64(values, partial, 4):
                    leader.all_gather_i64(partial, result, size * 4)
                local.broadcast_from_leader_i64(result, result.size)
            expected[:, 1] = epoch
            assert np.array_equal(result, expected), (rank, epoch, result)
        # Check wraparound semantics without signed C++ overflow.
        if nodes == 1:
            for dtype, method in ((np.int32, local.all_reduce_i32), (np.int64, local.all_reduce_i64)):
                value = np.array([np.iinfo(dtype).max if rank == 0 else int(rank == 1)], dtype=dtype)
                method(value, 1, 0)
                assert value[0] == np.iinfo(dtype).min


class TestNativeCollective(unittest.TestCase):
    def setUp(self):
        if _native() is None:
            self.skipTest("no native SHM extension or C++ compiler")

    def test_reduce_gather_and_epoch_reuse(self):
        for nodes, size in ((1, 2), (1, 4), (1, 8), (2, 4), (4, 2)):
            with self.subTest(nodes=nodes, size=size):
                _run_processes(_native_worker, nodes * size, nodes, 10007 if nodes == 1 else 5001)

    def test_bounds_lifetime_and_missing_peer(self):
        create = _native().ShmCollective.create_or_attach
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "shm")
            with self.assertRaises(ValueError):
                create(path, 0, 65, True)
            handle = create(path, 0, 1, True)
            buf = bytearray(8)
            with self.assertRaises(FileExistsError):
                create(path, 0, 1, True)
            with self.assertRaises(ValueError):
                create(path, 0, 2, False)
            handle.unlink()
            handle.unlink()
            self.assertFalse(os.path.exists(path))
            for count, op in ((0, 0), (2, 0), (1025, 0), (1, -1), (1, 3)):
                with self.subTest(count=count, op=op), self.assertRaises(ValueError):
                    handle.all_reduce_i64(buf, count, op)
            with self.assertRaises((BufferError, TypeError)):
                handle.all_reduce_i64(bytes(buf), 1, 0)
            with self.assertRaises(RuntimeError):
                handle.broadcast_from_leader_i64(buf, 1)
            self.assertTrue(handle.reduce_to_leader_i64(buf, 1, 0))
            with self.assertRaises(RuntimeError):
                handle.all_reduce_i64(buf, 1, 0)
            handle.broadcast_from_leader_i64(buf, 1)
            handle.close()
            handle.close()
            with self.assertRaises(RuntimeError):
                handle.all_reduce_i64(buf, 1, 0)
            handle = create(path, 0, 2, True, spin_iters=0, timeout_ms=25)
            with self.assertRaises(TimeoutError):
                handle.all_reduce_i64(buf, 1, 0)
            with self.assertRaises(TimeoutError):
                handle.all_reduce_i64(buf, 1, 0)
            handle.close()
            self.assertFalse(os.path.exists(path))

    def test_slow_path_and_mismatch(self):
        create = _native().ShmCollective.create_or_attach
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=2) as pool:
            path = os.path.join(tmp, "shm")
            a = create(path, 0, 2, True, spin_iters=0, timeout_ms=2000)
            b = create(path, 1, 2, False, spin_iters=0, timeout_ms=2000)
            a.unlink()
            x, y = np.array([1], np.int64), np.array([2], np.int64)
            for epoch in range(12):
                first, second = (a, b) if epoch % 2 else (b, a)
                future = pool.submit(first.all_reduce_i64, x, 1, 0)
                time.sleep(0.002)
                second.all_reduce_i64(y, 1, 0)
                future.result()
                assert x[0] == y[0] == 3 * 2**epoch
            future = pool.submit(b.all_reduce_i64, x, 1, 1)
            with self.assertRaises(RuntimeError):
                a.all_reduce_i64(y, 1, 0)
            with self.assertRaises(RuntimeError):
                future.result()
            a.close()
            b.close()


def _plane_worker(rank, size, directory, nodes, pure):
    local_size = size // nodes
    node, local_rank = divmod(rank, local_size)
    plane_type = sync.HierarchicalDPControlPlane
    with ExitStack() as stack:
        leader = None
        if local_rank == 0 and nodes > 1:
            leader = plane_type(node, nodes, 0, 1, os.path.join(directory, "leaders"), pure_python=pure)
            stack.callback(leader.close)

        def reduce_fn(tensor, op):
            assert leader is not None
            return leader.all_reduce_(tensor, op)

        def gather_fn(local):
            assert leader is not None
            return leader.all_gather_i64(local.reshape(-1).tolist()).reshape(size, -1)

        plane = plane_type(
            local_rank,
            local_size,
            node,
            nodes,
            os.path.join(directory, f"local-{node}"),
            reduce_fn,
            gather_fn,
            pure_python=pure,
        )
        stack.callback(plane.close)
        for dtype in (torch.int32, torch.int64, torch.float32):
            for op, func in ((dist.ReduceOp.SUM, sum), (dist.ReduceOp.MAX, max), (dist.ReduceOp.MIN, min)):
                tensor = torch.tensor([[rank, -rank]], dtype=dtype)
                assert sync.fast_cpu_all_reduce_(tensor, group=plane, op=op) is tensor
                assert tensor.tolist() == [[func(range(size)), func(-r for r in range(size))]]
        assert sync.fast_cpu_all_gather_i64([rank, -rank], plane).tolist() == [[r, -r] for r in range(size)]
        for epoch in range(32):
            # Rank 0 joins as an idle rank. A remote grammar request suppresses
            # the piggyback on all ranks, including that idle peer.
            if not (epoch % 3 == 1 and rank == 1):
                sync.set_pending_lmhead_piggyback(rank != 1 or epoch % 3 != 2, rank * 2, rank == 1)
            result = sync.sync_step_metadata(
                sync.StepMetaPayload(rank + 1, 2, 3, 4, 0, rank, 1),
                (2**51 + rank, -rank, rank % 4, epoch),
                dp_group=plane,
            )
            assert result.transport == ("hierarchical_shm" if nodes > 1 else "shm")
            assert result.dp_matrix[0].tolist() == list(range(1, size + 1))
            assert result.aux_per_rank.tolist() == [[2**51 + r, -r, r % 4, epoch] for r in range(size)]
            assert result.aux_matrix.tolist() == result.aux_per_rank.T.tolist()
            assert result.aux_sum[1] == -sum(range(size))
            expected = None if epoch % 3 == 1 else (epoch % 3 == 0, 2 * (size - 1), True)
            assert result.lmhead_decision == sync.consume_piggybacked_lmhead_decision() == expected
            assert sync.consume_piggybacked_lmhead_decision() is None
        if pure and nodes == 1:
            # A mismatched operation must fail both peers, including the
            # follower that is already waiting for a release.
            op = dist.ReduceOp.SUM if rank == 0 else dist.ReduceOp.MIN
            with unittest.TestCase().assertRaisesRegex(RuntimeError, "SHM collective"):
                plane.all_reduce_(torch.tensor([rank], dtype=torch.int64), op)


@unittest.skipUnless(_HAS_TORCH, "requires CPU torch")
class TestDPMetadataSync(unittest.TestCase):
    def setUp(self):
        enabled = patch.object(sync, "_is_fast_dp_sync_enabled", return_value=True)
        enabled.start()
        self.addCleanup(enabled.stop)
        self.addCleanup(sync.register_step_aux_provider, None)
        self.addCleanup(sync.clear_pending_lmhead_piggyback)

    def test_explicit_control_plane(self):
        for size, nodes, pure in ((2, 1, True), (4, 2, True), (8, 2, False), (8, 4, False)):
            with self.subTest(size=size, nodes=nodes, pure=pure):
                _run_processes(_plane_worker, size, nodes, pure)

    def test_local_replication_and_context_isolation(self):
        payload = sync.StepMetaPayload(13, 2)
        with patch.object(sync, "_control_plane", side_effect=AssertionError("unexpected collective")):
            result = sync.sync_step_metadata(payload, dp_size=1)
            self.assertEqual(result.transport, "local")
            self.assertEqual(result.dp_matrix.tolist(), [[13], [2], [0], [-1], [0], [0], [0]])
            self.assertEqual(result.dp_matrix.dtype, torch.int32)
            self.assertEqual(result.dp_matrix.device.type, "cpu")
            self.assertEqual(result.aux_matrix.shape, (0, 1))
            self.assertEqual(result.aux_per_rank.shape, (1, 0))
            self.assertEqual(result.aux_max, ())
            sync.set_pending_lmhead_piggyback(True, 0, False)
            result = sync.sync_step_metadata(payload, (-5, 17), dp_size=4, dp_rank=2, skip_coordination=True)
            self.assertEqual(result.aux_per_rank.tolist(), [[-5, 17]] * 4)
            self.assertEqual(result.aux_sum, (-20, 68))
            self.assertEqual(result.lmhead_decision, (True, 1, False))
            self.assertIsNone(sync.consume_piggybacked_lmhead_decision())
        self.assertIs(sync.get_last_synced_step_meta(), result)
        sync.register_step_aux_provider(lambda: (3,))
        with ThreadPoolExecutor(max_workers=1) as pool:
            self.assertIsNone(pool.submit(sync.get_last_synced_step_meta).result())
            self.assertIsNone(pool.submit(sync.get_step_aux_provider).result())

    def test_one_packed_gloo_vote_with_registered_r1_and_lmhead(self):
        provider = Mock(return_value=(843, 37, 5, 2**56))
        sync.register_step_aux_provider(provider)
        sync.set_pending_lmhead_piggyback(True, 3, False)
        local = [9, 2, 3, 3, 0, 3, 1]
        other = [17, 1, 0, -1, 0, 6, 0]

        def reduce(matrix):
            self.assertEqual(matrix.shape, (14, 2))
            self.assertEqual(matrix.dtype, torch.int64)
            self.assertEqual(matrix[:, 1].tolist(), local + [1, 3, 0, 843, 37, 5, 2**56])
            self.assertEqual(matrix[:, 0].tolist(), [0] * 14)
            matrix[:, 0] = torch.tensor(other + [1, 11, 1, 720, 41, 4, 2**56 + 1], dtype=torch.int64)

        group = NS(world_size=2, rank_in_group=1, dead_dp_ranks=set(), cpu_all_reduce_=Mock(side_effect=reduce))
        votes = torch.zeros((7, 2), dtype=torch.int32)
        votes[:, 1] = torch.tensor(local, dtype=torch.int32)
        self.assertFalse(sync.try_sync_step_matrix(group, votes))
        with patch.object(sync, "_is_fast_dp_sync_enabled", return_value=False), sync.pack_graph_votes():
            self.assertTrue(sync.try_sync_step_matrix(group, votes))
        self.assertEqual(group.cpu_all_reduce_.call_count, 1)
        self.assertEqual(provider.call_count, 1)
        self.assertEqual(votes.T.tolist(), [other, local])
        result = sync.get_last_synced_step_meta()
        self.assertEqual(result.transport, "gloo")
        self.assertEqual(result.aux_max, (843, 41, 5, 2**56 + 1))
        self.assertEqual(result.aux_min, (720, 37, 4, 2**56))
        self.assertEqual(result.aux_sum, (1563, 78, 9, 2**57 + 1))
        self.assertEqual(result.aux_matrix.dtype, torch.int64)
        self.assertEqual(sync.consume_piggybacked_lmhead_decision(), (True, 11, True))
        self.assertIsNone(sync.consume_piggybacked_lmhead_decision())

    def test_dead_rank_filter_and_missing_vote(self):
        def reduce(matrix):
            matrix[7:, 1] = torch.tensor([-1, 999, 1, 9000])
            matrix[7:, 2] = torch.tensor([0, 7, 0, -8])

        group = NS(world_size=3, rank_in_group=0, cpu_all_reduce_=reduce)
        local = sync.StepMetaPayload(3, 0, lmhead_fast_eligible=1, lmhead_num_logits=5)
        with patch.object(sync, "_control_plane", return_value=None):
            result = sync.sync_step_metadata(local, (2,), dp_group=group, dead_dp_ranks={1})
            self.assertEqual(result.live_dp_ranks, (0, 2))
            self.assertEqual(result.aux_per_rank.tolist(), [[2], [9000], [-8]])
            self.assertEqual((result.aux_min, result.aux_max, result.aux_sum), ((-8,), (2,), (-6,)))
            self.assertEqual(result.lmhead_decision, (False, 7, False))
            result = sync.sync_step_metadata(local, (2,), dp_group=group)
            self.assertIsNone(result.lmhead_decision)
            self.assertIsNone(sync.consume_piggybacked_lmhead_decision())
            # FT may mark a peer dead during the monitored operation itself.
            group.dead_dp_ranks = set()

            def fail_during_vote(matrix):
                reduce(matrix)
                group.dead_dp_ranks = {1}

            group.cpu_all_reduce_ = fail_during_vote
            result = sync.sync_step_metadata(local, (2,), dp_group=group)
            self.assertEqual((result.live_dp_ranks, result.aux_sum), ((0, 2), (-6,)))
            self.assertEqual(result.lmhead_decision, (False, 7, False))

    def test_worker_patch_preserves_monitored_reduction_and_local_skip(self):
        from vllm_ascend.patch.worker import patch_model_runner as runner
        from vllm_ascend.patch.worker.patch_distributed import GroupCoordinatorPatch

        group = GroupCoordinatorPatch.__new__(GroupCoordinatorPatch)
        group.world_size, group.rank_in_group = 2, 0
        group.group_name, group.cpu_group = "dp", object()
        group.dead_dp_ranks = set()
        callback = Mock(return_value=(1, 2, 3, 4))
        sync.register_step_aux_provider(callback)

        def upstream_vote():
            votes = torch.zeros((7, 2), dtype=torch.int32)
            votes[:, 0] = torch.tensor([3, 1, 1, 1, 0, 3, 0])
            group.cpu_all_reduce_(votes)
            return votes

        def monitored(matrix):
            self.assertEqual(matrix.shape, (14, 2))
            matrix[:, 1] = torch.tensor([5, 1, 1, 1, 0, 5, 0, -1, 0, 0, 6, 7, 8, 9])

        for ft, timeout in ((True, None), (False, 30)):
            group.cpu_timeout = timeout
            config = NS(parallel_config=NS(enable_fault_tolerance=ft))
            with (
                self.subTest(ft=ft, timeout=timeout),
                patch("vllm.config.get_current_vllm_config_or_none", return_value=config),
                patch.object(runner, "_sync_cudagraph_and_dp_padding", side_effect=upstream_vote),
                patch.object(GroupCoordinatorPatch.__base__, "cpu_all_reduce_", side_effect=monitored) as parent,
                patch.object(sync, "fast_cpu_all_reduce_", side_effect=AssertionError("FT used SHM")),
            ):
                self.assertEqual(runner.sync_cudagraph_and_dp_padding()[0].tolist(), [3, 5])
                self.assertEqual(parent.call_count, 1)
                self.assertEqual(sync.get_last_synced_step_meta().aux_sum, (7, 9, 11, 13))
        self.assertEqual(callback.call_count, 2)

        group.cpu_timeout = None
        config = NS(parallel_config=NS(enable_fault_tolerance=False))
        with (
            patch("vllm.config.get_current_vllm_config_or_none", return_value=None),
            patch("vllm_ascend.ascend_config._INIT_VLLM_CONFIG", config),
            patch.object(sync, "_control_plane") as lookup,
            patch.object(GroupCoordinatorPatch.__base__, "cpu_all_reduce_") as parent,
        ):
            # Explicit MAX/MIN are ordinary collectives even for seven rows.
            votes = torch.zeros((7, 2), dtype=torch.int32)
            plane = lookup.return_value
            plane.world_size = 2

            def reduce_peer(tensor, op):
                aggregate = {dist.ReduceOp.MAX: max, dist.ReduceOp.MIN: min}[op]
                tensor[0, 0] = aggregate(int(tensor[0, 0]), 7)
                return tensor

            plane.all_reduce_.side_effect = reduce_peer
            for op, value in ((dist.ReduceOp.MAX, 7), (dist.ReduceOp.MIN, -1)):
                votes[0, 0] = -1
                with sync.pack_graph_votes():
                    group.cpu_all_reduce_(votes, op=op)
                self.assertEqual(votes[0, 0], value)
            config.parallel_config.enable_fault_tolerance = True
            group.cpu_all_reduce_(votes)
            parent.assert_called_once_with(votes)
            self.assertEqual(callback.call_count, 2)

        desc = NS(cg_mode=NS(value=2))
        with (
            patch.object(runner, "_dispatch_cg_and_sync_dp", return_value=(desc, None)),
            patch.object(runner.dp_utils, "should_skip_dp_coordination", return_value=True),
        ):
            runner.dispatch_cg_and_sync_dp(None, 5, 10, 2, 2, 0, max_query_len=2)
            local = sync.get_last_synced_step_meta()
            self.assertEqual(local.transport, "local")
            self.assertEqual(local.dp_matrix.T.tolist(), [[10, 2, 2, 2, 0, 5, 0]] * 2)
            runner.dispatch_cg_and_sync_dp(None, 1, 1, 1, 2, 0, dp_sync_state=object())
            self.assertIs(sync.get_last_synced_step_meta(), local)
            self.assertEqual(callback.call_count, 3)

    def test_guards_delegate_without_shm_or_mutating_group(self):
        cpu = object()
        vector = torch.tensor([1, 2, 3], dtype=torch.int64)
        with (
            patch.object(dist, "all_reduce") as legacy,
            patch.object(sync.HierarchicalDPControlPlane, "from_process_group") as discover,
        ):
            for tensor, op, group, timeout in (
                (torch.zeros(1025, dtype=torch.int64), dist.ReduceOp.MAX, cpu, None),
                (torch.zeros(3, dtype=torch.float64), dist.ReduceOp.SUM, cpu, None),
                (torch.zeros((2, 3), dtype=torch.int32).T, dist.ReduceOp.MAX, cpu, None),
                (vector, dist.ReduceOp.PRODUCT, cpu, None),
                (vector, dist.ReduceOp.SUM, cpu, 1),
                (vector, dist.ReduceOp.SUM, NS(cpu_group=cpu, dead_dp_ranks={1}), None),
                (vector, dist.ReduceOp.SUM, NS(cpu_group=cpu, enable_fault_tolerance=True), None),
                (vector, dist.ReduceOp.MIN, NS(cpu_group=cpu, cpu_timeout=3), None),
            ):
                with self.subTest(op=op, group=group):
                    legacy.reset_mock()
                    self.assertIs(sync.fast_cpu_all_reduce_(tensor, group, op, timeout=timeout), tensor)
                    legacy.assert_called_once_with(tensor, op=op, group=cpu)
            with patch.object(sync, "_is_fast_dp_sync_enabled", return_value=False):
                legacy.reset_mock()
                sync.fast_cpu_all_reduce_(vector, cpu)
                legacy.assert_called_once_with(vector, op=dist.ReduceOp.SUM, group=cpu)
            discover.assert_not_called()

    def test_pure_python_fallback_reports_once_and_strict_mode_raises(self):
        sync._extension.cache_clear()
        self.addCleanup(sync._extension.cache_clear)
        with patch.object(sync, "_report_fallback") as report:
            self.assertIsNone(sync._load_shm_ext(pure_python=True))
            self.assertIsNone(sync._load_shm_ext(pure_python=True))
            self.assertEqual(report.call_count, 1)
        with (
            patch.object(sync, "_build_or_load_ext", side_effect=OSError("no compiler")),
            patch.object(sync, "_report_fallback", side_effect=RuntimeError("strict")),
            self.assertRaisesRegex(RuntimeError, "strict"),
        ):
            sync._load_shm_ext(pure_python=False)

    def test_discovery_caches_group_and_restores_interleaved_rank_order(self):
        # The local rank is alone on its node. Group ranks 0 and 2 share
        # another node, and global rank IDs differ from the DP column IDs.
        cpu = Mock(spec=dist.ProcessGroup)
        leaders = object()

        def discover(members, info, group):
            self.assertIs(group, cpu)
            remote = ("remote", 12, 1)
            members[:] = [
                info._replace(shm_identity=remote, global_rank=2),
                info,
                info._replace(shm_identity=remote, global_rank=12),
                info._replace(shm_identity=("third", 12, 1), global_rank=17),
            ]

        def reduce(tensor, group, op=dist.ReduceOp.SUM):
            if group is cpu:
                self.assertEqual(op, dist.ReduceOp.MIN)
                self.assertEqual(tensor.tolist(), [1])
            else:
                self.assertIs(group, leaders)
                self.assertEqual(tensor.tolist(), [[0, 0], [1, 11], [0, 0], [0, 0]])
                tensor[:] = torch.tensor([[i, i + 10] for i in range(4)], dtype=torch.int64)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sync, "_shm_location", return_value=(("local", 1, 1), os.path.join(tmp, "shm"))),
            patch.object(dist, "is_initialized", return_value=True),
            patch.object(dist, "get_world_size", return_value=4),
            patch.object(dist, "get_rank", side_effect=lambda g=None: 9 if g is None else 1),
            patch.object(dist, "get_backend", return_value="gloo"),
            patch.object(dist, "all_gather_object", side_effect=discover) as startup,
            patch.object(dist, "new_group", return_value=leaders) as create,
            patch.object(dist, "destroy_process_group") as destroy,
            patch.object(dist, "all_reduce", side_effect=reduce) as collective,
        ):
            try:
                for _ in range(2):
                    gathered = sync.fast_cpu_all_gather_i64([1, 11], cpu)
                    self.assertEqual(gathered.tolist(), [[i, i + 10] for i in range(4)])
                self.assertEqual(startup.call_count, 1)
                self.assertEqual(collective.call_count, 4)  # attach consensus, leader_pg consensus, two leader gathers
                create.assert_called_once_with([2, 9, 17], backend="gloo", use_local_synchronization=True)
                self.assertEqual(os.listdir(tmp), [])
            finally:
                sync.destroy_dp_control_plane(cpu)
                sync.destroy_dp_control_plane(cpu)
            destroy.assert_called_once_with(leaders)

    def test_discovery_rolls_back_all_ranks_when_leader_pg_fails(self):
        cpu = Mock(spec=dist.ProcessGroup)

        def discover(members, info, group):
            members[:] = [info, info._replace(shm_identity=("remote", 2, 1), global_rank=1)]

        calls = []

        def reduce(tensor, group, op=dist.ReduceOp.MIN):
            calls.append(tensor.tolist())
            if len(calls) == 2:
                tensor.fill_(0)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sync, "_shm_location", return_value=(("local", 1, 1), os.path.join(tmp, "shm"))),
            patch.object(dist, "get_world_size", return_value=2),
            patch.object(dist, "get_rank", return_value=0),
            patch.object(dist, "all_gather_object", side_effect=discover),
            patch.object(dist, "new_group", side_effect=RuntimeError("leader init failed")),
            patch.object(dist, "all_reduce", side_effect=reduce),
            patch.object(sync, "_report_fallback") as report,
        ):
            self.assertIsNone(sync.HierarchicalDPControlPlane.from_process_group(cpu))
            self.assertEqual(calls, [[1], [0]])
            report.assert_called_once()
            self.assertEqual(report.call_args.args[0], "leader_pg")
            self.assertEqual(os.listdir(tmp), [])

    def test_explicit_dead_rank_bypasses_shm_and_require_explicit_env_guard(self):
        cpu = Mock(spec=dist.ProcessGroup)
        saw_bypass = []

        class _FakeGroup:
            world_size = 2
            rank_in_group = 0
            dead_dp_ranks = set()
            cpu_group = cpu

            def cpu_all_reduce_(self, tensor):
                saw_bypass.append(sync.is_shm_bypassed())
                tensor[:, 1] = tensor[:, 0]

        grp = _FakeGroup()
        with patch.object(sync, "_control_plane") as cp:
            res = sync.sync_step_metadata(
                sync.StepMetaPayload(4, 1),
                dp_group=grp,
                dead_dp_ranks={1},
            )
            self.assertEqual(res.transport, "gloo")
            self.assertEqual(saw_bypass, [True])
            self.assertFalse(sync.is_shm_bypassed())
            cp.assert_not_called()

        vec = torch.tensor([1, 2], dtype=torch.int32)
        with (
            patch.object(sync, "_is_fast_dp_sync_enabled", return_value=False),
            patch.object(dist, "all_reduce") as legacy,
            patch.object(sync.HierarchicalDPControlPlane, "from_process_group") as discover,
        ):
            sync.fast_cpu_all_reduce_(vec, cpu, require_explicit_env=True)
            legacy.assert_called_once_with(vec, op=dist.ReduceOp.SUM, group=cpu)
            discover.assert_not_called()

    def test_discovery_propagates_a_single_strict_failure_before_attachment(self):
        def discover(members, info, group):
            members[1] = info._replace(global_rank=3, error="strict failure", fatal=True)

        with (
            patch.object(dist, "get_world_size", return_value=2),
            patch.object(dist, "get_rank", return_value=0),
            patch.object(dist, "all_gather_object", side_effect=discover),
            patch.object(dist, "all_reduce", side_effect=AssertionError("unmatched startup barrier")),
            patch.object(sync, "_shm_location", return_value=(("local", 1, 1), "unused")),
            patch.object(sync, "_load_shm_ext", return_value=None),
            self.assertRaisesRegex(RuntimeError, "rank 3: strict failure"),
        ):
            sync.HierarchicalDPControlPlane.from_process_group(object())


if __name__ == "__main__":
    unittest.main()
