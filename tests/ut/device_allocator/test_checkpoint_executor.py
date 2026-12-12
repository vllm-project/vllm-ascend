# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the worker lifetime and host checkpoint."""

import ctypes
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.device_allocator import checkpoint_executor as checkpoint


class TestCheckpointExecutor(TestCase):
    @patch.object(checkpoint.time, "sleep")
    def test_transient_low_hbm_does_not_end_wait(self, sleep):
        monitor = object.__new__(checkpoint._HBMMonitor)
        monitor.idle = [3100, 2800]
        monitor.read = MagicMock(side_effect=[[3100, 2803], [3100, 5300], [3105, 2805], [3104, 2804]])
        monitor.wait_for_release()
        self.assertEqual(sleep.call_count, 3)

    @patch("torch_npu.get_npu_format", return_value=2)
    @patch("acl.rt.memcpy", create=True)
    def test_checkpoint_restores_updated_weights_and_checks_layout(self, memcpy, _format):
        def copy_bytes(dst, capacity, src, length, direction):
            self.assertEqual(length, capacity)
            ctypes.memmove(dst, src, length)
            return 0

        memcpy.side_effect = copy_bytes
        with TemporaryDirectory() as directory:
            path = Path(directory) / "0"
            updated = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3).T
            source = [("scale", torch.tensor(4, dtype=torch.int8)), ("weight", updated)]
            source.append(("alias", updated[0]))
            self.assertEqual(checkpoint._transfer(path, source, restore=False), updated.nbytes + 1)
            target = [(name, torch.zeros_like(t)) for name, t in source[:2]]
            target.append(("alias", target[1][1][0]))
            with self.assertRaisesRegex(RuntimeError, "layout mismatch"):
                checkpoint._transfer(path, list(reversed(target)), restore=True)
            checkpoint._transfer(path, target, restore=True)
            for (_, actual), (_, expected) in zip(target, source):
                torch.testing.assert_close(actual, expected)

    def make_executor(self, **parallel):
        config = MagicMock()
        config.parallel_config = SimpleNamespace(
            nnodes=1,
            data_parallel_size=1,
            data_parallel_size_local=1,
            data_parallel_backend="mp",
            data_parallel_external_lb=False,
            data_parallel_hybrid_lb=False,
            data_parallel_rank_local=0,
            data_parallel_index=0,
            assigned_physical_gpu_ids=None,
            tensor_parallel_size=2,
            world_size=2,
            enable_expert_parallel=False,
            enable_eplb=False,
            _coord_store_port=0,
        )
        vars(config.parallel_config).update(parallel)
        config.lora_config = config.speculative_config = config.weight_transfer_config = None
        config.kv_transfer_config = config.ec_transfer_config = None
        config.cache_config.enable_extensible_kv_cache = False
        first, second = MagicMock(), MagicMock()
        factory = patch.object(checkpoint, "MultiprocExecutor", side_effect=[first, second])
        factory.start()
        self.addCleanup(factory.stop)
        with patch.object(checkpoint, "init_ascend_config"), patch.object(checkpoint, "_HBMMonitor") as monitor:
            executor = checkpoint.NPUCheckpointExecutor(config)
            self.monitor = monitor
        self.addCleanup(executor.shutdown)
        executor.set_kv_cache_layout("LBNHC", 1)
        executor.initialize_from_config(["rank0", "rank1"])
        return executor, first, second

    def test_dp_monitors_only_its_assigned_shard(self):
        self.make_executor(
            data_parallel_size=2,
            data_parallel_size_local=2,
            data_parallel_rank_local=1,
            enable_expert_parallel=True,
            assigned_physical_gpu_ids=[6, 4],
        )
        self.monitor.assert_called_once_with([6, 4])

    def test_dp_applies_local_rank_offset_before_visibility_mapping(self):
        with patch.object(checkpoint.current_platform, "device_id_to_physical_device_id", side_effect=[7, 5]) as remap:
            self.make_executor(
                data_parallel_size=2,
                data_parallel_size_local=2,
                data_parallel_rank_local=1,
                enable_expert_parallel=True,
            )
        self.assertEqual([call.args[0] for call in remap.call_args_list], [2, 3])
        self.monitor.assert_called_once_with([7, 5])

    def test_dp_workers_rendezvous_on_fresh_ports_after_launcher_exits(self):
        published = {}
        control = MagicMock(port=5001)
        control.set.side_effect = published.__setitem__
        control.get.side_effect = published.__getitem__
        startup = MagicMock()
        startup.get.return_value = b"5001"
        options = dict(
            data_parallel_size=2,
            data_parallel_size_local=2,
            enable_expert_parallel=True,
            data_parallel_master_ip="127.0.0.1",
            _coord_store_port=5000,
        )
        with (
            patch.object(checkpoint, "get_cached_tcp_store_client", return_value=startup),
            patch.object(checkpoint, "create_tcp_store", side_effect=[control, MagicMock(port=5002), control]),
        ):
            leader, _, _ = self.make_executor(data_parallel_rank=0, **options)
            follower, _, _ = self.make_executor(data_parallel_rank=1, **options)

        startup.set.assert_called_once_with("ascend_sleep_port", b"5001")
        self.assertEqual(published, {"workers/1": b"5002"})
        leader.sleep(2)
        follower.sleep(2)
        self.assertIsNone(leader._worker_store)
        with patch.object(checkpoint, "create_tcp_store", return_value=MagicMock(port=5003)):
            leader_config = leader._worker_config()
            follower_config = follower._worker_config()
        for executor, config in [(leader, leader_config), (follower, follower_config)]:
            self.assertEqual(config.parallel_config._coord_store_port, 5003)
            self.assertEqual(executor.parallel_config._coord_store_port, 5000)
        control.get.assert_called_with("workers/2")

    def test_rejects_remote_dp_or_external_balancing(self):
        for options in [
            dict(data_parallel_size=2),
            dict(data_parallel_size=2, data_parallel_size_local=2, data_parallel_external_lb=True),
        ]:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "single-node"):
                self.make_executor(**options)

    def test_rejects_moe_dp_without_expert_parallelism(self):
        with self.assertRaisesRegex(ValueError, "enable-expert-parallel"):
            self.make_executor(data_parallel_size=2, data_parallel_size_local=2)

    def test_backup_failure_keeps_workers_and_removes_partial_files(self):
        executor, old, _ = self.make_executor()
        old.collective_rpc.side_effect = OSError("tmpfs full")
        with self.assertRaisesRegex(OSError, "tmpfs full"):
            executor.sleep(1)
        self.assertIsNone(executor._snapshot)
        self.assertFalse(executor.is_sleeping)
        old.shutdown.assert_not_called()

    def test_staged_wake_does_not_schedule_before_kv_capture(self):
        executor, old, new = self.make_executor()
        executor.sleep(2)
        old.shutdown.assert_called_once()
        self.assertTrue(executor.is_sleeping)
        with self.assertRaisesRegex(RuntimeError, "Wake NPU"):
            executor.collective_rpc("execute_model")
        with self.assertRaisesRegex(ValueError, "weights before"):
            executor.wake_up(["kv_cache"])
        executor.wake_up(["weights"])
        self.assertEqual(executor.sleeping_tags, {"kv_cache"})
        new.initialize_from_config.assert_not_called()
        executor.wake_up(["kv_cache"])
        new.initialize_from_config.assert_called_once_with(["rank0", "rank1"])
        self.assertFalse(executor.is_sleeping)

    def test_failed_weight_restore_preserves_checkpoint(self):
        executor, _, new = self.make_executor()
        executor.sleep(1)
        path = Path(executor._snapshot.name)
        new.collective_rpc.side_effect = [None, RuntimeError("restore failed")]
        with self.assertRaisesRegex(RuntimeError, "restore failed"):
            executor.wake_up()
        self.assertTrue(path.is_dir())
        self.assertEqual(executor.sleeping_tags, {"weights", "kv_cache"})
        new.shutdown.assert_called_once()
        executor.shutdown()
        self.assertFalse(path.exists())
