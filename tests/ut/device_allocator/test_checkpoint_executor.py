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
from vllm_ascend.device_allocator import npu_process_checkpoint as storage


class TestCheckpointExecutor(TestCase):
    @patch.object(storage.time, "sleep")
    def test_transient_low_hbm_does_not_end_wait(self, sleep):
        monitor = object.__new__(storage._HBMMonitor)
        monitor.devices = [(0, 0), (0, 1)]
        monitor.idle = [3100, 2800]
        samples = [[3100, 2803], [3100, 5300], [3107, 2803], [3104, 2804]]
        with patch.object(monitor, "read", side_effect=samples):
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
            path.write_bytes(bytes(updated.nbytes + 1))
            self.assertEqual(storage._transfer(path, source, restore=False), updated.nbytes + 1)
            target = [(name, torch.zeros_like(t)) for name, t in source[:2]]
            target.append(("alias", target[1][1][0]))
            with self.assertRaisesRegex(RuntimeError, "layout mismatch"):
                storage._transfer(path, list(reversed(target)), restore=True)
            storage._transfer(path, target, restore=True)
            for (_, actual), (_, expected) in zip(target, source):
                torch.testing.assert_close(actual, expected)

    def make_executor(self, **parallel):
        config = MagicMock()
        config.parallel_config = SimpleNamespace(
            nnodes=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_elastic_ep=False,
            enable_fault_tolerance=False,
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
        config.model_config = SimpleNamespace(
            is_multimodal_model=False,
            is_moe=True,
            runner_type="generate",
            sleep_mode_backend="camem",
            enable_sleep_mode=True,
            sleep_preserve_parameter_names=[],
        )
        config.lora_config = config.speculative_config = config.weight_transfer_config = None
        config.kv_transfer_config = config.ec_transfer_config = None
        config.cache_config.enable_extensible_kv_cache = False
        first, second = MagicMock(), MagicMock()
        first.collective_rpc.return_value = second.collective_rpc.return_value = [64, 32]
        factory = patch.object(checkpoint, "MultiprocExecutor", side_effect=[first, second])
        factory.start()
        self.addCleanup(factory.stop)
        with patch.object(checkpoint, "init_ascend_config"), patch.object(storage, "_HBMMonitor") as monitor:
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
        with patch.object(storage.current_platform, "device_id_to_physical_device_id", side_effect=[7, 5]) as remap:
            self.make_executor(
                data_parallel_size=2,
                data_parallel_size_local=2,
                data_parallel_rank_local=1,
                enable_expert_parallel=True,
            )
        self.monitor.assert_called_once_with([7, 5])
        self.assertEqual([call.args[0] for call in remap.call_args_list], [2, 3])

    def test_dp_workers_rendezvous_on_fresh_ports_after_launcher_exits(self):
        published: dict[str, bytes] = {}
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
        cases: list[dict[str, int | bool]] = [
            dict(data_parallel_size=2),
            dict(decode_context_parallel_size=2),
            dict(enable_elastic_ep=True),
            dict(enable_fault_tolerance=True),
            dict(data_parallel_size=2, data_parallel_size_local=2, data_parallel_external_lb=True),
        ]
        for options in cases:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "single-node"):
                self.make_executor(**options)

    def test_rejects_moe_dp_without_expert_parallelism(self):
        with self.assertRaisesRegex(ValueError, "enable-expert-parallel"):
            self.make_executor(data_parallel_size=2, data_parallel_size_local=2)

    def test_backup_failure_keeps_workers_and_removes_partial_files(self):
        executor, old, _ = self.make_executor()
        old.collective_rpc.reset_mock()
        with (
            patch.object(storage.os, "posix_fallocate", side_effect=[None, OSError("tmpfs full")]),
            self.assertRaisesRegex(OSError, "tmpfs full"),
        ):
            executor.sleep(1)
        old.collective_rpc.assert_not_called()
        self.assertFalse(executor._checkpoint.has_weights)
        self.assertFalse(executor.is_sleeping)
        old.shutdown.assert_not_called()

    def test_dp_reservation_failure_notifies_engine_before_peers_can_hang(self):
        executor, old, _ = self.make_executor(
            data_parallel_size=2, data_parallel_size_local=2, enable_expert_parallel=True
        )
        failed = MagicMock()
        executor.register_failure_callback(failed)
        with (
            patch.object(storage.os, "posix_fallocate", side_effect=OSError("tmpfs full")),
            self.assertRaisesRegex(OSError, "tmpfs full"),
        ):
            executor.sleep(1)
        failed.assert_called_once()
        old.shutdown.assert_called_once()
        self.assertFalse(executor._checkpoint.has_weights)

    def test_dcmi_not_installed(self):
        pc = SimpleNamespace(assigned_physical_gpu_ids=[0], world_size=1)
        with patch.object(storage.ctypes, "CDLL", side_effect=OSError):
            snapshot = storage.NPUProcessCheckpoint(pc)
        snapshot.wait_for_release()
        snapshot.close()

    def test_shutdown_during_sleep_deletes_backup(self):
        executor, old, _ = self.make_executor()
        executor.sleep(1)
        folder = Path(executor._checkpoint._snapshot.name)
        executor.shutdown()
        self.assertFalse(folder.exists())
        old.shutdown.assert_called_once()

    def test_staged_wake_does_not_schedule_before_kv_capture(self):
        executor, old, new = self.make_executor()
        executor.sleep(2)
        old.shutdown.assert_called_once()
        executor.sleep(2)
        self.assertEqual(executor.collective_rpc("synchronize_device", non_block=True).result(), [None, None])
        self.assertTrue(executor.is_sleeping)
        with self.assertRaisesRegex(RuntimeError, "Wake NPU"):
            executor.collective_rpc("execute_model")
        with self.assertRaisesRegex(ValueError, "weights before"):
            executor.wake_up(["kv_cache"])
        executor.wake_up(["weights"])
        self.assertEqual(executor.sleeping_tags, {"kv_cache"})
        new.get_kv_cache_layer_configs.assert_called_once()
        new.set_kv_cache_layout.assert_called_once_with("LBNHC", 1)
        new.initialize_from_config.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "Fully wake"):
            executor.execute_model(None)
        with self.assertRaisesRegex(RuntimeError, "Finish waking"):
            executor.sleep()
        with self.assertRaisesRegex(ValueError, "already awake"):
            executor.wake_up(["weights"])
        executor.wake_up(["kv_cache"])
        new.initialize_from_config.assert_called_once_with(["rank0", "rank1"])
        self.assertFalse(executor.is_sleeping)

    def test_failed_transition_terminates_workers_and_notifies_engine_once(self):
        for stage in ("backup", "restore", "warmup"):
            with self.subTest(stage=stage):
                executor, old, new = self.make_executor()
                failed = MagicMock()
                executor.register_failure_callback(failed)
                if stage == "backup":
                    old.collective_rpc.side_effect = TimeoutError(stage)
                    action = executor.sleep
                else:
                    executor.sleep(1)
                    if stage == "restore":
                        new.collective_rpc.side_effect = [[64, 32], TimeoutError(stage)]
                    else:
                        new.compile_or_warm_up_model.side_effect = TimeoutError(stage)
                    action = executor.wake_up
                with self.assertRaisesRegex(TimeoutError, stage):
                    action()
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    executor.check_health()
                executor.shutdown()
                failed.assert_called_once()
                (old if stage == "backup" else new).shutdown.assert_called_once()
                self.assertFalse(executor._checkpoint.has_weights)

    def test_transient_monitor_failure_does_not_break_sleep_or_resume(self):
        executor, old, new = self.make_executor()
        del old._finalizer
        self.monitor.return_value.wait_for_release.side_effect = RuntimeError("dcmi")
        executor.sleep(1)
        folder = Path(executor._checkpoint._snapshot.name)
        self.assertEqual(sorted(f.stat().st_size for f in folder.iterdir()), [32, 64])
        self.assertTrue(executor.is_sleeping)
        executor.wake_up()
        self.assertFalse(folder.exists())
        new.compile_or_warm_up_model.assert_called_once()

    def test_discard_does_not_restart_workers(self):
        executor, old, _ = self.make_executor()
        executor.discard(("kv_cache",))
        executor.wake_up(["kv_cache"])
        self.assertFalse(executor.is_sleeping)
        old.shutdown.assert_not_called()
        self.assertEqual(old.collective_rpc.call_args.args[0], "wake_up")
