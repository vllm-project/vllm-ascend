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

    def make_executor(self):
        config = MagicMock()
        config.parallel_config = SimpleNamespace(
            nnodes=1, data_parallel_size=1, tensor_parallel_size=2, world_size=2, enable_expert_parallel=False
        )
        config.lora_config = config.speculative_config = config.weight_transfer_config = None
        config.kv_transfer_config = config.ec_transfer_config = None
        config.cache_config.enable_extensible_kv_cache = False
        first, second = MagicMock(), MagicMock()
        factory = patch.object(checkpoint, "MultiprocExecutor", side_effect=[first, second])
        factory.start()
        self.addCleanup(factory.stop)
        with patch.object(checkpoint, "init_ascend_config"), patch.object(checkpoint, "_HBMMonitor"):
            executor = checkpoint.NPUCheckpointExecutor(config)
        self.addCleanup(executor.shutdown)
        executor.set_kv_cache_layout("LBNHC", 1)
        executor.initialize_from_config(["rank0", "rank1"])
        return executor, first, second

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
