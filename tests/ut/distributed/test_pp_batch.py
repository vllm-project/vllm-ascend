# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
import weakref
from unittest.mock import Mock, patch

import torch
from vllm.distributed.parallel_state import GroupCoordinator, _split_tensor_dict

from vllm_ascend.distributed import pp_batch


class TestBatchedPPTransport(unittest.TestCase):
    def setUp(self):
        self.pp = Mock(ranks=[1, 3, 5], rank_in_group=1)
        self.pp._should_use_all_gather = GroupCoordinator._should_use_all_gather.__get__(self.pp)
        self.tp = Mock(world_size=2, rank_in_group=1)
        patcher = patch.object(pp_batch, "dist")
        self.dist = patcher.start()
        self.addCleanup(patcher.stop)
        self.work = Mock()
        self.dist.batch_isend_irecv.return_value = [self.work]
        self.transport = pp_batch.BatchedPPTransport(self.pp)
        self.dist.barrier.assert_called_once_with(group=self.pp.device_group)

    def test_send_batches_only_nonempty_device_slices_in_wire_order(self):
        data = {
            "hidden": torch.empty(3, 4, device="meta"),
            "step": 5,
            "aux": torch.arange(3),
            "empty": torch.empty(0, device="meta"),
            "residual": torch.empty(2, 8, device="meta")[:, ::2],
        }
        handles = self.transport.isend_tensor_dict(data, all_gather_group=self.tp)

        self.pp.isend_object.assert_called_once_with(_split_tensor_dict(data)[0], dst=2)
        self.dist.isend.assert_called_once_with(data["aux"], 5, group=self.pp.cpu_group)
        self.dist.batch_isend_irecv.assert_called_once()
        ops = self.dist.P2POp.call_args_list
        self.assertEqual([(op.args[1].numel(), op.args[1].storage_offset()) for op in ops], [(6, 6), (4, 0)])
        self.assertTrue(ops[1].args[1].is_contiguous())
        for op in ops:
            self.assertEqual((op.args[0], op.args[2], op.kwargs["group"]), (self.dist.isend, 5, self.pp.device_group))
        shard = weakref.ref(ops[0].args[1])
        self.dist.reset_mock()
        del ops
        self.assertIsNotNone(shard())
        for handle in handles:
            handle.wait()
        self.assertIsNone(shard())
        self.work.wait.assert_called_once()
        self.pp.isend_object.return_value.wait.assert_called_once()
        self.dist.isend.return_value.wait.assert_called_once()

    def test_recv_defers_gather_and_preserves_unsliced_fields(self):
        data = {
            "hidden": torch.empty(2, 4, device="meta"),
            "residual": torch.empty(3, device="meta"),
            "aux": torch.arange(3),
            "empty": torch.empty(0, 2),
            "step": 7,
        }
        self.pp.recv_object.return_value = _split_tensor_dict(data)[0]
        tensors, handles, postprocess = self.transport.irecv_tensor_dict(all_gather_group=self.tp)
        self.pp.recv_object.assert_called_once_with(src=0)
        self.dist.irecv.assert_called_once_with(tensors["aux"], 1, group=self.pp.cpu_group)
        self.dist.batch_isend_irecv.assert_called_once()
        ops = self.dist.P2POp.call_args_list
        self.assertEqual([op.args[1].shape for op in ops], [(4,), (3,)])
        for op in ops:
            self.assertEqual((op.args[0], op.args[2], op.kwargs["group"]), (self.dist.irecv, 1, self.pp.device_group))
        self.tp.all_gather.assert_not_called()
        self.tp.all_gather.return_value = torch.arange(8)
        for handle in handles:
            handle.wait()
        for fn in postprocess:
            fn()
        self.work.wait.assert_called_once()
        self.tp.all_gather.assert_called_once_with(ops[0].args[1], dim=0)
        torch.testing.assert_close(tensors["hidden"], torch.arange(8).reshape(2, 4))
        self.assertEqual(tensors["empty"].shape, (0, 2))
        self.assertEqual(tensors["step"], 7)

    def test_multiple_device_tensors_batch_regardless_of_size(self):
        for rows in (1, 16384):
            with self.subTest(rows=rows):
                self.dist.reset_mock()
                data = {
                    "hidden": torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta"),
                    "residual": torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta"),
                    "cpu": torch.arange(5),
                }
                self.pp.recv_object.return_value = _split_tensor_dict(data)[0]
                self.transport.isend_tensor_dict(data, all_gather_group=self.tp)
                self.transport.irecv_tensor_dict(all_gather_group=self.tp)
                self.assertEqual(self.dist.batch_isend_irecv.call_count, 2)
                self.dist.isend.assert_called_once()
                self.dist.irecv.assert_called_once()

    def test_single_tensor_and_metadata_only_skip_batch(self):
        for size in (0, 1):
            with self.subTest(size=size):
                self.dist.reset_mock()
                data = {
                    "activation": torch.empty(size, dtype=torch.uint8, device="meta"),
                    "empty": torch.empty(0, device="meta"),
                    "step": 1,
                }
                self.pp.recv_object.return_value = _split_tensor_dict(data)[0]
                self.transport.isend_tensor_dict(data, all_gather_group=None)
                received, _, postprocess = self.transport.irecv_tensor_dict(all_gather_group=None)
                self.assertEqual(received["activation"].shape, (size,))
                self.assertFalse(postprocess)
                self.assertEqual(self.dist.isend.call_count, int(size > 0))
                self.assertEqual(self.dist.irecv.call_count, int(size > 0))
                self.dist.batch_isend_irecv.assert_not_called()
