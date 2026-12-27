# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm_ascend.distributed.pp_boundary import PPBoundaryTransport


class TestPPBoundaryTransport(unittest.TestCase):
    def setUp(self):
        # Exercise the actual copy and view operations on CPU without a process group.
        self.link = object.__new__(PPBoundaryTransport)
        self.link._closing = False
        self.link._pending = []
        self.link._slot = {}
        self.link._groups = ["rx", "tx"]
        self.link._send_stream = Mock()
        self.link._tx = Mock(rank=1)
        self.config = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_batched_tokens=8, max_num_seqs=2),
            model_config=SimpleNamespace(dtype=torch.float32),
        )

    @patch("vllm_ascend.utils.get_pcp_profile_num_tokens", return_value=8)
    @patch.object(torch, "npu", create=True)
    def test_model_slot_and_delayed_reuse(self, npu, _capacity):
        npu.stream.return_value = nullcontext()
        npu.memory_allocated.side_effect = [256, 768]
        with self.assertRaisesRegex(ValueError, "make_empty_intermediate_tensors"):
            self.link.reserve(object(), self.config, "cpu")
        model = Mock()
        slot = torch.empty(8, 3)
        model.make_empty_intermediate_tensors.return_value = SimpleNamespace(tensors={"activation": slot})
        self.link.reserve(model, self.config, "cpu")
        self.assertEqual(self.link.slot_memory_bytes, 512)

        work = Mock()
        self.link._tx.isend_tensor_dict.return_value = [work]
        source = torch.ones(2, 3)
        self.link.send({"activation": source}, None)
        packet = self.link._tx.isend_tensor_dict.call_args.args[0]["activation"]
        source.zero_()
        torch.testing.assert_close(packet, torch.ones(2, 3))
        work.wait.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "activation"):
            self.link.send({"activation": torch.empty(9, 3)}, None)
        work.wait.side_effect = lambda: torch.testing.assert_close(packet, torch.ones(2, 3))
        self.link.send({"activation": source}, None)
        work.wait.assert_called_once()
        torch.testing.assert_close(slot[:2], source)

    @patch.object(torch, "npu", create=True)
    @patch("torch.distributed.destroy_process_group")
    def test_failed_wait_still_cleans_up_both_groups(self, destroy, _npu):
        first, second = Mock(), Mock()
        first.wait.side_effect = RuntimeError("send failed")
        self.link._pending = [first, second]
        self.link._slot = {"x": torch.ones(1)}
        destroy.side_effect = [RuntimeError("destroy failed"), None]
        with self.assertRaisesRegex(RuntimeError, "send failed"):
            self.link.close()
        second.wait.assert_called_once()
        self.assertEqual(self.link._groups, ["tx"])
        self.assertIn("x", self.link._slot)
        destroy.side_effect = None
        first.wait.side_effect = None
        self.link.close()
        self.assertFalse(self.link._groups)
        self.assertFalse(self.link._slot)
