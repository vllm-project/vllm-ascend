# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.worker.v2.spec_decode.target_dependent_ar import mtp_step0


class TestMTPStep0(TestCase):
    def setUp(self):
        self.block = torch.nn.Module()
        self.block.self_attn = torch.nn.Identity()
        self.block.mlp = torch.nn.Identity()
        self.predictor = SimpleNamespace(_mtp_layers=[SimpleNamespace(mtp_block=self.block)])
        self.stats = mtp_step0.MTPStep0Diagnostics(self.predictor)
        self.desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=6, num_reqs=1)

    def test_capture_requires_selection_and_reduced_moe_input(self):
        def forward(mtp_rows):
            hidden = self.block.self_attn(torch.zeros(6, 4))
            return self.block.mlp(hidden[:size])

        self.block.forward = forward
        for size, selected, active in [(6, None, False), (1, None, False), (6, [0], False), (1, [0], True)]:
            result = self.stats.capture(self.desc, partial(self.block, mtp_rows=selected))
            self.assertEqual(result.shape, (size, 4))
            self.assertEqual(self.stats.shapes[self.desc], (6, size, active))

    def test_capture_removes_hooks_on_error(self):
        with self.assertRaisesRegex(RuntimeError, "capture failed"):
            self.stats.capture(self.desc, MagicMock(side_effect=RuntimeError("capture failed")))
        self.assertFalse(self.block._forward_pre_hooks)
        self.assertFalse(self.block.self_attn._forward_hooks)
        self.assertFalse(self.block.mlp._forward_pre_hooks)

    def test_replay_skips_warmup_and_defers_event_reads(self):
        batch = SimpleNamespace(num_reqs=1, num_tokens=6)
        self.stats.shapes[self.desc] = (6, 1, True)
        run = MagicMock(return_value="output")
        start, end = MagicMock(), MagicMock()
        end.query.side_effect = [False, True]
        start.elapsed_time.return_value = 0.25
        with (
            patch.object(mtp_step0, "_WARMUP_REPLAYS", 1),
            patch.object(mtp_step0, "_MAX_PENDING", 1),
            patch.object(mtp_step0, "_WINDOW", 1),
            patch.object(torch, "npu", create=True) as npu,
            patch.object(mtp_step0, "logger") as logger,
        ):
            npu.Event.side_effect = [start, end]
            self.stats.replay(self.desc, batch, run)
            npu.Event.assert_not_called()
            self.stats.replay(self.desc, batch, run)
            self.stats.replay(self.desc, batch, run)
            start.elapsed_time.assert_not_called()
            self.assertEqual(self.stats.replay(self.desc, batch, run), "output")
            start.elapsed_time.assert_called_once_with(end)
            self.assertEqual(logger.info.call_args.args[-2:], (250.0, 250.0))
            self.assertEqual(run.call_count, 4)
            end.synchronize.assert_not_called()
