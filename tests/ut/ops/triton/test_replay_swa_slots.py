# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest import TestCase

import torch

from vllm_ascend.ops.triton.replay_swa_slots import build_replay_swa_slots


class TestReplaySwaSlots(TestCase):
    def test_cpu_fallback_crosses_pages_and_pads_each_request(self):
        block_table = torch.tensor([[3, 1 << 26], [0, 0]], dtype=torch.int32)
        replay_start = torch.tensor([31, 0], dtype=torch.int32)
        original_seq_lens = torch.tensor([34, 0], dtype=torch.int32)

        slots = build_replay_swa_slots(block_table, replay_start, original_seq_lens, 32, 1)

        # The second page starts beyond int32. Padding repeats the last slot.
        expected = torch.tensor([127, 1 << 31] + [(1 << 31) + 1] * 30 + [0] * 32, dtype=torch.int64)
        torch.testing.assert_close(slots, expected, rtol=0, atol=0)
