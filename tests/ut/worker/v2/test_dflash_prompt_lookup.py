# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from types import SimpleNamespace

import torch

from vllm_ascend.worker.v2.spec_decode.dflash.prompt_lookup import PromptLookup


class TestDFlashPromptLookup(unittest.TestCase):
    def setUp(self):
        self.lookup = PromptLookup(7, torch.device("cpu"))
        self.history = torch.full((2, 2048), -1, dtype=torch.int32)
        self.ends = torch.full((2,), 64, dtype=torch.int32)
        self.states = SimpleNamespace(
            all_token_ids=SimpleNamespace(gpu=self.history), total_len=SimpleNamespace(gpu=self.ends), vocab_size=256
        )
        for slot in range(2):
            self.history[slot, :52] = torch.arange(52) + 60 * slot
            self.history[slot, 52:64] = self.history[slot, :12]

    def step(self, slots=(1, 0), prompts=(39, 39), ids=("a", "b"), advance=(1, 8), prefill=False):
        n = len(slots)
        lengths = [0, 0]
        for slot, prompt in zip(slots, prompts):
            lengths[slot] = prompt
        self.states.prompt_len = SimpleNamespace(np=lengths)
        batch = SimpleNamespace(
            num_reqs=n,
            req_ids=ids,
            idx_mapping=torch.tensor(slots),
            idx_mapping_np=slots,
            prefill_len_np=prompts,
            has_prefill=prefill,
            num_tokens=n * 8,
            num_draft_tokens=n * 7,
        )
        return self.lookup.propose(batch, self.states, torch.tensor(advance))

    def test_previous_snapshot_and_reordered_slots(self):
        self.assertIsNone(self.step(prefill=True))
        self.history[0, 52] = 99
        self.assertEqual(self.step().tolist(), [list(range(73, 80)), list(range(20, 27))])
        self.assertIsNone(self.step())  # A single miss forces a neural query for both rows.
        self.assertIsNone(self.step(slots=(0, 1)))

    def test_standalone_disabled_but_tail_retained(self):
        self.history[1, 800:812] = self.history[1, :12]
        self.history[1, 52:64] = 0
        self.ends[1] = 812

        def single(name):
            return self.step((1,), (800,), (name,), (1,))

        self.assertIsNone(single("a"))
        self.assertIsNone(single("a"))
        self.assertIsNone(self.lookup.history)
        self.assertIsNone(self.step(prompts=(800, 39)))
        self.assertIsNone(self.step(prompts=(800, 39)))
        self.lookup.invalidate({"b"})
        self.assertIsNone(single("a"))
        self.assertEqual(single("a").tolist(), [list(range(73, 80))])
        self.assertIsNone(single("new"))
        self.assertIsNone(single("new"))

    def test_short_standalone_never_stages_history(self):
        for _ in range(3):
            self.assertIsNone(self.step((0,), (39,), ("solo",), (1,)))
        self.assertIsNone(self.lookup.history)

    def test_finished_id_cannot_reenter_as_tail(self):
        self.step()
        self.lookup.invalidate({"a"})
        for _ in range(2):
            self.assertIsNone(self.step((1,), (39,), ("a",), (1,)))

    def test_prompt_guard_and_invalid_tokens(self):
        for prompt, token in ((38, 12), (39, -1), (39, 256)):
            with self.subTest(prompt=prompt, token=token):
                self.lookup.invalidate()
                self.history[0, 12] = token
                for _ in range(2):
                    self.assertIsNone(self.step(prompts=(39, prompt)))

    def test_window_bound_and_short_history(self):
        for end in (20, 1037, 2049):
            with self.subTest(end=end):
                self.lookup.invalidate()
                self.ends[0] = end
                self.history[0, 1025:1037] = torch.arange(12)
                self.assertIsNone(self.step())
                self.assertIsNone(self.step())

    def test_compact_window_takes_latest_match(self):
        self.states.all_token_ids.gpu = self.history.repeat(10, 1)
        history = self.states.all_token_ids.gpu
        history[:, 30:42] = history[:, :12]
        history[:, 80:92] = history[:, :12]
        history[:, 52:64] = 42
        self.ends.fill_(92)
        self.assertIsNone(self.step(prompts=(69, 69)))
        self.assertEqual(self.step(prompts=(69, 69)).tolist(), [list(range(103, 110)), [50, 51, 42, 42, 42, 42, 42]])
