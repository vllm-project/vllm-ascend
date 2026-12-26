# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest

import torch

from vllm_ascend.worker.v2.spec_decode.dflash.prompt_lookup import apply_prompt_lookup


class TestDFlashPromptLookup(unittest.TestCase):
    def test_masked_slot_and_batch_limit(self):
        for batch in (1, 32, 33):
            with self.subTest(batch=batch):
                slots = torch.arange(batch)
                slots[0] = -1
                drafts = torch.ones((batch, 3), dtype=torch.int64)
                actual = apply_prompt_lookup(
                    drafts,
                    torch.full((batch, 24), 9),
                    torch.full((batch,), 24),
                    slots,
                    torch.ones(batch),
                    torch.arange(24),
                    64,
                )
                expected = drafts.clone()
                if batch == 32:
                    expected[1:] = 9
                self.assertTrue(torch.equal(actual, expected))

    def test_reordered_slots_and_latest_complete_match(self):
        suffix = list(range(8))
        rows = [
            suffix + [21, 22] + suffix,
            suffix + [31, 32] + suffix,
            suffix + [41, 42] + suffix + [51, 52] + suffix,
        ]
        history = torch.full((3, 40), -1, dtype=torch.int32)
        for i, row in enumerate(rows):
            history[i, : len(row)] = torch.tensor(row)
        drafts = torch.tensor([[1, 2], [3, 4], [5, 6]])
        result = apply_prompt_lookup(
            drafts,
            history,
            torch.tensor(list(map(len, rows))),
            torch.tensor([2, 0, 1]),
            torch.tensor([1, 2, 0]),
            torch.arange(40),
            64,
        )
        self.assertEqual(result.tolist(), [[51, 52], [21, 22], [5, 6]])
        self.assertEqual(drafts.tolist(), [[1, 2], [3, 4], [5, 6]])

    def test_preserve_original_draft(self):
        suffix = list(range(8))
        cases = {
            "short": ([1, 2, 3], 3, 32),
            "left padding": ([7] * 9, 9, 32),
            "no match": (list(range(24)), 24, 32),
            "outside window": (suffix + [9, 8] + suffix, 18, 16),
            "recycled slot": (suffix + [9, 8] + suffix, 8, 32),
            "out of vocabulary": (suffix + [9, 64] + suffix, 18, 32),
            "placeholder": (suffix + [-1, 8] + suffix, 18, 32),
            "short continuation": ([7] * 11, 11, 32),
        }
        for name, (row, length, window) in cases.items():
            with self.subTest(name=name):
                history = torch.zeros((1, 32), dtype=torch.int32)
                history[0, : len(row)] = torch.tensor(row)
                drafts = torch.tensor([[11, 12, 13, 14]])
                result = apply_prompt_lookup(
                    drafts,
                    history,
                    torch.tensor([length]),
                    torch.tensor([0]),
                    torch.tensor([1]),
                    torch.arange(window),
                    64,
                )
                self.assertEqual(result.tolist(), [[11, 12, 13, 14]])
