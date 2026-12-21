# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest

import torch

from vllm_ascend.attention.gdn_state_scan import gdn_prefill_state_scan


class TestGDNStateScan(unittest.TestCase):
    def test_matches_serial_recurrence(self):
        rng = torch.Generator().manual_seed(42)
        for length in (0, 1, 64, 65, 133, 2048):
            with self.subTest(length=length):
                k = torch.randn(2, 2, length, 8, generator=rng) * 0.1
                w = torch.randn(2, 4, length, 8, generator=rng) * 0.1
                u = torch.randn(2, 4, length, 5, generator=rng)
                gates = -torch.rand(2, 4, length, generator=rng) * 0.02
                g = torch.cat([part.cumsum(-1) for part in gates.split(64, dim=-1)], dim=-1)
                state = torch.randn(2, 4, 8, 5, generator=rng)

                h, v_new, final_state = gdn_prefill_state_scan(k, w, u, g, state.clone())
                self.assertEqual(h.shape, (2, 4, (length + 63) // 64, 8, 5))
                self.assertEqual(v_new.shape, u.shape)
                for index, start in enumerate(range(0, length, 64)):
                    tokens = slice(start, start + 64)
                    torch.testing.assert_close(h[:, :, index], state)
                    corrected = u[:, :, tokens] - w[:, :, tokens] @ state
                    torch.testing.assert_close(v_new[:, :, tokens], corrected)
                    gate = g[:, :, tokens]
                    decay = (gate[..., -1:] - gate).exp().unsqueeze(-1)
                    keys = k[:, [0, 0, 1, 1], tokens]
                    state = gate[..., -1:, None].exp() * state + keys.transpose(-1, -2) @ (decay * corrected)
                torch.testing.assert_close(final_state, state)

    def test_invalid_chunk_size_or_head_ratio(self):
        for size, key_heads, heads in ((0, 2, 2), (64, 2, 3), (64, 0, 2)):
            with self.subTest(size=size, key_heads=key_heads, heads=heads), self.assertRaises(ValueError):
                k = torch.zeros(1, key_heads, 1, 4)
                w = torch.zeros(1, heads, 1, 4)
                gdn_prefill_state_scan(k, w, w, torch.zeros(1, heads, 1), torch.zeros(1, heads, 4, 4), size)
