# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from vllm_ascend.ops.causal_conv1d import causal_conv1d_update
from vllm_ascend.patch.worker.patch_ascend_ops import _npu_causal_conv1d_update


class _NoScalarReads(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            raise AssertionError("Single-token decode must not read a device scalar")
        return func(*args, **(kwargs or {}))


class TestCausalConv1dUpdate(unittest.TestCase):
    def test_indexed_decode_without_scalar_reads(self):
        # Decimal place weights expose which two history entries each row saw.
        x = torch.tensor([1, 5, 10, 2, 3, 6, 7], dtype=torch.float32).view(-1, 1)
        weight = torch.tensor([[100.0, 10.0, 1.0]])
        for update, pad, live in ((causal_conv1d_update, -1, 0), (_npu_causal_conv1d_update, 0, 1)):
            with self.subTest(pad=pad):
                state = torch.tensor([8.0, 9.0, 42.0]).repeat(3, 1, 1)
                # The scheduler can supply more index rows than active tokens.
                slots = torch.tensor([live, 2, pad, live, live, 2, live, pad, pad], dtype=torch.int32).view(-1, 1)
                expected_state = state.clone()
                expected_state[live, 0, :2] = torch.tensor([3.0, 7.0])
                expected_state[2, 0, :2] = torch.tensor([5.0, 6.0])

                with _NoScalarReads():
                    out = update(x, state, weight, conv_state_indices=slots)

                expected = torch.tensor([891, 895, 10, 912, 123, 956, 237], dtype=x.dtype)
                torch.testing.assert_close(out, expected[:, None])
                torch.testing.assert_close(state, expected_state)

    def test_padding_preserves_input_and_history_precision(self):
        weight = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.bfloat16)
        slots = torch.tensor([0, 1, -1], dtype=torch.int32)
        x = torch.tensor([[2049.0], [3.0], [4097.0]])
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(state_dtype=dtype):
                state = torch.tensor([8.0, 257.0, 42.0], dtype=dtype).repeat(2, 1, 1)
                expected = state.clone()
                expected[1, 0, :2] = torch.tensor([257.0, 3.0], dtype=dtype)

                out = _npu_causal_conv1d_update(x, state, weight, conv_state_indices=slots)

                torch.testing.assert_close(out, x, rtol=0, atol=0)
                torch.testing.assert_close(state, expected, rtol=0, atol=0)

    def test_single_token_reuses_slot_table(self):
        weight = torch.tensor([[100.0, 10.0, 1.0]])
        state = torch.tensor([8.0, 9.0, 42.0]).repeat(2, 1, 1)
        slots = torch.zeros((1, 1), dtype=torch.int32)
        for slot, token, expected in ((1, 1, 891), (0, 5, 5), (-1, 6, 6), (1, 2, 912)):
            slots.fill_(slot)
            x = torch.full((1, 1), float(token))
            with _NoScalarReads():
                out = _npu_causal_conv1d_update(x, state, weight, conv_state_indices=slots)
            torch.testing.assert_close(out, torch.full_like(out, float(expected)))
        torch.testing.assert_close(state, torch.tensor([[[8.0, 9.0, 42.0]], [[1.0, 2.0, 42.0]]]))

    def test_width_one_preserves_state(self):
        x = torch.tensor([[2.0], [4.0], [6.0]])
        state = torch.ones(2, 1, 2)
        slots = torch.tensor([1, 0, 1], dtype=torch.int32)
        weight = torch.tensor([[3.0]], dtype=torch.bfloat16)
        out = _npu_causal_conv1d_update(x, state, weight, conv_state_indices=slots)
        torch.testing.assert_close(out, torch.tensor([[6.0], [4.0], [18.0]]))
        torch.testing.assert_close(state, torch.ones_like(state))

    def test_short_table_fails_before_any_write(self):
        state = torch.ones(2, 1, 2)
        with self.assertRaisesRegex(ValueError, "state index"):
            causal_conv1d_update(torch.zeros(2, 1), state, torch.ones(1, 3), conv_state_indices=torch.tensor([1]))
        torch.testing.assert_close(state, torch.ones_like(state))
