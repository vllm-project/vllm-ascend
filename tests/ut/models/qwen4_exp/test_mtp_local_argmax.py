# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for AscendQwen4ExpMTP.get_top_tokens local argmax reduction."""

import torch

from vllm_ascend.models.qwen4_exp.mtp import AscendQwen4ExpMTP


class _FakeLogitsProcessor:
    def __init__(self) -> None:
        self.calls: list[tuple[object, torch.Tensor]] = []

    def __call__(self, lm_head: torch.nn.Linear, hidden_states: torch.Tensor) -> torch.Tensor:
        return lm_head(hidden_states)

    def get_top_tokens(self, lm_head: torch.nn.Linear, hidden_states: torch.Tensor) -> torch.Tensor:
        self.calls.append((lm_head, hidden_states))
        return lm_head(hidden_states).argmax(dim=-1)


def test_ascend_qwen4_exp_mtp_get_top_tokens_delegates_and_matches_argmax() -> None:
    torch.manual_seed(0)
    mtp = AscendQwen4ExpMTP.__new__(AscendQwen4ExpMTP)
    torch.nn.Module.__init__(mtp)
    mtp.lm_head = torch.nn.Linear(16, 64, bias=False)
    mtp.logits_processor = _FakeLogitsProcessor()

    hidden = torch.randn(4, 16)
    top_tokens = mtp.get_top_tokens(hidden, spec_step_idx=0)
    expected = mtp.compute_logits(hidden, spec_step_idx=0).argmax(dim=-1)

    assert len(mtp.logits_processor.calls) == 1
    assert mtp.logits_processor.calls[0][0] is mtp.lm_head
    assert mtp.logits_processor.calls[0][1] is hidden
    assert torch.equal(top_tokens, expected)
