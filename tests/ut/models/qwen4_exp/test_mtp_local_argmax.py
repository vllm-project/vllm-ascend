# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for AscendQwen4ExpMTP.get_top_tokens and startup mode checks."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator

from vllm_ascend.models.qwen4_exp.mtp import AscendQwen4ExpMTP
from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
from vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils import validate_local_argmax_lm_head_mode
from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator


def test_ascend_qwen4_exp_mtp_get_top_tokens_delegates() -> None:
    mtp = AscendQwen4ExpMTP.__new__(AscendQwen4ExpMTP)
    torch.nn.Module.__init__(mtp)
    lm_head = torch.nn.Identity()
    sentinel = torch.tensor([3, 1], dtype=torch.int64)
    mtp.lm_head = lm_head  # type: ignore[assignment]
    mtp.logits_processor = SimpleNamespace(get_top_tokens=MagicMock(return_value=sentinel))

    hidden = torch.empty((2, 4))
    out = mtp.get_top_tokens(hidden, spec_step_idx=1)

    mtp.logits_processor.get_top_tokens.assert_called_once_with(lm_head, hidden)
    assert out is sentinel


def test_mtp_load_model_rejects_pcp_x_tp_local_argmax(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = AscendMTPSpeculator.__new__(AscendMTPSpeculator)
    spec.use_local_argmax_reduction = True
    spec.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=1))
    spec.model = SimpleNamespace(lm_head=SimpleNamespace(parallel_mode=VocabParallelMode.PCP_X_TP))
    monkeypatch.setattr(TargetDependentARSpeculator, "load_model", lambda self, _target: None)

    with pytest.raises(ValueError, match="use_local_argmax_reduction"):
        spec.load_model(torch.nn.Identity())


def test_validate_local_argmax_mode_matrix() -> None:
    fine_grained = SimpleNamespace(lm_head=SimpleNamespace(parallel_mode=VocabParallelMode.FINE_GRAINED))
    with pytest.raises(ValueError, match="use_local_argmax_reduction"):
        validate_local_argmax_lm_head_mode(fine_grained, use_local_argmax_reduction=True)  # type: ignore[arg-type]

    standard_tp = SimpleNamespace(lm_head=SimpleNamespace(parallel_mode=VocabParallelMode.STANDARD))
    validate_local_argmax_lm_head_mode(standard_tp, use_local_argmax_reduction=True)  # type: ignore[arg-type]

    pcp_disabled = SimpleNamespace(lm_head=SimpleNamespace(parallel_mode=VocabParallelMode.PCP_X_TP))
    validate_local_argmax_lm_head_mode(pcp_disabled, use_local_argmax_reduction=False)  # type: ignore[arg-type]


def test_validate_local_argmax_detects_nested_parallel_lm_head() -> None:
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    # Per-layer MTP head (e.g. shared_head.head without a top-level lm_head) must be caught.
    nested_head = ParallelLMHead.__new__(ParallelLMHead)
    torch.nn.Module.__init__(nested_head)
    nested_head.parallel_mode = VocabParallelMode.PCP_X_TP

    class _PerLayerMTP(torch.nn.Module):
        def __init__(self, head: torch.nn.Module) -> None:
            super().__init__()
            self.shared_head = torch.nn.Module()
            self.shared_head.head = head

    with pytest.raises(ValueError, match="PCP_X_TP"):
        validate_local_argmax_lm_head_mode(_PerLayerMTP(nested_head), use_local_argmax_reduction=True)

    # Non-LMHead embedding modules with PCP_X_TP must not trigger a false positive.
    embed_only = torch.nn.Module()
    embed = torch.nn.Identity()
    embed.parallel_mode = VocabParallelMode.PCP_X_TP  # type: ignore[attr-defined]
    embed_only.embed_tokens = embed
    validate_local_argmax_lm_head_mode(embed_only, use_local_argmax_reduction=True)
