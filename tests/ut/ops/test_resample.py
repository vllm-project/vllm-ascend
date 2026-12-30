# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.triton.spec_decode import resample as mod


class _RecordingKernel:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


def _setup_cpu_dispatch(monkeypatch, *, vector_cores=40):
    monkeypatch.setattr(mod, "_get_vectorcore_num", lambda: vector_cores)
    monkeypatch.setattr(mod, "vllm_version_is", lambda ver: False)
    monkeypatch.setattr(
        mod,
        "triton",
        SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b, next_power_of_2=lambda x: 1 << (x - 1).bit_length()),
    )
    resample_kernel = _RecordingKernel()
    finalize_kernel = _RecordingKernel()
    monkeypatch.setattr(mod, "_resample_kernel", resample_kernel)
    monkeypatch.setattr(mod, "_categorical_finalize_kernel", finalize_kernel)
    return resample_kernel, finalize_kernel


@pytest.mark.parametrize("has_draft_logits", [False, True])
def test_resample_cpu_dispatch_and_grid_sizing(monkeypatch, has_draft_logits):
    resample_kernel, finalize_kernel = _setup_cpu_dispatch(monkeypatch, vector_cores=40)
    num_reqs, vocab_size = 4, 4096
    sampled = torch.zeros((num_reqs, 4), dtype=torch.int64)
    num_sampled = torch.zeros(num_reqs, dtype=torch.int32)
    target_logits = torch.zeros((num_reqs * 4, vocab_size), dtype=torch.bfloat16)
    draft_logits = torch.zeros((num_reqs, 3, vocab_size), dtype=torch.bfloat16) if has_draft_logits else None
    lse = torch.zeros(num_reqs, dtype=torch.float32)
    cu_num_logits = torch.arange(0, num_reqs * 4 + 1, 4, dtype=torch.int32)
    expanded_idx = torch.arange(num_reqs, dtype=torch.int32).repeat_interleave(4)
    draft_sampled = torch.tensor([-1, 0, vocab_size - 1, vocab_size, (1 << 33) + 5] * 3 + [1], dtype=torch.int64)
    temperature = torch.full((num_reqs,), 0.7, dtype=torch.float32)
    seed = torch.zeros(num_reqs, dtype=torch.int64)
    pos = torch.arange(num_reqs * 4, dtype=torch.int64)

    mod.resample(
        sampled,
        num_sampled,
        target_logits,
        lse,
        draft_logits,
        lse,
        cu_num_logits,
        expanded_idx,
        draft_sampled,
        temperature,
        seed,
        pos,
    )

    assert len(resample_kernel.calls) == 1
    assert len(finalize_kernel.calls) == 1
    # 4 reqs * 4 blocks = 16 tasks < 40 vector cores
    assert resample_kernel.calls[0][0] == (16,)
    assert finalize_kernel.calls[0][0] == (num_reqs,)
    assert resample_kernel.calls[0][2]["HAS_DRAFT_LOGITS"] is has_draft_logits
    assert finalize_kernel.calls[0][2]["HAS_DRAFT_LOGITS"] is has_draft_logits
    assert resample_kernel.calls[0][2]["NAN_SAFE"] is True
    assert finalize_kernel.calls[0][2]["NAN_SAFE"] is True
    # draft_temperature defaults to temperature when omitted
    assert resample_kernel.calls[0][1][18] is temperature
    assert finalize_kernel.calls[0][1][21] is temperature


def test_resample_empty_and_validation(monkeypatch):
    resample_kernel, finalize_kernel = _setup_cpu_dispatch(monkeypatch)
    # Empty request batch must return early without launching kernels.
    mod.resample(
        torch.zeros((0, 2), dtype=torch.int64),
        torch.zeros(0, dtype=torch.int32),
        torch.zeros((0, 64), dtype=torch.bfloat16),
        torch.zeros(0, dtype=torch.float32),
        None,
        torch.zeros(0, dtype=torch.float32),
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(0, dtype=torch.int32),
        torch.zeros(0, dtype=torch.int64),
        torch.zeros(0, dtype=torch.float32),
        torch.zeros(0, dtype=torch.int64),
        torch.zeros(0, dtype=torch.int64),
    )
    assert not resample_kernel.calls
    assert not finalize_kernel.calls

    with pytest.raises(ValueError, match="vocab_size"):
        mod.resample(
            torch.zeros((1, 2), dtype=torch.int64),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros((2, 0), dtype=torch.bfloat16),
            torch.zeros(1, dtype=torch.float32),
            None,
            torch.zeros(1, dtype=torch.float32),
            torch.tensor([0, 2], dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int64),
            torch.ones(1, dtype=torch.float32),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
        )


def test_rejected_draft_token_int32_narrowing_contract(monkeypatch):
    """Exercise the same scalar guard as both kernels, with CPU operations."""
    monkeypatch.setattr(mod, "tl", torch)
    guard = getattr(mod._one_hot_rejected_token, "fn", mod._one_hot_rejected_token)
    vocab_size = 154880
    tokens = torch.tensor([-1, 0, 17, vocab_size - 1, vocab_size, (1 << 32) + 17], dtype=torch.int64)
    narrowed = guard(tokens, vocab_size)
    assert narrowed.dtype == torch.int32
    assert narrowed.tolist() == [-1, 0, 17, vocab_size - 1, -1, -1]
