# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_ascend.models.qwen4_exp.model_state import (
    AscendMambaHybridModelState,
    AscendQwen4ExpModelState,
    Qwen4ExpModelState,
)


@pytest.mark.parametrize(
    "case,widths",
    [
        ("decode", [1, 1]),
        ("decode", [2, 2]),
        ("decode", [4, 4]),
        ("decode", [7, 7]),
        ("decode", [3, 5]),
        ("prefill", [4, 4]),
        ("capture", [4, 4]),
        ("dummy", [4, 4]),
        ("exception", [4, 4]),
        ("different_batch", [4, 4]),
        ("failed_step", [4, 4]),
    ],
)
def test_history_stream_order(monkeypatch, case, widths):
    state = object.__new__(AscendQwen4ExpModelState)
    state.uses_ngram_embedding = True
    batch = SimpleNamespace(
        pcp=None,
        is_dummy=case == "dummy",
        has_prefill=case == "prefill",
        num_tokens=sum(widths),
        num_reqs=2,
        num_scheduled_tokens=np.array(widths),
    )
    req = object()
    order = []
    main = Mock()
    side = Mock()
    current = main
    main.wait_stream.side_effect = lambda stream: order.append("join")
    side.wait_stream.side_effect = lambda stream: order.append("fork")
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: case == "capture")
    monkeypatch.setattr(torch.npu, "Stream", lambda: side)
    monkeypatch.setattr(torch.npu, "current_stream", lambda: current)

    @contextmanager
    def use_stream(stream):
        nonlocal current
        previous, current = current, stream
        try:
            yield
        finally:
            current = previous

    monkeypatch.setattr(torch.npu, "stream", use_stream)

    def embed(*args):
        assert current is main
        order.append("embed")
        if case == "exception":
            raise ValueError("embedding error")

    def history(batch, req):
        synchronous = case in ("prefill", "capture", "dummy") or (case == "different_batch" and "join" in order)
        assert current is (main if synchronous else side)
        order.append("history")
        return batch

    monkeypatch.setattr(Qwen4ExpModelState, "prepare_inputs_embeds", embed)
    monkeypatch.setattr(state, "_build_history", history)
    if case == "exception":
        with pytest.raises(ValueError, match="embedding error"):
            state.prepare_inputs_embeds({}, batch, req)
        assert state._pending_history is None
        assert current is main
        assert order == ["fork", "history", "embed", "join"]
        return
    state.prepare_inputs_embeds({}, batch, req)
    assert current is main
    if case == "failed_step":
        finish = Mock()
        monkeypatch.setattr(AscendMambaHybridModelState, "finish_execution", finish)
        state.finish_execution(failed=True)
        side.synchronize.assert_called_once_with()
        finish.assert_called_once_with(failed=True)
        assert state._pending_history is None
        state.prepare_inputs_embeds({}, batch, req)
        assert state._prepare_ngram_context(batch, req) is batch
        return
    target = object() if case == "different_batch" else batch
    assert state._prepare_ngram_context(target, req) is target
    if case in ("decode", "different_batch"):
        side.wait_stream.assert_called_once_with(main)
        main.wait_stream.assert_called_once_with(side)
        assert order == ["fork", "history", "embed", "join"] + (["history"] if target is not batch else [])
        assert state._pending_history is None
    else:
        assert order == ["embed", "history"]


def test_stream_history_matches_synchronous_steps(monkeypatch):
    state = object.__new__(AscendQwen4ExpModelState)
    state.uses_ngram_embedding = True
    state.ngram_eos_token_id = -1
    state.ngram_context_offsets = torch.tensor([-3, -2, -1])
    state.ngram_context = torch.empty((3, 3), dtype=torch.int64)
    pointer = state.ngram_context.data_ptr()
    requests = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=torch.tensor([1, 3, 5])),
        all_token_ids=SimpleNamespace(gpu=torch.arange(24).view(3, 8)),
    )
    main, side = Mock(), Mock()
    current = main

    @contextmanager
    def use_stream(stream):
        nonlocal current
        previous, current = current, stream
        try:
            yield
        finally:
            current = previous

    monkeypatch.setattr(torch.npu, "Stream", lambda: side)
    monkeypatch.setattr(torch.npu, "current_stream", lambda: current)
    monkeypatch.setattr(torch.npu, "stream", use_stream)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(Qwen4ExpModelState, "prepare_inputs_embeds", lambda *args: None)
    for slots, lengths, history in [
        ([0, 1, 2], [1, 3, 5], [[-1, -1, 0], [8, 9, 10], [18, 19, 20]]),
        ([2, 0], [4, 3, 7], [[20, 21, 22], [1, 2, 3], [-1, -1, -1]]),
    ]:
        requests.num_computed_tokens.gpu.copy_(torch.tensor(lengths))
        batch = SimpleNamespace(
            pcp=None, is_dummy=False, has_prefill=False, num_reqs=len(slots), idx_mapping=torch.tensor(slots)
        )
        expected = state._build_history(batch, requests).clone()
        torch.testing.assert_close(expected, torch.tensor(history))
        state.ngram_context.fill_(-9)
        state.prepare_inputs_embeds({}, batch, requests)
        result = state._prepare_ngram_context(batch, requests)
        torch.testing.assert_close(result, expected)
        assert result.data_ptr() == pointer
        assert current is main and state._pending_history is None
    torch.testing.assert_close(result, torch.tensor([[20, 21, 22], [1, 2, 3], [-1, -1, -1]]))
