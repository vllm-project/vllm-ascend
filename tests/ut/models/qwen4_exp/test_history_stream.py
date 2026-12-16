# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState, Qwen4ExpModelState


@pytest.mark.parametrize("case", ["uniform", "mixed", "capture", "dummy", "exception", "different_batch"])
def test_history_stream_order(monkeypatch, case):
    state = object.__new__(AscendQwen4ExpModelState)
    state.uses_ngram_embedding = True
    batch = SimpleNamespace(
        pcp=None,
        is_dummy=case == "dummy",
        num_tokens=8,
        num_reqs=2,
        num_scheduled_tokens=np.array([3, 5] if case == "mixed" else [4, 4]),
    )
    req = object()
    order = []
    main = Mock()
    side = Mock()
    main.wait_stream.side_effect = lambda stream: order.append("join")
    side.wait_stream.side_effect = lambda stream: order.append("fork")
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: case == "capture")
    monkeypatch.setattr(torch.npu, "Stream", lambda: side)
    monkeypatch.setattr(torch.npu, "current_stream", lambda: main)
    monkeypatch.setattr(torch.npu, "stream", lambda stream: nullcontext())

    def embed(*args):
        order.append("embed")
        if case == "exception":
            raise ValueError("embedding error")

    def history(batch, req):
        order.append("history")
        return batch

    monkeypatch.setattr(Qwen4ExpModelState, "prepare_inputs_embeds", embed)
    monkeypatch.setattr(state, "_build_history", history)
    if case == "exception":
        with pytest.raises(ValueError, match="embedding error"):
            state.prepare_inputs_embeds({}, batch, req)
        assert state._pending_history is None
        assert order == ["fork", "history", "embed", "join"]
        return
    state.prepare_inputs_embeds({}, batch, req)
    target = object() if case == "different_batch" else batch
    assert state._prepare_ngram_context(target, req) is target
    if case in ("uniform", "different_batch"):
        side.wait_stream.assert_called_once_with(main)
        main.wait_stream.assert_called_once_with(side)
        assert order == ["fork", "history", "embed", "join"] + (["history"] if target is not batch else [])
        assert state._pending_history is None
    else:
        assert order == ["embed", "history"]
