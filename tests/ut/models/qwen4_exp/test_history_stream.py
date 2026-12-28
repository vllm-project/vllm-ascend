# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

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


@pytest.mark.parametrize(
    "capacity,history,width,dtype,graph_mode",
    [
        (1, 1, 16, torch.int32, False),
        (4, 3, 32, torch.int32, False),
        (4, 3, 139264, torch.int32, False),
        (5, 7, 64, torch.int64, False),
        (17, 7, 129, torch.int32, False),
        (4, 3, 32, torch.int32, True),
    ],
)
def test_fused_history_on_npu(capacity, history, width, dtype, graph_mode):
    if not hasattr(torch, "npu") or isinstance(torch.npu, Mock) or not torch.npu.is_available():
        pytest.skip("Real Ascend NPU required")
    state = object.__new__(AscendQwen4ExpModelState)
    state.ngram_eos_token_id = -1
    state.ngram_context_offsets = torch.arange(-history, 0, dtype=torch.int64, device="npu")
    state.ngram_context = torch.empty((capacity, history), dtype=dtype, device="npu")
    pointer = state.ngram_context.data_ptr()
    tokens = torch.arange(capacity * width, dtype=dtype).view(capacity, width)
    lengths = torch.arange(capacity, dtype=torch.int32).remainder(width)
    requests = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=lengths.npu()),
        all_token_ids=SimpleNamespace(gpu=tokens.npu()),
    )
    for step, active in enumerate([capacity, max(1, capacity // 2), 0, capacity]):
        if step == 3:
            lengths.copy_(torch.arange(capacity, dtype=torch.int32).add_(1))
        elif step:
            lengths.add_(3).clamp_max_(width)
        requests.num_computed_tokens.gpu.copy_(lengths)
        slots = torch.arange(active - 1, -1, -1, dtype=torch.int64)
        stride = 2 if capacity == 5 else 1
        mapping = slots.repeat_interleave(stride).npu()[::stride]
        batch = SimpleNamespace(pcp=None, is_dummy=False, num_reqs=active, idx_mapping=mapping)
        expected = torch.full((capacity, history), -1, dtype=dtype)
        for row, slot in enumerate(slots.tolist()):
            for col in range(history):
                index = int(lengths[slot]) + col - history
                if index >= 0:
                    expected[row, col] = tokens[slot, index]
        actual = state._build_history(batch, requests)
        if graph_mode:
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                actual = state._build_history(batch, requests)
            graph.replay()
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
        assert actual.data_ptr() == pointer


@pytest.mark.parametrize("rows,history,num_reqs,request_stride", [(1, 1, 1, 1), (4, 3, 2, 1), (17, 7, 17, 2)])
def test_history_launch_wrapper(monkeypatch, rows, history, num_reqs, request_stride):
    from vllm_ascend.ops.triton import ngram_history

    kernel = MagicMock()
    monkeypatch.setattr(ngram_history, "_ngram_history_kernel", kernel)
    tokens = torch.empty((rows, 129), dtype=torch.int32)
    committed = torch.zeros(rows, dtype=torch.int32)
    requests = torch.arange(rows * request_stride)[::request_stride]
    context = torch.empty((rows, history), dtype=torch.int32)
    pointer = context.data_ptr()
    result = ngram_history.build_ngram_history(tokens, committed, requests, context, num_reqs, -1)
    assert result is context and result.data_ptr() == pointer
    kernel.__getitem__.assert_called_once_with(((rows * history + 63) // 64,))
    args = kernel.__getitem__.return_value.call_args.args
    assert args[0] is tokens and args[1] is committed
    assert args[2] is requests and args[3] is context
    assert args[4:] == (num_reqs, rows, tokens.stride(0), request_stride, -1, history, 64)


def test_history_model_delegates_to_triton_wrapper(monkeypatch):
    from vllm_ascend.models.qwen4_exp import model_state

    state = object.__new__(AscendQwen4ExpModelState)
    state.ngram_eos_token_id = -1
    context = SimpleNamespace(device=SimpleNamespace(type="npu"))
    state.ngram_context = context
    tokens, committed, mapping = object(), object(), object()
    requests = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=tokens), num_computed_tokens=SimpleNamespace(gpu=committed)
    )
    batch = SimpleNamespace(pcp=None, num_reqs=2, idx_mapping=mapping)
    launch = Mock(return_value=context)
    monkeypatch.setattr(model_state, "build_ngram_history", launch)
    assert state._build_history(batch, requests) is context
    launch.assert_called_once_with(tokens, committed, mapping, context, 2, -1)
