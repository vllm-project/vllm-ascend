# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import multiprocessing
import sys
from queue import Empty
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.models.hy_v4_flash import sparse_catlass_decode as decode
from vllm_ascend.models.hy_v4_flash.sparse_catlass_compile import compile_kernel


class DeviceView:
    """Expose the NPU input contract while keeping all test data on CPU."""

    device = SimpleNamespace(type="npu")

    def __init__(self, tensor):
        self.tensor = tensor

    def __getattr__(self, name):
        return getattr(self.tensor, name)

    def __mul__(self, value):
        return self.tensor * value


@pytest.mark.parametrize("block_size", [64, 128])
def test_multiple_requests_keep_causal_lengths_and_padding(monkeypatch, block_size):
    monkeypatch.setattr(decode, "get_ascend_config", lambda: SimpleNamespace(enable_sparse_decode_catlass=True))
    monkeypatch.setattr(decode, "is_950", lambda: True)
    arange = torch.arange
    monkeypatch.setattr(
        decode.torch, "arange", lambda *args, **kw: arange(*args, **{k: v for k, v in kw.items() if k != "device"})
    )
    query = DeviceView(torch.zeros(12, 32, 576, dtype=torch.bfloat16))
    cache = DeviceView(torch.zeros(4 * block_size, 688, dtype=torch.uint8))
    table = DeviceView(torch.tensor([[3, 1], [2, 0]], dtype=torch.int32))
    selected = DeviceView(torch.full((2, 6, 2048), -1, dtype=torch.int32))
    lengths = DeviceView(torch.tensor([130, 0], dtype=torch.int64))
    sink = DeviceView(torch.zeros(32, dtype=torch.float32))
    calls = []

    def kernel(q, kv, indices, pages, offsets, used_q, used_kv, topk, sinks, scale, mask, lse, **kwargs):
        calls.append(True)
        assert kv.shape == (4 * block_size // 64, 64, 1, 688)
        expected = torch.tensor([[6, 7, 2, 3], [4, 5, 0, 1]]) if block_size == 128 else table.tensor
        torch.testing.assert_close(pages, expected.to(torch.int32))
        torch.testing.assert_close(offsets, torch.tensor([0, 6, 12], dtype=torch.int32))
        torch.testing.assert_close(used_kv, torch.tensor([130, 0], dtype=torch.int32))
        assert (indices == -1).all()
        assert used_q is None and topk is None and mask == 3 and not lse
        assert kwargs == {"host_query_offsets": [0, 6, 12], "full_history": False}
        return torch.ones(12, 32, 512, dtype=torch.bfloat16), None

    name = decode.__package__ + ".sparse_catlass_kernel"
    with patch.dict(sys.modules, {name: SimpleNamespace(_run_quant_mode2=kernel)}):
        result = decode.attend(query, cache, table, block_size, selected, lengths, sink, 0.1)
    assert calls == [True]
    assert result[:6].eq(1).all()
    assert result[6:].eq(0).all()


def test_disabled_backend_does_not_inspect_inputs_or_import_catlass(monkeypatch):
    monkeypatch.setattr(decode, "get_ascend_config", lambda: SimpleNamespace(enable_sparse_decode_catlass=False))
    assert decode.attend(None, None, None, 128, None, None, None, 0.1) is None


@pytest.mark.parametrize("heads,width", [(64, 2048), (32, 512)])
def test_swa_and_other_heads_keep_existing_backend(monkeypatch, heads, width):
    monkeypatch.setattr(decode, "get_ascend_config", lambda: SimpleNamespace(enable_sparse_decode_catlass=True))
    monkeypatch.setattr(decode, "is_950", lambda: True)
    q = DeviceView(torch.zeros(6, heads, 576, dtype=torch.bfloat16))
    selected = DeviceView(torch.zeros(1, 6, width, dtype=torch.int32))
    assert decode.attend(q, None, None, 128, selected, None, None, 0.1) is None


def test_compile_lock_releases_after_failure(tmp_path, monkeypatch):
    from vllm_ascend.models.hy_v4_flash import sparse_catlass_compile as compilation

    monkeypatch.setattr(compilation.tempfile, "gettempdir", lambda: str(tmp_path))

    def fail():
        raise RuntimeError("compile failed")

    with pytest.raises(RuntimeError, match="compile failed"):
        compile_kernel(fail)
    assert compile_kernel(lambda: "compiled") == "compiled"


def _compile_worker(queue, ready, release, wait):
    ready.set()

    def compiler():
        queue.put("entered")
        if wait:
            assert release.wait(10)
        return "compiled"

    compile_kernel(compiler)


def test_compilation_is_serialized_between_processes(tmp_path, monkeypatch):
    from vllm_ascend.models.hy_v4_flash import sparse_catlass_compile as compilation

    monkeypatch.setattr(compilation.tempfile, "gettempdir", lambda: str(tmp_path))
    ctx = multiprocessing.get_context("fork")
    queue, ready, second_ready, release = ctx.Queue(), ctx.Event(), ctx.Event(), ctx.Event()
    first = ctx.Process(target=_compile_worker, args=(queue, ready, release, True))
    second = ctx.Process(target=_compile_worker, args=(queue, second_ready, release, False))
    try:
        first.start()
        assert queue.get(timeout=10) == "entered"
        second.start()
        assert second_ready.wait(10)
        with pytest.raises(Empty):
            queue.get(timeout=0.2)
        release.set()
        assert queue.get(timeout=10) == "entered"
        first.join(10)
        second.join(10)
        assert first.exitcode == second.exitcode == 0
    finally:
        release.set()
        for proc in (first, second):
            if proc.is_alive():
                proc.terminate()
                proc.join(10)
