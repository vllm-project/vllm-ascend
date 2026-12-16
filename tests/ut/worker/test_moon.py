# SPDX-License-Identifier: Apache-2.0
"""Exercise the eager recovery contract on CPU without loading the NPU extension."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.worker.v2.sample.moon import moon_or_stock


@pytest.fixture
def route(monkeypatch):
    device = SimpleNamespace(type="npu")

    def tensor(shape, dtype):
        return SimpleNamespace(
            device=device,
            shape=shape,
            ndim=len(shape),
            dtype=dtype,
            requires_grad=False,
            is_contiguous=lambda: True,
            data_ptr=lambda: 32,
        )

    args = (tensor((2, 248320), torch.float32), tensor((2,), torch.int32), tensor((2,), torch.float32))
    npu = SimpleNamespace(device=lambda _: nullcontext(), is_current_stream_capturing=lambda: False)
    op = Mock()
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(torch.ops, "_C_ascend", SimpleNamespace(_try_moon=op))
    return args, op, Mock()


@pytest.mark.parametrize("last", [0, -1, 32, 7, 31])
def test_batch_status(route, last):
    args, op, stock = route
    candidate = object()
    # Row one succeeds. Row two can decline, disagree, or return an invalid count.
    flags = [1] * 8 + ([31] * 7 + [last] if last == 7 else [last] * 8)
    op.return_value = candidate, torch.tensor(flags + [0], dtype=torch.int32)
    result = moon_or_stock(*args, stock, batch_invariant=False)
    op.assert_called_once_with(*args)
    if last == 31:
        stock.assert_not_called()
        assert result is candidate
    else:
        stock.assert_called_once_with(*args, mask_value=-torch.inf, has_topp_only_rows=True)
        assert result is stock.return_value


@pytest.mark.parametrize("reason", ["invariant", "mask", "missing", "capture", "compile", "metadata"])
def test_bypass(route, reason, monkeypatch):
    args, op, stock = route
    if reason == "missing":
        monkeypatch.delattr(torch.ops._C_ascend, "_try_moon")
    elif reason == "capture":
        monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    elif reason == "compile":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    elif reason == "metadata":
        args[1].dtype = torch.int64
    mask = -123.0 if reason == "mask" else -torch.inf
    result = moon_or_stock(
        *args, stock, batch_invariant=reason == "invariant", mask_value=mask, has_topp_only_rows=False
    )
    op.assert_not_called()
    stock.assert_called_once_with(*args, mask_value=mask, has_topp_only_rows=False)
    assert result is stock.return_value
