# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""CPU tests for the packed C8 launch and duplicate-slot scan."""

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_ascend.attention import glm53_nope_cache_store as mod

_DEVICE = SimpleNamespace(type="npu", index=0)


def _tensor(shape, dtype, ptr, *, device=_DEVICE, offset=0):
    size = int(np.prod(shape))
    word_view = object()
    flat_view = Mock()
    flat_view.view.return_value = word_view
    return SimpleNamespace(
        shape=shape,
        ndim=len(shape),
        dtype=dtype,
        device=device,
        is_contiguous=lambda: True,
        data_ptr=lambda: ptr,
        numel=lambda: size,
        element_size=lambda: 1 if dtype == torch.int8 else 4,
        storage_offset=lambda: offset,
        view=Mock(return_value=flat_view),
        word_view=word_view,
    )


@pytest.mark.parametrize("rows", [1, 65, 1024])
def test_launch_views_bytes_as_flat_words(rows, monkeypatch):
    keys = _tensor((rows, 1, 512), torch.int8, 0x100000)
    scales = _tensor((rows, 1, 16), torch.int8, 0x200000)
    slots = _tensor((rows,), torch.int32, 0x300000)
    cache = _tensor((2, 128, 1, 528), torch.int8, 0x400000)
    launch = Mock()
    kernel = {(rows,): launch}
    monkeypatch.setattr(mod, "_store_nope", kernel)
    monkeypatch.setattr(mod.torch_npu, "npu", SimpleNamespace(device=lambda _: nullcontext()))
    monkeypatch.setattr(mod.torch_npu, "get_npu_format", lambda _: 2, raising=False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    assert mod.try_store_nope_packed_c8(keys, scales, slots, cache)
    for tensor in (keys, scales, cache):
        tensor.view.assert_called_once_with(-1)
        tensor.view.return_value.view.assert_called_once_with(torch.int32)
    launch.assert_called_once_with(keys.word_view, scales.word_view, slots, cache.word_view, rows, 256)


@pytest.mark.parametrize("case", ["cpu", "oversized", "overlap", "alignment", "cache_shape", "format", "compile"])
def test_store_fallback(case, monkeypatch):
    rows = 1025 if case == "oversized" else 4
    keys = _tensor((rows, 512), torch.int8, 0x100000)
    scales = _tensor((rows, 16), torch.int8, 0x200000)
    slots = _tensor((rows,), torch.int32, 0x300000)
    cache = _tensor((16, 528), torch.int8, 0x100000 if case == "overlap" else 0x400000)
    if case == "cpu":
        keys.device = SimpleNamespace(type="cpu", index=None)
    elif case == "alignment":
        keys.storage_offset = lambda: 1
    elif case == "cache_shape":
        cache.numel = lambda: 16 * 528 + 1
    monkeypatch.setattr(mod, "_store_nope", {})
    monkeypatch.setattr(mod.torch_npu, "get_npu_format", lambda _: 29 if case == "format" else 2, raising=False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: case == "compile")
    assert not mod.try_store_nope_packed_c8(keys, scales, slots, cache)


class _Vector(np.ndarray):
    def to(self, dtype):
        return self.astype(dtype)


@pytest.mark.parametrize("rows", [1, 65, 66, 130, 1024])
def test_duplicate_slot_scan_keeps_last_valid_row(rows):
    source = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    kernel = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "_store_nope")
    options = next(kw for kw in kernel.decorator_list[0].keywords if kw.arg == "do_not_specialize")
    assert ast.literal_eval(options.value) == ["num_rows", "cache_rows"]
    kernel.decorator_list.clear()

    slot_values = (np.arange(rows) % 7).astype(np.int64)
    slot_values[-1] = 0
    if rows > 1:
        slot_values[1] = -1
        slot_values[-2] = 9

    slots, keys, scales, cache = 0, rows, rows * 129, rows * 133
    memory = np.concatenate(
        [
            slot_values,
            np.arange(rows * 128),
            np.arange(rows * 4) + 1000000,
            np.full(9 * 132, -1),
        ]
    )

    def load(addr, mask=True, other=0):
        # Masked loads may refer past the end of their logical tensor.
        return np.where(mask, memory[np.where(mask, addr, 0)], other).view(_Vector)

    def store(addr, values, mask):
        memory[addr[mask]] = values[mask]

    tl = SimpleNamespace(
        program_id=lambda _: row,
        arange=np.arange,
        zeros=np.zeros,
        sum=np.sum,
        minimum=np.minimum,
        maximum=np.maximum,
        where=np.where,
        int32=np.int32,
        int64=np.int64,
        load=load,
        store=store,
    )
    ns = {"tl": tl}
    exec(compile(ast.Module(body=[kernel], type_ignores=[]), mod.__file__, "exec"), ns)
    for row in reversed(range(rows)):
        ns["_store_nope"](keys, scales, slots, cache, rows, 9)

    expected = np.full((9, 132), -1)
    for row, slot in enumerate(slot_values):
        if 0 <= slot < len(expected):
            expected[slot, :128] = memory[keys + row * 128 : keys + (row + 1) * 128]
            expected[slot, 128:] = memory[scales + row * 4 : scales + (row + 1) * 4]
    np.testing.assert_array_equal(memory[cache:].reshape(9, 132), expected)
