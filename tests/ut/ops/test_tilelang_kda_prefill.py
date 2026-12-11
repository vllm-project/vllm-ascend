# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import sys
from contextlib import nullcontext
from itertools import accumulate
from pathlib import Path
from threading import Barrier, get_ident
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.ops.tilelang.kda_prefill_policy import use_tilelang_kda_direct_state


@pytest.mark.parametrize(
    ("heads", "dim", "starts", "admitted"),
    [
        (16, 128, (0, 63), True),
        (16, 128, (0, 64, 1151), True),
        (8, 128, (0, 1151), True),
        (4, 128, (0, 1151), True),
        (32, 128, (0, 2177), True),
        (16, 64, (0, 1151), False),
        (3, 128, (0, 1151), False),
        (16, 128, (0,), False),
        (16, 128, (1, 64), False),
        (16, 128, (0, 64, 64), False),
    ],
)
def test_direct_state_admission(heads, dim, starts, admitted):
    assert use_tilelang_kda_direct_state(starts[-1], heads, dim, starts) is admitted


@pytest.fixture(scope="module")
def kda_prefill():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/tilelang/kda_prefill.py"
    placeholders = {
        name: Mock() for name in ("fcntl", "tilelang", "tilelang.ascend", "tilelang.ascend.language", "tilelang.env")
    }
    placeholders["fla_npu.ops.ascendc"] = Mock()
    with patch.dict(sys.modules, placeholders):
        spec = importlib.util.spec_from_file_location("_test_kda_prefill", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("has_npu", [False, True])
def test_cube_core_count_without_npu(kda_prefill, monkeypatch, has_npu):
    if has_npu:
        npu = Mock(is_available=Mock(return_value=False))
        monkeypatch.setattr(torch, "npu", npu, raising=False)
    else:
        monkeypatch.delattr(torch, "npu", raising=False)

    assert kda_prefill._cube_core_count.__wrapped__(torch.device("cpu")) == 0
    if has_npu:
        npu.get_device_properties.assert_not_called()


def test_compile_failure_leaves_no_ready_launcher(kda_prefill, monkeypatch):
    monkeypatch.setattr(kda_prefill, "tilelang_env", SimpleNamespace(is_cache_enabled=lambda: False))
    monkeypatch.setattr(kda_prefill, "_cube_core_count", lambda _: 32)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(device=lambda _: nullcontext()), raising=False)
    program = Mock()
    monkeypatch.setattr(kda_prefill, "_program", program)
    monkeypatch.setattr(kda_prefill.tilelang, "compile", Mock(side_effect=OSError("compile failed")))
    owner = kda_prefill._KdaPrefillJitKernel(torch.device("privateuseone:0"))
    key = kda_prefill._RecurrenceKey(8, 128, 131200)
    with pytest.raises(OSError, match="compile failed"):
        owner.compile(key)
    program.assert_called_once_with(8, 32, 128, state_stride=131200)
    assert owner.kernel(key) is None


def test_compile_many_overlaps_recurrence_keys(kda_prefill, monkeypatch):
    owner = kda_prefill._KdaPrefillJitKernel(torch.device("privateuseone:0"))
    keys = tuple(kda_prefill._RecurrenceKey(8, tile, 131200) for tile in (32, 128))
    barrier = Barrier(2, timeout=5)

    def compile_program(key, program):
        assert program == key.value_tile
        barrier.wait()
        owner._compiled_cache[key] = get_ident()

    monkeypatch.setattr(owner, "_make_program", lambda key: key.value_tile)
    compile_kernel = Mock(side_effect=compile_program)
    monkeypatch.setattr(owner, "_compile_program", compile_kernel)
    owner.compile_many((*keys, keys[0]))
    owner.compile_many(keys)
    assert compile_kernel.call_count == 2
    assert all(owner.kernel(key) is not None for key in keys)
    assert owner.kernel(keys[0]) != owner.kernel(keys[1])


@pytest.mark.parametrize(
    ("heads", "tiles"),
    [(2, (32, 128)), (4, (32, 128)), (8, (32, 128)), (16, (64, 128)), (32, (128,)), (64, (128,))],
)
def test_registration_covers_supported_heads(kda_prefill, monkeypatch, heads, tiles):
    device = Mock(type="npu")
    owner = Mock()
    monkeypatch.setattr(kda_prefill, "_cube_core_count", lambda _: 32)
    monkeypatch.setattr(kda_prefill, "_kernel_for_device", lambda _: owner)
    dim = 128
    width = heads * dim
    state_stride = width * dim + dim
    assert not kda_prefill.register_kda_prefill_warmup(device, heads, dim, None, torch.bfloat16)
    assert kda_prefill.register_kda_prefill_warmup(device, heads, dim, state_stride, torch.bfloat16)
    recurrence = tuple(kda_prefill._RecurrenceKey(heads, tile, state_stride) for tile in tiles)
    owner.register_warmup.assert_called_once_with(recurrence)
    owner.compile.assert_not_called()


@pytest.mark.parametrize(
    ("cores", "heads", "tiles"),
    [(28, 8, (64, 128)), (28, 16, (128,)), (32, 8, (32, 128)), (32, 16, (64, 128)), (0, 8, ())],
)
def test_registration_scales_with_device_cube_cores(kda_prefill, monkeypatch, cores, heads, tiles):
    device = Mock(type="npu")
    owner = Mock()
    monkeypatch.setattr(kda_prefill, "_cube_core_count", lambda _: cores)
    monkeypatch.setattr(kda_prefill, "_kernel_for_device", lambda _: owner)
    state_stride = heads * 128 * 128
    assert kda_prefill.register_kda_prefill_warmup(device, heads, 128, state_stride, torch.bfloat16) is bool(tiles)
    if tiles:
        keys = tuple(kda_prefill._RecurrenceKey(heads, tile, state_stride) for tile in tiles)
        owner.register_warmup.assert_called_once_with(keys)
    else:
        owner.register_warmup.assert_not_called()


@pytest.mark.parametrize(
    ("cores", "heads", "lengths", "warmed_tiles", "expected_tiles", "has_chunk_indices", "strided"),
    [
        (32, 8, (64, 31, 129), (32, 128), (32,), True, True),
        (32, 8, (64, 31, 129, 17), (32, 128), (128,), True, False),
        (32, 8, (64, 31, 129, 17), (32,), (128, 32), True, True),
        (28, 8, (4096,), (64, 128), (64,), False, False),
        (28, 8, (65, 96, 97), (64, 128), (64,), True, False),
        (28, 8, (64, 31, 129, 17), (64, 128), (128,), True, False),
        (28, 8, (64, 31, 129, 17), (64,), (128, 64), True, True),
        (28, 16, (4096,), (128,), (128,), False, False),
        (28, 16, (65, 64), (128,), (128,), False, True),
        (28, 16, (65,), (), (128,), False, True),
        (32, 16, (65,), (64, 128), (64,), False, True),
        (32, 16, (65, 64), (64, 128), (128,), False, False),
        (32, 16, (65, 64), (), (128, 64), True, True),
        (32, 32, (64,), (128,), (128,), False, False),
        (32, 32, (64,), (), (128,), False, False),
        (32, 16, (1151,), (64,), (64,), True, False),
        (32, 16, (4096, 4096), (128,), (128,), True, False),
        (32, 16, (4095, 4097), (128,), (128,), True, True),
    ],
)
def test_direct_state_selects_warmed_recurrence(
    kda_prefill, monkeypatch, cores, heads, lengths, warmed_tiles, expected_tiles, has_chunk_indices, strided
):
    device = SimpleNamespace(type="npu")
    offsets = (0, *accumulate(lengths))
    sequences = len(lengths)
    dim = 128
    chunk_indices_host = tuple(
        index
        for sequence, length in enumerate(lengths)
        for chunk in range((length + 63) // 64)
        for index in (sequence, chunk)
    )

    def npu_tensor(shape, dtype, *, strided=False):
        tensor = torch.empty(shape, dtype=dtype, device="meta")
        if strided:
            tensor = tensor.transpose(1, 2).contiguous().transpose(1, 2)
        return Mock(
            wraps=tensor,
            spec=torch.Tensor,
            device=device,
            shape=tensor.shape,
            dtype=dtype,
            contiguous=Mock(return_value=tensor.contiguous()),
        )

    q = npu_tensor((1, offsets[-1], heads, dim), torch.bfloat16, strided=strided)
    beta = npu_tensor(q.shape[:-1], torch.bfloat16, strided=strided)
    cache = npu_tensor((sequences, heads, dim, dim), torch.float32)
    slots = npu_tensor((sequences,), torch.int32)
    has_state = npu_tensor((sequences,), torch.bool)
    a_log = torch.arange(heads, dtype=torch.float32)[:, None]
    bias = torch.arange(2 * heads * dim, dtype=torch.float32)[::2]
    out = npu_tensor(q.shape, q.dtype)
    cu_tokens = npu_tensor((sequences + 1,), torch.int32)
    w, u, kg, qg = (npu_tensor((1, heads, offsets[-1], dim), q.dtype) for _ in range(4))
    g = npu_tensor(w.shape, torch.float32)
    aqk = npu_tensor((1, heads, offsets[-1], 64), torch.bfloat16)
    recurrence = Mock()
    owner = Mock(kernel=Mock(side_effect=lambda key: recurrence if key.value_tile in warmed_tiles else None))
    cann_prepare = Mock(return_value=(g, aqk, None, w, u, None, kg, qg, *([None] * 5)))
    monkeypatch.setattr(kda_prefill, "_cube_core_count", lambda _: cores)
    monkeypatch.setattr(kda_prefill, "_kernel_for_device", lambda _: owner)
    monkeypatch.setattr(kda_prefill, "npu_chunk_kda_fwd_prepare", cann_prepare)

    result = kda_prefill.chunk_kda_prefill(
        q,
        q,
        q,
        q,
        beta,
        cache,
        slots,
        has_state,
        a_log,
        bias,
        -5.0,
        out,
        cu_seqlens_host=offsets,
        chunk_indices_host=chunk_indices_host if has_chunk_indices else None,
        cu_tokens=cu_tokens if warmed_tiles else None,
    )
    keys = [call.args[0] for call in owner.kernel.call_args_list]
    expected = [kda_prefill._RecurrenceKey(heads, tile, cache.stride(0)) for tile in expected_tiles]
    assert keys == expected
    if warmed_tiles:
        cann_prepare.assert_called_once()
        args, kwargs = cann_prepare.call_args
        assert all(arg is q.contiguous.return_value and arg.is_contiguous() for arg in args[:4])
        assert args[4] is beta.contiguous.return_value and args[4].is_contiguous()
        assert args[5:] == (dim**-0.5, 64)
        flat_a_log = kwargs.pop("A_log")
        contiguous_bias = kwargs.pop("dt_bias")
        assert flat_a_log.is_contiguous() and contiguous_bias.is_contiguous()
        torch.testing.assert_close(flat_a_log, a_log.flatten())
        torch.testing.assert_close(contiguous_bias, bias)
        assert kwargs == {
            "layout": "BSND",
            "cu_seqlens": None if sequences == 1 else list(offsets),
            "chunk_indices": None if sequences == 1 else list(chunk_indices_host),
            "safe_gate": True,
            "lower_bound": -5.0,
            "use_gate_in_kernel": True,
            "use_qk_l2norm_in_kernel": True,
            "use_beta_sigmoid_in_kernel": True,
            "backward_mode": "none",
        }
        recurrence.assert_called_once()
        args = recurrence.call_args.args
        assert args[:6] == (w, u, kg, qg, g, aqk)
        assert args[7:] == (cu_tokens, slots, has_state, out)
        assert result is out
    else:
        cann_prepare.assert_not_called()
        recurrence.assert_not_called()
        assert result is None
