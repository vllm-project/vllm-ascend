# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import sys
from itertools import accumulate
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_ascend.ops.tilelang.kda_prefill_policy import use_tilelang_kda_direct_state


@pytest.mark.parametrize(
    ("heads", "dim", "starts", "admitted"),
    [
        (8, 128, (0, 64, 1151), True),
        (16, 64, (0, 1151), False),
        (3, 128, (0, 1151), False),
        (16, 128, (0, 64, 64), False),
    ],
)
def test_direct_state_admission(heads, dim, starts, admitted):
    assert use_tilelang_kda_direct_state(starts[-1], heads, dim, starts) is admitted


@pytest.fixture(scope="module")
def kda_prefill():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/tilelang/kda_prefill.py"
    placeholders = {name: Mock() for name in ("tilelang", "tilelang.ascend", "tilelang.ascend.language")}
    placeholders["fla_npu.ops.ascendc"] = Mock()
    with patch.dict(sys.modules, placeholders):
        spec = importlib.util.spec_from_file_location("_test_kda_prefill", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def jit_runtime(kda_prefill, monkeypatch):
    jit = Mock(_kernel_cache={})
    jit.func.parse_args.side_effect = lambda *args: (args, {})
    jit.side_effect = lambda *args: jit._kernel_cache[args]
    monkeypatch.setattr(kda_prefill, "_recurrence", jit)
    with patch.object(torch, "npu", create=True) as npu:
        npu.current_device.return_value = 0
        npu.is_current_stream_capturing.return_value = False
        yield npu, jit


def test_warmup_and_runtime_share_native_recurrence_cache(kda_prefill, jit_runtime):
    npu, jit = jit_runtime
    device = torch.device("privateuseone:0")
    prefill = kda_prefill.ChunkKdaPrefill(device)
    compiled_args = [(8, cores, tile, 131200, "float32") for cores, tile in ((32, 64), (32, 128), (28, 64), (28, 128))]
    caller = get_ident()

    def compile_kernel(*args):
        assert get_ident() == caller
        return Mock()

    jit.compile.side_effect = compile_kernel
    registry = JitWarmupRegistry(None)
    with registry.activate():
        for cores in (32, 28, 32):
            prefill.register_warmup(heads=8, cores=cores, state_stride=131200, state_dtype="float32")
    registry.warmup()
    assert [call.args for call in jit.compile.call_args_list] == compiled_args
    assert list(jit._kernel_cache) == compiled_args
    jit.assert_not_called()

    npu.is_current_stream_capturing.return_value = True
    key = prefill.dispatch(heads=8, cores=32, state_stride=131200, state_dtype="float32", prefer_full_tile=False)
    assert prefill._warmed_recurrence(key) is jit._kernel_cache[compiled_args[0]]
    assert prefill._warmed_recurrence(key._replace(state_stride=131328)) is None
    assert prefill._warmed_recurrence(key._replace(state_dtype="bfloat16")) is None
    assert prefill._warmed_recurrence(key._replace(cores=30)) is None
    npu.current_device.return_value = 1
    with pytest.raises(RuntimeError, match="each NPU worker device"):
        prefill._warmed_recurrence(key)
    jit.assert_called_once_with(*compiled_args[0])
    assert jit.compile.call_count == len(compiled_args)


@pytest.mark.parametrize(
    ("cores", "heads", "tiles"),
    [(28, 8, (64, 128)), (32, 4, (32, 128)), (32, 8, (64, 128)), (28, 16, (128,)), (0, 8, ())],
)
def test_registration_scales_with_device_cube_cores(kda_prefill, monkeypatch, cores, heads, tiles):
    device = Mock(type="npu", index=0)
    owner = kda_prefill.ChunkKdaPrefill(device)
    monkeypatch.setattr(owner, "register_warmup", Mock())
    monkeypatch.setattr(kda_prefill, "_cube_core_count", lambda _: cores)
    monkeypatch.setattr(kda_prefill, "_prefill_for_device", lambda _: owner)
    state_stride = (heads * 128 + 1) * 128
    assert kda_prefill.register_kda_prefill_warmup(device, heads, 128, None, torch.bfloat16) is None
    register = kda_prefill.register_kda_prefill_warmup
    assert register(device, heads, 128, state_stride + 8, torch.bfloat16, torch.bfloat16) is None
    assert register(device, heads, 128, state_stride, torch.bfloat16, torch.float16) is None
    prefill = register(device, heads, 128, state_stride, torch.bfloat16, torch.bfloat16)
    assert prefill == (owner.prefill if tiles else None)
    if tiles:
        owner.register_warmup.assert_called_once_with(
            heads=heads, cores=cores, state_stride=state_stride, state_dtype="bfloat16"
        )
        keys = owner.get_warmup_keys(**owner.register_warmup.call_args.kwargs)
        assert keys == [kda_prefill._RecurrenceKey(heads, cores, tile, state_stride, "bfloat16") for tile in tiles]
    else:
        owner.register_warmup.assert_not_called()


@pytest.mark.parametrize(
    ("cores", "heads", "lengths", "warmed_tiles", "expected_tiles", "has_chunk_indices", "strided"),
    [
        (32, 8, (4096, 4096), (64, 128), (64,), True, True),
        (32, 8, (64, 31, 129), (64, 128), (128,), True, True),
        (32, 16, (2048, 14_336), (64, 128), (64,), True, False),
        (32, 16, (64, 16_256, 64), (64, 128), (64,), True, False),
        (32, 16, (1,) * 63 + (15_376,), (64, 128), (128,), True, False),
        (28, 8, (64, 31, 129, 17), (64, 128), (128,), True, False),
        (28, 8, (64, 31, 129, 17), (64,), (128, 64), True, True),
        (28, 16, (65,), (), (), False, True),
    ],
)
@pytest.mark.parametrize(("state_dtype", "cache_type"), [(torch.float32, "float32"), (torch.bfloat16, "bfloat16")])
def test_direct_state_selects_warmed_recurrence(
    state_dtype,
    cache_type,
    kda_prefill,
    monkeypatch,
    jit_runtime,
    cores,
    heads,
    lengths,
    warmed_tiles,
    expected_tiles,
    has_chunk_indices,
    strided,
):
    """Check the CANN-to-TileLang handoff and the fallback on a cold cache."""
    _, jit = jit_runtime
    device = SimpleNamespace(type="npu", index=0)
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
        )

    q = npu_tensor((1, offsets[-1], heads, dim), torch.bfloat16, strided=strided)
    beta = npu_tensor(q.shape[:-1], torch.bfloat16, strided=strided)
    cache = npu_tensor((sequences, heads, dim, dim), state_dtype)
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
    jit._kernel_cache.update({(heads, cores, tile, cache.stride(0), cache_type): recurrence for tile in warmed_tiles})
    prefill = kda_prefill.ChunkKdaPrefill(device)
    cann_prepare = Mock(return_value=(g, aqk, None, w, u, None, kg, qg, *([None] * 5)))
    monkeypatch.setattr(kda_prefill, "_cube_core_count", lambda _: cores)
    monkeypatch.setattr(kda_prefill, "npu_chunk_kda_fwd_prepare", cann_prepare)

    result = prefill.prefill(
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
    keys = [call.args for call in jit.func.parse_args.call_args_list]
    expected = [(heads, cores, tile, cache.stride(0), cache_type) for tile in expected_tiles]
    assert keys == expected
    jit.compile.assert_not_called()
    if warmed_tiles:
        cann_prepare.assert_called_once()
        args, kwargs = cann_prepare.call_args
        assert all(arg is q for arg in args[:4])
        assert args[4] is beta
        assert args[5:] == (dim**-0.5, 64)
        flat_a_log = kwargs.pop("A_log")
        assert kwargs.pop("dt_bias") is bias
        torch.testing.assert_close(flat_a_log, a_log.flatten())
        assert kwargs == {
            "layout": "BSND",
            "cu_seqlens": None if sequences == 1 else offsets,
            "chunk_indices": None if sequences == 1 else chunk_indices_host,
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
        cache.view.assert_called_once_with(-1, heads * dim, dim)
        assert args[7:] == (cu_tokens, slots, has_state, out)
        assert result is out
    else:
        cann_prepare.assert_not_called()
        recurrence.assert_not_called()
        assert result is None
