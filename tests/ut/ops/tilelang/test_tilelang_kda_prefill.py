# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
from vllm_ascend.ops.tilelang.kda import causal_conv1d
from vllm_ascend.ops.tilelang.kda import prefill as kda_prefill
from vllm_ascend.ops.tilelang.kda.prefill_policy import resolve_kda_prefill_offsets


def test_direct_state_admission():
    starts = (0, 64, 1151)
    offsets = resolve_kda_prefill_offsets(1151, 8, 128, starts)
    assert offsets.starts == starts and offsets.max_length == 1087
    assert resolve_kda_prefill_offsets(1151, 8, 128, offsets) is offsets
    assert resolve_kda_prefill_offsets(64, 16, 128, None) is None


@pytest.fixture
def jit_runtime(monkeypatch):
    jit = Mock(_kernel_cache={})
    jit.func.parse_args.side_effect = lambda *args: (args, {})
    jit.side_effect = lambda *args: jit._kernel_cache[args]
    monkeypatch.setattr(kda_prefill, "_recurrence_jit", lambda: jit)
    monkeypatch.setattr(kda_prefill, "_prepare_kernel", Mock())
    with patch.object(torch, "npu", create=True) as npu:
        npu.current_device.return_value = 0
        npu.get_device_properties.return_value = SimpleNamespace(cube_core_num=32, vector_core_num=64)
        npu.is_current_stream_capturing.return_value = False
        yield npu, jit


def test_registration_and_replay(jit_runtime):
    npu, jit = jit_runtime
    cores = npu.get_device_properties.return_value.cube_core_num
    device = Mock(type="npu", index=0)
    heads = 16
    stride = (heads * 128 + 1) * 128
    register = kda_prefill.register_kda_prefill_warmup
    registry = JitWarmupRegistry(None)
    with registry.activate():
        for _ in range(2):
            launch = register(device, heads, 128, stride, torch.bfloat16, torch.bfloat16)
    jit.compile.assert_not_called()
    registry.warmup()
    expected = [(heads, cores, tile, stride, "bfloat16") for tile in (64, 128)]
    assert [c.args for c in jit.compile.call_args_list] == expected
    npu.is_current_stream_capturing.return_value = True
    owner = kda_prefill._prefill_for_device(device)
    assert launch == owner.prefill
    key = owner.CompileKey(*expected[0])
    assert owner._warmed_recurrence(key) is jit._kernel_cache[expected[0]]
    assert owner._warmed_recurrence(key._replace(state_stride=stride + 128)) is None
    assert owner._warmed_recurrence(key._replace(state_dtype="float32")) is None
    assert jit.compile.call_count == len(expected)


@pytest.mark.parametrize(
    "heads,lengths,tiles,expected,dtype",
    [
        (8, (4096, 4096), (64, 128), 64, torch.bfloat16),
        (6, (4096,), (64, 128), 64, torch.float32),
        (16, (4097, 4095), (64, 128), 128, torch.float32),
        (16, (64, 8192), (64, 128), 64, torch.float32),
        (16, (4097, 4095), (), None, torch.float32),
    ],
)
def test_direct_state_selects_warmed_recurrence(jit_runtime, monkeypatch, heads, lengths, tiles, expected, dtype):
    cores = 32
    cache_type = "bfloat16" if dtype == torch.bfloat16 else "float32"
    _, jit = jit_runtime
    starts = (0, *accumulate(lengths))
    chunk = _build_non_spec_chunked_prefill_metadata(
        SimpleNamespace(build_chunk32_host_metadata=False),
        torch.tensor(starts, dtype=torch.int32),
        torch.device("cpu"),
        build_device_metadata=False,
    )

    owner = kda_prefill.ChunkKdaPrefill(torch.device("meta"))
    owner.cores = cores
    with torch.device("meta"):
        q, k, v, gate = torch.empty(1, starts[-1], 4, heads, 128, dtype=torch.bfloat16).unbind(2)
        beta = torch.empty(q.shape[:-1], dtype=q.dtype)
        cache = torch.empty(len(lengths), heads, 128, 128, dtype=dtype)
        slots = torch.arange(len(lengths), dtype=torch.int32)
        initial = torch.empty_like(slots, dtype=torch.bool)
        cu = torch.tensor(starts, dtype=torch.int32)
        out = torch.empty_like(v)
        bias = torch.empty(heads * 128)
        a_log = torch.empty(heads, 1)
    kernels = {tile: Mock() for tile in tiles}
    for tile, kernel in kernels.items():
        jit._kernel_cache[heads, cores, tile, cache.stride(0), cache_type] = kernel
    prepare = Mock(return_value=tuple(object() for _ in range(13)))
    monkeypatch.setattr(kda_prefill, "_prepare_kernel", lambda: prepare)
    inputs = (q, k, v, gate, beta, cache, slots, initial, a_log, bias, -5.0, out)
    result = owner.prefill(
        *inputs,
        cu_seqlens_host=chunk.cu_seqlens_host,
        chunk_indices_host=chunk.chunk_indices_chunk64_host,
        cu_tokens=cu,
    )
    jit.compile.assert_not_called()
    if expected is None:
        assert result is None
        prepare.assert_not_called()
        return
    assert result is out
    prepare.assert_called_once()
    args, kwargs = prepare.call_args
    assert all(actual is wanted for actual, wanted in zip(args[:5], inputs[:5], strict=True))
    assert args[5:] == (128**-0.5, 64)
    assert kwargs["cu_seqlens"] == (starts if len(lengths) > 1 else None)
    assert kwargs["chunk_indices"] is (chunk.chunk_indices_chunk64_host if len(lengths) > 1 else None)
    assert kwargs["dt_bias"] is bias and kwargs["A_log"].shape == (heads,)
    assert kwargs["lower_bound"] == -5.0 and kwargs["safe_gate"] and kwargs["use_gate_in_kernel"]
    assert kwargs["use_beta_sigmoid_in_kernel"] and kwargs["use_qk_l2norm_in_kernel"]
    assert [tile for tile, kernel in kernels.items() if kernel.called] == [expected]
    kernels[expected].assert_called_once()
    args = kernels[expected].call_args.args
    assert args[:6] == tuple(prepare.return_value[i] for i in (3, 4, 6, 7, 0, 1))
    assert args[6].shape == (len(lengths), heads * 128, 128)
    assert args[7:] == (cu, slots, initial, out)


def test_conv_dispatch_and_decline(jit_runtime, monkeypatch):
    _, jit = jit_runtime
    monkeypatch.setattr(causal_conv1d, "_causal_conv1d_jit", lambda: jit)
    device = torch.device("meta")
    register = causal_conv1d.register_kda_conv_warmup
    registry = JitWarmupRegistry(None)
    with registry.activate():
        width = 3 * 256
        assert register(device, width, 3) is None
        assert register(device, width - 1, 4) is None
        convolve = register(device, width, 4)
    channels = width * 3
    with torch.device(device):
        x = torch.empty(65, channels + 6 + 2 * 128, dtype=torch.bfloat16)[:, :channels]
        weight = x.new_empty(4, channels)
        state = x.new_empty(2, 8, channels)
        flags = torch.empty(1, dtype=torch.bool)
        offsets = torch.empty(2, dtype=torch.int32)
        slots = torch.empty(1, dtype=torch.int32)
    assert convolve(x, weight, state, flags, offsets, slots) is None
    registry.warmup()
    executor = jit._kernel_cache[width, 64]
    unaligned = torch.empty_strided(state.shape, (8 * channels + 1, channels, 1), device=device, dtype=x.dtype)
    assert convolve(x, weight, unaligned, flags, offsets, slots) is None
    assert convolve(x, weight.float(), state, flags, offsets, slots) is None
    assert convolve(x, weight, state, flags, offsets, slots).shape == (3, 65, width)
    executor.assert_called_once()
    jit.compile.assert_called_once_with(width, 64)


@pytest.mark.parametrize("stride", [0, 128, 8 * 128**2 - 128, 8 * 128**2 + 1])
def test_overlapping_or_unaligned_pages_decline_before_prepare(jit_runtime, monkeypatch, stride):
    prepare = Mock()
    monkeypatch.setattr(kda_prefill, "_prepare_kernel", prepare)
    device = Mock(type="npu", index=0)
    assert kda_prefill.register_kda_prefill_warmup(device, 8, 128, stride, torch.bfloat16) is None
    owner = kda_prefill.ChunkKdaPrefill(torch.device("meta"))
    owner.cores = 32
    with torch.device("meta"):
        q = torch.empty(1, 64, 8, 128, dtype=torch.bfloat16)
        cache = torch.empty_strided((2, 8, 128, 128), (stride, 128**2, 128, 1))
        out = owner.prefill(
            q,
            q,
            q,
            q,
            q[..., 0],
            cache,
            torch.ones(1, dtype=torch.int32),
            torch.ones(1, dtype=torch.bool),
            torch.zeros(8),
            torch.zeros(8 * 128),
            -5.0,
            cu_seqlens_host=(0, 64),
            chunk_indices_host=(0, 0),
            cu_tokens=torch.tensor([0, 64], dtype=torch.int32),
        )
    assert out is None
    prepare.assert_not_called()
