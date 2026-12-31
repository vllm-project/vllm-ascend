# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.tilelang.mla_preprocess.nope_decode_eligibility import (
    PACKED_KV_BYTES,
    supports_decode_norm,
    supports_decode_norm_layer,
)
from vllm_ascend.ops.tilelang.mla_preprocess.nope_decode_preprocess import get_nope_decode_norm


class _WorkerTensor(torch.Tensor):
    @property
    def device(self) -> torch.device:
        return torch.device("npu:0")


@pytest.fixture
def shared_wrapper():
    get_nope_decode_norm.cache_clear()
    yield get_nope_decode_norm
    get_nope_decode_norm.cache_clear()


def test_decode_norm_registry_and_capture(monkeypatch, shared_wrapper):
    launches = []

    def compile_executor(slot_dtype, rows_per_task):
        def write_cache(_qkv, _gamma_q, _gamma_kv, slots, _norm, cache_rows, *_outputs):
            launches.append((slot_dtype, rows_per_task))
            cache_rows[slots.long(), 0] = rows_per_task

        return write_cache

    compile_kernel = Mock(side_effect=compile_executor)

    def make_jit(*args):
        jit = Mock(_kernel_cache={}, compile=compile_kernel)
        jit.func.parse_args.side_effect = lambda *args: (args, {})
        jit.side_effect = lambda *args: jit._kernel_cache[args]
        return jit

    factory = Mock(side_effect=make_jit)
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.tilelang.mla_preprocess.fused_rmsnorm_kv_cache",
        SimpleNamespace(make_decode_norm=factory),
    )
    capturing = False
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            current_device=lambda: 0,
            is_current_stream_capturing=lambda: capturing,
            device=lambda _: nullcontext(),
        ),
    )
    kernel = shared_wrapper(0, 1e-5, 1e-6, True)
    qkv = torch.empty(192, 2048, dtype=torch.bfloat16).as_subclass(_WorkerTensor)
    slots = torch.tensor([127], dtype=torch.int32).as_subclass(_WorkerTensor)
    cache_bytes = torch.zeros(1, 128, 1, PACKED_KV_BYTES, dtype=torch.uint8)
    cache = cache_bytes.view(torch.float8_e4m3fn).as_subclass(_WorkerTensor)

    capturing = True
    assert kernel.prepare(qkv[:1], slots, cache, PACKED_KV_BYTES) is None
    compile_kernel.assert_not_called()
    assert not cache_bytes.any()

    capturing = False
    registry = make_registry()
    with registry.activate():
        kernel.register_warmup()
    registry.warmup()
    assert shared_wrapper(0, 1e-5, 1e-6, True) is kernel

    capturing = True
    q_gamma = torch.ones(1536, dtype=torch.bfloat16)
    kv_gamma = torch.ones(512, dtype=torch.bfloat16)
    for rows, dtype, group in [(191, torch.int32, 1), (192, torch.int64, 3)]:
        launch = kernel.prepare(qkv[:rows], slots.to(dtype), cache, PACKED_KV_BYTES)
        assert launch is not None
        assert not cache_bytes.any()
        launch(q_gamma, kv_gamma)
        assert cache_bytes.view(torch.int32)[0, 127, 0, 0] == group
        assert cache_bytes.count_nonzero() == 1
        cache_bytes.zero_()

    assert launches == [("int32", 1), ("int64", 3)]
    assert compile_kernel.call_count == 4
    assert not cache_bytes.any()

    capturing = False
    compile_kernel.reset_mock()
    plain = shared_wrapper(0, 1e-5, 1e-6, False)
    assert plain.prepare(qkv[:1], slots, cache, PACKED_KV_BYTES) is None
    compile_kernel.assert_not_called()
    registry = make_registry()
    with registry.activate():
        plain.register_warmup()
    registry.warmup()
    launch = plain.prepare(qkv[:1], slots, cache, PACKED_KV_BYTES)
    norm, quantized = launch(q_gamma, kv_gamma)
    assert quantized is None and norm.shape == (1, 1536)
    factory.assert_called_with(1e-5, 1e-6, False)
    assert compile_kernel.call_count == 2


def test_decode_norm_declines_incompatible_views():
    q, kv = torch.ones(2048, dtype=torch.bfloat16).split([1536, 512])
    assert supports_decode_norm_layer(1536, 512, 0, q, kv)
    assert not supports_decode_norm_layer(1536, 512, 0, q, kv.float())
    assert not supports_decode_norm_layer(1536, 512, 0, q, kv.to("meta"))
    assert not supports_decode_norm_layer(1536, 512, 0, q, kv[:-1])
    storage = torch.empty(2 * 2048 + 1, dtype=torch.bfloat16)
    qkv = storage[:-1].view(2, 2048)
    slots = torch.arange(2, dtype=torch.int32)
    cache = torch.empty(1, 128, 1, PACKED_KV_BYTES, dtype=torch.float8_e4m3fn)
    assert supports_decode_norm(qkv, slots, cache, PACKED_KV_BYTES)
    assert not supports_decode_norm(storage[1:].view_as(qkv), slots, cache, PACKED_KV_BYTES)
    assert not supports_decode_norm(qkv, slots.to("meta"), cache, PACKED_KV_BYTES)
    assert not supports_decode_norm(qkv, slots, cache, 512)
    assert not supports_decode_norm(qkv, slots, cache[:, ::2], PACKED_KV_BYTES)
