# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Metadata-only eligibility and worker warmup contracts for A5 Verify."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_ascend.ops.tilelang import kda_recoverssm as parallel


@pytest.fixture
def owner(monkeypatch):
    monkeypatch.setattr(parallel, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(parallel, "get_aicore_num", lambda: 4)
    return parallel.KDAParallelVerify(3, 3, 4, torch.device("cpu"))


def inputs(owner):
    batch, tokens, heads, dim = 2, 7, owner.heads, 128
    packed = torch.empty(1, tokens, 3 * heads, dim, dtype=torch.bfloat16)
    q, k, v = packed.split(heads, dim=2)
    shape = (owner.capacity, heads, owner.window, dim)
    index_storage = torch.empty(batch, owner.window, dtype=torch.int32)
    return dict(
        q=q,
        k=k,
        v=v,
        raw_g=torch.empty_like(q),
        beta=torch.empty(1, tokens, heads, dtype=q.dtype),
        a_log=torch.empty(heads),
        bias=torch.empty(heads * dim),
        correction=torch.empty(shape),
        kg=torch.empty(*shape[:-1], 2 * dim, dtype=q.dtype),
        starts=torch.tensor([0, 4, 7], dtype=torch.int32),
        indices=index_storage[:, 0],
        out=torch.empty_like(q),
        decay=torch.empty(shape, dtype=q.dtype),
        normalized_key=torch.empty(shape, dtype=q.dtype),
    )


def test_accepts_packed_views_and_strided_indices(owner):
    values = inputs(owner)
    assert not values["q"].is_contiguous()
    assert values["indices"].stride(0) == owner.window
    assert owner._eligible(**values)
    for name in ("q", "k", "v"):
        values[name] = values[name].contiguous()
    assert owner._eligible(**values)


@pytest.mark.parametrize("name", ["beta", "normalized_key", "decay", "out"])
def test_incompatible_dtype_declines_without_copy(owner, name):
    values = inputs(owner)
    values[name] = values[name].float()
    assert not owner._eligible(**values)


def test_unrelated_packed_storage_and_noncontiguous_output_decline(owner):
    values = inputs(owner)
    values["k"] = values["k"].clone()
    assert not owner._eligible(**values)
    values = inputs(owner)
    shape = values["out"].shape
    values["out"] = torch.empty(shape[0], 2 * shape[1], *shape[2:], dtype=torch.bfloat16)[:, ::2]
    assert not owner._eligible(**values)


def test_layout_preserves_padded_pages_and_rejects_transposed_state(owner):
    row = owner.heads * 128 * 128 + 128
    storage = torch.empty(5, row)
    state = storage.as_strided((5, owner.heads, 128, 128), (row, 128 * 128, 128, 1))
    layout = owner.layout(state)
    assert layout is not None and layout.state_row_stride == row // 128
    assert owner.layout(state.transpose(-1, -2)) is None
    assert owner.layout(state.bfloat16()) is None


def test_scalar_row_arithmetic_cannot_overflow(owner):
    owner.device = torch.device("meta")
    state = torch.empty_strided(
        (2, owner.heads, 128, 128), ((parallel.MAX_INDEX + 1) * 128, 128 * 128, 128, 1), device="meta"
    )
    assert owner.layout(state) is None


def test_worker_owns_one_kernel_per_layout_and_disjoint_layer_scratch(owner, monkeypatch):
    second = parallel.KDAParallelVerify(owner.capacity, owner.heads, owner.window, torch.device("cpu"))
    state = torch.empty(5, owner.heads, 128, 128)
    registry = JitWarmupRegistry(None)
    layers = [
        SimpleNamespace(
            recoverssm_records=SimpleNamespace(parallel_verify=item), kv_cache=(None, state), gate_lower_bound=-5.0
        )
        for item in (owner, second)
    ]
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(jit_warmup_registry=registry),
        vllm_config=SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=dict(enumerate(layers)))),
    )
    parallel.register_kda_verify_warmup(worker)
    assert owner.kernel is second.kernel and len(registry) == 1
    assert owner.probes.data_ptr() != second.probes.data_ptr()
    assert owner.projected.data_ptr() != second.projected.data_ptr()
    compiled = []

    def compile_key(kernel, key):
        compiled.append(key)
        kernel._compiled_cache[key] = object()

    monkeypatch.setattr(parallel.VerifyKernel, "compile", compile_key)
    registry.warmup()
    assert len(compiled) == 2 * owner.capacity
    assert {key.batch for key in compiled} == {1, 2, 3}
    assert {key.index_stride for key in compiled} == {1, owner.window}
    assert all(key.packed and key.bounded and not key.store_raw_gate for key in compiled)


def test_capture_miss_keeps_existing_verify_fallback(owner, monkeypatch):
    owner.bind(torch.empty(5, owner.heads, 128, 128), {})
    key = parallel.VerifyCompileKey(2, True, 1, owner.heads * 128, True, False)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    assert owner.kernel.executor(key) is None
    sentinel = object()
    owner.kernel._compiled_cache[key] = sentinel
    assert owner.kernel.executor(key) is sentinel


def test_cpu_records_do_not_initialize_the_npu_backend(monkeypatch):
    from vllm_ascend.ops import kda_recoverssm_records as records

    def unexpected_probe():
        raise AssertionError("CPU allocation must not initialize NPU properties")

    monkeypatch.setattr(records, "is_950", unexpected_probe)
    result = records.AscendKDARecords.allocate(
        2, 3, 4, 128, torch.bfloat16, torch.device("cpu"), enable_parallel_verify=True
    )
    assert result.parallel_verify is None
    assert result.correction.device.type == result.key_gate.device.type == "cpu"
