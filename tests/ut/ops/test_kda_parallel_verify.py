# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Metadata-only eligibility and worker warmup contracts for A5 Verify."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.v1.worker import workspace

from vllm_ascend.ops.ascendc import kda_recoverssm as parallel


@pytest.fixture(autouse=True)
def worker_workspace(monkeypatch):
    # Metadata-only tests must not query or initialize an accelerator.
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    workspace.reset_workspace_manager()
    workspace.init_workspace_manager(torch.device("cpu"))
    yield workspace.current_workspace_manager()
    workspace.reset_workspace_manager()


@pytest.fixture
def owner(monkeypatch):
    monkeypatch.setattr(parallel, "get_cube_core_count", lambda _device: 4)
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


def test_worker_owns_one_kernel_per_layout_and_shared_layer_scratch(owner, monkeypatch):
    second = parallel.KDAParallelVerify(owner.capacity, owner.heads, owner.window, torch.device("cpu"))
    state = torch.empty(5, owner.heads, 128, 128)
    registry = JitWarmupRegistry(None)
    layers = [
        SimpleNamespace(parallel_verify=item, kv_cache=(None, state), gate_lower_bound=-5.0) for item in (owner, second)
    ]
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(jit_warmup_registry=registry),
        vllm_config=SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=dict(enumerate(layers)))),
    )
    parallel.register_kda_verify_warmup(worker)
    assert owner.kernel is second.kernel and len(registry) == 1
    for first, other in zip(owner._workspace(), second._workspace()):
        assert first.data_ptr() == other.data_ptr()
    compiled = []

    def compile_key(kernel, key):
        compiled.append(key)
        kernel._compiled_cache[key] = object()

    monkeypatch.setattr(parallel.VerifyKernel, "compile", compile_key)
    registry.warmup()
    assert len(compiled) == 1
    assert all(key.bounded and not key.store_raw_gate for key in compiled)


def test_workspace_reserves_full_core_bound_for_different_layers(owner):
    smaller = parallel.KDAParallelVerify(1, 1, 8, torch.device("cpu"))
    larger = parallel.KDAParallelVerify(8, 96, 4, torch.device("cpu"))
    first = owner._workspace()
    assert first[0].data_ptr() != first[1].data_ptr()
    assert first[0].shape == (8, 2, 16, 128)
    for other in (smaller, larger):
        assert all(a.data_ptr() == b.data_ptr() for a, b in zip(first, other._workspace()))


def test_native_warmup_survives_without_dsl_backends(owner, monkeypatch):
    registry = JitWarmupRegistry(None)
    layer = SimpleNamespace(parallel_verify=owner, kv_cache=(None, torch.empty(5, 3, 128, 128)), gate_lower_bound=None)
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(jit_warmup_registry=registry),
        vllm_config=SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={"kda": layer})),
    )
    parallel.register_kda_verify_warmup(worker)
    warmup = import_module("vllm_ascend.model_executor.warmup.kernel_warmup")
    monkeypatch.setattr(warmup, "HAS_TRITON", False)
    monkeypatch.setattr(warmup, "HAS_TILELANG", False)
    assert warmup._prune_unlaunchable_registrations(registry) == 0
    assert len(registry) == 1
    compiled = []
    monkeypatch.setattr(parallel.VerifyKernel, "compile", lambda _kernel, key: compiled.append(key))
    registry.warmup()
    assert len(compiled) == 1
    assert all(not key.bounded for key in compiled)


def test_workspace_survives_other_scratch_growth_and_lock(owner, worker_workspace, monkeypatch):
    before = owner._workspace()
    worker_workspace.get_simultaneous(((1024 * 1024,), torch.uint8))
    after = owner._workspace()
    assert all(a.data_ptr() == b.data_ptr() for a, b in zip(before, after))
    worker_workspace.lock()

    def unexpected_allocation(*args, **kwargs):
        raise AssertionError("Locked Verify workspace must not allocate tensor storage")

    monkeypatch.setattr(torch, "empty", unexpected_allocation)
    assert all(a.data_ptr() == b.data_ptr() for a, b in zip(after, owner._workspace()))


def test_workspace_isolates_execution_slots(owner, monkeypatch):
    workspace.reset_workspace_manager()
    workspace.init_workspace_manager(torch.device("cpu"), num_ubatches=2, num_lanes=2)
    pointers = set()
    for ubatch in (0, 1):
        monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda value=ubatch: value)
        for lane in (0, 1):
            with workspace.use_workspace_lane(lane):
                probes, projected = owner._workspace()
                assert probes.data_ptr() not in pointers
                pointers.add(probes.data_ptr())
                assert projected.data_ptr() != probes.data_ptr()
    assert len(pointers) == 4


def test_capture_miss_keeps_existing_verify_fallback(owner, monkeypatch):
    owner.bind(torch.empty(5, owner.heads, 128, 128), {})
    key = parallel.VerifyCompileKey(True, False)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    assert owner.kernel.executor(key) is None
    sentinel = object()
    owner.kernel._compiled_cache[key] = sentinel
    assert owner.kernel.executor(key) is sentinel


def test_batch_and_index_stride_reuse_one_native_dispatch(owner, monkeypatch):
    created, launched = [], []

    def executable(*mode):
        created.append(mode)
        return lambda *args: launched.append(args)

    monkeypatch.setattr(parallel, "NativeVerifyExecutable", executable)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    state = torch.empty(5, owner.heads, 128, 128)
    values = inputs(owner)
    assert launch_ascendc(owner, values, state) is values["out"]
    for name in ("q", "k", "v", "raw_g", "beta", "out"):
        values[name] = values[name][:, :4]
    values["out"] = torch.empty_like(values["v"])
    values["indices"] = torch.zeros(1, dtype=torch.int32)
    values["starts"] = torch.tensor([0, 4], dtype=torch.int32)
    assert launch_ascendc(owner, values, state) is values["out"]
    assert len(created) == 1 and len(launched) == 2
    assert len(owner.kernel._compiled_cache) == 1


def test_generic_native_head_bound_declines(owner):
    owner.heads = parallel.VERIFY_MAX_HEADS + 1
    assert owner.layout(torch.empty(1, owner.heads, 128, 128)) is None


@pytest.mark.parametrize(
    "name",
    ["q", "k", "v", "raw_g", "beta", "a_log", "bias", "correction", "kg", "starts", "indices", "out"],
)
def test_ascendc_entry_declines_incompatible_shapes_without_launch(owner, monkeypatch, name):
    values = inputs(owner)
    # Flattening a multidimensional tensor, or truncating metadata/parameters,
    # must select caller fallback rather than launch an unchecked kernel.
    tensor = values[name]
    values[name] = tensor.reshape(-1) if tensor.ndim > 1 else tensor[:1]
    state = torch.zeros(5, owner.heads, 128, 128)
    owner.bind(state, {})

    def unexpected_executor(_key):
        raise AssertionError("Unsupported inputs must not request an executor")

    monkeypatch.setattr(owner.kernel, "executor", unexpected_executor)
    assert launch_ascendc(owner, values, state) is None
    assert torch.count_nonzero(state) == 0


def launch_ascendc(owner, values, state, window=None):
    return parallel.kda_recoverssm_verify(
        values["q"],
        values["k"],
        values["v"],
        values["raw_g"],
        values["beta"],
        values["a_log"],
        values["bias"],
        -5.0,
        state,
        values["correction"],
        values["kg"],
        values["starts"],
        values["indices"],
        owner.window if window is None else window,
        out=values["out"],
        decay_cache=values["decay"],
        normalized_key_cache=values["normalized_key"],
        parallel_verify=owner,
    )


@pytest.mark.parametrize("mismatch", [False, True])
def test_ascendc_entry_declines_window_or_capture_miss_without_writes(owner, monkeypatch, mismatch):
    values = inputs(owner)
    for name in ("out", "correction", "kg", "decay", "normalized_key"):
        values[name].fill_(-31)
    state = torch.zeros(5, owner.heads, 128, 128)
    owner.bind(state, {})
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    assert launch_ascendc(owner, values, state, 8 if mismatch else 4) is None
    for name in ("out", "correction", "kg", "decay", "normalized_key"):
        assert torch.all(values[name] == -31)
    assert torch.count_nonzero(state) == 0
    assert not owner.kernel._compiled_cache


def test_shared_records_do_not_initialize_or_own_the_verify_backend(monkeypatch):
    from vllm_ascend.ops import kda_recoverssm_records as records

    def unexpected_probe():
        raise AssertionError("CPU allocation must not initialize NPU properties")

    monkeypatch.setattr(parallel, "get_cube_core_count", unexpected_probe)
    result = records.AscendKDARecords.allocate(2, 3, 4, 128, torch.bfloat16, torch.device("cpu"))
    assert not hasattr(result, "parallel_verify")
    assert result.correction.device.type == result.key_gate.device.type == "cpu"
