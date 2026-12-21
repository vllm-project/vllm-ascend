# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the decode HostTask dispatch guards and observations.

These tests mock the capture state, the device tensors and the HostTask bridge
so the decode scope, prefetch guard, geometry checks, fallback reasons and
public dispatch are pinned without an NPU.

All tests here exercise the decode HostTask path only.
"""

import contextlib
import math
import sys
import types

import pytest
import torch

from vllm_ascend.hisparse import cache_ops

HiSparseNPUOps = cache_ops.HiSparseNPUOps

ROW_BYTES = 64
BLOCK = 8
HOT_ROWS = 16
DENSE_STRIDE = BLOCK * ROW_BYTES


class _DecodeDevice:
    def __init__(self, name="npu:0"):
        self.type = name.split(":")[0]
        self.index = int(name.split(":")[1]) if ":" in name else 0
        self._name = name

    def __eq__(self, other):
        return isinstance(other, _DecodeDevice) and str(other) == self._name

    def __hash__(self):
        return hash(self._name)

    def __str__(self):
        return self._name


class _DecodeStorage:
    def __init__(self, nbytes):
        self._nbytes = nbytes

    def nbytes(self):
        return self._nbytes


class _DecodeTensor:
    """Minimal tensor metadata for the HostTask dispatch unit tests."""

    def __init__(self, device, dtype, shape, *, data_ptr=0, storage_bytes=None, storage_offset=0, elem_size=1):
        self.device = device
        self.dtype = dtype
        self.shape = tuple(shape)
        self.ndim = len(shape)
        self._data_ptr = data_ptr
        self._storage_bytes = storage_bytes if storage_bytes is not None else 1 << 20
        self._storage_offset = storage_offset
        self._elem_size = elem_size

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def numel(self):
        return math.prod(self.shape)

    def is_contiguous(self):
        return True

    def element_size(self):
        return self._elem_size

    def data_ptr(self):
        return self._data_ptr

    def storage_offset(self):
        return self._storage_offset

    def untyped_storage(self):
        return _DecodeStorage(self._storage_bytes)

    def view(self, dtype):
        return self


class _DecodeHost:
    def __init__(self, rows, width=ROW_BYTES, ptr=0x1000):
        self._rows = rows
        self._width = width
        self._ptr = ptr

    def size(self, dim):
        return self._rows if dim == 0 else self._width

    def data_ptr(self):
        return self._ptr

    def is_contiguous(self):
        return True

    @property
    def device(self):
        return types.SimpleNamespace(type="cpu")


class _DecodeStream:
    def __init__(self, raw=0xBEEF):
        self.npu_stream = raw


def _decode_ops(*, cpu_readable=True, attention_block_stride=None, decode_prefetch_guard=None):
    device = _DecodeDevice()
    mapping = types.SimpleNamespace(device=device, cpu_readable=cpu_readable, address_of=lambda tensor: 123)
    return HiSparseNPUOps(
        host_mapping=mapping,
        attention_block_stride=attention_block_stride,
        decode_host_task=True,
        decode_prefetch_guard=decode_prefetch_guard,
    )


def _decode_tensors(*, rows=2, topk=4, hot_stride=DENSE_STRIDE, block=BLOCK, row_bytes=ROW_BYTES, hot_rows=HOT_ROWS):
    device = _DecodeDevice()
    source = _DecodeTensor(device, torch.int32, (rows, topk), data_ptr=0x2000)
    destination = _DecodeTensor(device, torch.int32, (rows, topk), data_ptr=0x3000)
    counts = _DecodeTensor(device, torch.int32, (rows,), data_ptr=0x4000)
    required = ((hot_rows - 1) // block) * hot_stride + ((hot_rows - 1) % block + 1) * row_bytes
    hot = _DecodeTensor(
        device,
        torch.uint8,
        (hot_rows // block, block, row_bytes),
        data_ptr=0x5000,
        storage_bytes=required + 0x1000,
    )
    host = _DecodeHost(8)
    return host, hot, source, destination, counts


def _decode_kernel_spy(monkeypatch):
    launched = []

    class _Kernel:
        def __getitem__(self, item):
            return self

        def __call__(self, *args, **kwargs):
            launched.append((args, kwargs))

    monkeypatch.setattr(cache_ops, "gather_rows_kernel", _Kernel())
    return launched


def _decode_env(
    monkeypatch,
    *,
    gate=(True, ""),
    enqueue_status=1,
    attention_block_stride=None,
    decode_prefetch_guard=None,
    ops=None,
):
    if ops is None:
        ops = _decode_ops(attention_block_stride=attention_block_stride, decode_prefetch_guard=decode_prefetch_guard)
    monkeypatch.setattr(cache_ops, "_cache_layout", lambda h, hc: (ROW_BYTES, BLOCK, HOT_ROWS, DENSE_STRIDE))
    monkeypatch.setattr(cache_ops, "_decode_capture_gate", lambda: gate)
    monkeypatch.setattr(
        cache_ops.torch,
        "npu",
        types.SimpleNamespace(
            current_stream=lambda device: _DecodeStream(),
            current_device=lambda: 0,
            # WD patch (handshake/watchdog) runs the enqueue under the target
            # device; the CPU-only stub has no device context manager.
            device=lambda device: contextlib.nullcontext(),
        ),
        raising=False,
    )
    calls = []
    monkeypatch.setattr(cache_ops.decode_host_task, "available", lambda: True)

    def fake_enqueue(**kwargs):
        calls.append(kwargs)
        return enqueue_status

    monkeypatch.setattr(cache_ops.decode_host_task, "enqueue", fake_enqueue)
    return ops, calls


def test_decode_gate_rejects_eager_and_piecewise_and_accepts_full_capture(monkeypatch):
    """The gate is ``capturing and not PIECEWISE``: FULL capture runs as NONE."""
    import vllm.forward_context as vllm_fc
    from vllm.config.compilation import CUDAGraphMode

    monkeypatch.setattr(cache_ops, "_is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(vllm_fc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(vllm_fc, "in_piecewise_cudagraph", lambda: False, raising=False)
    monkeypatch.setattr(
        vllm_fc, "get_forward_context", lambda: types.SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE)
    )
    assert cache_ops._decode_capture_gate() == (False, "not_capturing")

    monkeypatch.setattr(
        vllm_fc,
        "get_forward_context",
        lambda: types.SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE),
    )
    assert cache_ops._decode_capture_gate() == (False, "piecewise")

    # FULL capture of the V2 worker enters the model with mode NONE and
    # capturing=True in the additional kwargs; the gate must accept it.
    for mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
        ctx = types.SimpleNamespace(
            cudagraph_runtime_mode=mode,
            additional_kwargs={"capturing": True},
        )
        monkeypatch.setattr(vllm_fc, "get_forward_context", lambda ctx=ctx: ctx)
        assert cache_ops._decode_capture_gate() == (True, "")

    # The real ModelWithContext signal: _EXTRA_CTX.capturing reads
    # forward_context.additional_kwargs["capturing"].
    ctx = types.SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE, additional_kwargs={"capturing": True})
    monkeypatch.setattr(vllm_fc, "get_forward_context", lambda: ctx)
    assert cache_ops._decode_capture_gate() == (True, "")

    # PIECEWISE helper also rejects even if a capturing flag leaked.
    monkeypatch.setattr(vllm_fc, "in_piecewise_cudagraph", lambda: True, raising=False)
    assert cache_ops._decode_capture_gate() == (False, "piecewise")

    monkeypatch.setattr(vllm_fc, "in_piecewise_cudagraph", lambda: False, raising=False)
    monkeypatch.setattr(vllm_fc, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(cache_ops.torch, "compiler", types.SimpleNamespace(is_compiling=lambda: True), raising=False)
    assert cache_ops._decode_capture_gate() == (False, "compiling")


def test_decode_gate_falls_back_to_stream_signal_without_extra_context(monkeypatch):
    import vllm.forward_context as vllm_fc
    from vllm.config.compilation import CUDAGraphMode

    monkeypatch.setattr(vllm_fc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(vllm_fc, "in_piecewise_cudagraph", lambda: False, raising=False)
    monkeypatch.setattr(
        vllm_fc, "get_forward_context", lambda: types.SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE)
    )
    monkeypatch.setattr(cache_ops, "_is_current_stream_capturing", lambda: True)
    assert cache_ops._decode_capture_gate() == (True, "")
    monkeypatch.setattr(cache_ops, "_is_current_stream_capturing", lambda: False)
    assert cache_ops._decode_capture_gate() == (False, "not_capturing")


def test_decode_host_task_armed_records_on_current_stream(monkeypatch):
    ops, calls = _decode_env(monkeypatch)
    launched = _decode_kernel_spy(monkeypatch)
    host, hot, source, destination, counts = _decode_tensors()
    ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert launched == [], "the kernel must not launch when the HOST task was armed"
    assert ops.decode_host_task_staged == 1
    assert ops.decode_host_task_fallbacks == {}
    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["stream"] == 0xBEEF
    assert kwargs["device_index"] == 0
    assert kwargs["host_ptr"] == 0x1000
    assert kwargs["hot_ptr"] == 0x5000
    assert kwargs["source_ptr"] == 0x2000
    assert kwargs["destination_ptr"] == 0x3000
    assert kwargs["counts_ptr"] == 0x4000
    assert (kwargs["rows"], kwargs["topk"]) == (2, 4)
    assert (kwargs["row_bytes"], kwargs["hot_block"]) == (ROW_BYTES, BLOCK)
    assert (kwargs["hot_stride_bytes"], kwargs["hot_rows"], kwargs["host_rows"]) == (
        DENSE_STRIDE,
        HOT_ROWS,
        8,
    )
    assert kwargs["attention_block_stride"] == 0


def test_decode_host_task_accepts_padded_hma_stride_with_matching_attention(monkeypatch):
    hot_stride = 4 * BLOCK * ROW_BYTES
    ops, calls = _decode_env(monkeypatch, attention_block_stride=4 * BLOCK)
    monkeypatch.setattr(
        cache_ops,
        "_cache_layout",
        lambda h, hc: (ROW_BYTES, BLOCK, HOT_ROWS, hot_stride),
    )
    launched = _decode_kernel_spy(monkeypatch)
    host, hot, source, destination, counts = _decode_tensors(hot_stride=hot_stride)
    ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert launched == []
    assert len(calls) == 1
    assert calls[0]["hot_stride_bytes"] == hot_stride
    assert calls[0]["attention_block_stride"] == 4 * BLOCK


def test_decode_host_task_rejects_attention_stride_mismatch(monkeypatch):
    hot_stride = 4 * BLOCK * ROW_BYTES
    ops, calls = _decode_env(monkeypatch, attention_block_stride=BLOCK)
    monkeypatch.setattr(cache_ops, "_cache_layout", lambda h, hc: (ROW_BYTES, BLOCK, HOT_ROWS, hot_stride))
    launched = _decode_kernel_spy(monkeypatch)
    host, hot, source, destination, counts = _decode_tensors(hot_stride=hot_stride)
    ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert calls == []
    assert len(launched) == 1
    assert ops.decode_host_task_fallbacks == {"attention_stride_mismatch": 1}


def test_decode_host_task_gate_fallback_reasons(monkeypatch):
    ops, calls = _decode_env(monkeypatch, gate=(False, "not_capturing"))
    launched = _decode_kernel_spy(monkeypatch)
    host, hot, source, destination, counts = _decode_tensors()
    ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert calls == [] and len(launched) == 1
    assert ops.decode_host_task_fallbacks == {"not_capturing": 1}
    assert ops.decode_host_task_staged == 0

    ops, calls = _decode_env(monkeypatch, gate=(False, "piecewise"))
    launched = _decode_kernel_spy(monkeypatch)
    ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert calls == [] and len(launched) == 1
    assert ops.decode_host_task_fallbacks == {"piecewise": 1}


def test_decode_host_task_non_raising_statuses_fall_back(monkeypatch):
    host, hot, source, destination, counts = _decode_tensors()
    for status, reason in (
        (0, "not_capturing"),
        (-1, "geometry_rejected"),
        (-2, "budget_rejected"),
        (-4, "register_failed"),
    ):
        ops, calls = _decode_env(monkeypatch, enqueue_status=status)
        launched = _decode_kernel_spy(monkeypatch)
        ops.hisparse_gather_compact(host, hot, source, destination, counts)
        assert len(calls) == 1
        assert len(launched) == 1, f"status {status} must keep the kernel"
        assert ops.decode_host_task_fallbacks == {reason: 1}, f"status {status}"
        assert ops.decode_host_task_staged == 0
        assert ops.decode_host_task is True


def test_decode_host_task_launch_and_query_failures_abort_capture(monkeypatch):
    host, hot, source, destination, counts = _decode_tensors()
    for status in (-3, -5):
        ops, calls = _decode_env(monkeypatch, enqueue_status=status)
        launched = _decode_kernel_spy(monkeypatch)
        with pytest.raises(RuntimeError, match="aborting capture"):
            ops.hisparse_gather_compact(host, hot, source, destination, counts)
        assert len(calls) == 1
        assert launched == [], "a capture abort must not mix in the kernel"


def test_decode_host_task_library_missing_and_follower_fallback(monkeypatch):
    host, hot, source, destination, counts = _decode_tensors()
    ops, calls = _decode_env(monkeypatch)
    monkeypatch.setattr(cache_ops.decode_host_task, "available", lambda: False)
    launched = _decode_kernel_spy(monkeypatch)
    ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert calls == [] and len(launched) == 1
    assert ops.decode_host_task is False
    assert ops.decode_host_task_fallbacks == {"library_unavailable": 1}

    ops, calls = _decode_env(monkeypatch)
    ops.host_cpu_readable = False
    launched = _decode_kernel_spy(monkeypatch)
    ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert calls == [] and len(launched) == 1
    assert ops.decode_host_task_fallbacks == {"host_not_cpu_readable": 1}


def test_decode_host_task_uses_slice_pointers_and_attention_block(monkeypatch):
    """Capture-time slice data_ptr() (offset included) reaches the C ABI."""
    ops, calls = _decode_env(monkeypatch, attention_block_stride=BLOCK)
    launched = _decode_kernel_spy(monkeypatch)
    host, hot, _, _, _ = _decode_tensors()
    device = _DecodeDevice()
    source = _DecodeTensor(device, torch.int32, (2, 4), data_ptr=0x7000)
    destination = _DecodeTensor(device, torch.int32, (2, 4), data_ptr=0x8000)
    counts = _DecodeTensor(device, torch.int32, (2,), data_ptr=0x9000)
    ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert launched == [] and len(calls) == 1
    assert calls[0]["source_ptr"] == 0x7000
    assert calls[0]["destination_ptr"] == 0x8000
    assert calls[0]["counts_ptr"] == 0x9000
    assert calls[0]["attention_block_stride"] == BLOCK


def test_decode_host_task_short_hot_storage_falls_back(monkeypatch):
    ops, calls = _decode_env(monkeypatch)
    launched = _decode_kernel_spy(monkeypatch)
    host, hot, source, destination, counts = _decode_tensors()
    # Shrink the backing storage below RequiredHotBytes.
    hot._storage_bytes = 64
    ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert calls == [] and len(launched) == 1
    assert ops.decode_host_task_fallbacks == {"geometry_rejected": 1}


# -- decode_scope (hybrid leader Triton / follower HostTask) -----------------


def _scope_cfg(*, decode, decode_scope):
    return types.SimpleNamespace(decode=decode, decode_scope=decode_scope)


def test_decode_host_task_scope_allows_leader_follower_matrix():
    from vllm_ascend.hisparse.backend import _decode_host_task_scope_allows

    leader = types.SimpleNamespace(is_group_leader=True)
    follower = types.SimpleNamespace(is_group_leader=False)
    # decode=false is off for every scope and role.
    for scope in ("all", "followers"):
        assert not _decode_host_task_scope_allows(leader, _scope_cfg(decode=False, decode_scope=scope))
        assert not _decode_host_task_scope_allows(follower, _scope_cfg(decode=False, decode_scope=scope))
    # decode=true + all keeps the existing every-layer behavior.
    assert _decode_host_task_scope_allows(leader, _scope_cfg(decode=True, decode_scope="all"))
    assert _decode_host_task_scope_allows(follower, _scope_cfg(decode=True, decode_scope="all"))
    # decode=true + followers leaves leaders on the Triton kernel.
    assert not _decode_host_task_scope_allows(leader, _scope_cfg(decode=True, decode_scope="followers"))
    assert _decode_host_task_scope_allows(follower, _scope_cfg(decode=True, decode_scope="followers"))


def _scope_group(*, follower_count):
    """Build a leader and its index group with ``follower_count`` followers."""
    group = types.SimpleNamespace(leader=None, followers=[])
    leader = types.SimpleNamespace(is_group_leader=True, index_group=group)
    group.leader = leader
    followers = [
        types.SimpleNamespace(is_group_leader=False, index_group=group)
        for _ in range(follower_count)
    ]
    group.followers.extend(followers)
    return leader, followers


def test_decode_host_task_scope_multi_follower_requires_two_followers():
    from vllm_ascend.hisparse.backend import _decode_host_task_scope_allows

    cfg = _scope_cfg(decode=True, decode_scope="multi_follower")

    leader, lone = _scope_group(follower_count=1)
    assert not _decode_host_task_scope_allows(leader, cfg)
    assert not _decode_host_task_scope_allows(lone[0], cfg)
    assert _decode_host_task_scope_allows(leader, _scope_cfg(decode=True, decode_scope="all"))
    assert _decode_host_task_scope_allows(lone[0], _scope_cfg(decode=True, decode_scope="all"))

    leader, pair = _scope_group(follower_count=2)
    assert not _decode_host_task_scope_allows(leader, cfg)
    assert all(_decode_host_task_scope_allows(follower, cfg) for follower in pair)

    _, full_group = _scope_group(follower_count=3)
    assert all(_decode_host_task_scope_allows(follower, cfg) for follower in full_group)

    # Conservative lookup: an object without index-group geometry stays on Triton.
    unknown = types.SimpleNamespace(is_group_leader=False)
    assert not _decode_host_task_scope_allows(unknown, cfg)
    assert _decode_host_task_scope_allows(unknown, _scope_cfg(decode=True, decode_scope="followers"))
    assert not _decode_host_task_scope_allows(unknown, _scope_cfg(decode=False, decode_scope="multi_follower"))


def test_decode_host_task_enabled_multi_follower_skips_lone_group(monkeypatch):
    from vllm_ascend.hisparse import backend as backend_mod

    mapping = types.SimpleNamespace(cpu_readable=True)
    prepared = []

    def fake_prepare(runtime, host_mapping):
        prepared.append(runtime)
        return True

    monkeypatch.setattr(
        backend_mod.AscendHiSparseBackend,
        "_prepare_decode_host_task",
        staticmethod(fake_prepare),
    )
    cfg = types.SimpleNamespace(
        hisparse_cpu_gather=_scope_cfg(decode=True, decode_scope="multi_follower")
    )
    monkeypatch.setattr(backend_mod, "get_ascend_config", lambda: cfg)
    enabled = backend_mod.AscendHiSparseBackend._decode_host_task_enabled

    leader, lone = _scope_group(follower_count=1)
    assert enabled(lone[0], mapping) is False
    assert prepared == []

    _, pair = _scope_group(follower_count=2)
    assert enabled(pair[0], mapping) is True
    assert prepared == [pair[0]]


def test_decode_host_task_enabled_gates_leaders_before_prepare(monkeypatch):
    from vllm_ascend.hisparse import backend as backend_mod

    leader = types.SimpleNamespace(is_group_leader=True)
    follower = types.SimpleNamespace(is_group_leader=False)
    mapping = types.SimpleNamespace(cpu_readable=True)
    prepared = []

    def fake_prepare(runtime, host_mapping):
        prepared.append(runtime)
        return True

    monkeypatch.setattr(
        backend_mod.AscendHiSparseBackend,
        "_prepare_decode_host_task",
        staticmethod(fake_prepare),
    )

    def set_cfg(*, decode, scope):
        cfg = types.SimpleNamespace(hisparse_cpu_gather=_scope_cfg(decode=decode, decode_scope=scope))
        monkeypatch.setattr(backend_mod, "get_ascend_config", lambda: cfg)

    enabled = backend_mod.AscendHiSparseBackend._decode_host_task_enabled

    # followers scope: leader is refused without preparing any arena/payload.
    set_cfg(decode=True, scope="followers")
    assert enabled(leader, mapping) is False
    assert prepared == []
    # follower is prepared like the existing path.
    assert enabled(follower, mapping) is True
    assert prepared == [follower]

    # all scope: leaders are prepared again (unchanged behavior).
    set_cfg(decode=True, scope="all")
    assert enabled(leader, mapping) is True
    assert prepared == [follower, leader]

    # decode=false: nothing is prepared for either role.
    set_cfg(decode=False, scope="all")
    assert enabled(leader, mapping) is False
    assert enabled(follower, mapping) is False
    assert prepared == [follower, leader]

    # A follower refusal still disables the path for that ops instance.
    set_cfg(decode=True, scope="followers")
    monkeypatch.setattr(
        backend_mod.AscendHiSparseBackend,
        "_prepare_decode_host_task",
        staticmethod(lambda runtime, host_mapping: False),
    )
    assert enabled(follower, mapping) is False


def _fake_runtime(*, is_leader, leader=None, mapping=None, kv_dtype=torch.bfloat16):
    # Mirror the real HiSparseIndexGroup shape: it has no ``caches`` attribute
    # (cache handles live on the separate HiSparseMLAIndexGroup).
    if is_leader:
        group = types.SimpleNamespace(leader=None)
    else:
        group = leader.index_group
    runtime = types.SimpleNamespace(
        is_group_leader=is_leader,
        index_group=group,
        registered_host_pool=types.SimpleNamespace(_hisparse_registration=mapping),
        kv_dtype=kv_dtype,
        device=torch.device("cpu"),
        _ascend_profiled_cache_ops=None,
    )
    if is_leader:
        group.leader = runtime
    return runtime


class _FakeCacheHandle:
    """Weakref-able stand-in for HiSparseCacheHandle (probe holds a weakref)."""

    def __init__(self, runtime, prefetch_decode_group=True):
        self.runtime = runtime
        self.prefetch_decode_group = prefetch_decode_group


def test_decode_prefetch_guard_probes_cache_handle():
    from vllm_ascend.hisparse.backend import _decode_prefetch_guard

    runtime = types.SimpleNamespace()
    response = _decode_prefetch_guard(runtime, types.SimpleNamespace(caches=[]))
    assert response is None
    other = _FakeCacheHandle(object(), True)
    assert _decode_prefetch_guard(runtime, types.SimpleNamespace(caches=[other])) is None
    handle = _FakeCacheHandle(runtime, False)
    probe = _decode_prefetch_guard(runtime, types.SimpleNamespace(caches=[other, handle]))
    assert probe is not None
    assert probe() is False
    handle.prefetch_decode_group = True
    assert probe() is True


def test_decode_host_task_prefetch_guard_falls_back_when_not_prefetched(monkeypatch):
    """W2-07: a follower HOST task is refused unless its group is prefetched."""
    state = {"prefetch": False}
    ops, calls = _decode_env(monkeypatch, decode_prefetch_guard=lambda: state["prefetch"])
    launched = _decode_kernel_spy(monkeypatch)
    host, hot, source, destination, counts = _decode_tensors()
    ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert calls == [] and len(launched) == 1
    assert ops.decode_host_task_staged == 0
    assert ops.decode_host_task_fallbacks == {"decode_prefetch_off": 1}
    # A decode/verification capture (prefetch_decode_group=true) arms the HOST task.
    state["prefetch"] = True
    ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert len(calls) == 1 and len(launched) == 1
    assert ops.decode_host_task_staged == 1
    assert ops.decode_host_task_fallbacks == {"decode_prefetch_off": 1}


def test_create_cache_ops_applies_decode_scope(monkeypatch):
    from vllm_ascend.hisparse import backend as backend_mod
    from vllm_ascend.hisparse.backend import AscendHiSparseBackend

    mapping = types.SimpleNamespace(device=torch.device("cpu"), cpu_readable=True)
    prepared = []

    def fake_prepare(runtime, host_mapping):
        prepared.append(runtime.is_group_leader)
        return True

    monkeypatch.setattr(
        backend_mod.AscendHiSparseBackend,
        "_prepare_decode_host_task",
        staticmethod(fake_prepare),
    )
    monkeypatch.setattr(backend_mod, "_allocate_resolver_workspace", lambda runtime: None)

    def set_cfg(*, decode, scope):
        cfg = types.SimpleNamespace(
            hisparse_cpu_gather=types.SimpleNamespace(decode=decode, decode_scope=scope)
        )
        monkeypatch.setattr(backend_mod, "get_ascend_config", lambda: cfg)

    leader = _fake_runtime(is_leader=True, mapping=mapping)
    follower = _fake_runtime(is_leader=False, leader=leader, mapping=mapping)
    # Bind a real leader ops object so the follower branch's isinstance check passes.
    leader.cache_ops = HiSparseNPUOps(mapping, workspace=None)
    backend = AscendHiSparseBackend()

    # hybrid: leader keeps Triton (no prepare), follower records HostTask and
    # carries a probe of the group's prefetch flag.
    set_cfg(decode=True, scope="followers")
    leader_ops = backend.create_cache_ops(leader)
    assert leader_ops.decode_host_task is False
    assert leader_ops.decode_prefetch_guard is None
    assert prepared == []
    follower_ops = backend.create_cache_ops(follower)
    assert follower_ops.decode_host_task is True
    # The real index group has no .caches, so the probe is the lambda: False
    # sentinel; the capture call path decides (see the real-shape test below).
    assert follower_ops.decode_prefetch_guard is not None
    assert follower_ops.decode_prefetch_guard() is False
    assert prepared == [False]

    # all: leader is prepared and armed like before; no per-batch prefetch guard.
    set_cfg(decode=True, scope="all")
    leader.cache_ops = HiSparseNPUOps(mapping, workspace=None)
    leader_ops = backend.create_cache_ops(leader)
    assert leader_ops.decode_host_task is True
    assert leader_ops.decode_prefetch_guard is None
    assert prepared == [False, True]

    # default off: neither role records a HostTask.
    set_cfg(decode=False, scope="all")
    leader.cache_ops = HiSparseNPUOps(mapping, workspace=None)
    assert backend.create_cache_ops(leader).decode_host_task is False
    assert backend.create_cache_ops(follower).decode_host_task is False
    assert prepared == [False, True]


def test_create_cache_ops_multi_follower_skips_lone_group(monkeypatch):
    from vllm_ascend.hisparse import backend as backend_mod
    from vllm_ascend.hisparse.backend import AscendHiSparseBackend

    mapping = types.SimpleNamespace(device=torch.device("cpu"), cpu_readable=True)
    prepared = []

    def fake_prepare(runtime, host_mapping):
        prepared.append(runtime.is_group_leader)
        return True

    monkeypatch.setattr(
        backend_mod.AscendHiSparseBackend,
        "_prepare_decode_host_task",
        staticmethod(fake_prepare),
    )
    monkeypatch.setattr(backend_mod, "_allocate_resolver_workspace", lambda runtime: None)
    cfg = types.SimpleNamespace(
        hisparse_cpu_gather=types.SimpleNamespace(
            decode=True, decode_scope="multi_follower"
        )
    )
    monkeypatch.setattr(backend_mod, "get_ascend_config", lambda: cfg)

    leader = _fake_runtime(is_leader=True, mapping=mapping)
    follower = _fake_runtime(is_leader=False, leader=leader, mapping=mapping)
    leader.index_group.followers = [follower]
    leader.cache_ops = HiSparseNPUOps(mapping, workspace=None)
    backend = AscendHiSparseBackend()

    # A lone follower (L8 G3 = {L6, L7}) stays on the Triton kernel.
    assert backend.create_cache_ops(leader).decode_host_task is False
    lone_ops = backend.create_cache_ops(follower)
    assert lone_ops.decode_host_task is False
    assert lone_ops.decode_prefetch_guard is None
    assert prepared == []

    # A multi-follower group (L8 G2 = {L2, L3, L4, L5}) uses the hybrid path.
    second = _fake_runtime(is_leader=False, leader=leader, mapping=mapping)
    leader.index_group.followers.append(second)
    follower_ops = backend.create_cache_ops(follower)
    assert follower_ops.decode_host_task is True
    assert follower_ops.decode_prefetch_guard is not None
    assert prepared == [False]


def test_create_cache_ops_hybrid_real_group_and_capture_call_path(monkeypatch):
    """opt-reviewer: upstream HiSparseIndexGroup has no ``caches`` attribute, so
    the cache-handle probe is None. That must NOT disable hybrid: the capture
    call path decides. Real-shape group + ``_resolve_and_stage_group`` arms;
    ``_stage_this_layer`` and unidentifiable callers fall back."""
    from vllm_ascend.hisparse import backend as backend_mod
    from vllm_ascend.hisparse.backend import AscendHiSparseBackend

    # The real-shape capture below runs with the CPU test doubles: the host
    # mapping device must match the fake cache device (``_DecodeDevice``),
    # otherwise the shared gather validation rejects it before the call path.
    mapping = types.SimpleNamespace(device=_DecodeDevice(), cpu_readable=True, address_of=lambda tensor: 123)
    prepared = []
    monkeypatch.setattr(
        backend_mod.AscendHiSparseBackend,
        "_prepare_decode_host_task",
        staticmethod(lambda runtime, host_mapping: prepared.append(runtime) or True),
    )
    monkeypatch.setattr(backend_mod, "_allocate_resolver_workspace", lambda runtime: None)
    cfg = types.SimpleNamespace(
        hisparse_cpu_gather=types.SimpleNamespace(decode=True, decode_scope="followers")
    )
    monkeypatch.setattr(backend_mod, "get_ascend_config", lambda: cfg)

    leader = _fake_runtime(is_leader=True, mapping=mapping)
    follower = _fake_runtime(is_leader=False, leader=leader, mapping=mapping)
    assert not hasattr(follower.index_group, "caches")
    leader.cache_ops = HiSparseNPUOps(mapping, workspace=None)
    backend = AscendHiSparseBackend()
    follower_ops = backend.create_cache_ops(follower)
    assert follower_ops.decode_host_task is True
    assert follower_ops.decode_prefetch_guard is not None
    assert follower_ops.decode_prefetch_guard() is False  # sentinel, not a disable
    assert prepared == [follower]

    # A real capture records the L8 followers from the leader's prefetch loop;
    # with no resolvable handle (sentinel probe false) they must still arm.
    _, calls = _decode_env(monkeypatch, ops=follower_ops)
    launched = _decode_kernel_spy(monkeypatch)
    host, hot, source, destination, counts = _decode_tensors()
    _run_l8_capture_mock(follower_ops, launched, host, hot, source, destination, counts)
    assert len(calls) == 4 and len(launched) == 2
    assert follower_ops.decode_host_task_staged == 4
    assert follower_ops.decode_host_task_fallbacks == {"decode_prefetch_off": 2}


def test_decode_staged_by_group_prefetch_caller_detection():
    from vllm_ascend.hisparse.cache_ops import _decode_staged_by_group_prefetch

    def _resolve_and_stage_group():
        return _decode_staged_by_group_prefetch()

    def _stage_this_layer():
        return _decode_staged_by_group_prefetch()

    def unrelated_caller():
        return _decode_staged_by_group_prefetch()

    assert _resolve_and_stage_group() is True
    assert _stage_this_layer() is False
    assert unrelated_caller() is None


def test_decode_host_task_prefetch_call_path_overrides_stale_flag(monkeypatch):
    """W2-07/opt-reviewer: a follower recorded from the leader's prefetch loop is
    armed even if the cache handle flag is still false (dummy capture forward);
    a follower staged by ``_stage_this_layer`` falls back to Triton."""
    ops, calls = _decode_env(monkeypatch, decode_prefetch_guard=lambda: False)
    launched = _decode_kernel_spy(monkeypatch)
    host, hot, source, destination, counts = _decode_tensors()

    def _resolve_and_stage_group():
        ops.hisparse_gather_compact(host, hot, source, destination, counts)

    def _stage_this_layer():
        ops.hisparse_gather_compact(host, hot, source, destination, counts)

    _resolve_and_stage_group()
    assert len(calls) == 1 and launched == []
    assert ops.decode_host_task_staged == 1
    assert ops.decode_host_task_fallbacks == {}
    _stage_this_layer()
    assert len(calls) == 1 and len(launched) == 1
    assert ops.decode_host_task_staged == 1
    assert ops.decode_host_task_fallbacks == {"decode_prefetch_off": 1}


def test_hybrid_full_capture_arms_followers_when_dummy_flag_is_unset(monkeypatch):
    """opt-reviewer W2-07: a FULL decode capture must arm the L8 followers even
    when the dummy capture forward leaves ``prefetch_decode_group`` false/None.

    L8 groups are 1/1/4/2: leaders L0/L1/L2/L6 keep the Triton kernel, followers
    L3/L4/L5/L7 record HOST tasks from the leader's ``_resolve_and_stage_group``
    prefetch loop.  The capture call path is authoritative; the cache flag is
    only a fallback for unidentifiable callers.  Calling from ``_stage_this_layer``
    (a self-staged follower, e.g. mixed prefill+decode capture) still falls back.
    """
    for stale_flag in (False, None):
        ops, calls = _decode_env(monkeypatch, decode_prefetch_guard=lambda flag=stale_flag: flag)
        launched = _decode_kernel_spy(monkeypatch)
        host, hot, source, destination, counts = _decode_tensors()
        _run_l8_capture_mock(ops, launched, host, hot, source, destination, counts)
        assert len(calls) == 4 and len(launched) == 2
        assert ops.decode_host_task_staged == 4
        assert ops.decode_host_task_fallbacks == {"decode_prefetch_off": 2}


def _run_l8_capture_mock(ops, launched, host, hot, source, destination, counts):
    def _resolve_and_stage_group():
        # Four follower swaps (L3, L4, L5, L7) are recorded by the leader's
        # prefetch loop in one call; the cache flag may still be unset/false.
        for _ in range(4):
            ops.hisparse_gather_compact(host, hot, source, destination, counts)

    _resolve_and_stage_group()
    assert len(launched) == 0
    assert ops.decode_host_task_staged == 4

    def _stage_this_layer():
        ops.hisparse_gather_compact(host, hot, source, destination, counts)

    _stage_this_layer()
    assert len(launched) == 1
    assert ops.decode_host_task_fallbacks == {"decode_prefetch_off": 1}

    def unrelated_caller():
        ops.hisparse_gather_compact(host, hot, source, destination, counts)

    unrelated_caller()
    assert len(launched) == 2
    assert ops.decode_host_task_fallbacks == {"decode_prefetch_off": 2}


# -- decode HostTask rollout guards (warnings only) --------------------------


class _WarnRecorder:
    def __init__(self):
        self.warnings = []
        self.infos = []

    def warning_once(self, message, *args, **kwargs):
        self.warnings.append(message if not args else message % args)

    def info_once(self, message, *args, **kwargs):
        self.infos.append(message if not args else message % args)


def _guard_config(*, decode=True, decode_scope="followers"):
    return types.SimpleNamespace(decode=decode, decode_scope=decode_scope)


def _guard_warnings(monkeypatch, cfg, *, region_stride=32768, layers=8):
    from vllm_ascend.hisparse import backend as backend_mod

    recorder = _WarnRecorder()
    monkeypatch.setattr(backend_mod, "logger", recorder)
    monkeypatch.setattr(backend_mod, "_read_num_hidden_layers", lambda: layers)
    runtime = types.SimpleNamespace(region_stride=region_stride)
    backend_mod._warn_decode_host_task_config(runtime, cfg)
    return recorder.warnings


def test_decode_guard_warns_for_all_scope_low_buffer_and_large_model(monkeypatch):
    # decode=false (the default) never warns, even with every other trigger set.
    assert (
        _guard_warnings(
            monkeypatch,
            _guard_config(decode=False, decode_scope="all"),
            region_stride=4096,
            layers=78,
        )
        == []
    )
    # The validated configuration (followers, 32768, 8 layers) is silent.
    assert (
        _guard_warnings(
            monkeypatch,
            _guard_config(decode=True, decode_scope="followers"),
            region_stride=32768,
            layers=8,
        )
        == []
    )

    warnings = _guard_warnings(
        monkeypatch,
        _guard_config(decode=True, decode_scope="all"),
        region_stride=8192,
        layers=78,
    )
    assert len(warnings) == 3
    joined = "\n".join(warnings)
    assert 'decode_scope="all"' in joined and "+5.94%" in joined
    assert "region_stride=8192" in joined and "+7.41%" in joined
    assert "78-layer" in joined and "57 follower callbacks/step" in joined

    # Low buffer alone (followers, validated layer count).
    warnings = _guard_warnings(
        monkeypatch,
        _guard_config(decode=True, decode_scope="followers"),
        region_stride=4096,
        layers=8,
    )
    assert len(warnings) == 1
    assert "region_stride=4096" in warnings[0]
    assert "derived default 4096" in warnings[0]
    assert "+7.41%" in warnings[0]
    assert "decode_scope" not in warnings[0]

    # Large model alone (followers, 32768).
    warnings = _guard_warnings(
        monkeypatch,
        _guard_config(decode=True, decode_scope="followers"),
        region_stride=32768,
        layers=78,
    )
    assert len(warnings) == 1
    assert "78-layer" in warnings[0]

    # Unreadable model config skips only the large-model warning.
    warnings = _guard_warnings(
        monkeypatch,
        _guard_config(decode=True, decode_scope="followers"),
        region_stride=32768,
        layers=None,
    )
    assert warnings == []

    # device_buffer_size is accepted as the fallback name of region_stride.
    from vllm_ascend.hisparse import backend as backend_mod

    recorder = _WarnRecorder()
    monkeypatch.setattr(backend_mod, "logger", recorder)
    monkeypatch.setattr(backend_mod, "_read_num_hidden_layers", lambda: None)
    backend_mod._warn_decode_host_task_config(
        types.SimpleNamespace(device_buffer_size=8192), _guard_config(decode=True, decode_scope="followers")
    )
    assert len(recorder.warnings) == 1 and "device_buffer_size/region_stride=8192" in recorder.warnings[0]


def test_decode_guard_never_raises_on_missing_or_odd_runtime_fields(monkeypatch):
    from vllm_ascend.hisparse import backend as backend_mod

    recorder = _WarnRecorder()
    monkeypatch.setattr(backend_mod, "logger", recorder)
    monkeypatch.setattr(backend_mod, "_read_num_hidden_layers", lambda: None)
    # No region_stride/device_buffer_size attributes at all, or a non-int value.
    for runtime in (types.SimpleNamespace(), types.SimpleNamespace(region_stride=None)):
        backend_mod._warn_decode_host_task_config(runtime, _guard_config(decode=True, decode_scope="followers"))
    assert recorder.warnings == []

    # A broken model-config read returns None rather than raising.
    monkeypatch.setattr(backend_mod, "_read_num_hidden_layers", backend_mod._read_num_hidden_layers)

    def _broken_import(*args, **kwargs):
        raise RuntimeError("config unavailable")

    import vllm.config as vllm_config

    monkeypatch.setattr(vllm_config, "get_current_vllm_config_or_none", _broken_import)
    assert backend_mod._read_num_hidden_layers() is None


def test_create_cache_ops_emits_decode_guard_warnings(monkeypatch):
    from vllm_ascend.hisparse import backend as backend_mod
    from vllm_ascend.hisparse.backend import AscendHiSparseBackend

    mapping = types.SimpleNamespace(device=torch.device("cpu"), cpu_readable=True)
    monkeypatch.setattr(
        backend_mod.AscendHiSparseBackend,
        "_prepare_decode_host_task",
        staticmethod(lambda runtime, host_mapping: True),
    )
    monkeypatch.setattr(backend_mod, "_allocate_resolver_workspace", lambda runtime: None)
    monkeypatch.setattr(backend_mod, "_read_num_hidden_layers", lambda: 78)
    recorder = _WarnRecorder()
    monkeypatch.setattr(backend_mod, "logger", recorder)

    def set_cfg(*, decode, scope):
        cfg = types.SimpleNamespace(
            hisparse_cpu_gather=types.SimpleNamespace(decode=decode, decode_scope=scope)
        )
        monkeypatch.setattr(backend_mod, "get_ascend_config", lambda: cfg)

    backend = AscendHiSparseBackend()
    leader = _fake_runtime(is_leader=True, mapping=mapping)
    leader.region_stride = 8192

    # decode=true + all + low buffer + large model: three warnings once.
    set_cfg(decode=True, scope="all")
    leader_ops = backend.create_cache_ops(leader)
    assert leader_ops.decode_host_task is True
    assert len(recorder.warnings) == 3
    assert any('decode_scope="all"' in message for message in recorder.warnings)
    assert any("region_stride=8192" in message for message in recorder.warnings)
    assert any("78-layer" in message for message in recorder.warnings)

    # decode=false: no warnings at all.
    recorder.warnings.clear()
    set_cfg(decode=False, scope="all")
    leader.cache_ops = HiSparseNPUOps(mapping, workspace=None)
    leader_ops = backend.create_cache_ops(leader)
    assert leader_ops.decode_host_task is False
    assert recorder.warnings == []
