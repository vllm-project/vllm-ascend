# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the decode HostTask dispatch guards and observations.

These tests mock the capture state, the device tensors and the HostTask bridge
so the capture gate, geometry checks, fallback reasons and public dispatch are
pinned without an NPU.

All tests here exercise the decode HostTask path only.
"""

import contextlib
import math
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


def _decode_ops(*, attention_block_stride=None):
    device = _DecodeDevice()
    mapping = types.SimpleNamespace(device=device, address_of=lambda tensor: 123)
    return HiSparseNPUOps(
        host_mapping=mapping,
        attention_block_stride=attention_block_stride,
        decode_host_task=True,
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
    enqueue_status=1,
    run_status=2,
    attention_block_stride=None,
    ops=None,
):
    if ops is None:
        ops = _decode_ops(attention_block_stride=attention_block_stride)
    monkeypatch.setattr(cache_ops, "_cache_layout", lambda h, hc: (ROW_BYTES, BLOCK, HOT_ROWS, DENSE_STRIDE))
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
    run_calls = []
    monkeypatch.setattr(cache_ops.decode_host_task, "available", lambda: True)

    def fake_enqueue(**kwargs):
        calls.append(kwargs)
        return enqueue_status

    def fake_run(**kwargs):
        run_calls.append(kwargs)
        return run_status

    monkeypatch.setattr(cache_ops.decode_host_task, "enqueue", fake_enqueue)
    monkeypatch.setattr(cache_ops.decode_host_task, "run", fake_run)
    return ops, calls, run_calls


def test_decode_host_task_armed_records_on_current_stream(monkeypatch):
    ops, calls, _run_calls = _decode_env(monkeypatch)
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
    ops, calls, _run_calls = _decode_env(monkeypatch, attention_block_stride=4 * BLOCK)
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
    ops, calls, _run_calls = _decode_env(monkeypatch, attention_block_stride=BLOCK)
    monkeypatch.setattr(cache_ops, "_cache_layout", lambda h, hc: (ROW_BYTES, BLOCK, HOT_ROWS, hot_stride))
    launched = _decode_kernel_spy(monkeypatch)
    host, hot, source, destination, counts = _decode_tensors(hot_stride=hot_stride)
    ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert calls == []
    assert len(launched) == 1
    assert ops.decode_host_task_fallbacks == {"attention_stride_mismatch": 1}


def test_decode_host_task_eager_runs_direct(monkeypatch):
    ops, calls, run_calls = _decode_env(monkeypatch, enqueue_status=0, run_status=2)
    launched = _decode_kernel_spy(monkeypatch)
    host, hot, source, destination, counts = _decode_tensors()
    ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert launched == [], "the kernel must not launch when the direct CPU gather completed"
    assert len(calls) == 1 and run_calls == calls
    assert ops.decode_host_task_staged == 1
    assert ops.decode_host_task_fallbacks == {}


def test_decode_host_task_keeps_triton_for_mixed_or_prefill_batch(monkeypatch):
    ops, calls, run_calls = _decode_env(monkeypatch)
    monkeypatch.setattr(cache_ops, "_batch_has_prefill", lambda: True)
    launched = _decode_kernel_spy(monkeypatch)
    host, hot, source, destination, counts = _decode_tensors()
    ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert calls == [] and run_calls == []
    assert len(launched) == 1
    assert ops.decode_host_task_staged == 0
    assert ops.decode_host_task_fallbacks == {"mixed_batch": 1}


def test_decode_host_task_direct_status_fallbacks(monkeypatch):
    host, hot, source, destination, counts = _decode_tensors()
    for status, reason in (
        (-1, "geometry_rejected"),
        (-2, "budget_rejected"),
        (-6, "device_mismatch"),
        (-7, "capturing"),
    ):
        ops, calls, run_calls = _decode_env(monkeypatch, enqueue_status=0, run_status=status)
        launched = _decode_kernel_spy(monkeypatch)
        ops.hisparse_gather_compact(host, hot, source, destination, counts)
        # A CAPTURING result retries enqueue once before recording the fallback.
        assert len(calls) == (2 if status == -7 else 1) and len(run_calls) == 1
        assert len(launched) == 1, f"status {status} must keep the kernel"
        assert ops.decode_host_task_fallbacks == {reason: 1}, f"status {status}"
        assert ops.decode_host_task_staged == 0
        assert ops.decode_host_task is True

    ops, calls, run_calls = _decode_env(monkeypatch, enqueue_status=0, run_status=-8)
    with pytest.raises(RuntimeError, match="failed to copy the plan or synchronize"):
        ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert len(calls) == 1 and len(run_calls) == 1


def test_decode_host_task_non_raising_statuses_fall_back(monkeypatch):
    host, hot, source, destination, counts = _decode_tensors()
    for status, reason in (
        (-1, "geometry_rejected"),
        (-2, "budget_rejected"),
        (-4, "register_failed"),
    ):
        ops, calls, _run_calls = _decode_env(monkeypatch, enqueue_status=status)
        launched = _decode_kernel_spy(monkeypatch)
        ops.hisparse_gather_compact(host, hot, source, destination, counts)
        assert len(calls) == 1
        assert _run_calls == []
        assert len(launched) == 1, f"status {status} must keep the kernel"
        assert ops.decode_host_task_fallbacks == {reason: 1}, f"status {status}"
        assert ops.decode_host_task_staged == 0
        assert ops.decode_host_task is True


def test_decode_host_task_launch_and_query_failures_abort_capture(monkeypatch):
    host, hot, source, destination, counts = _decode_tensors()
    for status in (-3, -5):
        ops, calls, _run_calls = _decode_env(monkeypatch, enqueue_status=status)
        launched = _decode_kernel_spy(monkeypatch)
        with pytest.raises(RuntimeError, match="aborting capture"):
            ops.hisparse_gather_compact(host, hot, source, destination, counts)
        assert len(calls) == 1
        assert launched == [], "a capture abort must not mix in the kernel"


def test_decode_host_task_library_missing_fallback(monkeypatch):
    host, hot, source, destination, counts = _decode_tensors()
    ops, calls, _run_calls = _decode_env(monkeypatch)
    monkeypatch.setattr(cache_ops.decode_host_task, "available", lambda: False)
    launched = _decode_kernel_spy(monkeypatch)
    ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert calls == [] and len(launched) == 1
    assert ops.decode_host_task is False
    assert ops.decode_host_task_fallbacks == {"library_unavailable": 1}


def test_decode_host_task_uses_slice_pointers_and_attention_block(monkeypatch):
    """Capture-time slice data_ptr() (offset included) reaches the C ABI."""
    ops, calls, _run_calls = _decode_env(monkeypatch, attention_block_stride=BLOCK)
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
    ops, calls, _run_calls = _decode_env(monkeypatch)
    launched = _decode_kernel_spy(monkeypatch)
    host, hot, source, destination, counts = _decode_tensors()
    # Shrink the backing storage below RequiredHotBytes.
    hot._storage_bytes = 64
    ops.hisparse_gather_compact(host, hot, source, destination, counts)
    assert calls == [] and len(launched) == 1
    assert ops.decode_host_task_fallbacks == {"geometry_rejected": 1}


# -- create_cache_ops opt-in -------------------------------------------------


def _fake_runtime(*, mapping, kv_dtype=torch.bfloat16):
    group = types.SimpleNamespace(leader=None)
    runtime = types.SimpleNamespace(
        index_group=group,
        registered_host_pool=types.SimpleNamespace(_hisparse_registration=mapping),
        kv_dtype=kv_dtype,
        device=torch.device("cpu"),
        _ascend_profiled_cache_ops=None,
    )
    group.leader = runtime
    return runtime


def test_create_cache_ops_enables_decode_host_task_only_when_configured(monkeypatch):
    from vllm_ascend.hisparse import backend as backend_mod
    from vllm_ascend.hisparse.backend import AscendHiSparseBackend

    mapping = types.SimpleNamespace(device=torch.device("cpu"))
    prepared = []

    def fake_prepare(runtime):
        prepared.append(runtime)
        return True

    monkeypatch.setattr(
        backend_mod.AscendHiSparseBackend,
        "_prepare_decode_host_task",
        staticmethod(fake_prepare),
    )
    monkeypatch.setattr(backend_mod, "_allocate_resolver_workspace", lambda runtime: None)

    def set_cfg(*, decode):
        cfg = types.SimpleNamespace(hisparse_cpu_gather=types.SimpleNamespace(decode=decode))
        monkeypatch.setattr(backend_mod, "get_ascend_config", lambda: cfg)

    runtime = _fake_runtime(mapping=mapping)
    backend = AscendHiSparseBackend()

    set_cfg(decode=True)
    ops = backend.create_cache_ops(runtime)
    assert ops.decode_host_task is True
    assert prepared == [runtime]

    set_cfg(decode=False)
    runtime.cache_ops = HiSparseNPUOps(mapping, workspace=None)
    ops = backend.create_cache_ops(runtime)
    assert ops.decode_host_task is False
    assert prepared == [runtime]
