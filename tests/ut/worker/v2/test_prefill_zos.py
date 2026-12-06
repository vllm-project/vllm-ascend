# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu import buffer_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.model_runner import BatchReqState, ExecuteModelState, GPUModelRunner

from vllm_ascend.ascend_config import AscendConfig, clear_ascend_config, init_ascend_config
from vllm_ascend.patch.worker import patch_uva
from vllm_ascend.worker.v2 import model_runner as runner_mod
from vllm_ascend.worker.v2.input_batch import AscendInputBuffers
from vllm_ascend.worker.v2.model_runner import NPUModelRunner, early_num_computed_tokens_copy
from vllm_ascend.worker.v2.utils import AsyncH2DBatchStager


class _FakeStream:
    def __init__(self, name: str, trace: list[tuple]) -> None:
        self.name = name
        self.trace = trace

    def wait_event(self, event: "_FakeEvent") -> None:
        self.trace.append((self.name, "wait_event", event.name))

    def wait_stream(self, other: "_FakeStream") -> None:
        self.trace.append((self.name, "wait_stream", other.name))


class _FakeEvent:
    def __init__(self, name: str, trace: list[tuple]) -> None:
        self.name = name
        self.trace = trace
        self.record_count = 0
        self.sync_count = 0

    def record(self, stream: _FakeStream | None = None) -> None:
        self.record_count += 1
        stream_name = stream.name if stream is not None else "current"
        self.trace.append((stream_name, "record", self.name))

    def synchronize(self) -> None:
        self.sync_count += 1
        self.trace.append(("host", "sync", self.name))


@pytest.fixture
def npu_stream_env(monkeypatch):
    """Install deterministic stream/event trackers for CPU-only stager tests."""
    trace: list[tuple] = []
    compute_stream = _FakeStream("compute", trace)
    current = [compute_stream]
    stream_idx = [0]
    event_idx = [0]
    created_streams: list[_FakeStream] = []
    created_events: list[_FakeEvent] = []
    capturing = [False]

    def make_stream(device=None):
        s = _FakeStream(f"h2d-{stream_idx[0]}", trace)
        stream_idx[0] += 1
        created_streams.append(s)
        return s

    def make_event(*args, **kwargs):
        e = _FakeEvent(f"evt-{event_idx[0]}", trace)
        event_idx[0] += 1
        created_events.append(e)
        return e

    @contextmanager
    def stream_ctx(target):
        prev = current[0]
        current[0] = target
        trace.append(("enter", target.name))
        try:
            yield
        finally:
            trace.append(("exit", target.name))
            current[0] = prev

    fake_npu = SimpleNamespace(
        Stream=make_stream,
        Event=make_event,
        stream=stream_ctx,
        current_stream=lambda: current[0],
        is_current_stream_capturing=lambda: capturing[0],
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr("vllm_ascend.worker.v2.utils.is_pin_memory_available", lambda: False)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(
        torch.Tensor,
        "record_stream",
        lambda self, stream: trace.append(("record_stream", stream.name)),
    )
    return SimpleNamespace(
        trace=trace,
        compute_stream=compute_stream,
        current=current,
        streams=created_streams,
        events=created_events,
        capturing=capturing,
    )


@pytest.fixture
def cpu_uva_env(monkeypatch, npu_stream_env):
    """Allow real UvaBufferWrapper / UvaBufferPool / UvaBackedTensor construction on CPU."""
    orig_zeros = torch.zeros

    def cpu_zeros(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        if kwargs.get("device") == "npu":
            kwargs["device"] = "cpu"
        return orig_zeros(*args, **kwargs)

    monkeypatch.setattr(patch_uva, "is_uva_available", lambda: False)
    monkeypatch.setattr(patch_uva, "_zeros_on_npu", lambda cpu: orig_zeros(cpu.shape, dtype=cpu.dtype))
    monkeypatch.setattr(torch, "zeros", cpu_zeros)
    monkeypatch.setattr(buffer_utils, "is_uva_available", lambda: True)
    return npu_stream_env


def test_init_ascend_config_enable_prefill_zos(monkeypatch):
    monkeypatch.setattr("vllm_ascend.platform.NPUPlatform.check_and_update_config", lambda *a, **kw: None)
    clear_ascend_config()
    try:
        cfg_default = init_ascend_config(VllmConfig())
        assert cfg_default.enable_prefill_zos is False
        clear_ascend_config()

        cfg_enabled = init_ascend_config(VllmConfig(additional_config={"enable_prefill_zos": True}))
        assert cfg_enabled.enable_prefill_zos is True
        clear_ascend_config()

        with pytest.raises(ValueError):
            init_ascend_config(VllmConfig(additional_config={"enable_prefill_zos": "invalid"}))
    finally:
        clear_ascend_config()

    # Also validate direct AscendConfig coercion rejects invalid strings.
    with pytest.raises(ValueError):
        AscendConfig(
            enable_prefill_zos=cast(Any, "invalid"),
            sparse_kv_offload_config=SimpleNamespace(enabled=False),
        )


def test_async_h2d_stager_validation_and_empty_inputs(npu_stream_env):
    for bad_conc in (True, False, 0, -1):
        with pytest.raises(ValueError, match="max_concurrency"):
            AsyncH2DBatchStager(torch.device("cpu"), max_concurrency=bad_conc)
    for bad_cap in (True, 0, 128):
        with pytest.raises(ValueError, match="initial_capacity_bytes"):
            AsyncH2DBatchStager(torch.device("cpu"), initial_capacity_bytes=bad_cap)

    stager = AsyncH2DBatchStager(torch.device("cpu"), max_concurrency=2, initial_capacity_bytes=512)
    with pytest.raises(ValueError, match="length mismatch"):
        stager.stage_arrays([np.array([1], dtype=np.int32)], [])
    with pytest.raises(ValueError, match="Unsupported H2D staging dtype"):
        stager.stage_arrays([np.array([1], dtype=np.int32)], [torch.bfloat16])

    assert stager.stage_arrays([], []) == []
    empty_views = stager.stage_arrays([np.empty(0, dtype=np.int32)], [torch.int32])
    assert len(empty_views) == 1
    assert empty_views[0].shape == (0,) and empty_views[0].dtype == torch.int32
    assert npu_stream_env.trace == []


def test_async_h2d_stager_alignment_overlap_growth_and_same_step_overflow(npu_stream_env):
    stager = AsyncH2DBatchStager(torch.device("cpu"), max_concurrency=2, initial_capacity_bytes=512)
    idx0 = np.array([5, 2, 9], dtype=np.int64)
    cu0 = np.array([0, 1, 2, 3], dtype=np.int32)
    qsl0 = np.array([0, 128, 256, 384], dtype=np.int32)

    # Step 0 uses newly allocated slot 0: one-time wait_stream precedes enter(h2d-0), zero host sync.
    with stager.step_scope():
        views0 = stager.stage_arrays([idx0, cu0, qsl0], [torch.int64, torch.int32, torch.int32])
    assert torch.equal(views0[0], torch.tensor([5, 2, 9], dtype=torch.int64))
    assert torch.equal(views0[1], torch.tensor([0, 1, 2, 3], dtype=torch.int32))
    assert torch.equal(views0[2], torch.tensor([0, 128, 256, 384], dtype=torch.int32))
    base_ptr = views0[0].untyped_storage().data_ptr()
    for view in views0:
        assert view.is_contiguous()
        assert view.untyped_storage().data_ptr() == base_ptr
        assert (view.storage_offset() * view.element_size()) % 256 == 0
    assert not any(ev[0] == "host" for ev in npu_stream_env.trace)
    assert npu_stream_env.trace.index(("h2d-0", "wait_stream", "compute")) < npu_stream_env.trace.index(
        ("enter", "h2d-0")
    )
    # Steady-state slot slabs are owned persistently; no per-step record_stream overhead.
    assert ("record_stream", "h2d-0") not in npu_stream_env.trace
    assert ("h2d-0", "record", stager._slots[0].dma_done_event.name) in npu_stream_env.trace
    assert ("compute", "wait_event", stager._slots[0].dma_done_event.name) in npu_stream_env.trace

    # Step 0 retires; step 1 uses newly allocated slot 1 with one-time wait_stream, zero host sync.
    stager.retire_active_step()
    assert ("compute", "record", stager._slots[0].consumer_done_event.name) in npu_stream_env.trace

    npu_stream_env.trace.clear()
    idx1 = np.array([1, 4], dtype=np.int64)
    with stager.step_scope():
        views1 = stager.stage_arrays([idx1], [torch.int64])
    assert torch.equal(views1[0], torch.tensor([1, 4], dtype=torch.int64))
    assert torch.equal(views0[0], torch.tensor([5, 2, 9], dtype=torch.int64))
    assert not any(ev[0] == "host" for ev in npu_stream_env.trace)
    assert ("record_stream", "h2d-0") not in npu_stream_env.trace
    assert npu_stream_env.trace.index(("h2d-0", "wait_stream", "compute")) < npu_stream_env.trace.index(
        ("enter", "h2d-0")
    )
    stager.retire_active_step()

    # Step 2 steady-state reuse of slot 0: NO wait_stream, NO record_stream, device-side consumer fence.
    npu_stream_env.trace.clear()
    idx2 = np.array([7, 8], dtype=np.int64)
    with stager.step_scope():
        views2 = stager.stage_arrays([idx2], [torch.int64])
    assert torch.equal(views2[0], torch.tensor([7, 8], dtype=torch.int64))
    assert ("host", "sync", stager._slots[0].dma_done_event.name) in npu_stream_env.trace
    assert ("host", "sync", stager._slots[0].consumer_done_event.name) not in npu_stream_env.trace
    assert ("h2d-0", "wait_stream", "compute") not in npu_stream_env.trace
    assert ("record_stream", "h2d-0") not in npu_stream_env.trace
    assert ("h2d-0", "wait_event", stager._slots[0].consumer_done_event.name) in npu_stream_env.trace
    stager.retire_active_step()

    # Dynamic growth exceeds 512B initial slab: records h2d_stream before dropping old slab,
    # and re-fences the newly allocated slab once on compute_stream.
    npu_stream_env.trace.clear()
    big = np.arange(300, dtype=np.int32)
    with stager.step_scope():
        grown = stager.stage_arrays([big], [torch.int32])
    assert torch.equal(grown[0], torch.arange(300, dtype=torch.int32))
    assert stager._slots[1].capacity >= 1200
    assert ("record_stream", "h2d-0") in npu_stream_env.trace
    assert npu_stream_env.trace.index(("h2d-0", "wait_stream", "compute")) < npu_stream_env.trace.index(
        ("enter", "h2d-0")
    )
    stager.retire_active_step()

    # Same-step > max_concurrency calls expand slots (fencing newly allocated slot 2) without corrupting Call 1.
    with stager.step_scope():
        call1 = stager.stage_arrays([np.array([11, 22], dtype=np.int64)], [torch.int64])[0]
        call2 = stager.stage_arrays([np.array([33, 44], dtype=np.int64)], [torch.int64])[0]
        npu_stream_env.trace.clear()
        call3 = stager.stage_arrays([np.array([55, 66], dtype=np.int64)], [torch.int64])[0]
    assert len(stager._slots) == 3
    assert npu_stream_env.trace.index(("h2d-0", "wait_stream", "compute")) < npu_stream_env.trace.index(
        ("enter", "h2d-0")
    )
    assert torch.equal(call1, torch.tensor([11, 22], dtype=torch.int64))
    assert torch.equal(call2, torch.tensor([33, 44], dtype=torch.int64))
    assert torch.equal(call3, torch.tensor([55, 66], dtype=torch.int64))
    stager.retire_active_step()

    # close() synchronizes pending DMA/consumer events and calls record_stream(h2d) before dropping slabs.
    slot0_dma = stager._slots[0].dma_done_event
    slot0_cons = stager._slots[0].consumer_done_event
    npu_stream_env.trace.clear()
    stager.close()
    assert ("host", "sync", slot0_dma.name) in npu_stream_env.trace
    assert ("host", "sync", slot0_cons.name) in npu_stream_env.trace
    assert ("record_stream", "h2d-0") in npu_stream_env.trace
    assert stager._slots == []


def test_real_uva_pool_growth_staged_write_and_real_uva_noop(monkeypatch, cpu_uva_env):
    stager = AsyncH2DBatchStager(torch.device("cpu"), max_concurrency=2)
    pool = buffer_utils.UvaBufferPool(4, torch.int64, max_concurrency=2)
    assert all(isinstance(b, patch_uva.UvaBufferWrapper) for b in pool._uva_bufs)

    # Step 0 flushes slot 1; Step 1 flushes slot 0.
    with stager.step_scope():
        out0 = pool.copy_to_uva(np.array([10, 20, 30, 40], dtype=np.int64))
    assert out0.tolist() == [10, 20, 30, 40]
    slot1_buf = cast(patch_uva.UvaBufferWrapper, pool._uva_bufs[1])
    assert slot1_buf._dma_done_pending is True
    assert slot1_buf._dma_done_event is not None
    slot1_dma_evt = slot1_buf._dma_done_event
    stager.retire_active_step()

    with stager.step_scope():
        out1 = pool.copy_chunks_to_uva([np.array([1, 2], dtype=np.int64), np.array([3, 4], dtype=np.int64)], 4)
    assert out1.tolist() == [1, 2, 3, 4]
    stager.retire_active_step()

    # Step 2 grows slot 1 from 4 -> 16: _next_buf syncs old slot1 DMA, and the newly allocated
    # buffer runs a one-time wait_stream(compute) before enter(h2d-0).
    cpu_uva_env.trace.clear()
    with stager.step_scope():
        grown = pool.copy_to_uva(np.arange(10, dtype=np.int64))
    assert grown.tolist() == list(range(10))
    assert ("host", "sync", slot1_dma_evt.name) in cpu_uva_env.trace
    assert ("record_stream", "h2d-0") in cpu_uva_env.trace
    assert ("record_stream", "compute") in cpu_uva_env.trace
    assert cpu_uva_env.trace.index(("h2d-0", "wait_stream", "compute")) < cpu_uva_env.trace.index(("enter", "h2d-0"))
    stager.retire_active_step()

    # Step 3 steady-state reuse of already-fenced slot 0 uses wait_event (no wait_stream, no record_stream).
    cpu_uva_env.trace.clear()
    with stager.step_scope():
        reused = pool.copy_to_uva(np.array([7, 8, 9], dtype=np.int64))
    assert reused.tolist() == [7, 8, 9]
    assert ("h2d-0", "wait_stream", "compute") not in cpu_uva_env.trace
    assert ("record_stream", "h2d-0") not in cpu_uva_env.trace
    stager.retire_active_step()

    # Real StagedWriteTensor.apply_write() offloads all 4 UvaBufferPool uploads onto h2d_stream
    # coalesced behind ONE dma_event record and ONE compute_stream wait strictly before the kernel.
    captured_kernel_args: list[tuple[Any, ...]] = []

    class _FakeKernel:
        def __getitem__(self, _grid):
            def _launch(*args, **kwargs):
                cpu_uva_env.trace.append(("compute", "kernel", "_apply_write_kernel"))
                captured_kernel_args.append(args)

            return _launch

    monkeypatch.setattr(buffer_utils, "_apply_write_kernel", _FakeKernel())
    swt = buffer_utils.StagedWriteTensor((4, 8), torch.int32, device=torch.device("cpu"), max_concurrency=2)
    swt.stage_write(1, 0, np.array([11, 22, 33], dtype=np.int32))
    swt.stage_write(3, 2, [44, 55])
    cpu_uva_env.trace.clear()
    with stager.step_scope():
        swt.apply_write()
    assert len(captured_kernel_args) == 1
    _, _, indices_uva, starts_uva, contents_uva, cu_lens_uva, _ = captured_kernel_args[0]
    assert indices_uva.tolist() == [1, 3]
    assert starts_uva.tolist() == [0, 2]
    assert contents_uva.tolist() == [11, 22, 33, 44, 55]
    assert cu_lens_uva.tolist() == [3, 5]
    assert sum(1 for ev in cpu_uva_env.trace if ev == ("enter", "h2d-0")) == 4
    assert sum(1 for ev in cpu_uva_env.trace if ev[0] == "h2d-0" and ev[1] == "record") == 1
    wait_indices = [i for i, ev in enumerate(cpu_uva_env.trace) if ev[0] == "compute" and ev[1] == "wait_event"]
    kernel_idx = cpu_uva_env.trace.index(("compute", "kernel", "_apply_write_kernel"))
    assert len(wait_indices) == 1 and wait_indices[0] < kernel_idx
    assert ("record_stream", "h2d-0") not in cpu_uva_env.trace
    stager.retire_active_step()

    # Second steady-state apply_write (after filling slot 1) dedupes consumer wait_event across all 4 pools.
    for val in ([66], [77]):
        swt.stage_write(0, 0, val)
        cpu_uva_env.trace.clear()
        with stager.step_scope():
            swt.apply_write()
        stager.retire_active_step()
    assert sum(1 for ev in cpu_uva_env.trace if ev[0] == "h2d-0" and ev[1] == "wait_event") == 1
    assert sum(1 for ev in cpu_uva_env.trace if ev[0] == "compute" and ev[1] == "wait_event") == 1
    assert ("record_stream", "h2d-0") not in cpu_uva_env.trace

    # Mid-batch CPU overwrite of a deferred buffer flushes batch DMA before host sync (zero race).
    b0 = cast(patch_uva.UvaBufferWrapper, pool._uva_bufs[0])
    cpu_uva_env.trace.clear()
    with stager.step_scope(), stager.batch_uva_flushes():
        b0.np[:2] = [100, 200]
        _ = b0.uva(2)
        assert not any(ev[0] == "compute" and ev[1] == "wait_event" for ev in cpu_uva_env.trace)
        b0.np[:2] = [300, 400]
        # Overwrite triggered flush_batched_uva -> dma record + compute wait + host sync.
        assert any(ev[0] == "h2d-0" and ev[1] == "record" for ev in cpu_uva_env.trace)
        assert any(ev[0] == "host" and ev[1] == "sync" for ev in cpu_uva_env.trace)
        out_after = b0.uva(2)
    assert out_after.tolist() == [300, 400]
    stager.retire_active_step()

    # Real UVA buffer (_use_real_uva=True) stays a complete no-op inside step_scope().
    real_uva_buf = patch_uva.UvaBufferWrapper(4, torch.int64)
    real_uva_buf._use_real_uva = True
    cpu_uva_env.trace.clear()
    with stager.step_scope():
        real_uva_buf.np[:2] = [9, 8]
        _ = real_uva_buf.uva(2)
    assert cpu_uva_env.trace == []
    stager.close()


def test_real_uva_backed_tensor_cross_step_and_external_fences(cpu_uva_env):
    stager = AsyncH2DBatchStager(torch.device("cpu"), max_concurrency=2)
    backed = buffer_utils.UvaBackedTensor(8, torch.int32, max_concurrency=2)
    buf0 = cast(patch_uva.UvaBufferWrapper, backed.pool._uva_bufs[0])
    buf1 = cast(patch_uva.UvaBufferWrapper, backed.pool._uva_bufs[1])

    # Step 0 (ZOS): flushes buf0, retires E0.
    backed.np[:4] = [1, 2, 3, 4]
    with stager.step_scope():
        backed.copy_to_uva(4)
    stager.retire_active_step()
    e0 = stager._last_step_consumer_event
    assert e0 is not None and buf0._consumer_done_event is e0

    # Step 1 (ZOS active step): stages arrays but NO flush on `backed` (compute reads backed.gpu == buf0._uva),
    # retires pre-allocated ring event E1 (zero new Event allocation).
    events_before_step1 = len(cpu_uva_env.events)
    with stager.step_scope():
        stager.stage_arrays([np.array([1, 2], dtype=np.int32)], [torch.int32])
    stager.retire_active_step()
    e1 = stager._last_step_consumer_event
    assert e1 is not None and e1 is not e0
    assert len(cpu_uva_env.events) == events_before_step1

    # Step 2 (ZOS): flushes buf1; rotating away from buf0 stamps buf0 with E1 (Step 1's reader fence).
    backed.np[:4] = [5, 6, 7, 8]
    with stager.step_scope():
        backed.copy_to_uva(4)
    assert buf0._consumer_done_event is e1
    stager.retire_active_step()

    # Step 3 (ZOS): reuses buf0 -> MUST wait on E1 (Step 1), NOT stale E0 (Step 0).
    cpu_uva_env.trace.clear()
    backed.np[:4] = [9, 10, 11, 12]
    with stager.step_scope():
        out3 = backed.copy_to_uva(4)
    assert out3.tolist() == [9, 10, 11, 12]
    assert ("h2d-0", "wait_event", e1.name) in cpu_uva_env.trace
    assert ("h2d-0", "wait_event", e0.name) not in cpu_uva_env.trace
    stager.retire_active_step()

    # Idle step_scope (zero staging, zero UVA flush) retires with 0 Event alloc/record
    # and forces a safe compute_stream fence when buf0 later rotates and reuses.
    cpu_uva_env.trace.clear()
    events_before_idle = len(cpu_uva_env.events)
    with stager.step_scope():
        pass
    stager.retire_active_step()
    assert cpu_uva_env.trace == []
    assert len(cpu_uva_env.events) == events_before_idle
    assert stager._last_step_consumer_event is None
    backed.np[:4] = [13, 14, 15, 16]
    with stager.step_scope():
        backed.copy_to_uva(4)
    assert buf0._needs_compute_stream_wait is True
    stager.retire_active_step()

    # Intervening non-ZOS flush sets _needs_compute_stream_wait; next ZOS flush waits compute_stream.
    backed.np[:4] = [20, 21, 22, 23]
    backed.copy_to_uva(4)
    assert buf0._needs_compute_stream_wait is True
    assert buf1._needs_compute_stream_wait is True
    cpu_uva_env.trace.clear()
    backed.np[:4] = [24, 25, 26, 27]
    with stager.step_scope():
        backed.copy_to_uva(4)
    assert ("h2d-0", "wait_stream", "compute") in cpu_uva_env.trace
    stager.retire_active_step()

    # Clear buf1's non-ZOS flag via a normal ZOS flush, then test an intervening dummy_run external epoch.
    backed.np[:4] = [28, 29, 30, 31]
    with stager.step_scope():
        backed.copy_to_uva(4)
    stager.retire_active_step()

    stager.mark_external_compute_step(capturing=False)
    e_ext = stager._external_consumer_event
    assert e_ext is not None
    cpu_uva_env.trace.clear()
    backed.np[:4] = [32, 33, 34, 35]
    with stager.step_scope():
        backed.copy_to_uva(4)
    assert ("h2d-0", "wait_event", e_ext.name) in cpu_uva_env.trace
    stager.retire_active_step()

    # Standalone UvaBufferWrapper (not owned by a pool) + sparse uint64 scatter keeps h2d_stream DMA-only.
    standalone = patch_uva.UvaBufferWrapper(8, torch.uint64)
    cpu_uva_env.trace.clear()
    with stager.step_scope():
        standalone.np[1] = 101
        standalone.np[5] = 505
        out_u64 = standalone.uva()
    assert int(out_u64[1].item()) == 101 and int(out_u64[5].item()) == 505
    assert ("h2d-0", "wait_stream", "compute") in cpu_uva_env.trace
    assert ("record_stream", "h2d-0") in cpu_uva_env.trace
    assert ("record_stream", "compute") in cpu_uva_env.trace
    assert standalone._pending_dma_src is not None
    assert standalone._dma_done_event is not None

    # Writing standalone host memory waits for sparse DMA and drops temporary pinned source.
    standalone_dma_evt = standalone._dma_done_event
    standalone.np[2] = 202
    assert ("host", "sync", standalone_dma_evt.name) in cpu_uva_env.trace
    assert standalone._pending_dma_src is None
    stager.close()


def _make_prepare_runner(enable_zos: bool, *, adaptive: bool = False, use_pp: bool = False):
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.device = torch.device("cpu")
    runner.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(runner_type="generate"),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=True),
    )
    runner.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE)
    runner.ascend_config = SimpleNamespace(
        enable_prefill_zos=enable_zos,
        ascend_compilation_config=SimpleNamespace(enable_static_kernel=False, enable_npugraph_ex=False),
    )
    runner.model_config = SimpleNamespace(rswa_window=None)
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    runner.max_num_reqs = 8
    runner.max_num_tokens = 64
    runner.decode_query_len = 2
    runner.pcp_manager = None
    runner.use_pp = use_pp
    runner.use_fia = False
    runner.speculator = None
    runner.sync_spec_pp_cpu_counts = False
    runner._is_diffusion_gemma = False
    runner._finegrained_tp_requires_graph = False
    runner.adaptive_verification = (
        SimpleNamespace(
            compact_batch=lambda d, n, c: (n, c),
            reallocate_drafts=lambda r, idx: (
                torch.tensor([0, 2], dtype=torch.int32),
                runner.input_buffers.query_start_loc,
                1,
                None,
            ),
        )
        if adaptive
        else None
    )
    runner.model_state = SimpleNamespace(num_new_sampled_tokens_per_step=1, postprocess_state=lambda *a, **kw: None)
    runner.eplb = SimpleNamespace(set_batch_phase=MagicMock())
    runner.input_buffers = AscendInputBuffers(max_num_reqs=8, max_num_tokens=64, device=torch.device("cpu"))
    runner.req_states = SimpleNamespace(
        req_id_to_index={"r0": 2, "r1": 5},
        num_computed_tokens_cpu=torch.zeros(8, dtype=torch.int32),
        num_computed_tokens_np=np.zeros(8, dtype=np.int32),
        num_computed_tokens=SimpleNamespace(gpu=torch.zeros(8, dtype=torch.int32)),
        all_token_ids=SimpleNamespace(gpu=torch.zeros((8, 64), dtype=torch.int32)),
        prefill_len=SimpleNamespace(
            gpu=torch.tensor([0, 0, 16, 0, 0, 12, 0, 0], dtype=torch.int32),
            np=np.array([0, 0, 16, 0, 0, 12, 0, 0], dtype=np.int32),
        ),
        next_prefill_tokens=torch.zeros((1, 8), dtype=torch.int32),
        last_sampled_tokens=torch.zeros((8, 1), dtype=torch.int64),
        draft_tokens=torch.zeros((8, 1), dtype=torch.int64),
    )
    runner._prefill_zos = AsyncH2DBatchStager(torch.device("cpu"), max_concurrency=2) if enable_zos else None
    runner._pending_spec_cpu_sync_reqs = set()
    runner._current_step_draft_req_ids = None
    return runner


@pytest.mark.parametrize(
    ("enable_zos", "cg_mode", "has_drafts", "adaptive", "use_fia", "use_pp", "expect_staged"),
    [
        (True, CUDAGraphMode.NONE, False, False, False, False, True),
        (True, CUDAGraphMode.PIECEWISE, True, False, False, False, True),
        (True, CUDAGraphMode.FULL, False, False, False, False, False),
        # Adaptive verification configured with zero drafts (adaptive_verification_active=False) still uses ZOS H2D.
        (True, CUDAGraphMode.NONE, False, True, True, False, True),
        (True, CUDAGraphMode.NONE, True, True, False, False, False),
        (True, CUDAGraphMode.NONE, False, False, False, True, False),
        (False, CUDAGraphMode.NONE, False, False, False, False, False),
    ],
)
def test_prepare_inputs_prefill_zos_h2d_routing_and_stable_query_start_loc(
    monkeypatch,
    npu_stream_env,
    enable_zos,
    cg_mode,
    has_drafts,
    adaptive,
    use_fia,
    use_pp,
    expect_staged,
):
    runner = _make_prepare_runner(enable_zos, adaptive=adaptive, use_pp=use_pp)
    runner.use_fia = use_fia
    async_copy_calls: list[int] = []

    def fake_async_copy(data, device=None, out=None, dtype=None):
        async_copy_calls.append(len(data))
        src = torch.as_tensor(data)
        if out is not None:
            return out.copy_(src.to(dtype=out.dtype))
        return src.to(device=device or torch.device("cpu"), dtype=dtype or src.dtype)

    monkeypatch.setattr(runner_mod, "async_copy_to_gpu", fake_async_copy)
    monkeypatch.setattr(runner_mod, "prepare_prefill_inputs", lambda *a, **kw: None)
    monkeypatch.setattr(runner_mod, "prepare_pos_seq_lens", lambda *a, **kw: None)
    monkeypatch.setattr(
        runner_mod,
        "combine_sampled_and_draft_tokens",
        lambda *a, **kw: torch.arange(a[8], dtype=torch.int64),
    )
    monkeypatch.setattr(
        runner_mod,
        "expand_idx_mapping",
        lambda idx, total, cu, width: (
            torch.zeros(total, dtype=torch.int64),
            torch.zeros(total, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(runner_mod, "update_cos_sin", lambda *a, **kw: None)

    req_ids = ["r0"] if adaptive else ["r0", "r1"]
    num_sched = np.array([2], dtype=np.int32) if adaptive else np.array([6, 4], dtype=np.int32)
    idx_np = np.array([2], dtype=np.intp) if adaptive else np.array([2, 5], dtype=np.intp)
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens=dict(zip(req_ids, num_sched.tolist())),
        scheduled_spec_decode_tokens={"r0": [99]} if has_drafts else {},
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        has_structured_output_requests=False,
    )
    batch_req_state = BatchReqState(
        req_ids=req_ids,
        num_scheduled_tokens=num_sched,
        num_tokens=int(num_sched.sum()),
        num_draft_tokens_np=np.array([1] + [0] * (len(req_ids) - 1), dtype=np.int32) if has_drafts else None,
        idx_mapping_np=idx_np,
        prefill_len_np=np.array([16] * len(req_ids), dtype=np.int32),
        num_computed_prefill_tokens_np=np.zeros(len(req_ids), dtype=np.int32),
        is_prefilling_np=np.ones(len(req_ids), dtype=np.bool_),
        max_seq_len_np=None,
        has_prefill=True,
        prefill_runs_as_decode_np=None,
        decode_graph_eligible=False,
    )
    batch_desc = BatchExecutionDescriptor(
        cg_mode=cg_mode,
        num_tokens=int(num_sched.sum()),
        num_reqs=len(req_ids) if cg_mode == CUDAGraphMode.FULL else None,
        uniform_token_count=None,
    )

    persistent_ptr = runner.input_buffers.query_start_loc.data_ptr()
    scope = runner._prefill_zos.step_scope() if runner._prefill_zos is not None else nullcontext()
    with scope:
        batch = runner._prepare_inputs_impl(scheduler_output, batch_req_state, batch_desc)

    expected_qsl = [0, *np.cumsum(num_sched).tolist()]
    assert batch.idx_mapping.tolist() == idx_np.tolist()
    assert batch.query_start_loc.tolist()[: len(req_ids) + 1] == expected_qsl
    # Persistent input_buffers.query_start_loc keeps a constant data_ptr() (FA3) and fresh contents (draft graphs).
    assert batch.query_start_loc.data_ptr() == persistent_ptr
    assert runner.input_buffers.query_start_loc[: len(req_ids) + 1].tolist() == expected_qsl
    assert runner.input_buffers.query_start_loc[len(req_ids) + 1 :].tolist() == [int(num_sched.sum())] * (
        runner.max_num_reqs + 2 - (len(req_ids) + 1)
    )
    if expect_staged:
        assert async_copy_calls == []
        assert ("enter", "h2d-0") in npu_stream_env.trace
    else:
        assert len(async_copy_calls) >= 2


def test_prefill_zos_spec_sync_elision_and_sample_tokens_flow(monkeypatch, npu_stream_env):
    runner = _make_prepare_runner(enable_zos=True)
    runner.speculator = object()
    runner.is_last_pp_rank = True
    runner.num_computed_tokens_event = _FakeEvent("spec-d2h", npu_stream_env.trace)
    runner.num_computed_tokens_stream = _FakeStream("spec-stream", npu_stream_env.trace)
    runner.num_computed_tokens_cpu = torch.tensor([0, 0, 15, 0, 0, 12, 0, 0], dtype=torch.int32)
    runner._can_skip_spec_cpu_length_sync = lambda: False  # type: ignore[method-assign]
    monkeypatch.setattr(runner_mod, "lmhead_tp_enable", lambda: False)
    monkeypatch.setattr(runner_mod, "d2h_record_source_ready", lambda *a, **kw: None)
    monkeypatch.setattr(runner, "_finalize_dump_data", lambda: None)

    copy_calls = [0]

    def _fake_copy() -> None:
        copy_calls[0] += 1
        runner.num_computed_tokens_event.record(runner.num_computed_tokens_stream)

    runner._copy_num_computed_tokens_to_cpu = _fake_copy  # type: ignore[method-assign]

    def _fake_super_sample(self, _grammar_output):
        with early_num_computed_tokens_copy(self):
            self.model_state.postprocess_state()
        return SimpleNamespace(sampled_token_ids=[])

    monkeypatch.setattr(GPUModelRunner, "sample_tokens", _fake_super_sample)

    def _make_state(req_ids, num_draft_tokens, per_req):
        return ExecuteModelState(
            input_batch=SimpleNamespace(
                req_ids=req_ids,
                num_draft_tokens=num_draft_tokens,
                num_draft_tokens_per_req=per_req,
            ),
            attn_metadata=None,
            slot_mappings_by_layer=None,
            hidden_states=None,
            aux_hidden_states=None,
            dp_sync_state=None,
            finished_req_ids=set(),
            ec_connector_output=None,
            cudagraph_stats=None,
            num_spec_tokens_to_schedule=0,
        )

    # 1. Zero-draft prefill chunks (incl. empty per-req dict shape num_draft_tokens=0): 0 D2H, 0 host sync.
    for chunk_computed, per_req in ((0, None), (8, np.array([0], dtype=np.int32)), (16, None)):
        runner.req_states.num_computed_tokens_cpu[2] = chunk_computed
        sched = SimpleNamespace(
            num_scheduled_tokens={"r0": 8},
            scheduled_cached_reqs=SimpleNamespace(req_ids=["r0"] if chunk_computed > 0 else []),
        )
        runner._update_seq_lens_cpu(sched, ["r0"])
        assert runner.num_computed_tokens_event.sync_count == 0
        assert runner.input_buffers.seq_lens_cpu[0].item() == chunk_computed + 8

        runner.execute_model_state = _make_state(["r0"], 0, per_req)
        runner.sample_tokens(None)
        assert copy_calls[0] == 0

    # 2. Mixed batch via real sample_tokens -> _collect_step_draft_req_ids: only r0 has drafts, not r1.
    runner.execute_model_state = _make_state(["r0", "r1"], 2, np.array([2, 0], dtype=np.int32))
    runner.sample_tokens(None)
    assert copy_calls[0] == 1
    assert runner._pending_spec_cpu_sync_reqs == {"r0"}

    # 3. Intervening zero-draft prefill for r1 skips sync & D2H; num_computed_tokens_cpu[5] stays stale (0).
    runner.num_computed_tokens_cpu[5] = 0
    runner.req_states.num_computed_tokens_cpu[5] = 4
    sched_r1 = SimpleNamespace(
        num_scheduled_tokens={"r1": 4},
        scheduled_cached_reqs=SimpleNamespace(req_ids=["r1"]),
    )
    runner._update_seq_lens_cpu(sched_r1, ["r1"])
    assert runner.num_computed_tokens_event.sync_count == 0
    assert runner.input_buffers.seq_lens_cpu[0].item() == 8
    runner.execute_model_state = _make_state(["r1"], 0, None)
    runner.sample_tokens(None)
    assert copy_calls[0] == 1

    # 4. Mixed step with pending r0 + non-pending r1 syncs ONLY r0 (15), preserving r1's fresh count (8).
    runner.req_states.num_computed_tokens_cpu[2] = 16
    runner.req_states.num_computed_tokens_cpu[5] = 8
    sched_mixed = SimpleNamespace(
        num_scheduled_tokens={"r0": 2, "r1": 4},
        scheduled_cached_reqs=SimpleNamespace(req_ids=["r0", "r1"]),
    )
    runner._update_seq_lens_cpu(sched_mixed, ["r0", "r1"])
    assert runner.num_computed_tokens_event.sync_count == 1
    assert runner.req_states.num_computed_tokens_cpu[2].item() == 15
    assert runner.req_states.num_computed_tokens_cpu[5].item() == 8
    assert runner.input_buffers.seq_lens_cpu[0].item() == 17
    assert runner.input_buffers.seq_lens_cpu[1].item() == 12
    assert runner._pending_spec_cpu_sync_reqs == set()

    # 5. _collect_step_draft_req_ids covers per_req=None fallback and pcp_manager.global_batch.
    runner.execute_model_state = _make_state(["r0", "r1"], 1, None)
    assert runner._collect_step_draft_req_ids(runner.execute_model_state) == {"r0", "r1"}
    runner.pcp_manager = SimpleNamespace(
        global_batch=SimpleNamespace(req_ids=["r1"], num_draft_tokens=1, num_draft_tokens_per_req=[1])
    )
    assert runner._collect_step_draft_req_ids(runner.execute_model_state) == {"r1"}
    runner.pcp_manager = None

    # 6. finish_requests (finished + preempted) and add_requests clear stale pending IDs (via monkeypatch).
    runner._pending_spec_cpu_sync_reqs = {"r0", "r1", "r2"}
    monkeypatch.setattr(GPUModelRunner, "finish_requests", lambda self, s: None)
    monkeypatch.setattr(GPUModelRunner, "add_requests", lambda self, s: None)
    runner.finish_requests(SimpleNamespace(finished_req_ids={"r0"}, preempted_req_ids={"r1"}))
    assert runner._pending_spec_cpu_sync_reqs == {"r2"}
    runner.add_requests(SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="r2")]))
    assert runner._pending_spec_cpu_sync_reqs == set()

    # 7. PP > 1 conservatively keeps synchronization enabled even when pending is empty.
    runner.use_pp = True
    sched_r0 = SimpleNamespace(
        num_scheduled_tokens={"r0": 2},
        scheduled_cached_reqs=SimpleNamespace(req_ids=["r0"]),
    )
    runner._update_seq_lens_cpu(sched_r0, ["r0"])
    assert runner.num_computed_tokens_event.sync_count == 2


def test_execute_model_and_sample_tokens_prefill_zos_lifecycle_and_retirement(monkeypatch, npu_stream_env):
    runner = _make_prepare_runner(enable_zos=True)
    runner.is_pooling_model = False
    runner.is_last_pp_rank = True
    runner.debugger = None
    runner._debugger_started = False
    runner.kvpp = SimpleNamespace(complete_forward=lambda: None)
    runner.model_state = SimpleNamespace(
        kvpp_is_dummy_run=False,
        finish_execution=MagicMock(),
        num_new_sampled_tokens_per_step=1,
    )
    runner.prompt_logprobs_worker = None
    runner.execute_model_state = None
    runner.dcp_size = 1
    monkeypatch.setattr(runner_mod, "has_kv_transfer_group", lambda: False)
    monkeypatch.setattr(runner_mod, "should_skip_allreduce_across_dp_group", lambda _cfg: False)
    monkeypatch.setattr(runner_mod, "lmhead_tp_enable", lambda: False)
    monkeypatch.setattr(runner_mod, "d2h_retire", lambda *a, **kw: None)
    monkeypatch.setattr(runner_mod, "d2h_record_source_ready", lambda *a, **kw: None)
    monkeypatch.setattr(runner, "_maybe_send_draft_kv", lambda *a, **kw: None)

    stager = runner._prefill_zos
    assert stager is not None
    retire_calls = [0]
    orig_retire = stager.retire_active_step

    def tracked_retire():
        retire_calls[0] += 1
        orig_retire()

    monkeypatch.setattr(stager, "retire_active_step", tracked_retire)
    seen_active: list[bool] = []
    sched = SimpleNamespace(total_num_scheduled_tokens=4, num_scheduled_tokens={"r0": 4})

    # 1. dummy_run / is_profile / graph capture / PP>1 never activate step_scope and stamp external epoch.
    def _record_active(self, *a, **kw):
        seen_active.append(patch_uva.get_active_h2d_stager() is stager)
        return None

    monkeypatch.setattr(GPUModelRunner, "execute_model", _record_active)
    runner.execute_model(sched, dummy_run=True)
    assert stager._external_epoch == 1
    assert stager._external_consumer_event is not None
    runner.execute_model(sched, is_profile=True)
    assert stager._external_epoch == 2
    npu_stream_env.capturing[0] = True
    runner.execute_model(sched)
    npu_stream_env.capturing[0] = False
    assert stager._external_epoch == 3
    assert stager._external_consumer_event is None
    runner.use_pp = True
    runner.execute_model(sched)
    runner.use_pp = False
    assert seen_active == [False, False, False, False]
    assert retire_calls[0] == 0

    # 2. Normal step keeps active slot until sample_tokens finishes (and retires even on error).
    seen_active.clear()
    runner.execute_model(sched)
    assert seen_active == [True]
    assert patch_uva.get_active_h2d_stager() is None
    assert retire_calls[0] == 0

    runner.execute_model_state = ExecuteModelState(
        input_batch=SimpleNamespace(req_ids=["r0"], num_draft_tokens=0, num_draft_tokens_per_req=None),
        attn_metadata=None,
        slot_mappings_by_layer=None,
        hidden_states=None,
        aux_hidden_states=None,
        dp_sync_state=None,
        finished_req_ids=set(),
        ec_connector_output=None,
        cudagraph_stats=None,
        num_spec_tokens_to_schedule=0,
    )
    monkeypatch.setattr(GPUModelRunner, "sample_tokens", lambda self, _g: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        runner.sample_tokens(None)
    assert runner._current_step_draft_req_ids is None
    assert retire_calls[0] == 1

    # 3. Non-last PP pooling & forward failure retire inside execute_model.
    runner.is_pooling_model = True
    monkeypatch.setattr(GPUModelRunner, "execute_model", lambda self, *a, **kw: IntermediateTensors({}))
    runner.execute_model(sched)
    assert retire_calls[0] == 2

    runner.is_pooling_model = False
    monkeypatch.setattr(
        GPUModelRunner,
        "execute_model",
        lambda self, *a, **kw: (_ for _ in ()).throw(ValueError("err")),
    )
    with pytest.raises(ValueError, match="err"):
        runner.execute_model(sched)
    assert retire_calls[0] == 3

    # 4. pool() retires active step even on error, and shutdown() closes stager & retires pending DMAs.
    monkeypatch.setattr(GPUModelRunner, "pool", lambda self: (_ for _ in ()).throw(RuntimeError("pool-err")))
    with pytest.raises(RuntimeError, match="pool-err"):
        runner.pool()
    assert retire_calls[0] == 4

    with stager.step_scope():
        stager.stage_arrays([np.array([1, 2], dtype=np.int32)], [torch.int32])
    assert stager._slots[0].dma_done_pending is True
    runner.model = SimpleNamespace(modules=lambda: ())
    runner._shared_engram_parent_stopped = True
    runner.shutdown()
    assert stager._slots == []


def test_prefill_zos_idle_retire_event_ring_reuse_and_full_decode_bypass(monkeypatch, cpu_uva_env):
    stager = AsyncH2DBatchStager(torch.device("cpu"), max_concurrency=2)
    pool = buffer_utils.UvaBufferPool(4, torch.int32, max_concurrency=2)
    ring_size = len(stager._consumer_event_ring)
    assert ring_size == stager.max_concurrency + 2

    # 1. Idle step_scope cycles without staging/UVA flushes perform 0 Event allocs and 0 stream calls.
    events_after_init = len(cpu_uva_env.events)
    cpu_uva_env.trace.clear()
    for _ in range(5):
        with stager.step_scope():
            pass
        stager.retire_active_step()
    assert len(cpu_uva_env.events) == events_after_init
    assert cpu_uva_env.trace == []

    # 2. Active steps wrap the pre-allocated consumer-event ring multiple times with 0 new Event allocs
    #    after each pool buffer allocates its one-time _owned_dma_event.
    for step in range(2):
        with stager.step_scope():
            pool.copy_to_uva(np.array([step, step + 1], dtype=np.int32))
        stager.retire_active_step()
    events_steady = len(cpu_uva_env.events)
    seen_consumer_events: list[Any] = []
    for step in range(ring_size * 2 + 1):
        with stager.step_scope():
            pool.copy_to_uva(np.array([step, step + 1], dtype=np.int32))
        stager.retire_active_step()
        seen_consumer_events.append(stager._last_step_consumer_event)
    assert len(cpu_uva_env.events) == events_steady
    assert set(seen_consumer_events) == set(stager._consumer_event_ring)

    ring_names = [evt.name for evt in stager._consumer_event_ring]
    cpu_uva_env.trace.clear()
    stager.close()
    for name in ring_names:
        assert ("host", "sync", name) in cpu_uva_env.trace
    assert stager._consumer_event_ring == []

    # 3. FULL_DECODE_ONLY pure decode steps bypass step_scope() & UVA offload at zero NPU/event cost,
    #    while prefill/chunked-prefill steps activate step_scope() and fence safely on return.
    runner = _make_prepare_runner(enable_zos=True)
    runner.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    runner.is_pooling_model = False
    runner.is_last_pp_rank = True
    runner.debugger = None
    runner._debugger_started = False
    runner.kvpp = SimpleNamespace(complete_forward=lambda: None)
    runner.model_state = SimpleNamespace(
        kvpp_is_dummy_run=False,
        finish_execution=MagicMock(),
        num_new_sampled_tokens_per_step=1,
    )
    runner.prompt_logprobs_worker = None
    runner.execute_model_state = None
    runner.dcp_size = 1
    monkeypatch.setattr(runner_mod, "has_kv_transfer_group", lambda: False)
    monkeypatch.setattr(runner_mod, "should_skip_allreduce_across_dp_group", lambda _cfg: False)
    monkeypatch.setattr(runner_mod, "lmhead_tp_enable", lambda: False)
    monkeypatch.setattr(runner_mod, "d2h_retire", lambda *a, **kw: None)
    monkeypatch.setattr(runner, "_maybe_send_draft_kv", lambda *a, **kw: None)

    backed = buffer_utils.UvaBackedTensor(4, torch.int32, max_concurrency=2)
    step_active_log: list[bool] = []
    capture_checks = [0]
    orig_is_capturing = torch.npu.is_current_stream_capturing

    def _counting_capturing():
        capture_checks[0] += 1
        return orig_is_capturing()

    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", _counting_capturing)

    def _fake_exec(self, _sched, *a, **kw):
        step_active_log.append(patch_uva.get_active_h2d_stager() is self._prefill_zos)
        backed.np[:2] = [1, 2]
        backed.copy_to_uva(2)
        return None

    monkeypatch.setattr(GPUModelRunner, "execute_model", _fake_exec)

    # Prefill step (new request): activates step_scope() and offloads UVA flush onto h2d_stream.
    prefill_sched = SimpleNamespace(
        total_num_scheduled_tokens=8,
        num_scheduled_tokens={"r0": 8},
        scheduled_new_reqs=[SimpleNamespace(req_id="r0")],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
        scheduled_spec_decode_tokens={},
    )
    runner.execute_model(prefill_sched)
    assert runner._prefill_zos is not None
    runner._prefill_zos.retire_active_step()
    assert step_active_log == [True]

    # Pure FULL-graph decode step: bypasses step_scope(), zero h2d offload, zero Event alloc/record, zero capture check.
    decode_sched = SimpleNamespace(
        total_num_scheduled_tokens=1,
        num_scheduled_tokens={"r0": 1},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=["r0"], num_computed_tokens=[16]),
        scheduled_spec_decode_tokens={},
    )
    cpu_uva_env.trace.clear()
    events_before_decode = len(cpu_uva_env.events)
    capture_checks[0] = 0
    runner.execute_model(decode_sched)
    runner._prefill_zos.retire_active_step()
    assert step_active_log == [True, False]
    assert len(cpu_uva_env.events) == events_before_decode
    assert capture_checks[0] == 0
    assert cpu_uva_env.trace == []

    # Chunked-prefill continuation (computed=8 < prefill_len=16, 2 new tokens): re-activates step_scope() safely.
    chunk_sched = SimpleNamespace(
        total_num_scheduled_tokens=2,
        num_scheduled_tokens={"r0": 2},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=["r0"], num_computed_tokens=[8]),
        scheduled_spec_decode_tokens={},
    )
    cpu_uva_env.trace.clear()
    runner.execute_model(chunk_sched)
    assert step_active_log == [True, False, True]
    assert (runner._prefill_zos.h2d_stream.name, "wait_stream", "compute") in cpu_uva_env.trace
    runner._prefill_zos.close()


def test_prefill_zos_fused_staged_writer_coalescing(monkeypatch, cpu_uva_env):
    stager = AsyncH2DBatchStager(torch.device("cpu"), max_concurrency=2)

    class _FakeKernel:
        def __getitem__(self, _grid):
            return lambda *args, **kwargs: cpu_uva_env.trace.append(("compute", "kernel", "_apply_write_kernel"))

    monkeypatch.setattr(buffer_utils, "_apply_write_kernel", _FakeKernel())
    t0 = buffer_utils.StagedWriteTensor((4, 8), torch.int32, device=torch.device("cpu"), max_concurrency=2)
    t1 = buffer_utils.StagedWriteTensor((4, 8), torch.int32, device=torch.device("cpu"), max_concurrency=2)
    writer = buffer_utils.FusedStagedWriter(torch.device("cpu"), max_writes=8, max_concurrency=2)
    ptrs = torch.zeros(2, dtype=torch.int64)
    strides = torch.tensor([8, 8], dtype=torch.int64)

    for step in range(3):
        t0.stage_write(0, 0, [step + 1, step + 2])
        t1.stage_write(1, 0, [step + 3])
        cpu_uva_env.trace.clear()
        with stager.step_scope():
            writer.apply([t0, t1], ptrs, strides)
        stager.retire_active_step()
        assert sum(1 for ev in cpu_uva_env.trace if ev == ("enter", "h2d-0")) == 5
        assert sum(1 for ev in cpu_uva_env.trace if ev[0] == "h2d-0" and ev[1] == "record") == 1
        wait_indices = [i for i, ev in enumerate(cpu_uva_env.trace) if ev[0] == "compute" and ev[1] == "wait_event"]
        kernel_idx = cpu_uva_env.trace.index(("compute", "kernel", "_apply_write_kernel"))
        assert len(wait_indices) == 1 and wait_indices[0] < kernel_idx
        assert ("record_stream", "h2d-0") not in cpu_uva_env.trace
    # On step 2 (steady-state slot 0 reuse), consumer wait_event is deduplicated to 1 across all 5 pools.
    assert sum(1 for ev in cpu_uva_env.trace if ev[0] == "h2d-0" and ev[1] == "wait_event") == 1
    stager.close()


def test_worker_v2_utils_and_model_runner_fresh_import_without_patch_worker():
    repo_root = Path(__file__).resolve().parents[4]
    code = "\n".join(
        [
            "import importlib.util, sys, types",
            "from unittest.mock import MagicMock",
            f"sys.path.insert(0, {str(repo_root)!r})",
            "def _stub(name, is_pkg=False):",
            "    mod = types.ModuleType(name)",
            "    mod.__spec__ = importlib.util.spec_from_loader(name, loader=None)",
            "    if is_pkg:",
            "        mod.__path__ = []",
            "    mod.__getattr__ = lambda _attr: MagicMock()",
            "    sys.modules.setdefault(name, mod)",
            "    return mod",
            "tr = MagicMock()",
            "tr.driver.active.utils.get_device_properties.return_value = {'num_aic': 8, 'num_vectorcore': 8}",
            "sys.modules.setdefault('triton.runtime', tr)",
            "tn = _stub('torch_npu', True)",
            "tn.npu = MagicMock()",
            "tn._C = MagicMock()",
            "tn.npu_fusion_attention = MagicMock()",
            "tn.npu_format_cast = MagicMock()",
            "sys.modules.setdefault('torch_npu._C', tn._C)",
            "sys.modules.setdefault('torch_npu._C._distributed_c10d', tn._C._distributed_c10d)",
            "_stub('torch_npu.op_plugin', True)",
            "_stub('torch_npu.op_plugin.atb', True)",
            "_stub('torch_npu.op_plugin.atb._atb_ops')",
            "_stub('torch_npu.profiler')",
            "_stub('acl', True)",
            "_stub('acl.rt')",
            "_stub('fla_npu', True)",
            "_stub('fla_npu.ops', True)",
            "_stub('fla_npu.ops.ascendc')",
            "_stub('mooncake.engine')",
            "bi = _stub('vllm_ascend._build_info')",
            "bi.__device_type__ = 'A2'",
            "import torch",
            "torch.npu = getattr(torch, 'npu', MagicMock())",
            "torch.npu.is_available = MagicMock(return_value=False)",
            "torch.npu.get_device_name = MagicMock(return_value='Ascend910B')",
            "sys.modules.setdefault('torch.npu', torch.npu)",
            "assert 'vllm_ascend.patch.worker' not in sys.modules",
            "import vllm_ascend.worker.v2.utils as utils_mod",
            "assert hasattr(utils_mod, 'communicator_switch')",
            "assert hasattr(utils_mod, 'AsyncH2DBatchStager')",
            "assert 'vllm_ascend.patch.worker' not in sys.modules",
            "import vllm_ascend.worker.v2.model_runner as runner_mod",
            "assert hasattr(runner_mod, 'NPUModelRunner')",
            "assert 'vllm_ascend.patch.worker' not in sys.modules",
            "import vllm_ascend.patch.worker.patch_uva as patch_uva",
            "assert hasattr(patch_uva, 'get_active_h2d_stager')",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Fresh import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
