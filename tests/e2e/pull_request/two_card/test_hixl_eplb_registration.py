# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Real HIXL registration/READ regression; no model weights are required."""

import statistics
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu
from torch.multiprocessing.spawn import ProcessExitedException
from vllm.distributed.eplb import rebalance_execute
from vllm.distributed.eplb.eplb_utils import CpuGpuEvent
from vllm.utils.network_utils import get_open_port
from vllm.v1.executor.multiproc_executor import WorkerProc

from vllm_ascend.distributed.eplb import eplb_communicator
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbState
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts, AscendUnquantizedFusedMoEMethod
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_ND,
    ACL_FORMAT_FRACTAL_NZ,
    AscendDeviceType,
    get_ascend_device_type,
    vllm_version_is,
)

_MIB = 1024 * 1024


@pytest.mark.parametrize(
    "first_module",
    ["vllm_ascend.distributed.eplb.eplb_state", "vllm_ascend.ops.fused_moe.routed_experts"],
)
def test_eplb_imports_in_fresh_process(first_module, tmp_path):
    # The worker module contains no application imports before the spawn target.
    script = tmp_path / "check_eplb_imports.py"
    script.write_text(
        textwrap.dedent("""
        import importlib
        import multiprocessing as mp
        import sys

        def check_imports(first_module):
            state_module = "vllm_ascend.distributed.eplb.eplb_state"
            moe_module = "vllm_ascend.ops.fused_moe.routed_experts"
            importlib.import_module(first_module)
            if first_module == state_module:
                assert "vllm_ascend.ops" not in sys.modules, "EPLB state initialized MoE execution"
            importlib.import_module(moe_module if first_module == state_module else state_module)
            import torch
            assert hasattr(torch.ops.vllm, "ascend_eplb_map_to_physical")
            assert hasattr(torch.ops.vllm, "ascend_eplb_record_expert_tokens")

        if __name__ == "__main__":
            worker = mp.get_context("spawn").Process(target=check_imports, args=(sys.argv[1],))
            worker.start()
            worker.join(90)
            if worker.is_alive():
                worker.terminate()
                worker.join()
                raise RuntimeError("spawn import timed out")
            sys.exit(worker.exitcode)
        """),
        encoding="utf-8",
    )
    result = subprocess.run([sys.executable, str(script), first_module], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def _migrate(communicator, buffers, rank: int) -> None:
    communicator.set_stream(None)
    communicator.set_transfer_context(np.arange(4), layer_idx=0)
    communicator.add_recv([tensor[0] for tensor in buffers], src_rank=1 - rank, expert_id=3 - 2 * rank)
    communicator.execute()


def _stacked_nz_worker(rank: int, port: int, dtype: torch.dtype) -> None:
    torch.npu.set_device(rank)
    # Install the Ascend writeback adapter in each spawned worker.
    import vllm_ascend.patch.platform.patch_eplb  # noqa: F401

    torch_npu.npu.config.allow_internal_format = True
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2, timeout=timedelta(seconds=300)
    )
    slots = 9
    # Vary both the expert and the position within each matrix using values exact in both dtypes.
    reference = (torch.arange(2 * slots * 32 * 64).reshape(2, slots, 32, 64) % 251).to(dtype)
    layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.local_num_experts = slots
    layer.quant_method = AscendUnquantizedFusedMoEMethod.__new__(AscendUnquantizedFusedMoEMethod)
    layer.w13_weight = torch_npu.npu_format_cast(reference[rank].npu(), ACL_FORMAT_FRACTAL_NZ)
    assert torch_npu.get_npu_format(layer.w13_weight) == ACL_FORMAT_FRACTAL_NZ
    weights = list(layer.get_expert_weights())
    # A whole-stack copy from the zero-offset slot would overwrite retained experts with the sentinel.
    buffers = [torch.empty_like(w).fill_(-1) for w in weights]
    assert buffers[0].shape == reference[rank].shape
    assert torch_npu.get_npu_format(buffers[0]) == ACL_FORMAT_FRACTAL_NZ
    communicator = eplb_communicator.AscendHixlEplbCommunicator(dist.group.WORLD, [weights], buffers)
    session = eplb_communicator._HixlSession(dist.group.WORLD)
    torch.npu.synchronize()
    session.initialize({"model": communicator})
    try:
        communicator.set_stream(None)
        # Exchange slots 0 and 8 with the peer in reverse order, retaining slots 1 through 7.
        old = np.arange(2 * slots).reshape(2, slots)
        new = old.copy()
        new[:, [0, -1]] = old[::-1, [-1, 0]]
        metadata = rebalance_execute.move_to_buffer(
            slots, old.ravel(), new.ravel(), weights, buffers, None, rank, communicator
        )
        rebalance_execute.move_from_buffer(weights, buffers, metadata, new.ravel(), rank)
        actual = torch_npu.npu_format_cast(layer.w13_weight, ACL_FORMAT_FRACTAL_ND).cpu()
        expected = reference[rank].clone()
        expected[[0, -1]] = reference[1 - rank, [-1, 0]]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        session.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hixl_stacked_nz_expert_writeback(monkeypatch, dtype):
    if not hasattr(rebalance_execute, "copy_rows"):
        pytest.skip("requires vLLM EPLB copy_rows")
    if torch.npu.device_count() < 2:
        pytest.skip("requires two NPU devices")
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    mp.spawn(_stacked_nz_worker, args=(get_open_port(), dtype), nprocs=2, join=True)


def _async_buffer_reuse_worker(rank: int, port: int, use_consumed_event: bool) -> None:
    torch.npu.set_device(rank)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2, timeout=timedelta(seconds=300)
    )
    weights = [[torch.full((2, 1024), rank + offset, dtype=torch.float32).npu()] for offset in (1, 11)]
    buffers = [torch.empty_like(weights[0][0])]
    communicator = eplb_communicator.AscendHixlEplbCommunicator(dist.group.WORLD, weights, buffers)
    session = eplb_communicator._HixlSession(dist.group.WORLD)
    session.initialize({"model": communicator})
    background = torch.npu.Stream()
    consumer = torch.npu.Stream()
    communicator.set_stream(background)

    # Keep the foreground copy queued long enough for a private HIXL stream
    # to overwrite its source unless execute honors the consumed-event wait.
    left = torch.randn(4096, 4096, dtype=torch.float16, device=f"npu:{rank}")
    right = torch.randn_like(left)
    scratch = torch.empty_like(left)
    torch.mm(left, right, out=scratch)
    torch.npu.synchronize()
    delay = torch.npu.NPUGraph()
    with torch.npu.graph(delay):
        for _ in range(256):
            torch.mm(left, right, out=scratch)

    def read_layer(layer: int) -> None:
        communicator.set_transfer_context(np.arange(4), layer_idx=layer)
        communicator.add_recv([buffers[0][0]], src_rank=1 - rank, expert_id=3 - 2 * rank)
        communicator.execute()

    with torch.npu.stream(background):
        read_layer(0)
    torch.npu.synchronize()
    assert torch.all(buffers[0][0].cpu() == 2 - rank)
    consumed = torch.empty_like(buffers[0][0])
    consumed_event = CpuGpuEvent()
    with torch.npu.stream(consumer):
        delay.replay()
        consumed.copy_(buffers[0][0], non_blocking=True)
        consumed_event.record(consumer)
    consumed_event.wait(stream=background)
    if use_consumed_event:
        communicator.set_consumed_event(consumed_event._event)

        def reject_stream_sync():
            raise AssertionError("event-based buffer reuse must not synchronize the background stream")

        communicator.set_stream(SimpleNamespace(synchronize=reject_stream_sync))
        start_transfers = session._start_transfers

        def check_read_dependency(reads):
            assert consumed_event._event.query()
            start_transfers(reads)

        session._start_transfers = check_read_dependency
    try:
        with torch.npu.stream(background):
            read_layer(1)
    finally:
        communicator.set_consumed_event(None)
    torch.npu.synchronize()
    assert torch.all(consumed.cpu() == 2 - rank)
    assert torch.all(buffers[0][0].cpu() == 12 - rank)
    session.close()
    dist.destroy_process_group()


@pytest.mark.parametrize("use_consumed_event", [False, True])
def test_async_read_waits_for_previous_layer_buffer_consumption(monkeypatch, use_consumed_event):
    if torch.npu.device_count() < 2:
        pytest.skip("requires two NPU devices")
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    mp.spawn(_async_buffer_reuse_worker, args=(get_open_port(), use_consumed_event), nprocs=2, join=True)


def _registration_worker(rank: int, port: int) -> None:
    torch.npu.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=300),
    )
    timings = []
    for _ in range(3):
        # Same start, different lengths: the failing log registered 84 MiB
        # and then 86 MiB at the same address. Both views share live storage.
        allocation = torch.full((86 * _MIB // 4,), rank + 1, dtype=torch.float32, device=f"npu:{rank}")
        weights = [allocation[: 84 * _MIB // 4].view(2, -1), allocation.view(2, -1)]
        buffers = [torch.empty_like(tensor) for tensor in weights]
        communicator = eplb_communicator.AscendHixlEplbCommunicator(dist.group.WORLD, [weights], buffers)
        session = eplb_communicator._HixlSession(dist.group.WORLD)
        session.initialize({"model": communicator})
        registered = tuple(session._registered_handles)
        # Grow the allocator, then let it reclaim unused mapped pages while
        # the original expert registrations and connections remain alive.
        extra = torch.empty(128 * _MIB, dtype=torch.uint8, device=f"npu:{rank}")
        del extra
        torch.npu.empty_cache()
        assert tuple(session._registered_handles) == registered

        with ThreadPoolExecutor(max_workers=1) as executor:
            for _ in range(4):
                executor.submit(_migrate, communicator, buffers, rank).result(timeout=300)
                for tensor in buffers:
                    assert torch.all(tensor[0] == 2 - rank).item()
        timings.extend(communicator._eplb_hixl_phase_timings)
        session.close()
        session.close()
        assert not session._storage_refs
        del session, communicator, buffers, weights, allocation
        torch.npu.empty_cache()
    # Exercise the 4000-region boundary on the real backend, including one
    # additional region for the receive buffer.
    region_count = 3999
    # A small allocator prefix can make a 2 MiB view cover two aligned
    # pages; leave another page between views so merging keeps them apart.
    region_spacing = 6 * _MIB
    allocation = torch.empty(region_count * region_spacing // 4, dtype=torch.float32, device=f"npu:{rank}")
    weights = [
        [allocation[offset : offset + 2 * _MIB // 4].view(2, -1)]
        for offset in range(0, allocation.numel(), region_spacing // 4)
    ]
    buffers = [torch.empty_like(weights[0][0])]
    communicator = eplb_communicator.AscendHixlEplbCommunicator(dist.group.WORLD, weights, buffers)
    session = eplb_communicator._HixlSession(dist.group.WORLD)
    session.initialize({"model": communicator})
    assert len(session._registered_handles) == 4000
    session.close()
    del session, communicator, buffers, weights, allocation
    torch.npu.empty_cache()
    if rank == 0:
        print(
            {
                "requests_per_migration": 1,
                "mean_transfer_ms": statistics.mean(t.transfer_ms for t in timings),
            }
        )
    dist.destroy_process_group()


def test_expandable_registration_growth_reclaim_and_rebuild(monkeypatch):
    if torch.npu.device_count() < 2:
        pytest.skip("requires two NPU devices")
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    mp.spawn(_registration_worker, args=(get_open_port(),), nprocs=2, join=True)


class _FailedDeregistration:
    def __init__(self, engine, rank):
        self.engine = engine
        self.rank = rank

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def deregister_mem(self, handle):
        invalid = eplb_communicator._resolve_hixl_module().PARAM_INVALID
        return invalid if self.rank == 0 else self.engine.deregister_mem(handle)


def _failed_close_worker(rank: int, port: int) -> None:
    torch.npu.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=300),
    )
    weights = torch.full((2, 1024), rank + 1, dtype=torch.float32, device=f"npu:{rank}")
    buffers = [torch.empty_like(weights)]
    communicator = eplb_communicator.AscendHixlEplbCommunicator(dist.group.WORLD, [[weights]], buffers)
    session = eplb_communicator._HixlSession(dist.group.WORLD)
    session.initialize({"model": communicator})
    _migrate(communicator, buffers, rank)
    session._engine = _FailedDeregistration(session._engine, rank)
    state: Any = AscendEplbState.__new__(AscendEplbState)
    state._close_error = None
    state._hixl_session = session
    state.async_worker = None
    state.model_states = {"model": SimpleNamespace(communicator=communicator)}
    try:
        state.close()
    except SystemExit:
        # The owner remains intact until the actual subprocess exits. This
        # failure must bypass the upstream RPC loop's `except Exception`.
        assert session._engine is not None
        assert session._storage_refs
        assert state._close_error is not None
        raise
    raise AssertionError("failed deregistration must terminate the worker")


def test_failed_deregistration_terminates_workers(monkeypatch):
    if torch.npu.device_count() < 2:
        pytest.skip("requires two NPU devices")
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    with pytest.raises(ProcessExitedException) as error:
        mp.spawn(_failed_close_worker, args=(get_open_port(),), nprocs=2, join=True)
    assert error.value.exit_code == 1


def _failed_initialization_worker(rank: int, port: int) -> None:
    torch.npu.set_device(rank)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    weights = torch.full((2, 1024), rank + 1, dtype=torch.float32, device=f"npu:{rank}")
    buffers = [torch.empty_like(weights)]
    register = eplb_communicator._HixlSession._register_tensor_segments

    def fail_after_registration(communicator, tensors):
        register(communicator, tensors)
        if rank == 0:
            communicator._engine = _FailedDeregistration(communicator._engine, rank)
            raise RuntimeError("injected initialization failure after real registration")

    eplb_communicator._HixlSession._register_tensor_segments = fail_after_registration

    def rebuild():
        communicator = eplb_communicator.AscendHixlEplbCommunicator(dist.group.WORLD, [[weights]], buffers)
        session = eplb_communicator._HixlSession(dist.group.WORLD)
        session.initialize({"model": communicator})

    def unexpected_response(_output, _call_id=None):
        raise AssertionError("failed rollback must bypass ordinary RPC error handling")

    rpc = SimpleNamespace(worker=SimpleNamespace(rebuild=rebuild), rank=rank, handle_output=unexpected_response)
    payload: tuple[str, tuple[()], dict[str, object], None] = ("rebuild", (), {}, None)
    rpc_request = payload if vllm_version_is("0.35.0") else (1, *payload)
    try:
        WorkerProc._execute_worker_rpc(rpc, rpc_request)
    except SystemExit as error:
        cause = error.__cause__
        assert cause is not None and hasattr(cause, "hixl_session")
        owner = cause.hixl_session
        assert owner._engine is not None
        assert owner._storage_refs
        if rank == 0:
            assert owner._registered_handles
        raise
    raise AssertionError("failed initialization rollback must terminate the worker")


def test_failed_initialization_rollback_terminates_workers_through_rpc(monkeypatch):
    if torch.npu.device_count() < 2:
        pytest.skip("requires two NPU devices")
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    with pytest.raises(ProcessExitedException) as error:
        mp.spawn(_failed_initialization_worker, args=(get_open_port(),), nprocs=2, join=True)
    assert error.value.exit_code == 1


class _TrackingEngine:
    def __init__(self, engine):
        self.engine = engine
        self.regions = []
        self.connections = 0
        self.finalizations = 0

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def register_mem(self, descriptor, mem_type):
        address, size = descriptor.addr, descriptor.len
        assert all(address + size <= start or start + length <= address for start, length in self.regions)
        status, handle = self.engine.register_mem(descriptor, mem_type)
        if status == 0:
            self.regions.append((address, size))
        return status, handle

    def connect(self, *args):
        self.connections += 1
        return self.engine.connect(*args)

    def finalize(self):
        self.finalizations += 1
        return self.engine.finalize()


class _TrackingBinding:
    def __init__(self, binding):
        self.binding = binding
        self.engines = []

    def __getattr__(self, name):
        return getattr(self.binding, name)

    def Hixl(self):
        engine = _TrackingEngine(self.binding.Hixl())
        self.engines.append(engine)
        return engine


def _shared_registration_worker(rank: int, port: int) -> None:
    torch.npu.set_device(rank)
    tracked = _TrackingBinding(eplb_communicator._resolve_hixl_module())
    eplb_communicator._resolve_hixl_module = lambda: tracked
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2, timeout=timedelta(seconds=300)
    )
    # Use distinct ordinary allocator storages and select two whose outward
    # registration ranges overlap. Neither tensor must start on a 2 MiB boundary.
    candidates = [torch.full((2, 16 * 1024), rank + 1, device=f"npu:{rank}") for _ in range(32)]
    alignment = 2 * _MIB
    pairs = [
        (left, right)
        for index, left in enumerate(candidates)
        for right in candidates[index + 1 :]
        if left.data_ptr() // alignment == right.data_ptr() // alignment
        and left.data_ptr() % alignment
        and right.data_ptr() % alignment
    ]
    assert pairs, "allocator did not produce the overlapping aligned ranges required by this regression"
    main_weight, draft_weight = pairs[0]
    assert main_weight.untyped_storage().data_ptr() != draft_weight.untyped_storage().data_ptr()
    draft_weight.fill_(rank + 11)
    buffers = {
        model: [torch.full_like(weight, -7)] for model, weight in (("draft", draft_weight), ("main", main_weight))
    }
    communicators = {
        model: eplb_communicator.AscendHixlEplbCommunicator(dist.group.WORLD, [[weight]], buffers[model])
        for model, weight in (("draft", draft_weight), ("main", main_weight))
    }
    session = eplb_communicator._HixlSession(dist.group.WORLD)
    state: Any = AscendEplbState.__new__(AscendEplbState)
    state._hixl_session = session
    state._close_error = None
    state.async_worker = None
    state.model_states = {key: SimpleNamespace(communicator=value) for key, value in communicators.items()}
    session.initialize(communicators)
    assert len(tracked.engines) == 1
    engine = tracked.engines[0]
    assert engine.connections == 1
    shared_page = main_weight.data_ptr() // alignment * alignment
    assert sum(start <= shared_page < start + length for start, length in engine.regions) == 1
    handles = tuple(session._registered_handles)
    with ThreadPoolExecutor(max_workers=1) as executor:
        for _ in range(8):
            extra = torch.empty(128 * _MIB, dtype=torch.uint8, device=f"npu:{rank}")
            del extra
            torch.npu.empty_cache()
            for model in ("draft", "main"):
                executor.submit(_migrate, communicators[model], buffers[model], rank).result(timeout=300)
                expected = (12 if model == "draft" else 2) - rank
                assert torch.all(buffers[model][0][0] == expected).item()
                assert torch.all(buffers[model][0][1] == -7).item()
            assert tuple(session._registered_handles) == handles
            assert torch.all(main_weight == rank + 1).item()
            assert torch.all(draft_weight == rank + 11).item()
    for tensor in candidates:
        if tensor is not draft_weight:
            assert torch.all(tensor == rank + 1).item()
    timings = [timing for c in communicators.values() for timing in c._eplb_hixl_phase_timings]
    state.close()
    state.close()
    assert engine.finalizations == 1
    assert not session._storage_refs
    if rank == 0:
        print(
            {
                "models": 2,
                "registered_regions": len(engine.regions),
                "registered_bytes": sum(size for _, size in engine.regions),
                "mean_transfer_ms": statistics.mean(t.transfer_ms for t in timings),
            }
        )
    dist.destroy_process_group()


def test_main_and_draft_share_aligned_registration_after_empty_cache(monkeypatch):
    if torch.npu.device_count() < 2:
        pytest.skip("requires two NPU devices")
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    mp.spawn(_shared_registration_worker, args=(get_open_port(),), nprocs=2, join=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("src_rows", "dst_rows", "expected_batches"),
    [
        ([0], [0], 1),
        ([1, 8], [1, 8], 0),
        *[([0], [j], 0) for j in range(1, 9)],
        *[([i], [0], 0) for i in range(1, 9)],
        ([0, 0], [2, 8], 0),
        # Zero appears on both sides but never in the same pair.
        ([0, 8, 8], [7, 0, 2], 0),
        # One bounded batch must also write both duplicates.
        ([0, 0, 0], [0, 2, 8], 1),
    ],
)
def test_stacked_nz_copy_rows(dtype, src_rows, dst_rows, expected_batches):
    """Check local writeback independently of the cross-rank HIXL reads."""
    if not torch.npu.is_available() or get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("requires an A3 NPU")
    if not hasattr(rebalance_execute, "copy_rows"):
        pytest.skip("requires vLLM EPLB copy_rows")

    from vllm_ascend.patch.platform import patch_eplb

    # Each slot and each stack have disjoint values, exact in both dtypes.
    old = (torch.arange(32 * 64).reshape(1, 32, 64) % 12 + 12 * torch.arange(9)[:, None, None]).to(dtype)
    new = old + 128
    expected = old.clone()
    expected[dst_rows] = new[src_rows]

    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    torch.npu.config.allow_internal_format = True
    try:
        dst = torch_npu.npu_format_cast(old.npu(), ACL_FORMAT_FRACTAL_NZ)
        src = torch.empty_like(dst)
        src.copy_(torch_npu.npu_format_cast(new.npu(), ACL_FORMAT_FRACTAL_NZ))
        assert all(torch_npu.get_npu_format(t) == ACL_FORMAT_FRACTAL_NZ for t in (src, dst))
        with patch.object(patch_eplb, "copy_nz_expert_rows", wraps=patch_eplb.copy_nz_expert_rows) as copy:
            rebalance_execute.copy_rows([dst], dst_rows, [src], src_rows)
        assert copy.call_count == expected_batches
        # Read back complete stacks so a slice copy cannot mask collateral writes.
        for tensor, reference in ((dst, expected), (src, new)):
            actual = torch_npu.npu_format_cast(tensor, ACL_FORMAT_FRACTAL_ND).cpu()
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    finally:
        torch.npu.config.allow_internal_format = previous == b"enable"
