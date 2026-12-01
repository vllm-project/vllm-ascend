import ctypes
from unittest.mock import Mock

import pytest
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import torch

from vllm_ascend.expert_offload import cpu_moe_calibration as calibration
from tests.ut.expert_offload.reference_transfer_policy import HostTransferPolicy


def test_cpu_microbenchmark_runs_single_and_repeated_routes(monkeypatch):
    calls = []
    clock = 0

    class UnpinnedTorch:
        def __getattr__(self, name):
            value = getattr(torch, name)
            if name not in ("empty", "full", "zeros"):
                return value

            def allocate(*args, pin_memory=False, **kwargs):
                return value(*args, **kwargs)

            return allocate

    class Probe:
        def __init__(self, pool, layer, hidden, intermediate, topk, capacity, pointers):
            assert capacity == 2
            assert pointers == [[17]]

        def forward_task(self, count, k, ids, weights, hidden, output, incremental):
            return count, k, ids

    def submit(task):
        nonlocal clock
        count, k, ids = task
        tokens = ctypes.c_int32.from_address(count).value
        routes = (ctypes.c_int64 * (tokens * k)).from_address(ids)
        assert all(routes[row * k] == routes[0] and routes[row * k + 1] == -1 for row in range(tokens))
        calls.append(tokens)
        clock += 100_000 if tokens == 1 else 120_000

    fake_kt = SimpleNamespace(kt_kernel_ext=SimpleNamespace(moe=SimpleNamespace(NZMOE=Probe)))
    monkeypatch.setitem(sys.modules, "kt_kernel", fake_kt)
    monkeypatch.setattr(calibration, "torch", UnpinnedTorch())
    monkeypatch.setattr(calibration, "perf_counter_ns", lambda: clock)
    backend = SimpleNamespace(
        config=SimpleNamespace(layer_idx=0, hidden_size=32, intermediate_size=32, top_k=2),
        _wrapper=SimpleNamespace(
            cpu_infer=SimpleNamespace(backend_=object(), submit=submit, sync=lambda _: None),
            moe=SimpleNamespace(weight_pointers=lambda: [[17]]),
        ),
    )

    assert calibration._measure_cpu(backend, expert_count=4) == (100_000, 120_000)
    assert calls.count(1) == calls.count(2) == calibration._SAMPLES + 2


def test_copy_microbenchmark_keeps_resident_destinations_untouched(monkeypatch):
    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self, stream):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, end):
            return 0.15

    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=Event, stream=lambda _: nullcontext()), raising=False)
    sources = [torch.full((8,), i + 1, dtype=torch.uint8) for i in range(4)]
    resident = torch.zeros(8, dtype=torch.uint8)
    plan = SimpleNamespace(
        fields=[
            ((source.untyped_storage(),), (resident.untyped_storage(),), (8,), name)
            for source, name in zip(sources, ("w13", "w2", "scale13", "scale2"))
        ],
    )

    def copy_batch(tasks):
        assert [task.nbytes for task in tasks] == [8, 8, 8, 8]
        for task, source in zip(tasks, sources):
            assert task.source.data_ptr() == source.data_ptr()
            assert task.destination.data_ptr() != resident.data_ptr()
            task.destination.copy_(task.source)

    transport = SimpleNamespace(copy_batch=copy_batch)
    assert calibration._measure_copy(plan, transport, object(), "cpu", expert_count=1) == 150_000
    assert torch.count_nonzero(resident) == 0


def test_duplicate_and_independent_routes_have_different_costs():
    costs = calibration.CpuMoeCosts(100_000, 120_000, 150_000)
    planner = HostTransferPolicy(
        experts=4, slots=2, config=SimpleNamespace(balance_max_transfers=2), costs=costs,
    )
    assert planner.plan([[2], [2]], [[1.0], [1.0]], [-1] * 4).loads == ()
    assert planner.plan([[2], [3]], [[1.0], [1.0]], [-1] * 4).loads == ((0, 2),)


def test_planner_attachments_reuse_only_matching_measured_costs(monkeypatch):
    from vllm_ascend.expert_offload import host_transfer
    from vllm_ascend.expert_offload.cpu_backend import kt_kernel_backend

    make_planner = Mock()
    monkeypatch.setitem(sys.modules, "_vllm_ascend_lrc", SimpleNamespace(NativeHostPlanner=make_planner))
    capturing = False
    monkeypatch.setattr(kt_kernel_backend, "_graph_capture_active", lambda: capturing)
    measure = Mock(side_effect=[calibration.CpuMoeCosts(8000, 12000, 50000),
                                calibration.CpuMoeCosts(15000, 21000, 90000)])
    monkeypatch.setattr(calibration, "calibrate_cpu_moe", measure)
    layers = [SimpleNamespace(log2phy=torch.tensor([0]), idx=i) for i in range(3)]
    plans = {i: SimpleNamespace(fields=[(None, None, [size], "w13")])
             for i, size in enumerate([64, 64, 128])}
    manager = SimpleNamespace(
        moe_layers=layers, _prepared_expert_h2d=plans, _cpu_moe_costs={},
        _prepare_expert_h2d_layer=lambda *_: None, _get_h2d_transport=object,
        _expert_dma_stream=object(), num_total_experts=4, num_device_experts_for_layer=lambda _: 2,
        cache_policy=None, offload_config=SimpleNamespace(cpu_moe=SimpleNamespace(
            startup_affinity=SimpleNamespace(dma_cpu=1), balance_max_transfers=2, balance_npu_fixed_us=0)),
    )

    def attach(i):
        backend = SimpleNamespace(config=SimpleNamespace(
            layer_idx=i, hidden_size=64, intermediate_size=128, top_k=2))
        host_transfer.HostExpertTransfer(manager, layers[i], backend)
        args = make_planner.call_args.args
        return args[3], args[4] - args[3], args[-1]

    assert attach(0) == (8, 50, 4)
    capturing = True
    assert attach(1) == (8, 50, 4)
    with pytest.raises(RuntimeError, match="before graph capture"):
        attach(2)
    assert measure.call_count == 1
    capturing = False
    assert attach(2) == (15, 90, 6)
    assert measure.call_count == 2
