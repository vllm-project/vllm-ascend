# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import Future
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import vllm_ascend.ops  # noqa: F401  # Register ops before Engram imports device_op.
from vllm_ascend.models.deepseek_v41.engram.ssd import unified_runtime as runtime_mod


@pytest.mark.parametrize(
    ("peers", "rank", "tp_size", "group_supplied", "drain_fails"),
    [
        (1, 0, 1, False, False),
        (1, 0, 2, True, False),
        (4, 0, 2, True, False),
        (4, 3, 2, True, False),
        pytest.param(1, 0, 1, False, True, id="undrained-reader-at-startup"),
    ],
)
def test_one_directory_and_reader_per_tp_position(monkeypatch, peers, rank, tp_size, group_supplied, drain_fails):
    group = SimpleNamespace(world_size=peers, rank_in_group=rank, cpu_group=object()) if group_supplied else None
    startup_group = group if peers > 1 else None
    tp_rank = tp_size - 1
    cfg = SimpleNamespace(
        shared_layout=Mock(return_value=Mock(window_rows=2, participants=peers, resident_bytes=1024)),
        io_cpus_for_rank=Mock(return_value=[]),
        table_paths=["rows.bin"],
        threads_per_disk=2,
        queue_depth=2,
        io_setup_events=4,
        total_host_budget_bytes=8 << 20,
        prefill_lookahead=False,
        force_full_read=False,
    )
    layers = [
        SimpleNamespace(layer_id=layer_id, packed_global_base=b, logical_rows=8, codes_dtype="I8")
        for layer_id, b in ((1, 0), (14, 8))
    ]
    bounds = [(0, 8), (8, 16)]
    manifest = SimpleNamespace(specs=layers, row_bytes=288, intervals=lambda: bounds)
    directory, planes, engine = Mock(rank=rank, capacity=12), Mock(), Mock()
    planes.numpy_views.return_value = (object(), object())
    make_directory, make_planes, make_engine = (Mock(return_value=x) for x in (directory, planes, engine))
    monkeypatch.setattr(runtime_mod, "SharedDirectory", make_directory)
    monkeypatch.setattr(runtime_mod, "SSDPlanes", make_planes)
    monkeypatch.setattr(runtime_mod, "SSDFillEngine", make_engine)
    monkeypatch.setattr(runtime_mod, "_Bank", Mock())
    monkeypatch.setattr(torch.npu, "Stream", Mock())
    monkeypatch.setattr(torch.npu, "set_device", Mock())
    monkeypatch.setattr(torch.npu, "current_device", Mock())
    broadcast = Mock()
    monkeypatch.setattr(runtime_mod.dist, "get_global_rank", Mock(return_value=0))
    monkeypatch.setattr(runtime_mod.dist, "broadcast_object_list", broadcast)

    kwargs = dict(
        device="cpu",
        num_layers=2,
        total_hash_cols=tp_size,
        col_count=1,
        col_start=tp_rank,
        max_tokens=2,
        tp_size=tp_size,
        local_rank=rank * tp_size + tp_rank,
        local_world_size=peers * tp_size,
        group=group,
    )
    if drain_fails:
        monkeypatch.setattr(torch.npu, "current_device", Mock(side_effect=RuntimeError("producer setup failed")))
        directory.close.side_effect = RuntimeError("reader has not drained")
        with pytest.raises(RuntimeError, match="reader has not drained"):
            runtime_mod.UnifiedEngramSSDRuntime(cfg, manifest, **kwargs)
        engine.close.assert_not_called()
        planes.close.assert_not_called()
        return
    rt = runtime_mod.UnifiedEngramSSDRuntime(cfg, manifest, **kwargs)
    try:
        cfg.shared_layout.assert_called_once_with(288, participants=peers, rank_query_rows=2, prefetch_query_rows=0)
        make_directory.assert_called_once_with(cfg.shared_layout.return_value, bounds, group=startup_group)
        make_planes.assert_called_once_with(12, "cpu", group=startup_group, codes_dtype=torch.int8)
        assert broadcast.call_count == int(peers > 1)
        if rank == 0:
            cfg.io_cpus_for_rank.assert_called_once_with(tp_rank, tp_size)
            make_engine.assert_called_once()
            directory.start_reader.assert_called_once_with(engine, *planes.numpy_views.return_value)
        else:
            make_engine.assert_not_called()
            directory.start_reader.assert_not_called()
    finally:
        rt.close()


@pytest.mark.parametrize("local_count", [0, 1, 3, 5])
def test_short_rank_joins_every_remote_window(monkeypatch, local_count):
    rt = object.__new__(runtime_mod.UnifiedEngramSSDRuntime)
    rt._generation = 7
    rt.window = 2
    rt.cfg = SimpleNamespace(force_full_read=False)
    rt.layer_ids = (1, 14)
    rt.capacity = 100
    rt.planes = SimpleNamespace(codes=None, scales=None)
    rt._stream = Mock()
    host_slots = torch.empty((2, 2), dtype=torch.int32)
    rt._banks = [
        SimpleNamespace(
            host_rows=torch.arange(2 * local_count, dtype=torch.int32),
            slots=torch.empty_like(host_slots),
            host_slots=host_slots,
            slot_arrays=host_slots.numpy(),
        )
    ]
    monkeypatch.setattr(torch.npu, "Event", Mock)
    monkeypatch.setattr(torch.npu, "stream", lambda _: nullcontext())
    gather = Mock()
    monkeypatch.setattr(runtime_mod, "gather_dequantize_host_uva", gather)
    rt.directory = Mock()
    posts = []

    def reserve(bank, layer, generation, rows, slots, *, window, channel, force_full_reads):
        assert (bank, generation, channel, force_full_reads) == (0, 8, 0, False)
        np.copyto(slots, rows)
        return (layer, window, len(rows))

    ready = (Future(), Future())

    def publish(lease, *, total_count, wants_prefetch):
        layer, window, _ = lease
        assert total_count == local_count and not wants_prefetch
        posts.append(lease)
        if layer == 1 or window >= max(1, (local_count + 1) // 2):
            assert ready[0].done()  # Local L1 is independent of remaining remote windows.
        return 5, True  # Another rank has three windows and a next chunk.

    rt.directory.reserve.side_effect = reserve
    rt.directory.publish.side_effect = publish
    outputs = {layer: torch.empty((local_count, 256)) for layer in rt.layer_ids}
    assert rt._produce(0, local_count, outputs, None, ready, None, False, False)
    assert posts == [(layer_id, w, max(0, min(2, local_count - 2 * w))) for layer_id in (0, 1) for w in range(3)]
    assert gather.call_count == 2 * ((local_count + 1) // 2)
    assert rt.directory.retire.call_count == 6
    assert all(future.done() for future in ready)


def test_idle_rank_skips_unsynchronized_startup():
    rt = object.__new__(runtime_mod.UnifiedEngramSSDRuntime)
    rt._active = None
    rt._epoch_fn = Mock(side_effect=[0, 1])
    rt._queue_empty = Mock()
    rt.prepare_idle()
    rt._queue_empty.assert_not_called()
    rt.prepare_idle()
    rt._queue_empty.assert_called_once_with(0)
    assert rt._active is rt._queue_empty.return_value


def test_prefetch_hit_joins_demand_and_optional_empty_round(monkeypatch):
    rt = object.__new__(runtime_mod.UnifiedEngramSSDRuntime)
    rt._active = rt._staging = rt._empty_spec = None
    rt._banks = [SimpleNamespace(reader_done=None), SimpleNamespace(reader_done=None)]
    pending = SimpleNamespace(
        key=("request", 9),
        lookup=Mock(bank=1),
        inputs={"engram_lookups": {1: Mock(), 14: Mock()}, "engram_mask": Mock()},
    )
    rt._pending = pending
    demand, empty_spec = Mock(), Mock()
    demand.producer.result.return_value = True  # Another rank predicted the next chunk.
    rt._queue_empty = Mock(side_effect=[demand, empty_spec])
    monkeypatch.setattr(torch.npu, "current_stream", Mock())
    monkeypatch.setattr(torch.npu, "Event", Mock)
    assert rt.take_prefill(pending.key) is pending.inputs
    assert rt._active.ready is pending.lookup.ready
    assert rt._active.producer is demand.producer
    rt.finish_execution()
    assert rt._queue_empty.call_args_list[0].args == (1,)
    assert rt._queue_empty.call_args_list[1].args == (0,)
    assert rt._queue_empty.call_args_list[1].kwargs == {"speculative": True}
    assert rt._empty_spec is empty_spec.producer
    assert rt.take_prefill(None) is None
    empty_spec.producer.result.assert_called_once_with()


def test_cancelled_prediction_drains_before_reusing_its_bank():
    rt = object.__new__(runtime_mod.UnifiedEngramSSDRuntime)
    rt._active = rt._staging = rt._empty_spec = None
    pending = rt._pending = SimpleNamespace(key=("old_request", 8), lookup=Mock())
    assert rt.take_prefill(("new_request", 0), wants_prefetch=True) is None
    pending.lookup.producer.result.assert_called_once_with()
    assert rt._pending is None and rt._active is None and rt._wants_prefetch


def test_discarded_prediction_reports_shared_reader_failure():
    rt = object.__new__(runtime_mod.UnifiedEngramSSDRuntime)
    rt._active = rt._staging = rt._empty_spec = None
    producer = Future()
    producer.set_exception(RuntimeError("shared reader failed"))
    rt._pending = SimpleNamespace(key=("old_request", 8), lookup=SimpleNamespace(producer=producer))
    with pytest.raises(RuntimeError, match="shared reader failed"):
        rt.take_prefill(("new_request", 0))
    assert rt._pending is None


@pytest.mark.parametrize("timeout", [float("nan"), float("inf")])
def test_activation_timeout_is_finite_before_contacting_workers(monkeypatch, timeout):
    from vllm_ascend import engram_ssd_activation as activation

    barrier = Mock()
    executor = Mock()
    monkeypatch.setattr(activation.dist, "barrier", barrier)
    with pytest.raises(ValueError, match="finite"):
        activation.activate_workers(executor, dp_group=object(), worker_count=1, timeout_s=timeout)
    barrier.assert_not_called()
    executor.collective_rpc.assert_not_called()
