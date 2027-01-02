# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
from functools import cached_property
from queue import Queue
from threading import Condition
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, call

import pytest
import torch
from vllm.distributed.utils import StatelessProcessGroup
from vllm.distributed.weight_transfer import m2n_common
from vllm.distributed.weight_transfer.base import ParamMeta, Shard, WeightSource
from vllm.distributed.weight_transfer.factory import WeightTransferEngineFactory, WeightTransferTrainerFactory
from vllm.distributed.weight_transfer.m2n_common import M2NAgreementRejected, M2NLayout, M2NMesh, M2NParamMeta
from vllm.distributed.weight_transfer.m2n_layout import M2NDestination

from vllm_ascend.distributed.device_communicators.pyhccl import HcclSendRecvType, PyHcclCommunicator
from vllm_ascend.distributed.device_communicators.pyhccl_wrapper import HCCLLibrary, hcclDataTypeEnum
from vllm_ascend.distributed.weight_transfer import hccl_m2n_engine, register_engine
from vllm_ascend.distributed.weight_transfer.hccl_m2n_engine import (
    HCCLM2NTrainerInitInfo,
    HCCLM2NTrainerWeightTransferEngine,
    HCCLM2NWeightTransferEngine,
    M2NWeightTransferUpdateInfo,
    _TransferSession,
    _validate_hccl_transfer_plan,
)
from vllm_ascend.distributed.weight_transfer.hccl_m2n_packed import (
    _PackedSlot,
    plan_batches,
    plan_packed_batches,
    transfer_packed_parameters,
)
from vllm_ascend.distributed.weight_transfer.hccl_m2n_transport import (
    TransferPiece,
    plan_rank_transfers,
    transfer_parameter,
)
from vllm_ascend.utils import vllm_version_is


class _MemoryP2P:
    available = True
    disabled = False

    def __init__(self, rank, queues):
        self.rank = rank
        self.queues = queues
        self.device = torch.device("cpu")

    def batch_send_recv(self, buffers, *, send, stream):
        assert len({peer for peer, _ in buffers}) == len(buffers)
        for peer, buffer in buffers:
            assert buffer.is_contiguous()
            if send:
                self.queues[self.rank, peer].put(buffer.clone())
            else:
                data = self.queues[peer, self.rank].get(timeout=5)
                assert data.shape == buffer.shape
                buffer.copy_(data)


class _FakeEvent:
    def __init__(self):
        self.synced = 0

    def synchronize(self):
        self.synced += 1


class _FakeStream:
    def __init__(self, device=None):
        self.device = device
        self.events: list[_FakeEvent] = []
        self.waited_events: list[_FakeEvent] = []
        self.waited_streams: list[Any] = []
        self.synced = 0

    def record_event(self):
        event = _FakeEvent()
        self.events.append(event)
        return event

    def wait_event(self, event):
        self.waited_events.append(event)

    def wait_stream(self, other):
        self.waited_streams.append(other)

    def synchronize(self):
        self.synced += 1


def _patch_fake_npu(monkeypatch):
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            device=lambda _: nullcontext(),
            synchronize=Mock(),
            current_stream=lambda _: _FakeStream(),
            Stream=_FakeStream,
            stream=lambda _: nullcontext(),
        ),
        raising=False,
    )
    monkeypatch.setattr(hccl_m2n_engine, "_require_nd", Mock())


class _MemoryStore:
    """Small thread-safe store for the upstream metadata protocol."""

    def __init__(self):
        self.timeout = timedelta(seconds=5)
        self.condition = Condition()
        self.data = {}

    def set(self, key, value):
        with self.condition:
            self.data[key] = value
            self.condition.notify_all()

    def check(self, keys):
        with self.condition:
            return all(key in self.data for key in keys)

    def get(self, key):
        with self.condition:
            if not self.condition.wait_for(lambda: key in self.data, timeout=5):
                raise TimeoutError(key)
            return self.data[key]


@pytest.mark.parametrize(
    "src_dim,dst_layout,dst_dim",
    [
        (0, M2NLayout(M2NMesh((1, 4), 2), (-1, 0)), 0),
        (0, M2NLayout(M2NMesh((1, 4), 2), (-1, 1)), 1),
        (1, M2NLayout(M2NMesh((1, 4), 2), (-1, 0)), 0),
        (0, M2NLayout(M2NMesh((4, 1), 2), None), None),
    ],
)
def test_reshard_moves_each_piece_to_its_destination(monkeypatch, src_dim, dst_layout, dst_dim):
    _patch_fake_npu(monkeypatch)
    tensor = torch.arange(64).reshape(8, 8)
    source = M2NLayout(M2NMesh((1, 2), 0), (-1, src_dim))
    queues: dict[tuple[int, int], Queue[torch.Tensor]] = {
        (src, dst): Queue() for src in range(2) for dst in range(2, 6)
    }
    stream = _FakeStream()
    for rank, shard in enumerate(tensor.chunk(2, dim=src_dim)):
        pieces = plan_rank_transfers(tuple(tensor.shape), source, dst_layout, rank)
        transfer_parameter(
            cast(Any, _MemoryP2P(rank, queues)), cast(Any, stream), shard, pieces, send=True, keepalive=[]
        )

    expected_shards = [tensor] * 4 if dst_dim is None else tensor.chunk(4, dim=dst_dim)
    for rank, expected in enumerate(expected_shards, start=2):
        pieces = plan_rank_transfers(tuple(tensor.shape), source, dst_layout, rank)
        received = torch.full(expected.shape, -1, dtype=expected.dtype)
        transfer_parameter(
            cast(Any, _MemoryP2P(rank, queues)), cast(Any, stream), received, pieces, send=False, keepalive=[]
        )
        torch.testing.assert_close(received, expected)
    assert all(queue.empty() for queue in queues.values())


def test_replicated_source_selects_one_sender_per_target():
    src = M2NLayout(M2NMesh((2, 1), 0), None)
    dst = M2NLayout(M2NMesh((2, 2), 2), (-1, 1))
    sending = [plan_rank_transfers((4, 8), src, dst, rank) for rank in range(2)]
    assert [len(plan) for plan in sending] == [2, 2]
    for rank in range(2, 6):
        (receive,) = plan_rank_transfers((4, 8), src, dst, rank)
        (send,) = [piece for piece in sending[receive.peer] if piece.peer == rank]
        assert send.local_slice[1] == slice((rank % 2) * 4, (rank % 2 + 1) * 4)
        assert receive.local_slice == (slice(0, 4), slice(0, 4))


@pytest.mark.parametrize("src_dp", [3, 4, 5])
def test_replicated_source_balances_destination_shards_and_replicas(src_dp):
    src = M2NLayout(M2NMesh((src_dp, 2), 0), (-1, 0))
    dst = M2NLayout(M2NMesh((2, 2), src_dp * 2), (-1, 1))
    weight = torch.arange(64).reshape(8, 8)
    totals = [0] * src.mesh.size
    for index in range(src_dp):
        plans = [
            plan_rank_transfers((8, 8), src, dst, rank, param_index=index)
            for rank in range(src.mesh.size + dst.mesh.size)
        ]
        counts = [len(plan) for plan in plans[: src.mesh.size]]
        assert sum(counts) == 8
        assert max(counts) - min(counts) <= 1
        for rank, count in enumerate(counts):
            totals[rank] += count

        for rank, receives in enumerate(plans[src.mesh.size :], start=src.mesh.size):
            assert len(receives) == 2
            received = torch.full((8, 4), -1, dtype=weight.dtype)
            for receive in receives:
                (send,) = [piece for piece in plans[receive.peer] if piece.peer == rank]
                shard = weight.chunk(2, dim=0)[receive.peer % 2]
                received[receive.local_slice] = shard[send.local_slice]
            torch.testing.assert_close(received, weight.chunk(2, dim=1)[rank % 2])
    assert totals == [4] * src.mesh.size


@pytest.mark.parametrize(
    "src_dp,dst_dp,dst_tp,axis,stable,peer_count",
    [
        (4, 4, 2, 0, True, 1),
        (2, 4, 2, 0, True, 2),
        (4, 2, 2, 1, True, 1),
        (4, 1, 2, 0, False, 1),
        (2, 1, 3, 0, False, 2),
    ],
)
def test_sender_rotation_depends_on_intersection_bytes(src_dp, dst_dp, dst_tp, axis, stable, peer_count):
    src = M2NLayout(M2NMesh((src_dp, 2), 0), (-1, 0))
    n = src.mesh.size
    dst = M2NLayout(M2NMesh((dst_dp, dst_tp), n), (-1, axis))
    totals = [0] * n
    peers: set[int] = set()
    first = None
    for step in range(8):
        weight = torch.arange(144).reshape(12, 12) + step
        plans = [plan_rank_transfers((12, 12), src, dst, r, param_index=step) for r in range(n + dst.mesh.size)]
        if first is None:
            first = plans
        elif step == 1:
            assert (plans == first) == stable
        peers.update(piece.peer for piece in plans[0])
        sends = {(r, piece.peer): piece for r in range(n) for piece in plans[r]}
        for r in range(n, len(plans)):
            expected = weight.chunk(dst_tp, dim=axis)[(r - n) % dst_tp]
            received = torch.full_like(expected, -1)
            for piece in plans[r]:
                send = sends.pop((piece.peer, r))
                tile = weight.chunk(2)[piece.peer % 2][send.local_slice]
                totals[piece.peer] += tile.nbytes
                received[piece.local_slice] = tile
            torch.testing.assert_close(received, expected)
        assert not sends
    assert len(peers) == peer_count
    assert len(set(totals)) == 1


def test_mesh_overlap_and_adjacent_ranges():
    src = M2NLayout(M2NMesh((2, 1), 1), None)
    with pytest.raises(ValueError, match="overlap"):
        plan_rank_transfers((4, 4), src, M2NLayout(M2NMesh((2, 1), 2), None), 1)
    assert plan_rank_transfers((4, 4), src, M2NLayout(M2NMesh((2, 1), 3), None), 1)


def test_replicated_source_distributes_load_across_params():
    src = M2NLayout(M2NMesh((4, 1), 0), None)
    dst = M2NLayout(M2NMesh((1, 1), 4), None)
    selected_senders = [plan_rank_transfers((4, 4), src, dst, rank=4, param_index=index)[0].peer for index in range(8)]
    assert selected_senders == [0, 1, 2, 3, 0, 1, 2, 3]
    for index, sender in enumerate(selected_senders):
        for rank in range(4):
            pieces = plan_rank_transfers((4, 4), src, dst, rank=rank, param_index=index)
            assert len(pieces) == (1 if rank == sender else 0)


def test_hccl_batch_uses_element_counts_and_validates_inputs(monkeypatch):
    missing_lib = HCCLLibrary.__new__(HCCLLibrary)
    missing_lib.lib, missing_lib._funcs = SimpleNamespace(), {}
    with pytest.raises(RuntimeError, match="HcclBatchSendRecv"):
        missing_lib.require_batch_send_recv()

    native_batch = Mock(return_value=0)
    library = HCCLLibrary.__new__(HCCLLibrary)
    library.lib, library._funcs = SimpleNamespace(HcclBatchSendRecv=native_batch), {}
    group = PyHcclCommunicator.__new__(PyHcclCommunicator)
    group.available, group.disabled = True, False
    group.rank, group.world_size, group.device = 0, 3, torch.device("cpu")
    group.comm, group.hccl = ctypes.c_void_p(), library

    stream = cast(Any, SimpleNamespace(npu_stream=42, device=group.device))
    group.batch_send_recv([], send=True, stream=stream)
    native_batch.assert_not_called()

    data = torch.zeros((3, 2), dtype=torch.bfloat16)
    foreign_stream = cast(Any, SimpleNamespace(npu_stream=43, device=torch.device("meta")))
    with pytest.raises(ValueError, match="stream must be on the communicator device"):
        group.batch_send_recv([(2, data)], send=True, stream=foreign_stream)
    native_batch.assert_not_called()

    group.batch_send_recv([(2, data)], send=True, stream=stream)
    items, count, _, raw_stream = native_batch.call_args.args
    assert (count, raw_stream.value) == (1, 42)
    assert (items[0].buffer, items[0].count, items[0].remote_rank) == (data.data_ptr(), 6, 2)
    assert (items[0].datatype, items[0].send_recv_type) == (hcclDataTypeEnum.hcclBfloat16, HcclSendRecvType.SEND)

    for bad_buffers, match in [
        ([(0, data)], "Invalid or duplicate"),
        ([(1, data), (1, data)], "Invalid or duplicate"),
        ([(1, data.t())], "nonempty contiguous"),
        ([(1, torch.empty((0, 2)))], "nonempty contiguous"),
    ]:
        with pytest.raises(ValueError, match=match):
            group.batch_send_recv(bad_buffers, send=True, stream=stream)

    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _: stream), raising=False)
    buffers = [(1, data), (2, torch.zeros((4, 2), dtype=torch.bfloat16))]
    group.batch_send_recv(buffers, send=False)
    items, count, _, raw_stream = native_batch.call_args.args
    assert (count, raw_stream.value) == (2, 42)
    for item, (peer, tensor) in zip(items, buffers, strict=True):
        assert item.send_recv_type == HcclSendRecvType.RECV
        assert item.remote_rank == peer
        assert item.buffer == tensor.data_ptr()
        assert item.count == tensor.numel()
        assert item.datatype == hcclDataTypeEnum.hcclBfloat16
    with pytest.raises(TypeError, match="npu_stream"):
        group.batch_send_recv([(1, data)], send=True, stream=cast(Any, object()))

    group.disabled = True
    with pytest.raises(RuntimeError, match="unavailable"):
        group.batch_send_recv([(1, data)], send=True, stream=stream)


def test_transfer_parameter_keepalive_and_sync_on_error(monkeypatch):
    _patch_fake_npu(monkeypatch)
    tensor = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    pieces = plan_rank_transfers((4, 4), M2NLayout(M2NMesh((1, 1), 0), None), M2NLayout(M2NMesh((1, 2), 1), (-1, 1)), 0)
    with pytest.raises(TypeError, match="keepalive"):
        cast(Any, transfer_parameter)(Mock(), _FakeStream(), tensor, pieces, send=True, sync=False)
    keepalive: list[torch.Tensor] = []
    stream = _FakeStream()
    transfer_parameter(
        cast(Any, _MemoryP2P(0, {(0, 1): Queue(), (0, 2): Queue()})),
        cast(Any, stream),
        tensor,
        pieces,
        send=True,
        sync=False,
        keepalive=keepalive,
    )
    assert stream.synced == 0 and len(keepalive) == 3 and keepalive[0] is tensor

    err_stream = _FakeStream()
    with pytest.raises(RuntimeError, match="hccl boom"):
        transfer_parameter(
            Mock(batch_send_recv=Mock(side_effect=RuntimeError("hccl boom"))),
            cast(Any, err_stream),
            tensor,
            pieces,
            send=True,
            sync=True,
            keepalive=keepalive,
        )
    assert err_stream.synced == 1
    failed_sync = Mock(side_effect=RuntimeError("drain failed"))
    monkeypatch.setattr(err_stream, "synchronize", failed_sync)
    keepalive.clear()
    with pytest.raises(RuntimeError, match="drain failed"):
        transfer_parameter(Mock(), cast(Any, err_stream), tensor, pieces, send=True, keepalive=keepalive)
    assert len(keepalive) == 3 and keepalive[0] is tensor
    transfer_parameter(Mock(), cast(Any, err_stream), tensor, (), send=True, keepalive=keepalive)
    failed_sync.assert_called_once()

    staged_bufs: list[torch.Tensor] = []

    def fail_recv(buffers, *, send, stream):
        assert not send
        for _, buf in buffers:
            buf.fill_(9.0)
            staged_bufs.append(buf)
        raise RuntimeError("recv boom")

    dst = torch.zeros((4, 4), dtype=torch.float32)
    recv_pieces = (TransferPiece(peer=0, local_slice=(slice(0, 4), slice(0, 2))),)
    assert not dst[recv_pieces[0].local_slice].is_contiguous()
    recv_stream = _FakeStream()
    recv_keepalive: list[torch.Tensor] = []
    with pytest.raises(RuntimeError, match="recv boom"):
        transfer_parameter(
            cast(Any, SimpleNamespace(batch_send_recv=fail_recv)),
            cast(Any, recv_stream),
            dst,
            recv_pieces,
            send=False,
            sync=True,
            keepalive=recv_keepalive,
        )
    assert torch.equal(dst, torch.zeros((4, 4), dtype=torch.float32))
    assert len(recv_keepalive) == 2 and recv_keepalive[0] is dst and recv_keepalive[1] is staged_bufs[0]
    assert recv_stream.synced == 1


def _make_worker_engine(
    model=None,
    *,
    metas=None,
    dst_mesh=None,
    metadata_group=None,
    session=None,
    destinations=None,
    allow_direct=True,
):
    worker = HCCLM2NWeightTransferEngine(
        Mock(allow_partial_updates=False),
        SimpleNamespace(parallel_config=Mock(), model_config=Mock()),
        torch.device("cpu"),
        model if model is not None else Mock(),
    )
    if metas is not None:
        worker._metas = metas
        worker._index = {meta.name: idx for idx, meta in enumerate(metas)}
    worker._dst_mesh = dst_mesh
    worker._source_digest = "digest"
    worker._allow_direct = allow_direct
    worker._metadata_group = metadata_group
    worker._handle = session
    if destinations is not None:
        worker._parameter_destinations = destinations
    return worker


def _run_concurrent(*callables):
    with ThreadPoolExecutor(max_workers=len(callables)) as pool:
        futures = [pool.submit(fn) for fn in callables]
        return [future.result(timeout=10) for future in futures]


@pytest.mark.parametrize("budget", [0, 1024])
def test_mixed_peer_strategies_rejected_before_transfer(budget):
    store = _MemoryStore()
    groups = [StatelessProcessGroup(rank=r, world_size=2, store=store) for r in range(2)]
    mesh = M2NMesh((1, 1), 1)
    group = Mock()
    session = _TransferSession(group, [], plan_agreed=False, packed_buffer_size_bytes=budget)
    legacy = f"source:packed:{budget}" if budget else "source"

    def check(rank):
        with pytest.raises(M2NAgreementRejected, match="digest disagrees"):
            if rank == 0:
                session.finalize_plan(groups[rank], [], "source", mesh, [])
            else:
                m2n_common.check_complete_plan_agreement(groups[rank], legacy, mesh, [])

    _run_concurrent(lambda: check(0), lambda: check(1))
    assert not session.plan_agreed
    group.batch_send_recv.assert_not_called()


def test_session_rejects_runtime_error_before_hccl(monkeypatch):
    group = StatelessProcessGroup(rank=0, world_size=1, store=_MemoryStore())
    native_group = Mock()
    monkeypatch.setattr(hccl_m2n_engine, "PyHcclCommunicator", native_group)
    with pytest.raises(RuntimeError, match="assigned NPU device"):
        hccl_m2n_engine._open_session(group, torch.device("cpu"))
    native_group.assert_not_called()


def test_communicator_failure_rejected_on_all_ranks(monkeypatch):
    store = _MemoryStore()
    comm = Mock(available=True, disabled=False)
    fault = RuntimeError("warmup fault")

    def create(group, device):
        if group.rank == 1:
            raise fault
        return comm

    def attempt(rank):
        group = StatelessProcessGroup(rank=rank, world_size=2, store=store)
        with pytest.raises(RuntimeError, match="communicator_init.*rank 1.*warmup fault") as error:
            hccl_m2n_engine._open_session(group, torch.device("cpu"))
        if rank == 1:
            assert error.value.__cause__ is fault

    monkeypatch.setattr(hccl_m2n_engine, "_check_hccl_runtime", Mock())
    monkeypatch.setattr(hccl_m2n_engine, "_create_hccl_communicator", create)
    _run_concurrent(lambda: attempt(0), lambda: attempt(1))
    comm.close.assert_called_once()


class _LocalSource(WeightSource):
    def __init__(self, shard):
        self.shard = shard

    @cached_property
    def metadata(self):
        return [ParamMeta("weight", torch.float32, (4, 4), owners=(0, 1), mesh_shape=(2,), placements=(Shard(0),))]

    def iter_local(self):
        yield "weight", self.shard

    def iter_full(self):
        raise AssertionError("HCCL M2N must send local shards")


@pytest.mark.parametrize("failures", [0, 1, 2])
def test_two_update_rounds_reconstruct_latest_weight(monkeypatch, failures):
    from vllm.model_executor.model_loader import reload

    _patch_fake_npu(monkeypatch)
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    start = Mock()
    finish = Mock(side_effect=[RuntimeError("reload fault")] * failures + [None, None])
    monkeypatch.setattr(reload, "start_reload", start)
    monkeypatch.setattr(reload, "finish_reload", finish)
    monkeypatch.setattr(hccl_m2n_engine, "HCCLLibrary", Mock())
    monkeypatch.setattr(hccl_m2n_engine, "direct_reload_active", lambda m: False)

    source_layout = M2NLayout(M2NMesh((2, 1), 0), (0, -1))
    dst_mesh = M2NMesh((1, 1), 2)
    meta = M2NParamMeta("weight", torch.float32, (4, 4), source_layout)
    queues: dict[tuple[int, int], Queue[torch.Tensor]] = {(src, 2): Queue() for src in range(2)}
    store = _MemoryStore()
    metadata = [StatelessProcessGroup(rank=rank, world_size=3, store=store) for rank in range(3)]
    monkeypatch.setattr(hccl_m2n_engine, "PyHcclCommunicator", lambda group, device: _MemoryP2P(group.rank, queues))
    device = SimpleNamespace(type="npu", index=0)
    sessions = _run_concurrent(*[lambda g=group: hccl_m2n_engine._open_session(g, device) for group in metadata])

    worker = _make_worker_engine(metas=[meta], dst_mesh=dst_mesh, metadata_group=metadata[2], session=sessions[2])
    client = SimpleNamespace(
        is_paused=Mock(return_value=False),
        pause_generation=Mock(),
        resume_generation=Mock(),
        start_weight_update=worker.start_weight_update,
        update_weights=worker.update_weights,
        finish_weight_update=worker.finish_weight_update,
    )
    tensor = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    trainers = []
    for rank, shard in enumerate(tensor.chunk(2)):
        trainer = HCCLM2NTrainerWeightTransferEngine(
            client=client, source=_LocalSource(shard), is_sender=rank == 0, rank=rank
        )
        trainer._prepare_source_plan(trainer.source, 2)
        trainer._routes = hccl_m2n_engine._hccl_routes(trainer._wire_params, dst_mesh, 3)
        trainer._num_trainer_ranks = 2
        trainer._dst_mesh = dst_mesh
        trainer._source_digest = "digest"
        trainer._metadata_group = metadata[rank]
        trainer.group = sessions[rank].group
        trainer._handle = sessions[rank]
        trainers.append(trainer)

    loaded: dict[str, torch.Tensor] = {}
    worker.model.load_weights.side_effect = lambda weights: loaded.update(weights)
    if failures == 2:
        with pytest.raises(RuntimeError, match="reload fault"):
            _run_concurrent(*[trainer.send_weights for trainer in trainers])
        assert start.call_count == finish.call_count == 2
        assert all(trainer._failed for trainer in trainers)
        return
    first_weight = tensor.clone()
    _run_concurrent(*[trainer.send_weights for trainer in trainers])
    retained = loaded["weight"]
    torch.testing.assert_close(retained, first_weight)

    tensor.add_(100)
    _run_concurrent(*[trainer.send_weights for trainer in trainers])
    torch.testing.assert_close(loaded["weight"], tensor)
    torch.testing.assert_close(retained, first_weight)
    assert start.call_args_list == [call(worker.model)] * (2 + failures)
    kwargs = {} if vllm_version_is("0.36.0") else {"allow_partial": False}
    assert finish.call_args_list == [call(worker.model, worker.model_config, worker.device, **kwargs)] * (2 + failures)


def test_failed_trainer_session_cannot_send_again():
    client = Mock()
    client.start_weight_update.side_effect = RuntimeError("update failed")
    trainer = HCCLM2NTrainerWeightTransferEngine(client=client, source=Mock(), is_sender=True)
    trainer._handle = _TransferSession(Mock(), [])
    trainer.group = trainer._handle.group
    trainer._routes = hccl_m2n_engine._hccl_routes([], M2NMesh((1, 1), 1), 2)
    with pytest.raises(RuntimeError, match="update failed"):
        trainer.send_weights()
    with pytest.raises(RuntimeError, match="session is not ready"):
        trainer.send_weights()
    client.start_weight_update.assert_called_once()


def test_registered_worker_and_trainer_dispatch(monkeypatch):
    monkeypatch.setattr(WeightTransferEngineFactory, "_registry", {})
    monkeypatch.setattr(WeightTransferTrainerFactory, "_registry", {})
    register_engine()
    assert WeightTransferEngineFactory._registry["hccl_m2n"]() is HCCLM2NWeightTransferEngine
    assert (
        WeightTransferTrainerFactory._registry[HCCLM2NTrainerInitInfo.backend]() is HCCLM2NTrainerWeightTransferEngine
    )


def test_validate_hccl_transfer_plan_allows_more_than_16_source_shards():
    src_layout = M2NLayout(M2NMesh((1, 32), 0), (-1, 0))
    dst_mesh = M2NMesh((1, 1), 32)
    meta = M2NParamMeta("weight", torch.bfloat16, (64, 4), src_layout)
    _validate_hccl_transfer_plan([meta], dst_mesh, [None])


def test_shutdown_resets_failed_state_for_reinit():
    group = Mock()
    trainer = HCCLM2NTrainerWeightTransferEngine(client=Mock(), source=Mock(), is_sender=True)
    trainer._handle = _TransferSession(group, [])
    trainer.group = group
    trainer._failed = True
    trainer.shutdown()
    assert trainer._failed is False
    assert trainer._handle is None
    group.close.assert_called_once()

    worker_group = Mock()
    worker = _make_worker_engine(session=_TransferSession(worker_group, []))
    worker._failed = True
    worker._next_parameter_index = 1
    worker.shutdown()
    assert worker._failed is False
    assert worker._next_parameter_index == 0
    assert worker._handle is None
    assert worker._index == {}
    worker_group.close.assert_called_once()


def test_receive_weights_supports_chunked_subset_updates(monkeypatch):
    _patch_fake_npu(monkeypatch)
    src = M2NLayout(M2NMesh((1, 1), 0), None)
    dst = M2NLayout(M2NMesh((1, 1), 1), None)
    w1 = torch.arange(4, 8, dtype=torch.float32).reshape(2, 2)
    metas = [
        M2NParamMeta("w0", torch.float32, (2, 2), src),
        M2NParamMeta("w1", torch.float32, (2, 2), src),
    ]
    queues: dict[tuple[int, int], Queue[torch.Tensor]] = {(0, 1): Queue()}
    sender, receiver = _MemoryP2P(0, queues), _MemoryP2P(1, queues)
    send_pieces = [plan_rank_transfers((2, 2), src, dst, 0, param_index=i) for i in range(2)]
    recv_pieces = [plan_rank_transfers((2, 2), src, dst, 1, param_index=i) for i in range(2)]

    w0 = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    transfer_parameter(cast(Any, sender), cast(Any, _FakeStream()), w0, send_pieces[0], send=True, keepalive=[])
    transfer_parameter(cast(Any, sender), cast(Any, _FakeStream()), w1, send_pieces[1], send=True, keepalive=[])

    worker = _make_worker_engine(
        metas=metas,
        session=_TransferSession(cast(Any, receiver), recv_pieces),
        destinations=[M2NDestination("fallback", None, shape=(2, 2)) for _ in metas],
    )
    loaded: dict[str, torch.Tensor] = {}
    worker.model.load_weights.side_effect = lambda weights: loaded.update(weights)

    with pytest.raises(ValueError, match="contiguous manifest order"):
        worker.receive_weights(M2NWeightTransferUpdateInfo(names=["w1", "w0"]))
    assert worker._next_parameter_index == 0
    worker.receive_weights(M2NWeightTransferUpdateInfo(names=["w0"]))
    worker.receive_weights(M2NWeightTransferUpdateInfo(names=["w1"]))
    torch.testing.assert_close(loaded["w1"], w1)
    torch.testing.assert_close(loaded["w0"], w0)
    assert worker._next_parameter_index == 2


def test_shared_load_plan_direct_staged_fallback_and_mark_loaded(monkeypatch):
    _patch_fake_npu(monkeypatch)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.direct_mod = torch.nn.Linear(4, 2, bias=False)
            self.fused_mod = torch.nn.Linear(4, 4, bias=False)
            self.bad_nd = torch.nn.Linear(4, 2, bias=False)
            self.bad_precast = torch.nn.Linear(4, 2, bias=False)
            self.bad_precast.precast_fp32_weight = True
            self.loaded_fallback: dict[str, torch.Tensor] = {}

        def load_weights(self, weights):
            self.loaded_fallback.update(weights)

    model = _Model()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

    src_layout = M2NLayout(M2NMesh((1, 1), 0), None)
    dst_mesh = M2NMesh((1, 1), 1)
    metas = [
        M2NParamMeta("direct_mod.weight", torch.float32, (2, 4), src_layout),
        M2NParamMeta("fused_mod.part", torch.float32, (2, 4), src_layout),
        M2NParamMeta("bad_nd.weight", torch.float32, (2, 4), src_layout),
        M2NParamMeta("bad_precast.weight", torch.float32, (2, 4), src_layout),
    ]
    staged_slice = model.fused_mod.weight[::2, :]
    box = (((0, 2), (0, 4)),)
    fake_entries = {
        m.name: SimpleNamespace(boxes=box, writes=(SimpleNamespace(module=m.name.split(".")[0], tensor="weight"),))
        for m in metas
    }
    fake_dests = {
        "direct_mod.weight": [(box[0], model.direct_mod.weight)],
        "fused_mod.part": [(box[0], staged_slice)],
        "bad_nd.weight": [(box[0], model.bad_nd.weight)],
        "bad_precast.weight": [(box[0], model.bad_precast.weight)],
    }
    fake_plan = SimpleNamespace(
        entries=fake_entries,
        get_boxes=lambda name: fake_entries[name].boxes,
        get_dest=lambda name: fake_dests[name],
    )

    marked: list[str] = []
    monkeypatch.setattr(hccl_m2n_engine, "plan_loads", lambda m, ms: fake_plan)
    monkeypatch.setattr(hccl_m2n_engine, "direct_reload_active", lambda m: True)
    monkeypatch.setattr(hccl_m2n_engine, "mark_loaded", lambda m, name: marked.append(name))
    monkeypatch.setattr(hccl_m2n_engine, "_is_nd", lambda tensor: tensor.data_ptr() != model.bad_nd.weight.data_ptr())

    store = _MemoryStore()
    groups = [StatelessProcessGroup(rank=r, world_size=2, store=store) for r in range(2)]
    queues: dict[tuple[int, int], Queue[torch.Tensor]] = {(0, 1): Queue()}
    src_tensors = {
        m.name: torch.arange(8, dtype=torch.float32).reshape(2, 4) + offset
        for m, offset in zip(metas, (1.0, 10.0, 20.0, 30.0))
    }

    class _MultiSource(WeightSource):
        @cached_property
        def metadata(self):
            return []

        def iter_local(self):
            for meta in metas:
                yield meta.name, src_tensors[meta.name]

    trainer = HCCLM2NTrainerWeightTransferEngine(client=Mock(), source=_MultiSource(), is_sender=True, rank=0)
    trainer._metas, trainer._dst_mesh, trainer._source_digest = metas, dst_mesh, "digest"
    trainer._metadata_group = groups[0]
    trainer._handle = _TransferSession(cast(Any, _MemoryP2P(0, queues)), [], plan_agreed=False)
    trainer.group = trainer._handle.group

    worker = _make_worker_engine(
        model,
        metas=metas,
        dst_mesh=dst_mesh,
        metadata_group=groups[1],
        session=_TransferSession(cast(Any, _MemoryP2P(1, queues)), [], plan_agreed=False),
    )

    _run_concurrent(
        trainer._send,
        lambda: worker.receive_weights(M2NWeightTransferUpdateInfo(names=[m.name for m in metas])),
    )

    assert [d.kind for d in worker._parameter_destinations] == ["direct", "staged", "fallback", "fallback"]
    torch.testing.assert_close(model.direct_mod.weight, src_tensors["direct_mod.weight"])
    torch.testing.assert_close(model.fused_mod.weight[::2, :], src_tensors["fused_mod.part"])
    torch.testing.assert_close(model.loaded_fallback["bad_nd.weight"], src_tensors["bad_nd.weight"])
    torch.testing.assert_close(model.loaded_fallback["bad_precast.weight"], src_tensors["bad_precast.weight"])
    assert marked == ["direct_mod.weight", "fused_mod.weight"]
    assert worker._metadata_group is None


def test_shared_load_plan_layerwise_falls_back_to_loader(monkeypatch):
    plan_loads_mock = Mock()
    monkeypatch.setattr(hccl_m2n_engine, "plan_loads", plan_loads_mock)
    monkeypatch.setattr(hccl_m2n_engine, "direct_reload_active", lambda m: False)

    src_layout = M2NLayout(M2NMesh((1, 1), 0), None)
    dst_mesh = M2NMesh((1, 1), 1)
    metas = [M2NParamMeta("weight", torch.float32, (2, 4), src_layout)]
    store = _MemoryStore()
    groups = [StatelessProcessGroup(rank=r, world_size=2, store=store) for r in range(2)]
    queues: dict[tuple[int, int], Queue[torch.Tensor]] = {(0, 1): Queue()}

    trainer = HCCLM2NTrainerWeightTransferEngine(client=Mock(), source=Mock(), is_sender=True, rank=0)
    trainer._metas, trainer._dst_mesh, trainer._source_digest = metas, dst_mesh, "digest"
    trainer._metadata_group = groups[0]
    t_session = _TransferSession(cast(Any, _MemoryP2P(0, queues)), [], plan_agreed=False)

    worker = _make_worker_engine(metas=metas, dst_mesh=dst_mesh, metadata_group=groups[1])
    w_session = _TransferSession(cast(Any, _MemoryP2P(1, queues)), [], plan_agreed=False)

    _run_concurrent(
        lambda: trainer._agree_hccl_destination_plan(t_session),
        lambda: worker._agree_hccl_destination_plan(w_session),
    )

    plan_loads_mock.assert_not_called()
    assert [d.kind for d in worker._parameter_destinations] == ["fallback"]
    assert t_session.plan_agreed is True
    assert w_session.plan_agreed is True


def test_finish_drain_failure_blocks_replay(monkeypatch):
    _patch_fake_npu(monkeypatch)
    worker = _make_worker_engine(metas=[], session=_TransferSession(Mock(), []))
    monkeypatch.setattr("vllm.model_executor.model_loader.reload.finish_reload", Mock(side_effect=ValueError("reload")))
    torch.npu.synchronize.side_effect = RuntimeError("sync failed")
    with pytest.raises(RuntimeError, match="sync failed"):
        worker.finish_weight_update()
    with pytest.raises(RuntimeError, match="session is not ready"):
        worker.start_weight_update()


def test_last_fallback_must_be_consumed(monkeypatch):
    _patch_fake_npu(monkeypatch)
    meta = M2NParamMeta("weight", torch.float32, (2, 2), M2NLayout(M2NMesh((1, 1), 0), None))
    session = _TransferSession(Mock(), [])
    monkeypatch.setattr(session, "transfer", Mock(return_value=(torch.ones(2, 2) for _ in range(1))))
    worker = _make_worker_engine(
        metas=[meta], session=session, destinations=[M2NDestination("fallback", None, shape=(2, 2))]
    )
    worker.model.load_weights.side_effect = next
    with pytest.raises(RuntimeError, match="did not consume"):
        worker.receive_weights(M2NWeightTransferUpdateInfo(names=["weight"]))
    assert worker._next_parameter_index == 0


def test_finish_rejects_incomplete_update(monkeypatch):
    _patch_fake_npu(monkeypatch)
    meta = M2NParamMeta("weight", torch.float32, (2, 2), M2NLayout(M2NMesh((1, 1), 0), None))
    worker = _make_worker_engine(metas=[meta], session=_TransferSession(Mock(), []))
    with pytest.raises(RuntimeError, match="did not load the complete"):
        worker.finish_weight_update()
    assert worker._failed
    assert worker._next_parameter_index == 0


def test_agreement_rejected_shuts_down_cleanly_for_reinit(monkeypatch):
    _patch_fake_npu(monkeypatch)
    group = Mock()
    meta = M2NParamMeta("weight", torch.float32, (2, 2), M2NLayout(M2NMesh((1, 1), 0), None))
    worker = _make_worker_engine(
        metas=[meta],
        dst_mesh=M2NMesh((1, 1), 1),
        metadata_group=Mock(rank=1),
        session=_TransferSession(group, [], plan_agreed=False),
    )
    monkeypatch.setattr(worker, "_agree_hccl_destination_plan", Mock(side_effect=M2NAgreementRejected("mismatch")))
    with pytest.raises(M2NAgreementRejected, match="mismatch"):
        worker.update_weights({"names": ["weight"]})
    group.close.assert_called_once()
    assert worker._handle is None and worker._failed is False


def test_transfer_session_drains_keepalive_before_empty_sync_and_on_error(monkeypatch):
    _patch_fake_npu(monkeypatch)
    p0 = plan_rank_transfers((2, 2), M2NLayout(M2NMesh((1, 1), 0), None), M2NLayout(M2NMesh((1, 1), 1), None), rank=1)
    queues: dict[tuple[int, int], Queue[torch.Tensor]] = {(0, 1): Queue()}
    queues[0, 1].put(torch.ones((2, 2)))

    stream = _FakeStream()
    out = list(
        _TransferSession(cast(Any, _MemoryP2P(1, queues)), [p0, ()]).transfer(
            cast(Any, stream),
            iter([torch.zeros((2, 2)), torch.zeros((2, 2))]),
            send=False,
            needs_host_sync=[False, True],
        )
    )
    assert len(out) == 2 and stream.synced == 1

    queues[0, 1].put(torch.ones((2, 2)))
    failing = _FakeStream()
    monkeypatch.setattr(failing, "synchronize", Mock(side_effect=RuntimeError("sync failed")))
    before = len(_TransferSession._unsynchronized_tensors)
    try:
        with pytest.raises(RuntimeError, match="sync failed"):
            list(
                _TransferSession(cast(Any, _MemoryP2P(1, queues)), [p0]).transfer(
                    cast(Any, failing), iter([torch.zeros((2, 2)).T]), send=False, needs_host_sync=[True]
                )
            )
        assert len(_TransferSession._unsynchronized_tensors) == before + 2
    finally:
        del _TransferSession._unsynchronized_tensors[before:]


def test_plan_batches_packs_mixed_dtypes_within_budget():
    src = M2NLayout(M2NMesh((1, 1), 0), None)
    metas = [
        M2NParamMeta("w0", torch.bfloat16, (4, 4), src),  # 32B
        M2NParamMeta("norm0", torch.float32, (4,), src),  # 16B
        M2NParamMeta("w1", torch.bfloat16, (4, 4), src),  # 32B
        M2NParamMeta("big", torch.float32, (8, 8), src),  # 256B
        M2NParamMeta("w2", torch.int8, (16,), src),  # 16B
    ]
    assert plan_batches(metas, max_bytes=96) == (range(0, 3), range(3, 4), range(4, 5))


def test_packed_slot_shares_only_identical_send_sequences(monkeypatch):
    _patch_fake_npu(monkeypatch)
    src = M2NLayout(M2NMesh((1, 2), 0), (-1, 0))
    dst = M2NLayout(M2NMesh((4, 2), 2), (-1, 1))
    plans = [plan_rank_transfers((4, 8), src, dst, r) for r in range(10)]
    stream = cast(Any, _FakeStream())
    slots = [_PackedSlot() for _ in plans]
    queues: dict[tuple[int, int], Queue[torch.Tensor]] = {(i, j): Queue() for i in range(2) for j in range(2, 10)}
    for step in (0, 100):
        weights = [torch.arange(32).reshape(4, 8) + step + i for i in (0, 50)]
        for rank, plan in enumerate(plans):
            send = rank < 2
            group = Mock(wraps=_MemoryP2P(rank, queues))
            data = [w.chunk(2)[rank] if send else torch.empty_like(w[:, :4]) for w in weights]
            slots[rank].submit(group, stream, stream, data, [plan, plan], send=send)
            buffers = group.batch_send_recv.call_args.args[0]
            ptrs = {r: b.data_ptr() for r, b in buffers}
            assert list(ptrs) == sorted(ptrs)
            assert len(set(ptrs.values())) == 2
            assert sum(b.nbytes for b in slots[rank].buffers.values()) == 256
            if send:
                assert len(ptrs) == 8
                assert all(ptrs[r] == ptrs[2 + r % 2] for r in ptrs)
            else:
                assert len(ptrs) == 2
                for got, w in zip(data, weights, strict=True):
                    torch.testing.assert_close(got, w.chunk(2, dim=1)[rank % 2])

    # Equal slices from different parameter positions must never alias.
    group = Mock()
    slots[0].submit(group, stream, stream, weights, [(plans[0][0],), (plans[0][2],)], send=True)
    assert len({b.data_ptr() for _, b in group.batch_send_recv.call_args.args[0]}) == 2
    assert len(slots[0].buffers) == 2


def test_packed_padding_cleared_on_slot_reuse(monkeypatch):
    _patch_fake_npu(monkeypatch)
    src = M2NLayout(M2NMesh((1, 1), 0), None)
    dst = M2NLayout(M2NMesh((1, 1), 1), None)
    pieces = [plan_rank_transfers((1,), src, dst, 0)] * 2
    slot = _PackedSlot()
    stream = cast(Any, _FakeStream())
    group = Mock()
    for sentinel in (99, 77):
        slot.buffers[0] = torch.full((32,), sentinel, dtype=torch.uint8)
        tensors = [torch.tensor([value], dtype=torch.uint8) for value in (1, 2)]
        slot.submit(group, stream, stream, tensors, pieces, send=True)
        wire = group.batch_send_recv.call_args.args[0][0][1]
        assert wire.tolist() == [1] + [0] * 15 + [2] + [0] * 15


def test_packed_transfer_mixed_dtypes_and_noncontiguous_slices(monkeypatch):
    _patch_fake_npu(monkeypatch)
    src = M2NLayout(M2NMesh((1, 2), 0), (-1, 0))
    dst = M2NLayout(M2NMesh((1, 4), 2), (-1, 1))
    tensors = [
        torch.arange(32, dtype=torch.float32).reshape(4, 8),
        torch.arange(32, dtype=torch.bfloat16).reshape(4, 8),
        torch.arange(32, dtype=torch.int8).reshape(4, 8),
    ]
    metas = [M2NParamMeta(f"p{i}", t.dtype, tuple(t.shape), src) for i, t in enumerate(tensors)]
    batches = plan_batches(metas, max_bytes=1024)
    assert batches == (range(0, 3),)

    queues: dict[tuple[int, int], Queue[torch.Tensor]] = {(s, d): Queue() for s in range(2) for d in range(2, 6)}
    for rank in range(2):
        pieces = [plan_rank_transfers(m.shape, src, dst, rank, param_index=i) for i, m in enumerate(metas)]
        shards = [t.chunk(2, dim=0)[rank] for t in tensors]
        comm_stream = _FakeStream()
        list(
            transfer_packed_parameters(
                cast(Any, _MemoryP2P(rank, queues)),
                cast(Any, _FakeStream()),
                iter(shards),
                pieces,
                batches,
                send=True,
                comm_stream=cast(Any, comm_stream),
            )
        )
        assert comm_stream.synced == 1

    for rank in range(2, 6):
        pieces = [plan_rank_transfers(m.shape, src, dst, rank, param_index=i) for i, m in enumerate(metas)]
        expected = [t.chunk(4, dim=1)[rank - 2] for t in tensors]
        received_bufs = [torch.zeros_like(e) for e in expected]
        main_stream = _FakeStream()
        comm_stream = _FakeStream()
        out = list(
            transfer_packed_parameters(
                cast(Any, _MemoryP2P(rank, queues)),
                cast(Any, main_stream),
                iter(received_bufs),
                pieces,
                batches,
                send=False,
                comm_stream=cast(Any, comm_stream),
                needs_host_sync=[False] * len(metas),
            )
        )
        for got, exp in zip(out, expected):
            torch.testing.assert_close(got, exp)
        # Direct-write batches skip per-batch host event waits and drain once at the end.
        assert all(ev.synced == 0 for ev in main_stream.events)
        assert main_stream.synced == 1
        assert comm_stream.synced == 1
    assert all(q.empty() for q in queues.values())


def test_packed_transfer_with_staged_destinations_and_mark_loaded(monkeypatch):
    _patch_fake_npu(monkeypatch)
    marked: list[str] = []
    monkeypatch.setattr(hccl_m2n_engine, "mark_loaded", lambda m, name: marked.append(name))

    src = M2NLayout(M2NMesh((1, 1), 0), None)
    dst = M2NLayout(M2NMesh((1, 1), 1), None)
    metas = [
        M2NParamMeta("fused.q", torch.float32, (2, 4), src),
        M2NParamMeta("fused.k", torch.float32, (2, 4), src),
    ]
    w_q = torch.arange(8, dtype=torch.float32).reshape(2, 4) + 1.0
    w_k = torch.arange(8, dtype=torch.float32).reshape(2, 4) + 100.0
    fused_target = torch.zeros((4, 4), dtype=torch.float32)

    queues: dict[tuple[int, int], Queue[torch.Tensor]] = {(0, 1): Queue()}
    send_pieces = [plan_rank_transfers(m.shape, src, dst, 0, param_index=i) for i, m in enumerate(metas)]
    recv_pieces = [plan_rank_transfers(m.shape, src, dst, 1, param_index=i) for i, m in enumerate(metas)]
    batches = plan_batches(metas, max_bytes=1024)
    assert batches == (range(0, 2),)

    list(
        transfer_packed_parameters(
            cast(Any, _MemoryP2P(0, queues)),
            cast(Any, _FakeStream()),
            iter([w_q, w_k]),
            send_pieces,
            batches,
            send=True,
            comm_stream=cast(Any, _FakeStream()),
        )
    )

    dst_q = M2NDestination("staged", None, shape=(2, 4), copies=(((slice(0, 2), slice(0, 4)), fused_target[0:2, :]),))
    dst_k = M2NDestination("staged", None, shape=(2, 4), copies=(((slice(0, 2), slice(0, 4)), fused_target[2:4, :]),))
    dst_q.loaded = dst_k.loaded = ("fused.weight",)
    worker = _make_worker_engine(
        metas=metas,
        destinations=[dst_q, dst_k],
        session=_TransferSession(cast(Any, _MemoryP2P(1, queues)), recv_pieces, batches, packed_buffer_size_bytes=1024),
    )

    with pytest.raises(ValueError, match="contiguous manifest order"):
        worker.receive_weights(M2NWeightTransferUpdateInfo(names=["fused.k", "fused.q"]))
    assert worker._next_parameter_index == 0
    worker.receive_weights(M2NWeightTransferUpdateInfo(names=["fused.q", "fused.k"]))
    assert worker._next_parameter_index == 2
    torch.testing.assert_close(fused_target[0:2, :], w_q)
    torch.testing.assert_close(fused_target[2:4, :], w_k)
    assert marked == ["fused.weight", "fused.weight"]
    worker.model.load_weights.assert_not_called()


def test_packed_transfer_interleaved_oversized_single_param_stays_on_comm_stream(monkeypatch):
    _patch_fake_npu(monkeypatch)

    class _StreamRecordingP2P(_MemoryP2P):
        def __init__(self, rank, queues):
            super().__init__(rank, queues)
            self.streams: list[Any] = []

        def batch_send_recv(self, buffers, *, send, stream):
            self.streams.append(stream)
            super().batch_send_recv(buffers, send=send, stream=stream)

    src = M2NLayout(M2NMesh((1, 1), 0), None)
    dst = M2NLayout(M2NMesh((1, 1), 1), None)
    tensors = [
        torch.arange(8, dtype=torch.float32).reshape(2, 4),  # 32B
        torch.arange(8, dtype=torch.bfloat16).reshape(2, 4),  # 16B
        torch.arange(64, dtype=torch.float32).reshape(8, 8),  # 256B (oversized)
        torch.arange(8, dtype=torch.float32).reshape(2, 4) + 50.0,  # 32B
        torch.arange(8, dtype=torch.bfloat16).reshape(2, 4) + 10.0,  # 16B
    ]
    metas = [M2NParamMeta(f"p{i}", t.dtype, tuple(t.shape), src) for i, t in enumerate(tensors)]
    batches = plan_batches(metas, max_bytes=64)
    assert batches == (range(0, 2), range(2, 3), range(3, 5))

    queues: dict[tuple[int, int], Queue[torch.Tensor]] = {(0, 1): Queue()}
    send_pieces = [plan_rank_transfers(m.shape, src, dst, 0, param_index=i) for i, m in enumerate(metas)]
    recv_pieces = [plan_rank_transfers(m.shape, src, dst, 1, param_index=i) for i, m in enumerate(metas)]

    sender_p2p = _StreamRecordingP2P(0, queues)
    send_main = _FakeStream()
    send_comm = _FakeStream()
    list(
        transfer_packed_parameters(
            cast(Any, sender_p2p),
            cast(Any, send_main),
            iter(tensors),
            send_pieces,
            batches,
            send=True,
            comm_stream=cast(Any, send_comm),
        )
    )
    assert sender_p2p.streams and all(s is send_comm for s in sender_p2p.streams)
    assert all(ev.synced == 0 for ev in send_comm.events)

    receiver_p2p = _StreamRecordingP2P(1, queues)
    recv_main = _FakeStream()
    recv_comm = _FakeStream()
    recv_bufs = [torch.zeros_like(t) for t in tensors]
    out = list(
        transfer_packed_parameters(
            cast(Any, receiver_p2p),
            cast(Any, recv_main),
            iter(recv_bufs),
            recv_pieces,
            batches,
            send=False,
            comm_stream=cast(Any, recv_comm),
            needs_host_sync=[False] * len(metas),
        )
    )
    assert receiver_p2p.streams and all(s is recv_comm for s in receiver_p2p.streams)
    assert all(ev.synced == 0 for ev in recv_main.events)
    for got, exp in zip(out, tensors):
        torch.testing.assert_close(got, exp)
    assert all(q.empty() for q in queues.values())


def test_packed_transfer_ping_pong_buffer_growth_and_host_sync(monkeypatch):
    _patch_fake_npu(monkeypatch)
    src, dst = M2NLayout(M2NMesh((1, 1), 0), None), M2NLayout(M2NMesh((1, 1), 1), None)
    shapes = [(2, 2), (2, 2), (2, 2), (2, 2), (2, 4), (2, 4)]
    tensors = [torch.arange(s[0] * s[1], dtype=torch.float32).reshape(s) + i * 10.0 for i, s in enumerate(shapes)]
    metas = [M2NParamMeta(f"p{i}", t.dtype, tuple(t.shape), src) for i, t in enumerate(tensors)]
    assert plan_packed_batches(metas, max_bytes=0) == () and plan_packed_batches(metas, max_bytes=16) == ()

    batches = (range(0, 2), range(2, 4), range(4, 6))
    queues: dict[tuple[int, int], Queue[torch.Tensor]] = {(0, 1): Queue()}
    s_pieces = [plan_rank_transfers(m.shape, src, dst, 0, param_index=i) for i, m in enumerate(metas)]
    r_pieces = [plan_rank_transfers(m.shape, src, dst, 1, param_index=i) for i, m in enumerate(metas)]

    s_comm, r_main, r_comm = _FakeStream(), _FakeStream(), _FakeStream()
    list(
        transfer_packed_parameters(
            cast(Any, _MemoryP2P(0, queues)),
            cast(Any, _FakeStream()),
            iter(tensors),
            s_pieces,
            batches,
            send=True,
            comm_stream=cast(Any, s_comm),
        )
    )
    assert s_comm.events[0].synced == 1 and len(s_comm.waited_events) == 3

    out = list(
        transfer_packed_parameters(
            cast(Any, _MemoryP2P(1, queues)),
            cast(Any, r_main),
            iter([torch.zeros_like(t) for t in tensors]),
            r_pieces,
            batches,
            send=False,
            comm_stream=cast(Any, r_comm),
            needs_host_sync=[True] * len(metas),
        )
    )
    for got, exp in zip(out, tensors):
        torch.testing.assert_close(got, exp)
    assert [ev.synced for ev in r_main.events] == [1, 1, 1] and len(r_main.waited_events) == 3


def test_packed_transfer_errors_and_options(monkeypatch):
    _patch_fake_npu(monkeypatch)
    src, dst = M2NLayout(M2NMesh((1, 1), 0), None), M2NLayout(M2NMesh((1, 1), 1), None)
    pieces = [plan_rank_transfers((2, 2), src, dst, 0, param_index=i) for i in range(2)]
    queues: dict[tuple[int, int], Queue[torch.Tensor]] = {(0, 1): Queue()}

    def run(ts, ps, bs, ms=None, cs=None):
        return list(
            transfer_packed_parameters(
                cast(Any, _MemoryP2P(0, queues)),
                cast(Any, ms or _FakeStream()),
                iter(ts),
                ps,
                bs,
                send=True,
                comm_stream=cast(Any, cs or _FakeStream()),
            )
        )

    with pytest.raises(RuntimeError, match="ended before"):
        run([], pieces[:1], (range(0, 1),))
    with pytest.raises(RuntimeError, match="exceeded"):
        run([torch.zeros((2, 2))] * 3, pieces, (range(0, 2),))

    main_stream, comm_stream = _FakeStream(), _FakeStream()
    monkeypatch.setattr(comm_stream, "synchronize", Mock(side_effect=RuntimeError("comm drain failed")))
    before = len(_PackedSlot._unsynchronized_slots)
    try:
        with pytest.raises(RuntimeError, match="comm drain failed"):
            run([torch.zeros((2, 2))] * 2, pieces, (range(0, 2),), main_stream, comm_stream)
        assert main_stream.synced == 1 and len(_PackedSlot._unsynchronized_slots) == before + 2
    finally:
        del _PackedSlot._unsynchronized_slots[before:]


def test_packed_options():
    for bad_size in (-1, cast(Any, True)):
        with pytest.raises(ValueError, match="nonnegative integer"):
            HCCLM2NTrainerInitInfo(
                master_address="127.0.0.1",
                master_port=29500,
                rank=0,
                num_trainer_ranks=1,
                world_size=2,
                dst_mesh_dims=(1, 1),
                packed_buffer_size_bytes=bad_size,
            )
    assert hccl_m2n_engine._plan_digest("abc", 0) == "abc:hccl-stable-peers-v1"
    assert hccl_m2n_engine._plan_digest("abc", 1024) == "abc:hccl-stable-peers-v1:packed:1024"
