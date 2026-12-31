# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
from contextlib import nullcontext
from queue import Queue
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch
from vllm.distributed.weight_transfer.m2n_common import M2NLayout, M2NMesh

from vllm_ascend.distributed.device_communicators.pyhccl import HcclSendRecvType, PyHcclCommunicator
from vllm_ascend.distributed.device_communicators.pyhccl_wrapper import HCCLLibrary, hcclDataTypeEnum
from vllm_ascend.distributed.weight_transfer.hccl_m2n_transport import (
    TransferPiece,
    plan_rank_transfers,
    transfer_parameter,
)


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
