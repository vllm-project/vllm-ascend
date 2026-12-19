# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test the HIXL lifetime on real upstream arena blocks without device I/O."""

import gc
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.distributed.weight_transfer import sharded_rdt_trainer as transport


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(gc, "freeze", lambda: None)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch, "npu", MagicMock(), raising=False)
    monkeypatch.setattr(transport, "HixlSession", lambda device: MagicMock(endpoint="publisher"))
    # Resolve the NPU device descriptor to CPU only during construction.
    cpu = torch.device("cpu")
    with monkeypatch.context() as patch:
        patch.setattr(torch, "device", lambda *a: cpu)
        actor = transport._HixlProducerServer(
            device_index=0,
            served={"w": ("float32", (4, 4))},
            units={"w": 0},
            arena_bytes=32,
            bucket_bytes=32,
            workers_per_replica=1,
            stall_timeout_s=1,
        )
    actor._hixl.allocate.side_effect = lambda n: torch.empty(n, dtype=torch.uint8)
    actor.warmup_hixl()
    for worker in (0, 1):
        actor.register_consumer(worker, [[("w", ((1, 3), (0, 4)))]])
        actor.attach(worker, f"peer-{worker}")
    return actor


def test_two_readers_share_one_pack_until_both_acknowledge(server):
    for sync in (1, 2):
        server.begin_sync([0, 1], sync)
        weight = torch.arange(16, dtype=torch.float32).view(4, 4) * sync
        server._publish(0, {"w": weight})
        a = server.bucket(0, 0, sync)
        assert a == server.bucket(1, 0, sync) == ("publisher", server._arena.data_ptr(), 32)
        assert server._packed_count == 1
        torch.testing.assert_close(server._arena.view(torch.float32).view(2, 4), weight[1:3])
        server.release_bucket(sync - 1, 1, 0)
        server.release_bucket(sync, 0, 0)
        server.release_bucket(sync, 0, 0)
        assert server._holds[0].out == 1
        server.release_bucket(sync, 1, 0)
        assert not server._holds
        assert server.end_sync() == [0]
    assert torch.npu.current_stream.return_value.synchronize.call_count == 2


def test_disconnect_reclaims_unread_descriptor_before_shutdown(server):
    server.begin_sync([0], 1)
    server._publish(0, {"w": torch.ones(4, 4)})
    server.bucket(0, 0, 1)
    server.detach(0, "stale")
    assert server._holds
    with pytest.raises(RuntimeError, match="inference"):
        server.shutdown()
    server.detach(0, "peer-0")
    server.detach(1, "peer-1")
    assert not server._holds
    server._hixl.close.side_effect = RuntimeError("close failed")
    with pytest.raises(RuntimeError, match="close failed"):
        server.shutdown()
    assert server._arena is not None and server._published
    server._hixl.close.side_effect = None
    server.shutdown()
    assert server._arena is None
    assert not server._published and not server._sources and not server._base_cache
    with pytest.raises(RuntimeError, match="closing"):
        server.attach(1, "late")


def test_export_slot_reuses_upstream_layout_and_handle(monkeypatch):
    trainer = object.__new__(transport.ShardedRDTHixlTrainerWeightTransferEngine)
    trainer._export_ring = [None]
    trainer._export_ring_args = [None]
    reduce_storage = MagicMock(return_value=("handle",))
    monkeypatch.setattr(transport, "_reduce_npu_storage", reduce_storage)
    for value in (3, 5):
        held = [("a", torch.tensor([value], dtype=torch.float32)), ("b", torch.arange(3))]
        storages, views, refs = trainer._pack_for_export(held, 0)
        assert list(storages.values()) == [("handle",)]
        assert views["a"][0] == views["b"][0]
        assert views["b"][-1] == 2
        for name, tensor in held:
            torch.testing.assert_close(refs[name], tensor)
    reduce_storage.assert_called_once()


def test_npu_ipc_publish_rebuilds_view_and_drops_temporary_storage(server, monkeypatch):
    base = torch.arange(32, dtype=torch.float32)

    def rebuild(
        cls,
        size,
        stride,
        offset,
        storage,
        dtype,
        storage_device,
        storage_handle,
        storage_size_bytes,
        storage_offset_bytes,
    ):
        assert storage_device == 0
        return base.view(torch.uint8)

    monkeypatch.setitem(
        sys.modules, "torch_npu.multiprocessing.reductions", SimpleNamespace(rebuild_npu_tensor=rebuild)
    )
    args = (None,) * 6 + (7, b"ipc", base.nbytes, 0)
    server.begin_sync([0], 1)
    server.publish_unit(0, ({5: args}, {"w": (5, "float32", [4, 4], [4, 1], 4)}, None, ()))
    assert args in server._base_cache
    server.bucket(0, 0, 1)
    torch.testing.assert_close(server._arena.view(torch.float32), base[8:16])
    assert args not in server._base_cache
    server.release_bucket(1, 0, 0)
    assert server.end_sync() == [0]


def test_reject_shifted_ipc_fields():
    def rebuild(
        cls,
        size,
        stride,
        offset,
        storage,
        dtype,
        extra,
        storage_device,
        storage_handle,
        storage_size_bytes,
        storage_offset_bytes,
    ):
        pass

    with pytest.raises(RuntimeError, match="IPC storage layout"):
        transport._ipc_device_index(rebuild)
