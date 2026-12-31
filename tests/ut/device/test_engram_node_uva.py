# SPDX-License-Identifier: Apache-2.0
"""Node-local UVA cleanup after a partial unregister."""

import mmap
import os
import weakref
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend import engram_node_shared as shared
from vllm_ascend.models.deepseek_v41.engram import embedding, npu


@pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="requires Linux memfd sealing")
def test_node_buffer_retries_only_outstanding_registrations(monkeypatch, tmp_path):
    events = []
    mappings: weakref.WeakSet[mmap.mmap] = weakref.WeakSet()

    class BasePages(mmap.mmap):
        def __init__(self, *args, **kwargs):
            mappings.add(self)

        def madvise(self, *args):
            raise OSError("THP unavailable")

    def get_device_pointer(pointer, output, flags):
        output._obj.value = pointer.value
        return 0

    def unregister(pointer):
        events.append(pointer.value)
        return next(results)

    lib = SimpleNamespace(
        aclrtHostRegisterV2=Mock(return_value=0),
        aclrtHostGetDevicePointer=get_device_pointer,
        aclrtHostUnregister=unregister,
    )
    monkeypatch.setattr(npu, "_host_library", lambda: lib)
    monkeypatch.setattr(npu.DeviceOperator, "host_register_flags", lambda: 0)
    monkeypatch.setattr(npu, "CHUNK_ROWS", mmap.PAGESIZE)
    monkeypatch.setattr(mmap, "mmap", BasePages)
    device_api = SimpleNamespace(current_device=lambda: 0, synchronize=lambda: events.append("sync"))
    monkeypatch.setattr(torch, "npu", device_api, raising=False)
    monkeypatch.setattr(embedding, "get_tp_group", lambda: SimpleNamespace(cpu_group=None))
    monkeypatch.setattr(embedding, "in_the_same_node_as", lambda _: [True])
    monkeypatch.setattr(embedding, "get_engram_dp_group", lambda: None)
    monkeypatch.setattr(embedding, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(embedding, "get_tensor_model_parallel_rank", lambda: 0)

    rows = 2 * mmap.PAGESIZE
    shard = tmp_path / "table"
    shard.write_bytes(bytes(rows * 32))
    with shard.open("rb") as source:
        source_stat = shared._source_stat(os.fstat(source.fileno()))
    parts = {"codes": {"shape": [rows, 32]}, "scales": {"shape": [rows, 1]}}
    lease = Mock(fds=[], metadata={"parts": parts, "inodes": []})
    monkeypatch.setattr(embedding, "NodeTableLease", lambda **kw: lease)
    with ExitStack() as stack:
        for name, part in parts.items():
            fd = shared._load_sealed_memfd(
                dict(name=name, shard=shard, source_stat=source_stat, offset=0, size=rows * part["shape"][1])
            )
            stack.callback(os.close, fd)
            lease.fds.append(fd)
        with monkeypatch.context() as device:
            cpu = torch.device("cpu")
            device.setattr(torch, "device", lambda *args: cpu)
            table = embedding.AscendParallelEngramEmbedding(
                rows,
                32,
                (rows - 1,),
                0,
                cpu_offload=True,
                dp_shared_memory=True,
                storage_dtype=torch.float8_e4m3fn,
                checkpoint_layer_id=0,
                node_shared={"generation": "test"},
            )
        first, second = table._codes_uva.ptrs.tolist()
        scales = table._scales_uva.ptrs.tolist()
        snapshot = table.state_dict()
        results = iter([0, 17, 0, 0, 0])
        with pytest.raises(RuntimeError, match="rc=17"):
            table.close_host_offload()
        lease.release.assert_not_called()
        assert table.weight.shape == (rows - 1, 32) and table.weight_scale_inv.shape == (rows - 1, 1)
        table.close_host_offload()
        table.close_host_offload()
        assert events == ["sync", second, first, "sync", first, "sync", *reversed(scales)]
        lease.release.assert_called_once_with()
        assert table.weight.numel() == table.weight_scale_inv.numel() == 0
        # Do not dereference a potentially unmapped tensor on regression.
        assert sum(not m.closed for m in mappings) == 2
        del snapshot
        assert not mappings
