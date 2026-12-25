# SPDX-License-Identifier: Apache-2.0
"""Node-local UVA cleanup after a partial unregister."""

import mmap
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.deepseek_v41.engram import npu


@pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="requires Linux memfd sealing")
def test_node_buffer_retries_only_outstanding_registrations(monkeypatch):
    import fcntl

    events = []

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
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda: events.append("sync")), raising=False)
    fd = os.memfd_create("engram-ut", os.MFD_ALLOW_SEALING)
    try:
        rows = 2 * mmap.PAGESIZE
        os.ftruncate(fd, rows)
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK)
        buffer = npu.NodeUvaBuffer(fd, (rows, 1), torch.uint8, "cpu")
        assert buffer.ptrs is not None
        first, second = buffer.ptrs.tolist()
        results = iter([0, 17, 0])
        with pytest.raises(RuntimeError, match="rc=17"):
            buffer.close()
        assert buffer.tensor is not None
        buffer.close()
        buffer.close()
        assert events == ["sync", second, first, "sync", first]
        assert buffer.tensor is None and buffer.mapping is None
    finally:
        os.close(fd)
