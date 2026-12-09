# SPDX-License-Identifier: Apache-2.0
"""Node-local UVA ownership across partial registration and cleanup failures."""

import fcntl
import mmap
import os
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.deepseek_v41.engram import embedding, npu, shared_pool


def test_node_buffer_retries_only_outstanding_registrations(monkeypatch):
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


def test_scale_registration_failure_retains_lease_until_unregistered(monkeypatch):
    table = object.__new__(embedding.AscendParallelEngramEmbedding)
    torch.nn.Module.__init__(table)
    table.tp_size, table.vocab_start_idx = 1, 0
    table.storage_dtype, table.scale_dtype = torch.float8_e4m3fn, torch.uint8
    table._codes_uva = table._scales_uva = None
    table._checkpoint_key = "layer.weight"
    lease = Mock(fds=[10, 11], metadata={"parts": {"codes": {"shape": [2, 32]}, "scales": {"shape": [2, 1]}}})
    monkeypatch.setattr(embedding, "NodeTableLease", lambda *args, **kwargs: lease)
    codes, scales = Mock(), Mock()
    error = npu.HostUvaBufferCleanupError(scales, ValueError("get device pointer"), RuntimeError("unregister"))
    monkeypatch.setattr(embedding, "NodeUvaBuffer", Mock(side_effect=[codes, error]))
    scales.close.side_effect = [RuntimeError("unregister"), None]
    # The production rollback helper retains failed cleanups until process exit.
    retained: list[Callable[[], None]] = []
    monkeypatch.setattr(shared_pool, "_failed_startup_cleanups", retained)
    config = {"endpoint": "owner", "generation": "g1", "fingerprint": "fp", "timeout": 1, "rpc_timeout": 30}
    with pytest.raises(npu.HostUvaBufferCleanupError):
        table._attach_node_table(config, (2, 32), (2, 1), "cpu")
    assert table._codes_uva is None and table._scales_uva is scales
    lease.release.assert_not_called()
    assert retained == [table.close_host_offload]
    retained[0]()
    table.close_host_offload()
    codes.close.assert_called_once_with()
    assert scales.close.call_count == 2
    lease.release.assert_called_once_with()
