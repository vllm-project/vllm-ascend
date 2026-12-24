# SPDX-License-Identifier: Apache-2.0
import subprocess
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def native_ops():
    from vllm_ascend.moonep import _C

    if _C is None:
        pytest.skip("requires the compiled A5 MoonEP extension")
    return torch.ops._C_ascend


def test_vmm_registration_and_release(native_ops, monkeypatch):
    from vllm_ascend.moonep import buffer_c

    monkeypatch.setattr(buffer_c, "_VMM_REGISTRY", [])
    monkeypatch.setattr(buffer_c, "_SHMEM_BACKING_LOCKED", False)
    monkeypatch.setattr(buffer_c, "acl_vmm_granularity", lambda device: 4096)
    fabric = bytes(range(64))
    allocate = Mock(return_value=(8192, 123, 0, 4096, fabric))
    release = Mock()
    monkeypatch.setattr(buffer_c, "acl_vmm_alloc_source", allocate)
    monkeypatch.setattr(buffer_c, "acl_vmm_free_source", release)
    view = torch.empty(3, 4, dtype=torch.bfloat16)
    monkeypatch.setattr(buffer_c, "create_sym_tensor_from_ptr", Mock(return_value=view))

    tensor = buffer_c.create_vmm_physical([3, 4], torch.bfloat16, 1)
    assert tensor is view
    allocate.assert_called_once_with(4096, 1)
    assert buffer_c.symmetric_descriptors() == ((8192, 4096, 123, fabric),)

    monkeypatch.setattr(buffer_c, "_SHMEM_BACKING_LOCKED", True)
    with pytest.raises(RuntimeError, match="before a successful collective shmem finalize"):
        tensor._vmm_allocation.destroy()
    release.assert_not_called()
    monkeypatch.setattr(buffer_c, "_SHMEM_BACKING_LOCKED", False)
    tensor._vmm_allocation.destroy()
    tensor._vmm_allocation.destroy()
    release.assert_called_once_with(8192, 123)
    assert buffer_c.symmetric_descriptors() == ()


@pytest.mark.parametrize("ip_port", [None, "tcp://127.0.0.1:12345"])
@pytest.mark.parametrize("overlap", [False, True])
def test_shmem_bootstrap_protects_registered_buffers(native_ops, monkeypatch, ip_port, overlap):
    from vllm_ascend.moonep import buffer_c
    from vllm_ascend.moonep._common import ACLSHMEM_DATA_OP_MTE, ACLSHMEM_DATA_OP_UDMA

    monkeypatch.setattr(buffer_c, "_SHMEM_BACKING_LOCKED", False)
    uid = b"binary\x00uid" if ip_port is None else None
    bootstrap = ip_port if ip_port is not None else uid
    entry = "acl_shmem_init_with_buffers_ip_port" if ip_port is not None else "acl_shmem_init_with_buffers"
    descriptors = [(8192, 4096, 123, bytes(64))]
    engines = ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_UDMA
    status = 1

    def initialize(*args, prefetch_overlap):
        assert buffer_c._SHMEM_BACKING_LOCKED
        assert args == (0, 2, 0, engines, bootstrap, descriptors, 0, True, 2)
        assert prefetch_overlap is overlap
        return status

    monkeypatch.setattr(buffer_c, entry, initialize)

    def register():
        buffer_c.shmem_init_with_buffer(
            descriptors,
            0,
            2,
            uid_bytes=uid,
            ip_port=ip_port,
            device_id=0,
            data_op_engine_type=engines,
            enable_udma=True,
            qp_count=2,
            prefetch_overlap=overlap,
        )

    with pytest.raises(RuntimeError, match="failed with 1"):
        register()
    assert not buffer_c._SHMEM_BACKING_LOCKED
    status = 0
    register()
    assert buffer_c._SHMEM_BACKING_LOCKED
    monkeypatch.setattr(buffer_c, "acl_shmem_finalize", lambda: 0)
    assert buffer_c.shmem_finalize() == 0
    assert not buffer_c._SHMEM_BACKING_LOCKED


def test_shmem_keeps_cpp_symbols_private(native_ops):
    from vllm_ascend.moonep.runtime_audit import audit_loaded_shmem_library

    library = audit_loaded_shmem_library()["realpath"]
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", "--format=posix", library], text=True)
    exports = {line.split()[0] for line in symbols.splitlines()}
    assert {"aclshmemx_init_attr_with_buffers", "aclshmem_finalize"} <= exports
    # Both SHMEM and MemFabric instantiate std::vector for incompatible hybm_exchange_info types.
    assert not {name for name in exports if name.startswith("_Z")}
