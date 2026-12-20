# SPDX-License-Identifier: Apache-2.0
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from vllm_ascend.ascend_config import MoonEPConfig
from vllm_ascend.moonep import launchers


@pytest.fixture
def native_ops():
    if not hasattr(torch.ops._C_ascend, "moonep_home_gmm"):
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


def test_planning_workspace_lifetime(native_ops, monkeypatch):
    from vllm_ascend.moonep import ops

    allocation = SimpleNamespace(size=4096, destroy=Mock())
    workspace = SimpleNamespace(_vmm_allocation=allocation, data_ptr=lambda: 8192)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(ops, "create_vmm_physical", Mock(return_value=workspace))
    translate = Mock(return_value=12288)
    monkeypatch.setattr(ops, "map_to_sym_ptr", translate)
    launch = Mock()
    monkeypatch.setattr(ops, "launch_planning_op", launch)

    planning = ops.PlanningOp(128)
    assert planning.allocation_bytes == 4096
    translate.assert_not_called()
    ctx = dict(
        rank=0,
        R=2,
        S=1,
        K=1,
        E=2,
        B=1,
        NvS=1,
        config=MoonEPConfig(),
        load_stats_barrier_mode=0,
        planning_num_sms=8,
        planning_workspace=torch.zeros(1, dtype=torch.int32),
    )
    plan = SimpleNamespace(
        dst=None, experts_to_copy=None, dup_groups=None, dup_loffs=None, dup_counts=None, local_counts=None
    )
    for _ in range(2):
        planning.compute(ctx, None, None, plan)
    translate.assert_called_once_with(8192, "planning_workspace")
    assert launch.call_args.args[8:10] == (12288, 128)
    planning.destroy()
    planning.destroy()
    allocation.destroy.assert_called_once_with()


def test_shmem_keeps_cpp_symbols_private(native_ops):
    from vllm_ascend.moonep.runtime_audit import audit_loaded_shmem_library

    library = audit_loaded_shmem_library()["realpath"]
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", "--format=posix", library], text=True)
    exports = {line.split()[0] for line in symbols.splitlines()}
    assert {"aclshmemx_init_attr_with_buffers", "aclshmem_finalize"} <= exports
    # Both SHMEM and MemFabric instantiate std::vector for incompatible hybm_exchange_info types.
    assert not {name for name in exports if name.startswith("_Z")}


def test_public_extension_registers_moonep_without_shmem(native_ops):
    # Test import order in a fresh interpreter. The parent has already loaded MoonEP.
    script = textwrap.dedent("""
        import sys
        from pathlib import Path

        import torch
        import torch_npu
        from vllm_ascend.utils import bootstrap_custom_op_env

        def shmem_paths():
            return {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                    if "/libshmem.so" in line}

        bootstrap_custom_op_env()
        before = shmem_paths()
        from vllm_ascend import vllm_ascend_C

        for op in ("planning", "dispatch", "dispatch.mxfp8", "prefetch", "combine_publish",
                   "combine_weighted", "home_gmm", "gmm2_out"):
            assert torch._C._dispatch_has_kernel_for_dispatch_key("_C_ascend::moonep_" + op, "PrivateUse1"), op
        assert "vllm_ascend.moonep._C" not in sys.modules
        assert shmem_paths() == before
        assert not hasattr(torch.ops._moonep_runtime, "communication_state")

        from vllm_ascend import moonep
        assert moonep.ShmemRuntime is not None
        assert len(shmem_paths()) == 1
        try:
            torch.ops._moonep_runtime.communication_state()
        except RuntimeError as exc:
            assert "Initialize MoonEP SHMEM" in str(exc), str(exc)
        else:
            raise AssertionError("A fresh process unexpectedly has an initialized SHMEM group")
    """)
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize(
    ("name", "written"),
    [
        (
            "moonep_planning",
            {
                "dst",
                "cu_seqlens",
                "experts_to_copy",
                "dup_groups",
                "dup_loffs",
                "dup_counts",
                "local_workspace",
                "local_counts",
            },
        ),
        ("moonep_dispatch", {"hidden_buf", "weights_buf", "sync"}),
        ("moonep_dispatch.mxfp8", {"output", "output_scales", "packed_input", "hidden_buf", "weights_buf", "sync"}),
        ("moonep_prefetch", {"slots"}),
        ("moonep_combine_weighted", {"output", "sync", "scratch"}),
        ("moonep_gmm2_out", {"out"}),
        ("moonep_combine_publish", {"destination"}),
        ("moonep_home_gmm", {"output"}),
    ],
)
def test_native_registration(native_ops, name, written):
    packet, _, overload = name.partition(".")
    op = getattr(getattr(native_ops, packet), overload or "default")
    assert op.has_kernel_for_dispatch_key(torch._C.DispatchKey.PrivateUse1)
    assert {arg.name for arg in op._schema.arguments if arg.alias_info and arg.alias_info.is_write} == written


class CaptureMoonEPOps(TorchDispatchMode):
    """Capture the real dispatcher calls with CPU tensors, without submitting work to SHMEM."""

    def __init__(self):
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.namespace == "_C_ascend" and any(isinstance(arg, torch.Tensor) for arg in args):
            self.calls.append((func, args))
            if func == torch.ops._C_ascend.moonep_prefetch.default:
                return args[1]
            return None
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("udma", [False, True])
@pytest.mark.parametrize("dedup", [False, True])
def test_launchers_use_registered_schemas(native_ops, udma, dedup):
    from vllm_ascend.moonep.ops import DispatchOp, PrefetchOp

    ids = torch.zeros(1, dtype=torch.int32)
    hidden = torch.zeros(1, 1, dtype=torch.bfloat16)
    sync = torch.zeros(8, dtype=torch.uint8)
    plan = SimpleNamespace(dst=ids, dup_groups=ids, dup_loffs=ids, dup_counts=ids)
    ctx = dict(
        hidden_buf=hidden,
        dispatch_sync_buffer=sync,
        S=1,
        K=1,
        H=1,
        R=1,
        E=1,
        B=1,
        rank=0,
        num_valid_tokens=1,
        config=MoonEPConfig(enable_source_deduplication=dedup),
        use_udma=udma,
    )
    home = hidden.reshape(1, 1, 1)
    slots = torch.empty_like(home)
    with CaptureMoonEPOps() as capture:
        launchers.launch_planning_op(
            ids,
            ids,
            ids,
            ids,
            ids,
            ids,
            ids,
            ids,
            128,
            64,
            1,
            1,
            1,
            1,
            1,
            1,
            8,
            0,
            1,
            enable_source_deduplication=dedup,
            load_stats_barrier_mode=2,
            local_counts=None,
        )
        DispatchOp().compute(ctx, hidden, None, plan)
        launchers.launch_fused_mxfp8_dispatch(ctx, hidden, ids, hidden, ids, ids, hidden if udma else None, None, plan)
        assert PrefetchOp().compute(ctx, home, slots, ids) is slots
    assert [call[0] for call in capture.calls] == [
        native_ops.moonep_planning.default,
        native_ops.moonep_dispatch.default,
        native_ops.moonep_dispatch.mxfp8,
        native_ops.moonep_prefetch.default,
    ]
    assert [arg.name for arg in native_ops.moonep_planning.default._schema.arguments][-3:] == [
        "enable_source_deduplication",
        "load_stats_barrier_mode",
        "local_counts",
    ]
    assert capture.calls[0][1][19:21] == (dedup, 2)
    assert capture.calls[2][1][-2] is dedup
    assert all(args[-1] is udma for _, args in capture.calls[1:])


def test_weighted_combine_reuses_growing_workspace(native_ops, monkeypatch):
    from vllm_ascend.moonep.ops import CombineOp

    stage = CombineOp()
    hidden = torch.empty(8, 32, dtype=torch.bfloat16)
    ids = torch.zeros(8, dtype=torch.int32)
    weights = torch.ones(8, dtype=torch.float32)
    sync = torch.empty(32, dtype=torch.uint8)
    plan = SimpleNamespace(dst=ids, dup_groups=ids, dup_loffs=ids, dup_counts=ids)
    ctx = dict(hidden_buf=hidden, combine_sync_buffer=sync, S=4, K=1, H=32, R=1, rank=0, num_valid_tokens=4)
    stream = Mock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda device: stream)
    with CaptureMoonEPOps() as capture:
        ctx["use_udma"] = False
        stage.compute_weighted(ctx, hidden, plan, weights)
        assert stage._local_workspace is None
        ctx["use_udma"] = True
        for tokens in (4, 8, 4):
            ctx.update(S=tokens, num_valid_tokens=tokens)
            stage.compute_weighted(ctx, hidden, plan, weights)
    assert all(op == native_ops.moonep_combine_weighted.default for op, _ in capture.calls)
    args4, args8, args4_again = [args for _, args in capture.calls[1:]]
    assert all(args[-2] is sync for args in (args4, args8, args4_again))
    bytes_per_route = hidden.size(1) * hidden.element_size() + ids.element_size()
    assert args4[-1].numel() == 4 * bytes_per_route
    assert args8[-1].numel() == 8 * bytes_per_route
    assert args4_again[-1] is args8[-1]
    stream.synchronize.assert_called_once()
    stage.destroy()
    assert stage._local_workspace is None


@pytest.mark.parametrize("ranks, use_udma", [(2, False), (8, True)])
@pytest.mark.parametrize(("barrier", "expected"), [("auto", 0), ("push", 1), ("pull", 2)])
def test_buffer_transport_and_slots(native_ops, monkeypatch, ranks, use_udma, barrier, expected):
    from vllm_ascend.moonep import api

    def allocate(shape, dtype, device):
        tensor = torch.zeros(shape, dtype=dtype)
        tensor._vmm_allocation = SimpleNamespace(size=tensor.nbytes)
        return tensor

    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda _: SimpleNamespace(name="Ascend950"))
    monkeypatch.setattr(api, "_is_ascend950", lambda *_: True)
    monkeypatch.setattr(api, "create_vmm_physical", allocate)
    monkeypatch.setattr(api, "PlanningOp", lambda _: SimpleNamespace(allocation_bytes=128))
    monkeypatch.setattr(api, "planning_workspace_sizes", lambda *_: (16, 128))
    monkeypatch.setattr(api, "_log_context_buffer_size", lambda _: None)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda size, dtype, device: empty(size, dtype=dtype))
    config = MoonEPConfig(
        transport_type="udma" if use_udma else "mte", planning_num_cores=16, planning_load_stats_barrier_mode=barrier
    )
    ctx = api._create_context(32, 128, 2, 256, ranks, num_sms=8, group=None, rank=0, config=config)
    assert ctx["planning_num_sms"] == 16
    assert ctx["load_stats_barrier_mode"] == expected
    assert ctx["B"] == 256 // ranks
    assert ctx["use_udma"] is use_udma
