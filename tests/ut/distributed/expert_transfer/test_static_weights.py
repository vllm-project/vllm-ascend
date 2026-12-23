# SPDX-License-Identifier: Apache-2.0
"""Exercise real byte offsets on CPU, with ACL calls replaced by memmove."""

import ctypes
import gc
import sys
from contextlib import nullcontext
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend import cpu_binding
from vllm_ascend.ascend_config import ExpertOffloadConfig
from vllm_ascend.distributed.expert_transfer import (
    expert_offload_manager,
    expert_offload_method,
    memfabric,
    static_policy,
)
from vllm_ascend.distributed.expert_transfer import expert_offload_utils as offload
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import HostExpertStore
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import (
    TorchExpertTransfer,
    copy_physical,
    submit_acl,
    verify_physical,
)
from vllm_ascend.distributed.expert_transfer.memfabric import MAX_COPY_BYTES, STAGING_NAMES, copy_records
from vllm_ascend.distributed.expert_transfer.vmm import VMMExpertStorage
from vllm_ascend.models.host_offload import track_host_offload_owners
from vllm_ascend.ops.fused_moe import routed_experts
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.w4a4 import w4a4_mxfp4 as w4a4
from vllm_ascend.quantization.methods.w4a8 import w4a8_mxfp4 as mxfp
from vllm_ascend.quantization.quant_type import QuantType


@pytest.mark.parametrize("chunk_size,records", [(32, 12), (78, 4)])
def test_static_plan_uses_local_ids_and_coalesces_each_role(native_runtime, chunk_size, records):
    original = {name: torch.arange(112 * n).to(torch.uint8).reshape(112, n) for n, name in enumerate(STAGING_NAMES, 1)}
    target = {key: data.clone() for key, data in original.items()}
    store = SimpleNamespace(prepared={})
    for key, data in original.items():
        target[key][34:].zero_()
        chunks = [part.clone() for part in data[34:].split(chunk_size)]
        store.prepared[key] = offload.PreparedExpertTensor(
            chunks[0], data.shape[1], tuple(chunks[1:]), first_local_expert=34
        )
    # The full readback covers all valid local ids, including both chunk boundaries.
    for expert in (-1, 0, 33, 112):
        with pytest.raises(IndexError):
            store.prepared[STAGING_NAMES[0]].source_chunk(expert)
    host = [(i, i) for i in range(34, 112)]
    plan = TorchExpertTransfer._copy_parameters(store, target, host, None, ())
    assert len(plan) == records and all(r[3] == 1 for r in plan)
    submit_acl(plan, native_runtime.stream)
    for key, data in original.items():
        assert torch.equal(target[key], data)
    sparse = TorchExpertTransfer._copy_parameters(store, target, host[::2], None, ())
    assert len(sparse) == 4 * 39
    with pytest.raises(ValueError, match="destination row"):
        TorchExpertTransfer._copy_parameters(store, target, [(34, -1)], None, ())


@pytest.fixture
def vmm_runtime(native_runtime):
    """Track physical aliasing and back each virtual address with a separate CPU buffer."""
    rt = sys.modules["acl"].rt
    buffers, mappings = {}, {}
    handles: set[int] = set()

    def reserve(n, *_):
        buf = ctypes.create_string_buffer(n)
        addr = ctypes.addressof(buf)
        buffers[addr] = buf
        return addr, 0

    def physical(n, *_):
        h = len(handles) + 1
        handles.add(h)
        return h, 0

    def bind(ptr, n, offset, handle, flags):
        assert offset == flags == 0 and handle in handles
        mappings[ptr] = (n, handle)
        return 0

    def free(h):
        assert not mappings
        handles.remove(h)
        return 0

    def construct(meta, storage):
        # A5 retags a directly constructed 4D ND scale as NCHW.
        if meta["npu_format"] == npu.Format.ND:
            assert len(meta["size"]) == 3
        return torch.empty(0, dtype=meta["dtype"]).set_(storage, 0, meta["size"], meta["stride"])

    rt.mem_get_allocation_granularity = lambda *_: (32, 0)
    rt.reserve_mem_address, rt.malloc_physical, rt.map_mem = reserve, physical, bind
    rt.unmap_mem = lambda ptr: mappings.pop(ptr) and 0
    rt.free_physical = free
    rt.release_mem_address = lambda ptr: buffers.pop(ptr) and 0
    native_runtime.npu.device = lambda _: nullcontext()
    npu = native_runtime.torch_npu
    npu.Format = SimpleNamespace(ND=2)
    npu.get_npu_format = lambda t: npu.Format.ND if t.ndim == 4 else 29
    npu._C = SimpleNamespace(
        _construct_storage_from_data_pointer=lambda ptr, dev, n: torch.frombuffer(
            buffers[ptr], dtype=torch.uint8, count=n
        ).untyped_storage(),
        _construct_NPU_Tensor_From_Storage_And_Metadata=construct,
    )
    yield mappings
    if mappings:  # A failed mock call can retain its last view in a traceback.
        gc.collect()
    assert not mappings and not handles and not buffers


@pytest.mark.parametrize("transpose", [False, True])
def test_vmm_dual_views_share_prefix_and_rotate_suffix(native_runtime, vmm_runtime, transpose):
    pool = VMMExpertStorage(torch.device("cpu"))
    views = []
    for i in range(2):
        data = torch.arange(48, dtype=torch.uint8) + 48 * i
        weight, scale = data.view(2, 4, 6), data.view(2, 4, 3, 2)
        if transpose:
            weight, scale = weight.transpose(1, 2), scale.transpose(1, 2)
        prefix = dict(weight=weight, scale=scale, bias=data[:2].view(2, 1).clone())
        layer = SimpleNamespace(**{k: v.clone() for k, v in prefix.items()})
        a, b = pool.bind(layer, prefix, 6)
        views.append((a, b))
        for key, expected in prefix.items():
            assert torch.equal(getattr(layer, key), expected)
            assert torch.equal(a[key][:2], expected)
            assert a[key].stride() == b[key].stride() == expected.stride()
            assert a[key].shape == b[key].shape == (6, *expected.shape[1:])
            assert a[key].data_ptr() != b[key].data_ptr()
            assert vmm_runtime[a[key].data_ptr()] == vmm_runtime[b[key].data_ptr()]
    # S ends at byte 48 in a private 64-byte block. The small bias never needs a shared page.
    for key in ("weight", "scale"):
        ptr = [slot[key].data_ptr() for pair in views for slot in pair]
        assert vmm_runtime[ptr[0]] != vmm_runtime[ptr[2]]
        assert vmm_runtime[ptr[0]][0] == 64
        tails = [vmm_runtime[p + 64] for p in ptr]
        assert tails[:2] == tails[2:] and tails[0] != tails[1] and tails[0][0] == 96
    assert len(vmm_runtime) == 20
    assert native_runtime.calls.count((3, 48)) == 4
    alias = a["weight"].detach()
    del a, b, views
    pool.close()
    assert vmm_runtime
    del alias
    assert not vmm_runtime


def test_vmm_partial_mapping_failure_releases_once(vmm_runtime):
    pool = VMMExpertStorage(torch.device("cpu"))
    bind = pool.rt.map_mem
    pool.rt.map_mem = lambda *args: 123 if vmm_runtime else bind(*args)
    layer = SimpleNamespace(weight=torch.ones(2, 16))
    with pytest.raises(RuntimeError, match="ACL error 123"):
        pool.bind(layer, {"weight": layer.weight}, 6)
    pool.close()
    pool.close()


def test_interleaved_expert_rows_fail_before_copy(native_runtime):
    layer = SimpleNamespace(local_num_experts=6, weight=torch.empty(2, 8))
    staging = SimpleNamespace(weight=torch.empty(8, 4).t())
    with pytest.raises(ValueError, match="storage-major"):
        HostExpertStore(layer, ("weight",)).prepare_suffix(layer, staging, 2)
    assert not native_runtime.calls


def test_split_verification_detects_corrupt_suffix(native_runtime, monkeypatch):
    layer = SimpleNamespace(local_num_experts=6, weight=torch.zeros(2, 8, dtype=torch.uint8))
    stage = SimpleNamespace(weight=torch.ones(4, 8, dtype=torch.uint8))

    def corrupt(dst, *args, **kwargs):
        copy_physical(dst, *args, **kwargs)
        dst[0] = 0

    monkeypatch.setattr(expert_offload_manager, "copy_physical", corrupt)
    with pytest.raises(RuntimeError, match="byte verification"):
        HostExpertStore(layer, ("weight",)).prepare_suffix(layer, stage, 2, scratch=torch.empty(32, dtype=torch.uint8))


def test_physical_copy_rejects_shifted_overflow(native_runtime):
    t = torch.zeros(8, dtype=torch.uint8)
    with pytest.raises(ValueError, match="storage"):
        copy_physical(t[1:], t, 8, 2)
    with pytest.raises(ValueError, match="storage"):
        copy_physical(t, t, 8, 2, src_offset=1)
    assert not native_runtime.calls


def test_byte_check_covers_partial_last_chunk(native_runtime):
    buf = torch.arange(44, dtype=torch.uint8)
    expected = buf[3:40].clone()
    scratch = torch.empty(5, dtype=torch.uint8)
    verify_physical(buf, expected, 3, scratch)
    assert native_runtime.calls.count((2, 5)) == 7
    assert native_runtime.calls.count((2, 2)) == 1
    expected[-1] = 0
    with pytest.raises(RuntimeError, match="offset 38"):
        verify_physical(buf, expected, 3, scratch)


def huge_mapping(start, stop, page_kb=2048, flags="rd wr ht"):
    return f"{start:x}-{stop:x} rw-p 0 00:00 0\nKernelPageSize:  {page_kb} kB\nVmFlags: {flags}\n"


@pytest.mark.parametrize("middle", ["huge", "4k", "thp", "gap", "unknown", "denied"])
def test_memfabric_validates_every_mapping_in_a_source(monkeypatch, middle):
    page = 2 << 20
    mappings = {
        "huge": huge_mapping(page, 2 * page),
        "4k": huge_mapping(page, 2 * page, 4),
        "thp": huge_mapping(page, 2 * page, flags="rd wr hg"),
        "gap": "",
        "unknown": f"{page:x}-{2 * page:x} rw-p 0 00:00 0\nVmFlags: rd wr ht\n",
    }
    smaps = huge_mapping(0, page) + mappings.get(middle, "") + huge_mapping(2 * page, 4 * page)
    reader = Mock(return_value=StringIO(smaps), side_effect=PermissionError if middle == "denied" else None)
    monkeypatch.setattr(memfabric, "open", reader, raising=False)
    buffers = {3 * page: torch.empty(1, dtype=torch.uint8), page - 1: torch.empty(page + 2, dtype=torch.uint8)}
    if middle == "huge":
        memfabric.verify_hugetlb(buffers)
    else:
        with pytest.raises(RuntimeError, match="HugeTLB"):
            memfabric.verify_hugetlb(buffers)


def static_config(mega=False, **options):
    return SimpleNamespace(
        enable_fused_mc2=int(mega),
        ascend_compilation_config=SimpleNamespace(enable_static_kernel=False),
        expert_offload_config=ExpertOffloadConfig(
            enabled=True, residency_policy="static", num_device_experts=2, **options
        ),
    )


@pytest.fixture
def staging(monkeypatch, native_runtime):
    cfg = static_config(host_allocator="memfabric", verify_split=True, memfabric_pool_size_gb=1)
    policy = static_policy.StaticExpertPolicy(cfg)
    policy.configure(SimpleNamespace(num_rotating=3, quant_type=QuantType.W4A8MXFP))
    monkeypatch.setattr(static_policy, "VERIFY_CHUNK_BYTES", 16)
    pool = policy.memfabric
    pool.device_id = 0
    pool.pool = Mock(empty=lambda shape, dtype: torch.empty(shape, dtype=dtype))
    pool.pool.free.return_value = pool.pool.sparse_copy.return_value = 0
    stage = policy._staging_modules[0] = torch.nn.Module()
    for key in STAGING_NAMES:
        stage.register_parameter(key, torch.nn.Parameter(torch.zeros(3, 8, dtype=torch.uint8), False))
    reader = Mock(return_value=StringIO(huge_mapping(0, 1 << 64)))
    monkeypatch.setattr(memfabric, "open", reader, raising=False)
    yield policy, stage, reader
    assert not native_runtime.allocations
    policy.close_host_offload()


@pytest.mark.parametrize("failure", ["ordinary", "capacity", "weight_dtype", "scale_dtype"])
def test_memfabric_rejects_before_rebinding(staging, failure):
    policy, stage, reader = staging
    if failure == "weight_dtype":
        stage.w2_weight.data = stage.w2_weight.data.view(torch.float8_e8m0fnu)
    elif failure == "scale_dtype":
        stage.w2_weight_scale.data = stage.w2_weight_scale.data.half()
    before = [p.data_ptr() for p in stage.parameters()]
    if failure == "capacity":
        policy.memfabric.capacity = 96  # Weights fit, but not the verification buffer.
    elif failure == "ordinary":
        reader.return_value = StringIO(huge_mapping(0, 1 << 64, 4))
    error = {"capacity": MemoryError, "ordinary": RuntimeError}.get(failure, ValueError)
    with pytest.raises(error, match="verification|HugeTLB|staging parameter"):
        policy.bind_staging()
    assert [p.data_ptr() for p in stage.parameters()] == before
    assert policy._reuse is None


@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float8_e8m0fnu])
def test_memfabric_reuses_staging_and_keeps_aliases_alive(staging, native_runtime, scale_dtype):
    policy, stage, reader = staging
    pool = policy.memfabric
    api = pool.pool
    params = dict(stage.named_parameters())
    for name, param in params.items():
        if name.endswith("_scale"):
            param.data = param.data.view(scale_dtype)
    policy.bind_staging()
    assert policy._verify_scratch.data_ptr() in pool._buffers
    with pytest.raises(RuntimeError, match="fixed after"):
        pool.allocate(1)
    pointers = {name: p.data_ptr() for name, p in params.items()}
    layer = SimpleNamespace(local_num_experts=5)
    for name, param in params.items():
        assert param is getattr(stage, name) and pointers[name] in pool._buffers
        assert param.dtype == (scale_dtype if name.endswith("_scale") else torch.uint8)
        param.data = param.data.clone()
        param.data.view(torch.uint8).fill_(17)
        setattr(layer, name, torch.empty((2, 8), dtype=param.dtype))
    store = HostExpertStore(layer, STAGING_NAMES)
    reuse = policy._reuse.pop(0)
    store.prepare_suffix(layer, stage, 2, reuse=reuse, scratch=policy._verify_scratch)
    assert not reuse and {k: t.data.data_ptr() for k, t in store.prepared.items()} == pointers
    assert all(t.data.eq(17).all() for t in store.prepared.values())
    assert native_runtime.calls.count((2, 24)) == len(STAGING_NAMES)  # One D2H per weight.
    reader.assert_called_once()
    policy.close_host_offload()
    api.uninitialize.assert_not_called()
    del store
    assert not pool._buffers and api.free.call_count == len(STAGING_NAMES) + 1
    api.uninitialize.assert_called_once()


def test_memfabric_reports_unreleased_bytes_on_close():
    pool = memfabric.MemfabricPool(1)
    api = pool.pool = Mock(empty=lambda shape, dtype: torch.empty(shape, dtype=dtype))
    api.free.side_effect = [1, 0]
    first, last = pool.allocate(32), pool.allocate(8)
    del first, last
    with pytest.raises(RuntimeError, match="32 bytes"):
        pool.close()
    assert api.free.call_count == 2
    api.uninitialize.assert_not_called()


def test_memfabric_transfer_bounds_and_descriptors(staging, monkeypatch):
    policy, stage, reader = staging
    policy.bind_staging()
    pool = policy.memfabric
    buf = stage.w13_weight
    device = SimpleNamespace(type="npu", index=0)
    for sparse in (False, True):
        with pytest.raises(ValueError, match="outside live"):
            pool.prepare([(100, buf.data_ptr() + 1, 24, 1)], device, sparse=sparse)
    make_tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda values, dtype, device: make_tensor(values, dtype=dtype))
    records = [(100, buf.data_ptr(), 24, 1)]
    assert pool.prepare(records, device, sparse=False) == records
    tensors = pool.prepare(records, device)
    pool.submit(tensors, device)
    assert [value.item() for value in tensors] == [buf.data_ptr(), 100, 24, 1]
    pool.pool.sparse_copy.assert_called_once()
    reader.assert_called_once()


def test_int32_sparse_copy_boundary():
    n = MAX_COPY_BYTES
    assert copy_records([(10, 42, n + 4)]) == [(10, 42, n), (10 + n, 42 + n, 4)]


@pytest.fixture
def static_moe(monkeypatch):
    monkeypatch.setattr("vllm.compilation.backends.model_tag", "backbone")
    monkeypatch.setattr(
        routed_experts,
        "get_current_vllm_config",
        lambda: SimpleNamespace(model_config=SimpleNamespace(runner_type="generate")),
    )
    return SimpleNamespace(
        is_act_and_mul=True,
        hidden_dim=256,
        activation="silu",
        in_dtype=torch.uint8,
        rocm_aiter_fmoe_enabled=False,
        tp_shard_with_padding=False,
        intermediate_size_per_partition_unpadded=256,
        moe_parallel_config=SimpleNamespace(enable_eplb=False),
        has_bias=False,
        experts_per_token=4,
        num_local_experts=6,
        num_experts=12,
        intermediate_size_per_partition=256,
        hidden_dim_unpadded=256,
    )


@pytest.mark.parametrize("layout", ["gmm", "mega", "swiglu_oai"])
def test_static_loader_to_native_method(monkeypatch, native_runtime, vmm_runtime, static_moe, layout):
    """Load noncontiguous EP ids and check the resident and staged layouts for each native scheme."""
    from vllm_ascend import ascend_forward_context as context

    moe = static_moe
    mega = layout == "mega"
    cfg = static_config(mega, prefetch_enabled=False)
    comm = object()
    mode = context.MoECommType.FUSED_MC2 if mega else None
    extra = SimpleNamespace(use_mega_moe=mega, moe_comm_type=mode, moe_comm_method=comm, capturing=False)
    for module in (context, expert_offload_method, mxfp):
        monkeypatch.setattr(module, "_EXTRA_CTX", extra)
    monkeypatch.setattr(routed_experts, "get_ascend_config", lambda: cfg)
    monkeypatch.setattr(torch.Tensor, "npu", lambda self, **kwargs: self.clone(), raising=False)
    npu = native_runtime.npu
    npu.Event = Mock
    npu.current_stream = lambda *a: native_runtime.stream
    npu.is_current_stream_capturing = lambda: False
    npu.memory_allocated = Mock(side_effect=[1000, 1064])
    if layout == "swiglu_oai":
        moe.activation = w4a4.MoEActivation.SWIGLUOAI_UNINTERLEAVE
        moe.swiglu_limit = 7.0
        scheme = object.__new__(w4a4.AscendW4A4MXFP4DynamicFusedMoEMethod)
        monkeypatch.setattr(w4a4, "get_current_vllm_config", lambda: SimpleNamespace(quant_config=None))
        monkeypatch.setattr(w4a4, "use_cann_megamoe", lambda _: False)
        monkeypatch.setattr(w4a4, "can_use_gmm_swiglu_oai_mx_quant", lambda *a, **kw: True)
        cast = Mock(side_effect=lambda x: x.clone())
        monkeypatch.setattr(w4a4, "cast_mxfp4_swiglu_oai_weight", cast)
    else:
        scheme = object.__new__(mxfp.AscendW4A8MXFPDynamicFusedMoEMethod)
    scheme.use_expert_weight_list = False
    scheme.group_size = 32
    scheme.apply = lambda **kwargs: kwargs
    for module in (mxfp, static_policy):
        monkeypatch.setattr(module, "use_cann_megamoe", lambda _: mega)
        monkeypatch.setattr(module, "get_current_vllm_config", lambda: None)
    native = AscendFusedMoEMethod(scheme, moe)
    quant_config = SimpleNamespace(online_quantization_config=None, get_quant_method=Mock(return_value=native))
    local = {i: j for j, i in enumerate((7, 1, 9, 3, 5, 11))}

    def load(layer, param, value, weight_name, shard_id, expert_id, return_success=False):
        if expert_id in local:
            param[local[expert_id]].fill_(value)
        return return_success and expert_id in local

    ep = SimpleNamespace(
        local_num_experts=6,
        placement_strategy="round_robin",
        expert_map=torch.tensor([local.get(i, -1) for i in range(12)]),
        expert_mask=None,
        routing_tables=None,
        map_global_to_local=lambda i: local.get(i, -1),
    )
    native.maybe_roundup_sizes = lambda h, i, *args: (h, i)
    monkeypatch.setattr(routed_experts.RoutedExperts, "weight_loader", load)
    runner = SimpleNamespace(ascend_config=cfg, device="cpu", model_memory_usage=2000)
    with track_host_offload_owners() as owners:
        layer = runner.model = routed_experts.AscendRoutedExperts(
            "experts", torch.uint8, moe, quant_config, expert_map_manager=ep
        )
        assert moe.num_local_experts == layer.local_num_experts == 6
        assert "_get_quant_method" not in vars(layer)
        method = layer.quant_method
        assert type(method) is expert_offload_method.ExpertOffloadMoEMethod
        assert method.quant_method is scheme
        policy = layer._expert_offload_binding.static_policy
        assert owners == [policy]
        assert layer.w13_weight.shape[0] == 2
        assert policy._staging_modules[0].w13_weight.shape[0] == 4
        for index, name in enumerate(STAGING_NAMES):
            param = getattr(layer, name)
            for i in range(12):
                assert param.weight_loader(param, i + 12 * index, name, "w1", i, return_success=True) == (i in local)
        method.process_weights_after_loading(layer)
        assert not policy._staging_modules
        if layout == "swiglu_oai":
            assert [call.args[0].shape[0] for call in cast.call_args_list] == [2, 4]
            cast.reset_mock()
        resident = layer.w13_weight
        before = resident.clone()
        with pytest.raises(RuntimeError, match="reloaded"):
            resident.weight_loader(resident, 99, "w13_weight", "w1", 7)
        assert torch.equal(resident, before)
    monkeypatch.setattr(cpu_binding, "_PINNED_HOST_MEMORY_REGISTERED", False)
    offload.initialize(runner)
    assert cpu_binding.pinned_host_memory_registered()
    binding = layer._expert_offload_binding
    assert binding.manager is offload.get_manager(layer) and runner.model_memory_usage == 2064
    assert not binding.host_store.tensors
    assert all(buf.num_experts == 4 and buf.first_local_expert == 2 for buf in binding.host_store.prepared.values())
    ids, weights, x = torch.tensor([[7, 3]]), torch.tensor([[0.6, 0.4]]), torch.ones(1, 4)
    call = method.apply(layer, x, weights, ids)
    assert binding in binding.pool.owners
    view = call["layer"]
    assert call["topk_ids"] is ids and call["topk_weights"] is weights
    assert view.ascend_expert_map is layer.ascend_expert_map and extra.moe_comm_method is comm
    if mega:
        bundle = scheme.get_fused_mc2_weights(view)
        roles = (bundle.w1, bundle.w2, bundle.w1_scale, bundle.w2_scale)
        assert all(len(role) == 1 for role in roles)
        assert bundle.w1_scale[0].dtype == bundle.w2_scale[0].dtype == torch.float8_e8m0fnu
        tensors = [role[0] for role in roles]
    else:
        tensors = [getattr(view, name) for name in STAGING_NAMES]
    for index, tensor in enumerate(tensors):
        expected = torch.tensor(list(local), dtype=torch.uint8) + 12 * index
        assert torch.equal(tensor.view(torch.uint8).reshape(6, -1), expected[:, None].expand(6, tensor[0].numel()))
    release = policy.slot_states[0].slot_free.record
    release.reset_mock()
    scheme.apply = Mock(side_effect=RuntimeError("failed reader"))
    with pytest.raises(RuntimeError, match="failed reader"):
        method.apply(layer, x, weights, ids)
    release.assert_called_once()
    assert extra.moe_comm_method is comm
    binding.manager.shutdown()


@pytest.fixture
def build_bf16(monkeypatch, static_moe):
    from vllm.model_executor.layers.fused_moe import unquantized_fused_moe_method as bf16

    monkeypatch.setattr(bf16.UnquantizedFusedMoEMethod, "dispatch_forward", Mock())
    monkeypatch.setattr(bf16, "select_unquantized_moe_backend", lambda **kw: (None, None))
    monkeypatch.setattr(bf16.UnquantizedFusedMoEMethod, "maybe_roundup_sizes", lambda self, h, i, *a: (h, i))
    ep = Mock(local_num_experts=6, expert_map=None, expert_mask=None, routing_tables=None)
    ep.map_global_to_local = lambda i: i if i < 6 else -1

    def build(cfg):
        monkeypatch.setattr(routed_experts, "get_ascend_config", lambda: cfg)
        return routed_experts.AscendRoutedExperts("experts", torch.bfloat16, static_moe, None, expert_map_manager=ep)

    return build


def test_static_bf16_replaces_registered_custom_op(build_bf16):
    with track_host_offload_owners():
        layer = build_bf16(static_config())
        assert "_get_quant_method" not in vars(layer) and "_replace_quant_method" not in vars(layer)
        assert layer.moe_config.num_local_experts == layer.local_num_experts == 6
        assert isinstance(layer.quant_method, expert_offload_method.ExpertOffloadMoEMethod)
        assert isinstance(layer.quant_method.quant_method, routed_experts.AscendUnquantizedFusedMoEMethod)
        assert layer.w13_weight.shape == (2, 512, 256)
        assert layer._expert_offload_binding.static_policy._staging_modules[0].w13_weight.shape == (4, 512, 256)


def test_static_allocation_failure_restores_count_and_releases_pool(monkeypatch, static_moe, build_bf16):
    cfg = static_config(host_allocator="memfabric", transfer_backend="memfabric", memfabric_pool_size_gb=64)
    create = Mock(side_effect=MemoryError("allocation failed"))
    monkeypatch.setattr(routed_experts.UnquantizedFusedMoEMethod, "create_weights", create)
    with track_host_offload_owners() as owners:
        policy = static_policy.StaticExpertPolicy.for_current_load(cfg)
        assert policy.memfabric.capacity == 64 << 30
        api = policy.memfabric.pool = Mock()
        with pytest.raises(MemoryError):
            build_bf16(cfg)
        assert owners == [policy] and create.call_args.kwargs["num_experts"] == 2
        assert "_get_quant_method" not in vars(create.call_args.kwargs["layer"])
        owners[0].close_host_offload()
    assert static_moe.num_local_experts == 6
    with pytest.raises(RuntimeError, match="V2 model loading context"):
        static_policy.StaticExpertPolicy.for_current_load(cfg)
    api.uninitialize.assert_called_once()
