# SPDX-License-Identifier: Apache-2.0
"""Exercise real byte offsets on CPU, with ACL calls replaced by memmove."""

import sys
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.distributed.expert_transfer import expert_offload_manager, memfabric
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import (
    FullExpertPool,
    HostExpertStore,
    MXFPExpertAdapter,
)
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import PreparedExpertTensor
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import (
    TorchExpertTransfer,
    copy_physical,
    submit_acl,
    verify_physical,
)
from vllm_ascend.distributed.expert_transfer.memfabric import MAX_COPY_BYTES, STAGING_NAMES, MemfabricPool, copy_records
from vllm_ascend.quantization.quant_type import QuantType


def test_local_id_is_shifted_once_before_chunk_lookup():
    chunks = [torch.empty((n, 5), dtype=torch.uint8) for n in (32, 32, 14)]
    prepared = PreparedExpertTensor(chunks[0], 5, tuple(chunks[1:]), first_local_expert=34)
    assert prepared.num_experts == 78
    for expert in range(34, 112):
        buf, row = prepared.source_chunk(expert)
        assert buf is chunks[(expert - 34) // 32] and row == (expert - 34) % 32
    for expert in (-1, 0, 33, 112):
        with pytest.raises(IndexError):
            prepared.source_chunk(expert)


@pytest.mark.parametrize("chunked", [True, False])
def test_static_plan_uses_local_ids_and_coalesces_each_role(native_runtime, chunked):
    original = {name: torch.arange(112 * n).to(torch.uint8).reshape(112, n) for n, name in enumerate(STAGING_NAMES, 1)}
    resident = {key: data[:34].clone() for key, data in original.items()}
    target = {key: torch.zeros_like(data) for key, data in original.items()}
    store = SimpleNamespace(prepared={})
    for key, data in original.items():
        chunks = tuple(chunk.clone() for chunk in data[34:].split(32 if chunked else 78))
        store.prepared[key] = PreparedExpertTensor(chunks[0], data.shape[1], chunks[1:], first_local_expert=34)
    binding = SimpleNamespace(num_experts=112, slot_to_expert=tuple(range(34)))
    host, device = FullExpertPool.expert_loads(binding)
    assert host[0] == (34, 34)
    plan = TorchExpertTransfer._copy_parameters(store, target, host, resident, device)
    assert sum(r[3] == 1 for r in plan) == (12 if chunked else 4)
    assert sum(r[3] == 3 for r in plan) == 4
    submit_acl(plan, native_runtime.stream)
    for key, data in original.items():
        assert torch.equal(target[key], data)
    sparse = TorchExpertTransfer._copy_parameters(store, target, host[::2], None, ())
    assert len(sparse) == 4 * 39
    with pytest.raises(ValueError, match="destination row"):
        TorchExpertTransfer._copy_parameters(store, target, [(34, -1)], None, ())


@pytest.mark.parametrize(
    "quant_type,mega",
    [(QuantType.W4A8MXFP, True), (QuantType.W4A8MXFP, False), (QuantType.W4A4MXFP, False)],
)
def test_fixed_split_roundtrip(native_runtime, quant_type, mega):
    full = {key: torch.arange(6 * 24).to(torch.uint8).reshape(6, 4, 6) for key in STAGING_NAMES}

    def make_layer(rows):
        layer = torch.nn.Module()
        for name, values in full.items():
            payload = values[rows].clone()
            setattr(layer, name, torch.nn.Parameter(payload if mega else payload.transpose(1, 2), requires_grad=False))
        return layer

    layer = make_layer(slice(2))
    staging = make_layer(slice(2, None))
    reuse = {key: torch.empty(4 * 24, dtype=torch.uint8) for key in full}
    pointers = {buf.data_ptr() for buf in reuse.values()}
    layer.local_num_experts = 6
    store = HostExpertStore(layer, STAGING_NAMES)
    store.remember_layout((name, t) for name, t in full.items())
    resident = store.prepare_suffix(
        layer,
        staging,
        2,
        allocate=Mock(side_effect=AssertionError),
        reuse=reuse,
        scratch=torch.empty(96, dtype=torch.uint8),
    )
    host = store.prepared

    def convert(slot):
        if not mega:
            for param in slot.parameters():
                param.data = param.data.transpose(1, 2)

    scheme = SimpleNamespace(quant_type=quant_type, process_weights_after_loading=convert)
    rebuilt = MXFPExpertAdapter(layer, scheme).allocate_weights(store, 6, "cpu")
    assert not native_runtime.allocations
    assert not reuse and {buf.data.data_ptr() for buf in host.values()} == pointers
    assert native_runtime.calls.count((2, 4 * 24)) == 8
    for role, prefix in resident.items():
        assert prefix.shape[0] == 2
        assert host[role].data.shape == (4, 24)
        assert torch.equal(host[role].data, full["w13_weight"][2:].reshape(4, 24))
        assert rebuilt[role].stride() == prefix.stride() and rebuilt[role].shape[0] == 6
        assert torch.equal(
            prefix.reshape(2, -1) if mega else prefix.transpose(1, 2).reshape(2, -1),
            full["w13_weight"][:2].reshape(2, -1),
        )


def test_interleaved_expert_rows_fail_before_copy(native_runtime):
    layer = SimpleNamespace(local_num_experts=6, weight=torch.empty(2, 8))
    staging = SimpleNamespace(weight=torch.empty(8, 4).t())
    with pytest.raises(ValueError, match="storage-major"):
        HostExpertStore(layer, ("weight",)).prepare_suffix(layer, staging, 2)
    assert not native_runtime.calls


def test_split_verification_detects_corrupt_mega_suffix(native_runtime, monkeypatch):
    layer, staging = torch.nn.Module(), torch.nn.Module()
    for name in STAGING_NAMES:
        setattr(layer, name, torch.zeros((2, 8), dtype=torch.uint8))
        setattr(staging, name, torch.ones((4, 8), dtype=torch.uint8))
    calls = 0

    def corrupt(dst, *args, **kwargs):
        nonlocal calls
        copy_physical(dst, *args, **kwargs)
        calls += 1
        if calls == 1:
            dst[0] = 0

    monkeypatch.setattr(expert_offload_manager, "copy_physical", corrupt)
    layer.local_num_experts = 6
    store = HostExpertStore(layer, STAGING_NAMES)
    with pytest.raises(RuntimeError, match="byte verification"):
        store.prepare_suffix(layer, staging, 2, scratch=torch.empty(32, dtype=torch.uint8))


def test_physical_copy_rejects_shifted_overflow(native_runtime):
    t = torch.zeros(8, dtype=torch.uint8)
    with pytest.raises(ValueError, match="storage"):
        copy_physical(t[1:], t, 8, 2)
    with pytest.raises(ValueError, match="storage"):
        copy_physical(t, t, 8, 2, src_offset=1)
    assert not native_runtime.calls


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


@pytest.mark.parametrize("failure", [None, "ordinary", "capacity"])
def test_memfabric_verifies_weights_and_scratch_before_binding(native_runtime, monkeypatch, failure):
    from vllm_ascend.distributed.expert_transfer import static_policy

    options = SimpleNamespace(host_allocator="memfabric", verify_split=True, memfabric_pool_size_gb=1)
    policy = static_policy.StaticExpertPolicy(SimpleNamespace(expert_offload_config=options, enable_fused_mc2=1))
    policy.configure(SimpleNamespace(num_rotating=3, quant_type=QuantType.W4A8MXFP))
    pool = policy.memfabric
    monkeypatch.setattr(static_policy, "VERIFY_CHUNK_BYTES", 16)
    pool.capacity = 96 if failure == "capacity" else 128
    pool.pool = Mock(empty=lambda shape, dtype: torch.empty(shape, dtype=dtype))
    pool.pool.free.return_value = 0
    stage = policy._staging_modules[0] = torch.nn.Module()
    for key in STAGING_NAMES:
        setattr(stage, key, torch.nn.Parameter(torch.zeros((3, 8), dtype=torch.uint8), requires_grad=False))
    before = [p.data_ptr() for p in stage.parameters()]
    smaps = huge_mapping(0, 1 << 64, 4 if failure == "ordinary" else 2048)
    monkeypatch.setattr(memfabric, "open", Mock(return_value=StringIO(smaps)), raising=False)
    if failure:
        with pytest.raises(MemoryError if failure == "capacity" else RuntimeError, match="verification|HugeTLB"):
            policy.bind_staging()
        assert [p.data_ptr() for p in stage.parameters()] == before
        assert policy._reuse is None
    else:
        policy.bind_staging()
        assert policy._verify_scratch.data_ptr() in pool._buffers
        pointers = {name: p.data_ptr() for name, p in stage.named_parameters()}
        assert all(p in pool._buffers for p in pointers.values())
        with pytest.raises(RuntimeError, match="fixed after"):
            pool.allocate(1)
        # Mimic moving the checkpoint to the NPU and converting it in-place.
        layer = SimpleNamespace(local_num_experts=5)
        for name, param in stage.named_parameters():
            param.data = param.data.clone().fill_(17)
            setattr(layer, name, torch.empty((2, 8), dtype=torch.uint8))
        store = HostExpertStore(layer, STAGING_NAMES)
        store.prepare_suffix(layer, stage, 2, reuse=policy._reuse.pop(0), scratch=policy._verify_scratch)
        assert {key: value.data.data_ptr() for key, value in store.prepared.items()} == pointers
        assert all(value.data.eq(17).all() for value in store.prepared.values())
        del store
    assert not native_runtime.allocations
    policy.close()
    del stage
    assert not pool._buffers and pool.pool is None


def test_direct_memfabric_staging_lifetime_and_bounds(monkeypatch):
    pool = MemfabricPool(1)
    api = Mock(empty=lambda shape, dtype: torch.empty(shape, dtype=dtype))
    api.free.return_value = api.sparse_copy.return_value = 0
    pool.pool = api
    pool.device_id = 0
    stage = torch.nn.Module()
    for key in STAGING_NAMES:
        setattr(stage, key, torch.nn.Parameter(torch.zeros((3, 8), dtype=torch.uint8), requires_grad=False))
    original = dict(stage.named_parameters())
    smaps = Mock(side_effect=lambda *a, **kw: StringIO(huge_mapping(0, 1 << 64)))
    monkeypatch.setattr(memfabric, "open", smaps, raising=False)
    entries = pool.bind_staging({0: stage}, 3)
    smaps.assert_called_once()
    for key, buf in entries[0].items():
        assert original[key] is getattr(stage, key)
        assert buf.data_ptr() == original[key].data_ptr()
    device = SimpleNamespace(type="npu", index=0)
    for sparse in (False, True):
        with pytest.raises(ValueError, match="outside live"):
            pool.prepare([(100, buf.data_ptr() + 1, 24, 1)], device, sparse=sparse)
    make_tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda values, dtype, device: make_tensor(values, dtype=dtype))
    tensors = pool.prepare([(100, buf.data_ptr(), 24, 1)], device)
    pool.submit(tensors, device)
    assert [value.item() for value in tensors] == [buf.data_ptr(), 100, 24, 1]
    api.sparse_copy.assert_called_once()
    smaps.assert_called_once()
    pool.close()
    api.uninitialize.assert_not_called()
    del entries, buf, stage, original
    assert api.free.call_count == 4
    api.uninitialize.assert_called_once()


def test_int32_sparse_copy_boundary():
    n = MAX_COPY_BYTES
    assert copy_records([(10, 42, n + 4)]) == [(10, 42, n), (10 + n, 42 + n, 4)]


@pytest.mark.parametrize("mega", [False, True])
def test_static_loader_to_native_method(monkeypatch, native_runtime, mega):
    """Run the actual Ascend binding, EP loading, full pool and quantized apply."""
    from vllm_ascend.ascend_config import ExpertOffloadConfig
    from vllm_ascend.distributed.expert_transfer import expert_offload_method
    from vllm_ascend.distributed.expert_transfer import expert_offload_utils as offload
    from vllm_ascend.ops.fused_moe import routed_experts
    from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
    from vllm_ascend.quantization.methods.w4a8 import w4a8_mxfp4 as mxfp

    cfg = SimpleNamespace(
        enable_fused_mc2=int(mega),
        ascend_compilation_config=SimpleNamespace(enable_static_kernel=False),
        expert_offload_config=ExpertOffloadConfig(
            enabled=True, residency_policy="static", num_device_experts=2, prefetch_enabled=False
        ),
    )
    comm = object()
    extra = SimpleNamespace(use_mega_moe=mega, moe_comm_type=1 if mega else None, moe_comm_method=comm, capturing=False)
    monkeypatch.setattr(expert_offload_method, "_EXTRA_CTX", extra)
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ascend_forward_context",
        SimpleNamespace(_EXTRA_CTX=extra, MoECommType=SimpleNamespace(FUSED_MC2=1)),
    )
    monkeypatch.setattr("vllm.compilation.backends.model_tag", "backbone")
    monkeypatch.setattr(routed_experts, "get_ascend_config", lambda: cfg)
    monkeypatch.setattr(
        routed_experts,
        "get_current_vllm_config",
        lambda: SimpleNamespace(model_config=SimpleNamespace(runner_type="generate")),
    )
    monkeypatch.setattr(torch.Tensor, "npu", lambda self, **kwargs: self.clone(), raising=False)
    npu = native_runtime.npu
    npu.Event = Mock
    npu.current_stream = lambda *a: native_runtime.stream
    npu.is_current_stream_capturing = lambda: False
    npu.memory_allocated = Mock(side_effect=[1000, 1064])
    moe = SimpleNamespace(
        is_act_and_mul=True,
        hidden_dim=64,
        activation="silu",
        in_dtype=torch.uint8,
        rocm_aiter_fmoe_enabled=False,
        tp_shard_with_padding=False,
        intermediate_size_per_partition_unpadded=64,
        moe_parallel_config=SimpleNamespace(enable_eplb=False),
        has_bias=False,
        experts_per_token=4,
        num_local_experts=6,
        num_experts=12,
        intermediate_size_per_partition=64,
        hidden_dim_unpadded=64,
    )
    scheme = object.__new__(mxfp.AscendW4A8MXFPDynamicFusedMoEMethod)
    scheme.use_expert_weight_list = False
    scheme.group_size = 32
    scheme.get_weight = lambda rows, *args: {
        name: torch.zeros(rows, 4, 8, dtype=torch.uint8) for name in STAGING_NAMES[:2]
    }
    scheme.get_dynamic_quant_param = lambda rows, *args: {
        name: torch.zeros(rows, 4, 8, dtype=torch.uint8) for name in STAGING_NAMES[2:]
    }
    scheme.apply = Mock()
    if mega:
        monkeypatch.setattr(mxfp, "use_cann_megamoe", lambda _: True)
        monkeypatch.setattr(mxfp, "get_current_vllm_config", lambda: None)
        monkeypatch.setattr(mxfp, "_EXTRA_CTX", extra)
        monkeypatch.setattr(mxfp, "fp4_packed_nz", lambda: SimpleNamespace(cast=lambda x: x.clone()))
    else:
        scheme.process_weights_after_loading = Mock()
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
    with offload.loading(runner):
        layer = runner.model = routed_experts.AscendRoutedExperts(
            "experts", torch.uint8, moe, quant_config, expert_map_manager=ep
        )
        assert moe.num_local_experts == layer.local_num_experts == 6
        method = layer.quant_method
        assert type(method) is expert_offload_method.ExpertOffloadMoEMethod
        assert method.quant_method is scheme
        policy = offload.loading_policy()
        assert layer.local_num_experts == 6 and layer.w13_weight.shape[0] == 2
        assert policy._staging_modules[0].w13_weight.shape[0] == 4
        for index, name in enumerate(STAGING_NAMES):
            param = getattr(layer, name)
            for i in range(12):
                assert param.weight_loader(param, i + 12 * index, name, "w1", i, return_success=True) == (i in local)
        method.process_weights_after_loading(layer)
        assert not policy._staging_modules
    assert offload.loading_policy() is None
    offload.initialize(runner)
    binding = layer._expert_offload_binding
    assert binding.manager is offload.get_manager(layer) and runner.model_memory_usage == 2064
    assert not binding.host_store.tensors
    assert all(buf.num_experts == 4 and buf.first_local_expert == 2 for buf in binding.host_store.prepared.values())
    ids, weights, x = torch.tensor([[7, 3]]), torch.tensor([[0.6, 0.4]]), torch.ones(1, 4)
    binding.prefetch()
    method.apply(layer, x, weights, ids)
    scheme.apply.assert_called_once()
    call = scheme.apply.call_args.kwargs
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
        assert torch.equal(tensor.view(torch.uint8).reshape(6, -1), expected[:, None].expand(6, 32))
    release = policy.slot_states[0].slot_free.record
    release.reset_mock()
    scheme.apply.side_effect = RuntimeError("failed reader")
    with pytest.raises(RuntimeError, match="failed reader"):
        method.apply(layer, x, weights, ids)
    release.assert_called_once()
    assert extra.moe_comm_method is comm
    binding.manager.shutdown()


def test_static_bf16_replaces_registered_custom_op(monkeypatch):
    from vllm_ascend.ascend_config import ExpertOffloadConfig
    from vllm_ascend.distributed.expert_transfer import expert_offload_utils as offload
    from vllm_ascend.distributed.expert_transfer.expert_offload_method import ExpertOffloadMoEMethod
    from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

    monkeypatch.setattr("vllm.compilation.backends.model_tag", "backbone")
    cfg = SimpleNamespace(
        enable_fused_mc2=0,
        expert_offload_config=ExpertOffloadConfig(enabled=True, residency_policy="static", num_device_experts=2),
    )
    moe = SimpleNamespace(
        num_experts=6,
        num_local_experts=6,
        experts_per_token=4,
        has_bias=False,
        is_act_and_mul=True,
        hidden_dim_unpadded=8,
        intermediate_size_per_partition=4,
        intermediate_size_per_partition_unpadded=4,
    )
    layer = torch.nn.Module()
    layer.layer_name, layer.moe_config = "experts", moe
    layer.hidden_size, layer.params_dtype, layer.weight_loader = 8, torch.bfloat16, Mock()
    layer._map_global_expert_id_to_local_expert_id = int
    native = object.__new__(AscendUnquantizedFusedMoEMethod)
    torch.nn.Module.__init__(native)
    native.moe = moe
    with offload.loading(SimpleNamespace(ascend_config=cfg)):
        with offload.expert_offload_weights(layer, cfg, moe):
            layer.quant_method = native
            native.create_weights(
                layer, moe.num_local_experts, 8, 4, layer.params_dtype, weight_loader=layer.weight_loader
            )
        assert isinstance(layer.quant_method, ExpertOffloadMoEMethod)
        assert layer.quant_method.quant_method is native
        assert layer.w13_weight.shape == (2, 8, 8)
        assert offload.loading_policy()._staging_modules[0].w13_weight.shape == (4, 8, 8)


def test_static_load_failure_releases_context_and_pool():
    from vllm_ascend.ascend_config import ExpertOffloadConfig
    from vllm_ascend.distributed.expert_transfer import expert_offload_utils as offload

    options = ExpertOffloadConfig(
        enabled=True,
        residency_policy="static",
        num_device_experts=34,
        host_allocator="memfabric",
        transfer_backend="memfabric",
        memfabric_pool_size_gb=64,
        wrap_prefetch=True,
    )
    config = SimpleNamespace(expert_offload_config=options, enable_fused_mc2=1)
    with pytest.raises(RuntimeError, match="bad shard"), offload.loading(SimpleNamespace(ascend_config=config)):
        policy = offload.loading_policy()
        policy.configure(SimpleNamespace(num_rotating=78, quant_type=QuantType.W4A8MXFP))
        assert policy.memfabric.capacity == 64 << 30
        api = policy.memfabric.pool = Mock()
        raise RuntimeError("bad shard")
    assert offload.loading_policy() is None
    api.uninitialize.assert_called_once()


def test_static_restores_local_count_on_failed_initial_allocation(monkeypatch):
    from vllm_ascend.ascend_config import ExpertOffloadConfig
    from vllm_ascend.distributed.expert_transfer import expert_offload_utils as offload

    monkeypatch.setattr("vllm.compilation.backends.model_tag", "backbone")
    cfg = SimpleNamespace(
        enable_fused_mc2=0,
        expert_offload_config=ExpertOffloadConfig(enabled=True, residency_policy="static", num_device_experts=2),
    )
    moe = SimpleNamespace(num_local_experts=6, experts_per_token=4, has_bias=False)
    with offload.loading(SimpleNamespace(ascend_config=cfg)):
        with pytest.raises(RuntimeError, match="allocation failed"), offload.expert_offload_weights(None, cfg, moe):
            assert moe.num_local_experts == 2
            raise RuntimeError("allocation failed")
        assert moe.num_local_experts == 6


@pytest.mark.parametrize("failure", [None, "bind", "register"])
def test_hugetlb_registration_follows_storage(monkeypatch, failure):
    import gc
    import mmap

    from vllm_ascend.distributed.expert_transfer import hugetlb_host as host

    page = host.PAGE_BYTES
    memory = mmap.mmap(-1, 2 * page)
    allocate = Mock(return_value=memory)
    bind = Mock(return_value=int(failure == "bind"))
    register = Mock(side_effect=RuntimeError("pin failed") if failure == "register" else None)
    unregister = Mock()
    monkeypatch.setattr(
        host, "mmap", SimpleNamespace(mmap=allocate, MAP_ANONYMOUS=1, MAP_PRIVATE=2, PROT_READ=1, PROT_WRITE=2)
    )
    monkeypatch.setattr(host, "_mbind", lambda: bind)
    monkeypatch.setattr(torch.ops._C_ascend, "register_pinned_host_mmap", register, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "unregister_pinned_host_mmap", unregister, raising=False)
    if failure:
        with pytest.raises(OSError if failure == "bind" else RuntimeError):
            host.allocate_buffer(page + 1, 3)
        assert memory.closed
        unregister.assert_not_called()
        if failure == "bind":
            register.assert_not_called()
        return

    source = host.allocate_buffer(page + 1, 3)
    address = source.data_ptr()
    assert source.numel() == page + 1
    assert allocate.call_args.args == (-1, 2 * page)
    assert allocate.call_args.kwargs["flags"] & host.MAP_HUGETLB
    assert bind.call_args.args[3]._obj.value == 1 << 3
    region = register.call_args.args[0]
    assert region.data_ptr() == address and region.numel() == 2 * page
    view = source[page:]
    del source
    gc.collect()
    unregister.assert_not_called()
    assert not memory.closed
    del view
    gc.collect()
    unregister.assert_called_once_with(region)
    assert memory.closed


@pytest.mark.parametrize("fail_attributes", [True, False])
def test_va0_releases_registered_pointer_after_last_view(monkeypatch, fail_attributes):
    import ctypes

    from vllm_ascend.distributed.expert_transfer import va0_pinned as va0

    memory = ctypes.create_string_buffer(16)
    lib = Mock()

    def allocate(out, n, cfg):
        assert cfg._obj.attrs[0].value.vaFlag == 0
        out._obj.value = ctypes.addressof(memory)
        return 0

    lib.aclrtMallocHostWithCfg.side_effect = allocate
    lib.aclrtPointerGetAttributes.return_value = int(fail_attributes)
    lib.aclrtFreeHost.return_value = 0
    monkeypatch.setattr(va0, "api", lambda: lib)
    if fail_attributes:
        with pytest.raises(RuntimeError, match="pointer attributes"):
            va0.empty_registered(16)
    else:
        view = va0.empty_registered(16)[2:]
        assert view.data_ptr() == ctypes.addressof(memory) + 2
        lib.aclrtFreeHost.assert_not_called()
        del view
    lib.aclrtFreeHost.assert_called_once()
    assert lib.aclrtFreeHost.call_args.args[0].value == ctypes.addressof(memory)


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
