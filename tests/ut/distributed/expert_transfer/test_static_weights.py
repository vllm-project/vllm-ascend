# SPDX-License-Identifier: Apache-2.0
"""Exercise real byte offsets on CPU, with ACL calls replaced by memmove."""

import sys
from dataclasses import dataclass
from functools import wraps
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.distributed.expert_transfer import weight_layout
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import FullExpertPool
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import PreparedExpertTensor
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import (
    TorchExpertTransfer,
    copy_physical,
    submit_acl,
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


@pytest.mark.parametrize("chunked,combined", [(False, True), (True, True), (False, False)])
def test_static_plan_uses_local_ids_and_coalesces_each_role(native_runtime, chunked, combined):
    original = {name: torch.arange(112 * n).to(torch.uint8).reshape(112, n) for n, name in enumerate(STAGING_NAMES, 1)}
    resident = {key: data[:34].clone() for key, data in original.items()}
    target = {key: torch.zeros_like(data if combined else data[34:]) for key, data in original.items()}
    store = SimpleNamespace(prepared={})
    for key, data in original.items():
        chunks = tuple(chunk.clone() for chunk in data[34:].split(32 if chunked else 78))
        store.prepared[key] = PreparedExpertTensor(chunks[0], data.shape[1], chunks[1:], first_local_expert=34)
    binding = SimpleNamespace(num_experts=112, slot_to_expert=tuple(range(34)))
    host, device = FullExpertPool.expert_loads(binding, combined=combined)
    assert host[0] == (34, 34 if combined else 0)
    plan = TorchExpertTransfer._copy_parameters(store, target, host, resident, device)
    assert sum(r[3] == 1 for r in plan) == (12 if chunked else 4)
    assert sum(r[3] == 3 for r in plan) == (4 if combined else 0)
    submit_acl(plan, native_runtime.stream)
    for key, data in original.items():
        assert torch.equal(target[key], data if combined else data[34:])
    sparse = TorchExpertTransfer._copy_parameters(store, target, host[::2], None, ())
    assert len(sparse) == 4 * 39
    with pytest.raises(ValueError, match="destination row"):
        TorchExpertTransfer._copy_parameters(store, target, [(34, -1)], None, ())


@pytest.mark.parametrize("pre_sized", [True, False])
@pytest.mark.parametrize(
    "quant_type,mega",
    [(QuantType.W4A8MXFP, True), (QuantType.W4A8MXFP, False), (QuantType.W4A4MXFP, False)],
)
def test_fixed_split_roundtrip(native_runtime, monkeypatch, quant_type, mega, pre_sized):
    monkeypatch.setattr(weight_layout, "npu_format_of", lambda _: 0)
    full = {key: torch.arange(6 * 24).to(torch.uint8).reshape(6, 4, 6) for key in STAGING_NAMES}

    def make_layer(rows):
        layer = torch.nn.Module()
        for name, values in full.items():
            payload = values[rows].clone()
            if mega:
                setattr(layer, "cann_mega_moe_" + name + "_list", [payload])
            else:
                setattr(layer, name, torch.nn.Parameter(payload.transpose(1, 2), requires_grad=False))
        return layer

    layer = make_layer(slice(2 if pre_sized else 6))
    staging = make_layer(slice(2, None)) if pre_sized else None
    reuse = {key: torch.empty(4 * 24, dtype=torch.uint8) for key in full}
    pointers = {buf.data_ptr() for buf in reuse.values()}
    resident, host, layouts = weight_layout.prepare_fixed_weights(
        layer,
        staging,
        quant_type,
        mega=mega,
        static=2,
        rotating=4,
        allocate=Mock(side_effect=AssertionError),
        reuse=reuse,
        verify=True,
    )
    assert not reuse and {buf.data.data_ptr() for buf in host.values()} == pointers
    assert native_runtime.calls.count((2, 4 * 24)) == 8
    for role, prefix in resident.items():
        assert prefix.shape[0] == 2
        assert host[role].data.shape == (4, 24)
        assert torch.equal(host[role].data, full["w13_weight"][2:].reshape(4, 24))
        rebuilt = weight_layout.allocate_rows(prefix, 6, layouts[role], quant_type)
        assert rebuilt.stride() == prefix.stride()
        assert torch.equal(
            prefix.reshape(2, -1) if mega else prefix.transpose(1, 2).reshape(2, -1),
            full["w13_weight"][:2].reshape(2, -1),
        )


def test_split_verification_detects_corrupt_mega_suffix(native_runtime, monkeypatch):
    layer, staging = torch.nn.Module(), torch.nn.Module()
    for name in STAGING_NAMES:
        setattr(layer, "cann_mega_moe_" + name + "_list", [torch.zeros((2, 8), dtype=torch.uint8)])
        setattr(staging, "cann_mega_moe_" + name + "_list", [torch.ones((4, 8), dtype=torch.uint8)])
    calls = 0

    def corrupt(dst, *args, **kwargs):
        nonlocal calls
        copy_physical(dst, *args, **kwargs)
        calls += 1
        if calls == 1:
            dst[0] = 0

    monkeypatch.setattr(weight_layout, "copy_physical", corrupt)
    with pytest.raises(RuntimeError, match="byte verification"):
        weight_layout.prepare_fixed_weights(
            layer,
            staging,
            QuantType.W4A8MXFP,
            mega=True,
            static=2,
            rotating=4,
            allocate=lambda n: torch.empty(n, dtype=torch.uint8),
            reuse=None,
            verify=True,
        )


def test_physical_copy_rejects_shifted_overflow(native_runtime):
    t = torch.zeros(8, dtype=torch.uint8)
    with pytest.raises(ValueError, match="storage"):
        copy_physical(t[1:], t, 8, 2)
    with pytest.raises(ValueError, match="storage"):
        copy_physical(t, t, 8, 2, src_offset=1)
    assert not native_runtime.calls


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
    entries = pool.bind_staging({0: stage}, 3)
    for key, buf in entries[0].items():
        assert original[key] is getattr(stage, key)
        assert buf.data_ptr() == original[key].data_ptr()
    device = SimpleNamespace(type="npu", index=0)
    with pytest.raises(ValueError, match="outside live"):
        pool.prepare([(100, buf.data_ptr() + 1, 24, 1)], device)
    make_tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda values, dtype, device: make_tensor(values, dtype=dtype))
    tensors = pool.prepare([(100, buf.data_ptr(), 24, 1)], device)
    pool.submit(tensors, device)
    assert [value.item() for value in tensors] == [buf.data_ptr(), 100, 24, 1]
    api.sparse_copy.assert_called_once()
    pool.close()
    api.uninitialize.assert_not_called()
    del entries, buf, stage, original
    assert api.free.call_count == 4
    api.uninitialize.assert_called_once()


def test_int32_sparse_copy_boundary():
    n = MAX_COPY_BYTES
    assert copy_records([(10, 42, n + 4)]) == [(10, 42, n), (10 + n, 42 + n, 4)]


@pytest.mark.parametrize(
    "legacy,mega,merged", [(True, True, True), (False, True, True), (False, False, True), (False, False, False)]
)
def test_static_loader_to_first_reader(monkeypatch, native_runtime, load_hook_class, legacy, mega, merged):
    """Use the actual runner initialization, EP checkpoint routing, V2 pool and MLP hooks."""
    from vllm_ascend.ascend_config import ExpertOffloadConfig
    from vllm_ascend.distributed.expert_transfer import expert_offload_utils as offload
    from vllm_ascend.distributed.expert_transfer.split_apply import rotation_split_apply
    from vllm_ascend.expert_rotation.config import ExpertRotationConfig

    cfg = SimpleNamespace(
        expert_rotation_config=ExpertRotationConfig(enabled=legacy, num_rotating_experts=4, pre_sized=True),
        expert_offload_config=ExpertOffloadConfig(
            enabled=not legacy,
            residency_policy="static",
            num_device_experts=2,
            prefetch_enabled=False,
            merged_gmm=merged,
        ),
    )
    extra = SimpleNamespace(
        use_mega_moe=mega, moe_comm_type=1 if mega else None, capturing=False, is_decode_only_node=False
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ascend_forward_context",
        SimpleNamespace(_EXTRA_CTX=extra, MoECommType=SimpleNamespace(FUSED_MC2=1), use_cann_megamoe=lambda _: mega),
    )
    monkeypatch.setattr(sys.modules["vllm.config"], "get_current_vllm_config", lambda: None, raising=False)
    tags = SimpleNamespace(model_tag="backbone")
    monkeypatch.setattr(sys.modules["vllm.compilation"], "backends", tags, raising=False)
    monkeypatch.setattr(weight_layout, "npu_format_of", lambda _: 0)
    monkeypatch.setattr(torch.Tensor, "npu", lambda self, **kwargs: self.clone(), raising=False)
    npu = native_runtime.npu
    npu.empty_cache = Mock()
    npu.Event = Mock
    npu.current_stream = lambda *a: native_runtime.stream
    npu.is_current_stream_capturing = lambda: False
    npu.memory_allocated = Mock(side_effect=[1000, 1064])
    layer = torch.nn.Module()
    layer.params_dtype = torch.uint8
    layer.layer_name = "moe"
    layer.top_k = 4
    layer.local_num_experts = 6
    layer.ascend_expert_map = object()
    layer._map_global_expert_id_to_local_expert_id = lambda i: i - 6 if i >= 6 else -1

    def load(param, value, weight_name, shard_id, expert_id):
        if expert_id >= 6:
            param[expert_id - 6].fill_(value)

    layer.weight_loader = load

    allocations = []

    def parameters(names, rows):
        allocations.append((names, rows))
        return {name: torch.zeros((rows, 4), dtype=torch.uint8) for name in names}

    def set_weight_attrs(param, attributes):
        for key, value in attributes.items():
            setattr(param, key, value)

    method = load_hook_class(
        "vllm_ascend/quantization/method_adapters.py",
        "AscendFusedMoEMethod",
        {"create_weights"},
        object,
        {
            "torch": torch,
            "set_weight_attrs": set_weight_attrs,
            "FusedMoeWeightScaleSupported": SimpleNamespace(CHANNEL=SimpleNamespace(value="channel")),
        },
    )()
    method.quant_method = SimpleNamespace(
        validate_weight_shapes=lambda *args: None,
        get_weight=lambda rows, *args: parameters(STAGING_NAMES[:2], rows),
        get_dynamic_quant_param=lambda rows, *args: parameters(STAGING_NAMES[2:], rows),
    )

    def process(holder):
        if mega:
            for key in STAGING_NAMES:
                setattr(holder, "cann_mega_moe_" + key + "_list", [getattr(holder, key).detach().clone()])

    method.process_weights_after_loading = process
    runner = SimpleNamespace(model=layer, ascend_config=cfg, device="cpu", model_memory_usage=2000)
    moe = load_hook_class(
        "vllm_ascend/ops/fused_moe/fused_moe.py", "AscendMoERunner", {"_init_expert_rotation"}, object, {"wraps": wraps}
    )()
    moe.routed_experts = layer
    moe.hidden_size = 4
    moe.moe_config = SimpleNamespace(num_experts=12, num_local_experts=6, intermediate_size_per_partition=4)
    moe.quant_type = QuantType.W4A8MXFP
    moe._quant_method = method
    with offload.loading(runner):
        policy = offload.loading_policy()
        assert policy.merged_gmm is merged and not policy.list_layout
        with offload.expert_offload_weights(layer, cfg):
            method.create_weights(layer, 6, 4, 4, torch.uint8, weight_loader=layer.weight_loader)
            prefix = layer.w13_weight
            assert prefix.shape[0] == 2 and layer.local_num_experts == 6
        tags.model_tag = "draft"
        draft = torch.nn.Module()
        with offload.expert_offload_weights(draft, cfg):
            assert not draft._expert_rotation_enabled
        moe._init_expert_rotation()
        assert policy.options.num_device_experts == 2 and layer.w13_weight is prefix
        assert [rows for _, rows in allocations] == [2, 2, 4, 4]
        npu.empty_cache.assert_not_called()
        for name in STAGING_NAMES:
            param = getattr(layer, name)
            for i in range(12):
                param.weight_loader(param, i, name, "w1", i)
        method.process_weights_after_loading(layer)
    assert offload.loading_policy() is None
    assert method.process_weights_after_loading is process
    offload.initialize(runner)
    manager = offload.get_manager(layer)
    binding = layer._expert_offload_binding
    assert manager.observation_tokens is None and binding.manager is manager
    assert runner.model_memory_usage == 2064
    assert binding.num_experts == 6 and binding.slot_to_expert == (0, 1)
    assert not binding.host_store.tensors and not policy._staging_modules
    assert all(buf.num_experts == 4 and buf.first_local_expert == 2 for buf in binding.host_store.prepared.values())
    manager.has_prefill = False
    ctx = policy.make_runtime_ctx(0)
    extra.rotation_ctx = ctx

    @dataclass
    class Weights:
        w1: object
        w2: object
        w1_scale: object
        w2_scale: object
        w1_scale_bias: object = None
        w2_scale_bias: object = None

    expected = torch.arange(6, 12, dtype=torch.uint8)
    if mega:
        weights = Weights(*(getattr(layer, "cann_mega_moe_" + name + "_list") for name in STAGING_NAMES))
        comm = load_hook_class(
            "vllm_ascend/ops/fused_moe/moe_comm_method.py",
            "FusedMC2CommImpl",
            {"fused_experts"},
            object,
            {"_EXTRA_CTX": extra, "FusedExpertsResult": SimpleNamespace, "TokenDispatcherWithMC2": object},
        )()
        comm.token_dispatcher = object()
        comm.enable_fused_mc2 = 1

        def consume(inputs, payload, **kwargs):
            assert not ctx.consumed
            for role in (payload.w1, payload.w2, payload.w1_scale, payload.w2_scale):
                assert len(role) == 1 and torch.equal(role[0][:, 0], expected)
            return "computed", 6

        comm._apply_cann_mega_moe = consume
        result = comm.fused_experts(SimpleNamespace(layer=layer, weights=weights))
        assert result.routed_out == "computed"
    else:

        @dataclass
        class Inputs:
            layer: object
            weights: object
            quant: object
            hidden_states: object
            group_list: object
            group_list_type: int = 0
            dynamic_scale: object = None
            topk_scales: object = None
            expanded_row_idx: object = None
            topk_ids: object = None
            lora_context: object = None

        inputs = Inputs(
            layer,
            Weights(*(getattr(layer, key) for key in STAGING_NAMES)),
            SimpleNamespace(quant_type=moe.quant_type),
            torch.ones(6, 1),
            torch.arange(1, 7),
        )

        def read(inputs):
            assert inputs.layer.ascend_expert_map is layer.ascend_expert_map
            assert inputs.hidden_states.storage_offset() == 0
            assert torch.equal(inputs.weights.w1, inputs.layer.w13_weight)
            assert layer.w13_weight.shape[0] == 2
            return inputs.layer.w13_weight[:, :1], None

        result, _ = rotation_split_apply(inputs, ctx, read)
        assert torch.equal(result[:, 0], expected)
    assert ctx.consumed
    offload.shutdown(runner)
    assert offload.get_manager(layer) is None and not binding.host_store.prepared
    assert binding.manager is None and not manager.full_pool.buffers and not policy.plans


def test_static_load_failure_releases_context_and_pool():
    from vllm_ascend.ascend_config import ExpertOffloadConfig
    from vllm_ascend.distributed.expert_transfer import expert_offload_utils as offload
    from vllm_ascend.expert_rotation.config import ExpertRotationConfig

    legacy = ExpertRotationConfig(
        enabled=True,
        num_rotating_experts=78,
        pre_sized=True,
        prefetch_enabled=True,
        host_allocator="memfabric",
        memfabric_pool_size_gb=64,
        wrap_prefetch=True,
    )
    config = SimpleNamespace(expert_rotation_config=legacy, expert_offload_config=ExpertOffloadConfig())
    with pytest.raises(RuntimeError, match="bad shard"), offload.loading(SimpleNamespace(ascend_config=config)):
        policy = offload.loading_policy()
        policy.configure(
            SimpleNamespace(
                moe_config=SimpleNamespace(num_local_experts=112),
                quant_type=QuantType.W4A8MXFP,
                routed_experts=SimpleNamespace(top_k=8),
            )
        )
        assert policy.options.wrap_prefetch and policy.options.num_device_experts == 34
        assert policy.options.transfer_backend == "memfabric" and policy.memfabric.capacity == 64 << 30
        api = policy.memfabric.pool = Mock()
        raise RuntimeError("bad shard")
    assert offload.loading_policy() is None
    api.uninitialize.assert_called_once()
    with pytest.raises(ValueError, match="memfabric_pool_size_gb"):
        ExpertRotationConfig(enabled=True, num_rotating_experts=78, host_allocator="memfabric").as_offload_config(112)


@pytest.mark.parametrize("bound", [False, True])
def test_k31_ordered_acl_handoff(monkeypatch, bound):
    import ctypes

    from vllm_ascend.expert_rotation import manager as legacy

    worker = Mock()
    affinity = SimpleNamespace(active_copy=lambda: worker, install=Mock())
    monkeypatch.setitem(sys.modules, "va0_cpu_affinity", affinity)
    calls: list[str | tuple[int, int, int, int, int]] = []

    def acquire(output):
        calls.append("flush")
        ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p))[0] = 321
        return 0

    lib = SimpleNamespace(k31_va0_bound_stream=acquire)
    monkeypatch.setattr(legacy.ctypes, "CDLL", lambda _: lib)

    def copy(dst, capacity, src, size, kind, stream):
        calls.append((dst, src, size, stream, kind))
        return 0

    monkeypatch.setitem(sys.modules, "acl", SimpleNamespace(rt=SimpleNamespace(memcpy_async=copy)))
    worker.submit.side_effect = lambda rows: calls.extend(rows)
    policy = SimpleNamespace(
        acl_submit=submit_acl,
        options=SimpleNamespace(host_allocator="va0", prefetch_enabled=True),
        list_layout=False,
    )
    legacy.bind_k31_submission(policy, ".", bind_copy_threads=bound)
    legacy.bind_k31_submission(policy, ".", bind_copy_threads=bound)
    for kind in (1, 3):
        policy.acl_submit([(200, 100, 32, kind)], SimpleNamespace(npu_stream=999))
    assert calls == ["flush", (200, 100, 32, 321, 1), "flush", (200, 100, 32, 321, 3)]
    assert affinity.install.call_count == int(bound)
    assert worker.submit.call_count == 2 * int(bound)


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("counts", [(1, 2), (1, 0), (0, 2), (0, 0)])
def test_packed_fp4_dispatch_reassembles_full_width(merged, counts):
    from vllm_ascend.distributed.expert_transfer.split_apply import rotation_split_apply

    @dataclass
    class Inputs:
        hidden_states: torch.Tensor
        group_list: torch.Tensor
        weights: object
        quant: object
        group_list_type: int = 0
        layer: object = None
        lora_context: object = None
        dynamic_scale: object = None
        topk_scales: object = None
        topk_ids: object = None
        expanded_row_idx: object = None

    manager = Mock(merged_gmm=merged)
    manager.build_rot_weights.side_effect = lambda w, slot: w
    ctx = SimpleNamespace(manager=manager, slot_idx=0, row_offset=1, num_static=1, own_rows=4)
    inputs = Inputs(
        torch.zeros((5, 4), dtype=torch.uint8),
        torch.tensor(counts).cumsum(0) + ctx.row_offset,
        SimpleNamespace(w2=torch.empty((2, 1, 8))),
        SimpleNamespace(quant_type=QuantType.W4A4MXFP),
    )

    def gmm(rows):
        return torch.ones((rows.hidden_states.shape[0], 8), dtype=torch.bfloat16), None

    result, _ = rotation_split_apply(inputs, ctx, gmm)
    expected = torch.zeros((5, 8), dtype=torch.bfloat16)
    expected[1 : 1 + sum(counts)] = 1
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("failure", [None, "bind", "register"])
def test_hugetlb_registration_follows_storage(monkeypatch, failure):
    import gc
    import mmap

    from vllm_ascend.distributed.expert_transfer import hugetlb_host as host

    page = host.PAGE_BYTES
    memory = mmap.mmap(-1, 2 * page)
    allocate = Mock(return_value=memory)
    bind = Mock(return_value=int(failure == "bind"))
    register = Mock(return_value=int(failure == "register"))
    unregister = Mock(return_value=0)
    monkeypatch.setattr(
        host, "mmap", SimpleNamespace(mmap=allocate, MAP_ANONYMOUS=1, MAP_PRIVATE=2, PROT_READ=1, PROT_WRITE=2)
    )
    monkeypatch.setattr(host, "api", lambda: (bind, register, unregister))
    monkeypatch.setattr(host, "record", Mock())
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
    register.assert_called_once_with(address, 2 * page, host.ACL_HOST_REG_PINNED)
    view = source[page:]
    del source
    gc.collect()
    unregister.assert_not_called()
    assert not memory.closed
    del view
    gc.collect()
    unregister.assert_called_once_with(address)
    assert memory.closed


def test_byte_check_covers_partial_last_chunk(native_runtime):
    buf = torch.arange(44, dtype=torch.uint8)
    expected = buf[3:40].clone()
    scratch = torch.empty(5, dtype=torch.uint8)
    weight_layout._check_copy(buf, expected, 37, 3, scratch)
    assert native_runtime.calls.count((2, 5)) == 7
    assert native_runtime.calls.count((2, 2)) == 1
    expected[-1] = 0
    with pytest.raises(RuntimeError, match="offset 38"):
        weight_layout._check_copy(buf, expected, 37, 3, scratch)
