# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the follower dispatch with Core's real swap scheduler and CPU tensors."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

pytest.importorskip("vllm.v1.hisparse.backend")
from vllm.v1.hisparse.runtime import HiSparseCacheHandle, HiSparseRuntime

from vllm_ascend.attention import sfa_hisparse
from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.hisparse import backend, cache_ops
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES


@pytest.mark.parametrize("case", ["eligible", "mtp", "other-spec", "pcp", "int8", "other-model", "no-kernel"])
def test_constructor_selects_registered_operator_only_on_supported_configuration(case, monkeypatch):
    cfg = (
        SimpleNamespace(model_type="deepseek_v32", architectures=["DeepseekV32ForCausalLM"])
        if case == "other-model"
        else SimpleNamespace(model_type="glm_moe_dsa", architectures=["GlmMoeDsaForCausalLM"])
    )
    parallel = SimpleNamespace(decode_context_parallel_size=1)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=cfg, hf_text_config=cfg),
        speculative_config=(
            SimpleNamespace(method="mtp" if case == "mtp" else "dspark", num_speculative_tokens=1)
            if case in ("mtp", "other-spec")
            else None
        ),
        cache_config=SimpleNamespace(cache_dtype="int8" if case == "int8" else "fp8"),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=32),
        parallel_config=parallel,
    )

    def init_sfa(impl, *args, **kwargs):
        impl.enable_sparse_sfa_turboquant = False
        impl.enable_sparse_sfa_c8 = True
        impl.c8_cache_dtype = torch.int8 if case == "int8" else torch.float8_e4m3fn
        impl.kv_lora_rank, impl.qk_rope_head_dim, impl.sfa_qsfa_tile_size = 512, 64, 128
        impl.vllm_config = config
        impl.has_indexer, impl.skip_topk = True, False
        impl.pcp_enabled = case == "pcp"

    monkeypatch.setattr(sfa_hisparse.AscendSFAImpl, "__init__", init_sfa)
    group = Mock(spec=sfa_hisparse.HiSparseMLAIndexGroup)
    group.logical_topk_indices = torch.empty((1, 2048), dtype=torch.int32)
    # The stripped group interface also works with versioned Core class mocks.
    group.cache = Mock()
    builder = SimpleNamespace(register_layer=lambda *a, **kw: (group, 0))
    namespace = SimpleNamespace()
    monkeypatch.setattr(torch.ops, "_C_ascend", namespace)
    impl = AscendHiSparseImpl(index_group_builder=builder)
    if case != "no-kernel":
        namespace.FusedPrefetchSFA = object()
    expected_op = namespace.FusedPrefetchSFA if case in ("eligible", "mtp", "other-model") else None
    assert impl._fused_prefetch_op is expected_op
    assert impl._fused_decode_query_len == (1 if config.speculative_config is None else 2)


@pytest.mark.parametrize(
    "requests,rows,padded_rows,prefills,query_len,max_query_len,supported",
    [
        (2, 2, 2, 0, 1, 1, True),
        (31, 31, 32, 0, 1, 1, True),
        (33, 33, 33, 0, 1, 1, False),
        (0, 0, 4, 1, 4, 4, False),
        (2, 4, 8, 1, 2, 2, False),
        (1, 2, 2, 0, 2, 1, False),
        (32, 64, 64, 0, 2, 2, True),
        (32, 160, 160, 0, 5, 5, True),
        (32, 49, 64, 0, 2, 2, True),
        (32, 32, 32, 0, 1, 2, True),
        (32, 65, 72, 0, 2, 2, False),
        (1, 1, 1, 0, 1, 2, True),
    ],
)
def test_decode_scope(requests, rows, padded_rows, prefills, query_len, max_query_len, supported):
    metadata = SimpleNamespace(
        num_decode_tokens=rows, num_decodes=requests, num_prefills=prefills, max_query_len=query_len
    )
    query = torch.empty((padded_rows, 8, 512), dtype=torch.bfloat16)
    logical = torch.empty((padded_rows, 2048), dtype=torch.int32)
    assert sfa_hisparse._supports_fused_decode(metadata, query, logical, max_query_len=max_query_len) is supported


def test_plan_must_be_the_actual_resolver_slice():
    physical = torch.empty((8, 2048), dtype=torch.int32)
    shared = SimpleNamespace(
        physical_topk_indices=physical,
        swap_host_physical_rows=physical.clone(),
        swap_device_physical_rows=physical.clone(),
        swap_counts=torch.zeros(8, dtype=torch.int32),
    )
    plan = sfa_hisparse.compact_plan(physical[3:5], shared)
    for actual, parent in zip(
        plan, (shared.swap_host_physical_rows, shared.swap_device_physical_rows, shared.swap_counts)
    ):
        assert cache_ops.same_view(actual, parent[3:5])
    assert sfa_hisparse.compact_plan(physical[3:5].clone(), shared) is None
    assert sfa_hisparse.compact_plan(physical[3:5, 1:], shared) is None


def test_shared_slab_pages():
    slab = torch.empty((3, 4, 128, C8_ROW_BYTES), dtype=torch.uint8)
    assert sfa_hisparse.disjoint_pages(slab[:, 1], slab[:, 2])
    assert not sfa_hisparse.disjoint_pages(slab[:, 1], slab[:, 1])
    assert not sfa_hisparse.disjoint_pages(slab[:, 1, 1:], slab[:, 1, :-1])


@pytest.fixture
def schedule(monkeypatch, request):
    requests, query_len = getattr(request, "param", (2, 1))
    rows, topk = requests * query_len, 2048
    plan_buffer = torch.zeros((rows, topk), dtype=torch.int32)
    shared = SimpleNamespace(
        physical_topk_indices=plan_buffer,
        swap_host_physical_rows=plan_buffer.clone(),
        swap_device_physical_rows=plan_buffer.clone(),
        swap_counts=torch.zeros(rows, dtype=torch.int32),
    )
    group = SimpleNamespace(shared_topk=shared, copy_stream=MagicMock(), logical_topk_ready=None)
    monkeypatch.setattr(torch, "Event", Mock())
    stream = Mock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: stream)
    # Keep Core's swap scheduler and real cache binding; stub NPU-only work.
    monkeypatch.setattr(backend, "_allocate_resolver_workspace", lambda runtime: None)
    monkeypatch.setattr(cache_ops, "_check_packed_cache", lambda cache: None)
    triton_launch = MagicMock()
    monkeypatch.setattr(cache_ops, "gather_rows_kernel", triton_launch)
    runtimes = [object.__new__(HiSparseRuntime) for _ in range(4)]
    group.leader, group.followers = runtimes[0], runtimes[1:]
    slab = torch.empty((2, 4, 128, C8_ROW_BYTES), dtype=torch.float8_e4m3fn)
    npu_backend = backend.AscendHiSparseBackend()
    mapping = SimpleNamespace(device=slab.device, address_of=lambda tensor: tensor.data_ptr())
    handles = []
    for i, runtime in enumerate(runtimes):
        runtime._reset_binding_state()
        runtime.index_group = group
        runtime.is_group_leader = i == 0
        runtime._resolve_residency = Mock()
        runtime._host_cache = torch.empty((128, C8_ROW_BYTES), dtype=torch.float8_e4m3fn)
        hot = slab[:, i]
        runtime.hot = SimpleNamespace(cache=hot, attention_cache=hot, block_size=128, attention_block_stride=512)
        runtime.device, runtime.kv_dtype = hot.device, hot.dtype
        runtime.registered_host_pool = SimpleNamespace(_hisparse_registration=mapping)
        runtime.cache_ops = npu_backend.create_cache_ops(runtime)
        handle = HiSparseCacheHandle(runtime)
        handle.source_block_table = torch.zeros((rows, 1), dtype=torch.int32)
        handle.prefetch_decode_group = True
        handles.append(handle)
    index = SimpleNamespace(
        has_indexer=True,
        caches=handles,
        cache=handles.__getitem__,
        set_logical_topk_ready=Mock(),
        physical_kv_cache=lambda i: runtimes[i].hot.cache,
    )
    edges = []

    # Stand in for the device attention launch on a CPU worker. Publishing a
    # completion uses the same views as the real fused operator, including plan slices.
    def attention(query, rope, cache, physical, *, prefetch=None, **kwargs):
        if prefetch is not None:
            target, plan = prefetch
            edges.append(runtimes.index(target))
            target.cache_ops.completed_prefetch = cache_ops.CompletedPrefetch(
                (target.host_cache, target.hot.cache, *plan), stream
            )
        return query

    layers = []
    for i, handle in enumerate(handles):
        impl = object.__new__(AscendHiSparseImpl)
        impl.index_group, impl.index_group_index = index, i
        impl.hisparse_cache, impl._fused_prefetch_op = handle, Mock()
        impl._fused_decode_query_len = query_len
        impl.enable_sparse_sfa_c8 = True
        impl._attention_physical = attention
        layers.append(impl)

    query = torch.ones((rows + 1, 8, 512), dtype=torch.bfloat16)
    rope = torch.ones((*query.shape[:-1], 64), dtype=query.dtype)
    logical = torch.empty((rows + 1, topk), dtype=torch.int32)
    metadata = SimpleNamespace(
        num_prefills=0,
        num_decodes=requests,
        num_decode_tokens=rows,
        max_query_len=query_len,
        req_id_per_token=torch.arange(requests, dtype=torch.int32).repeat_interleave(query_len),
        query_start_loc=torch.arange(0, rows + 1, query_len, dtype=torch.int32),
        block_size=128,
        hisparse_for_capture=False,
    )

    def run(i):
        return layers[i]._execute_sparse_flash_attention_process(query, rope, None, logical, metadata, None, None)

    return SimpleNamespace(
        run=run,
        layers=layers,
        handles=handles,
        group=group,
        index=index,
        edges=edges,
        launches=triton_launch.__getitem__.return_value,
        stream=stream,
        metadata=metadata,
    )


@pytest.mark.parametrize(
    "group_size,fallback",
    [
        (1, None),
        (2, None),
        (4, None),
        (4, "missing-op"),
        (4, "draft"),
        (4, "alias"),
        (4, "no-indexer"),
        (4, "replaced-hot"),
    ],
)
def test_follower_prefetch_dispatch(schedule, group_size, fallback):
    s = schedule
    active_handles = s.handles[:group_size]
    s.index.caches = active_handles
    s.group.followers = [handle.runtime for handle in active_handles[1:]]

    if fallback == "missing-op":
        for layer in s.layers:
            layer._fused_prefetch_op = None
    elif fallback == "draft":
        active_handles[-1].draft_layer = True
    elif fallback == "alias":
        active_handles[1].runtime.hot.cache = active_handles[0].runtime.hot.cache
    elif fallback == "no-indexer":
        s.index.has_indexer = False
    elif fallback == "replaced-hot":
        follower = active_handles[1].runtime
        follower.hot.cache = follower.hot.cache.clone()

    for i in range(group_size):
        output = s.run(i)
        assert torch.all(output[:2] == 1)
        assert torch.all(output[2:] == 0)

    expected_edges = list(range(1, group_size)) if fallback is None else []
    assert s.edges == expected_edges
    assert active_handles[0].prefetch_decode_group
    assert s.launches.call_args_list[0].args[0] == active_handles[0].runtime.host_cache.data_ptr()
    assert s.launches.call_count == (1 if expected_edges else group_size)
    assert all(handle.runtime.cache_ops.completed_prefetch is None for handle in active_handles)


@pytest.mark.parametrize("schedule", [(32, 2), (32, 5)], indirect=True)
def test_mtp_verification_passes_full_plan_to_three_followers(schedule):
    s = schedule
    rows = s.metadata.num_decode_tokens
    for i in range(len(s.index.caches)):
        output = s.run(i)
        assert output.shape[0] == rows + 1
        assert torch.all(output[:rows] == 1)
        assert torch.all(output[rows:] == 0)
    assert s.edges == [1, 2, 3]
    assert s.launches.call_count == 1
    resolver = s.group.leader._resolve_residency
    resolver.assert_called_once()
    assert resolver.call_args.kwargs["shared_rows"] == slice(0, rows)
    assert torch.equal(resolver.call_args.kwargs["req_id_per_token"], s.metadata.req_id_per_token)
    assert all(h.runtime.cache_ops.completed_prefetch is None for h in s.handles)


def test_follower_binding_rejects_foreign_host_mapping(schedule):
    follower = schedule.handles[1].runtime
    follower.registered_host_pool = SimpleNamespace(_hisparse_registration=SimpleNamespace(device=torch.device("meta")))
    with pytest.raises(ValueError, match="host registration must belong to the cache device"):
        backend.AscendHiSparseBackend().create_cache_ops(follower)


def test_follower_destination_follows_hot_binding(schedule):
    follower = schedule.handles[1].runtime
    previous = follower.cache_ops.prefetch_destination
    slab = torch.zeros((2, 4, 128, C8_ROW_BYTES), dtype=torch.uint8)
    hot = slab[:, 2].view(torch.float8_e4m3fn)
    follower.hot = SimpleNamespace(cache=hot, attention_cache=hot, block_size=128, attention_block_stride=512)
    follower.cache_ops = backend.AscendHiSparseBackend().create_cache_ops(follower)
    destination = follower.cache_ops.prefetch_destination
    assert destination.cache is hot
    assert destination.byte_view.data_ptr() == hot.data_ptr() != previous.byte_view.data_ptr()
    assert (destination.rows, destination.block_size, destination.stride_bytes) == (256, 128, 512 * C8_ROW_BYTES)
    assert destination.byte_view.numel() == (512 + 128) * C8_ROW_BYTES
    destination.byte_view[destination.stride_bytes] = 37
    assert slab[1, 2, 0, 0].item() == 37
    assert slab[1, 1, 0, 0].item() == 0


def test_wrong_layer_plan_falls_back(schedule):
    s = schedule
    s.run(0)
    runtime = s.handles[1].runtime
    assert runtime.cache_ops.completed_prefetch is not None
    # A rebound input can have identical shape and content but different storage.
    runtime._host_cache = runtime.host_cache.clone()
    s.run(1)
    assert s.launches.call_count == 2
    assert s.launches.call_args.args[0] == runtime.host_cache.data_ptr()
    assert runtime.cache_ops.completed_prefetch is None


def test_aborted_chain_is_retired_at_next_leader(schedule):
    s = schedule
    s.run(0)
    ops = s.handles[1].runtime.cache_ops
    stale = ops.completed_prefetch
    assert stale is not None
    stale.stream = Mock()  # The next forward can enter on a different stream.
    for h in s.handles:
        h.runtime.begin_forward()
    s.run(0)
    s.group.copy_stream.wait_stream.assert_any_call(stale.stream)
    assert ops.completed_prefetch is not stale
    assert s.launches.call_count == 2


def test_resolver_error_restores_leader_schedule(schedule):
    s = schedule
    s.handles[0].runtime._resolve_residency.side_effect = RuntimeError("resolve failed")
    with pytest.raises(RuntimeError, match="resolve failed"):
        s.run(0)
    assert s.handles[0].prefetch_decode_group is True
    assert all(h.runtime.cache_ops.completed_prefetch is None for h in s.handles)


@pytest.mark.parametrize("decode_rows", [0, 2], ids=["pure-prefill", "mixed"])
def test_prefill_keeps_resident_path(schedule, decode_rows):
    s = schedule
    s.metadata.num_prefills = 1
    s.metadata.num_decode_tokens = s.metadata.num_decodes = decode_rows
    s.metadata.prefill_valid_token_mask = torch.ones((3, 1), dtype=torch.bool)
    for i, layer in enumerate(s.layers):
        layer._try_c8_resident_prefill = Mock(side_effect=lambda query, *args: query)
        s.run(i)
        layer._try_c8_resident_prefill.assert_called_once()
    assert not s.edges
    assert s.launches.call_count == (4 if decode_rows else 0)
