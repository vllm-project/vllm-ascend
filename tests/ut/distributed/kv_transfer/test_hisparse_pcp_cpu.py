# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU contracts at the PCP / HiSparse boundary; no device kernels are run."""

import math
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

pytest.importorskip("vllm.v1.hisparse.backend")
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import HiSparseConnectorWorker
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    HiSparseHotManager,
)
from vllm.v1.hisparse.runtime import HiSparseCacheHandle
from vllm.v1.worker.gpu import kv_connector as core_step
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.hisparse.pcp import (
    PCPHiSparseConnector,
    prepare_pcp_query_metadata,
    prepare_pcp_query_states,
)
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.35.0"):
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseResidentManager as HiSparseDeviceManager
else:
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseDeviceManager


def metadata(num_tokens=3, decode=True):
    return NS(
        num_actual_tokens=num_tokens,
        num_decode_tokens=num_tokens if decode else 0,
        max_query_len=1 if decode else max(num_tokens, 2),
        num_reqs=num_tokens,
        req_id_per_token=torch.arange(num_tokens, dtype=torch.int32),
        query_start_loc=torch.arange(num_tokens + 1, dtype=torch.int32),
    )


def handle():
    runtime = NS(
        begin_forward=Mock(),
        eager_host_mirror=False,
        **({"resident_source_index": 0} if vllm_version_is("0.35.0") else {"device_group_index": 0}),
        max_num_reqs=2,
        max_swap_rows=16,
        request_state_indices=torch.tensor([7, 9], dtype=torch.int32),
        is_group_leader=True,
    )
    cache = HiSparseCacheHandle(runtime)
    cache.view = NS(cache=torch.zeros(12, 8, dtype=torch.uint8))
    cache.slot_mapping = torch.tensor([10, 11, -1, 12, 13, -1])
    return cache


@pytest.mark.parametrize(
    "world_size,dtype,rope_dim,decode",
    [
        (2, torch.bfloat16, 0, False),
        (2, torch.bfloat16, 64, True),
        (4, torch.float16, 64, False),
    ],
)
def test_unquantized_pcp_writes_all_gathered_rows_without_query_truncation(
    monkeypatch, world_size, dtype, rope_dim, decode
):
    from vllm_ascend.attention import sfa_hisparse
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
    from vllm_ascend.hisparse import cache_ops

    impl = sfa_hisparse.AscendHiSparseImpl.__new__(sfa_hisparse.AscendHiSparseImpl)
    impl.use_pcp, impl.is_pcp_decode_sharded, impl.enable_sparse_sfa_c8 = True, decode, False
    impl.kv_lora_rank, impl.qk_rope_head_dim = 4, rope_dim
    impl._kv_staging_capacity = 128
    impl.vllm_config = NS(parallel_config=NS(prefill_context_parallel_size=world_size))
    impl.index_group = NS(logical_topk_indices=torch.empty(1))
    impl.kv_a_layernorm = torch.nn.Identity()
    impl.hisparse_cache = handle()
    monkeypatch.setattr(
        sfa_hisparse,
        "current_workspace_manager",
        lambda: NS(get_persistent_resource=lambda key, allocate: allocate()),
    )
    cache = impl.hisparse_cache
    width, rows = 4 + rope_dim, 3 * world_size
    cache.view.cache = torch.zeros(rows, width, dtype=dtype)
    cache.slot_mapping = torch.arange(rows, dtype=torch.int64)
    cache.slot_mapping[2::3] = -1
    meta = metadata(decode=decode)
    meta.num_input_tokens = 3
    meta.hisparse_num_write_tokens = rows
    meta.hisparse_num_valid_write_rows = None
    cache._prepare_for_batch(meta)
    assert cache.num_actual_tokens == 3
    # NoPE has two projected rows and one padded row in each rank stride.
    local_rows = 3 if rope_dim else 2
    local_kv = torch.arange(local_rows * width, dtype=dtype).reshape(local_rows, width)
    cos = sin = torch.ones(3, rope_dim, dtype=dtype) if rope_dim else None

    def preprocess(self, kv, cos, sin, caches, slots, metadata):
        assert caches[0].shape == (world_size, 128, 1, 4)
        assert caches[1].shape == (world_size, 128, 1, rope_dim)
        assert slots.numel() == rows
        caches[0].view(-1, 4)[:rows].copy_(kv[:, :4])
        caches[1].view(-1, rope_dim)[:rows].copy_(kv[:, 4:])

    def scatter(latent, rope, destination, mapping, valid_rows):
        assert latent.shape[0] == mapping.numel() == rows
        assert valid_rows is None
        valid = mapping >= 0
        destination[mapping[valid]] = torch.cat((latent, rope), dim=-1)[valid]

    monkeypatch.setattr(AscendSFAImpl, "_exec_kv_local", preprocess)
    monkeypatch.setattr(sfa_hisparse, "get_pcp_group", lambda: NS(world_size=world_size))
    monkeypatch.setattr(sfa_hisparse, "needs_pcp_kv_gather", lambda *args: True)
    monkeypatch.setattr(sfa_hisparse, "all_gather_async", lambda value, group: (torch.cat([value] * world_size), None))
    monkeypatch.setattr(cache_ops, "scatter_packed_kv", scatter)
    monkeypatch.setattr(sfa_hisparse, "finish_hisparse_kv_update", Mock())
    finish = impl.exec_kv(local_kv, cos, sin, (), cache.slot_mapping, meta, defer_wait=True)
    assert not cache.view.cache.any()
    finish()
    for rank in range(world_size):
        torch.testing.assert_close(cache.view.cache[3 * rank : 3 * rank + 2], local_kv[:2])
        assert not cache.view.cache[3 * rank + 2].any()


def make_connector(padded_tokens=3):
    meta = metadata()
    local = NS(num_tokens=3, idx_mapping=torch.tensor([7, 7, 9], dtype=torch.int64))
    global_batch = NS(
        num_tokens=7,
        idx_mapping=torch.tensor([7, 9], dtype=torch.int32),
        req_ids=["A", "B"],
        is_prefilling_np=np.array([False, False]),
    )
    original_slots = torch.tensor([[50, 51, 52], [100, 101, 102], [-1, -1, -1]])
    cache = handle()
    original_tables = tuple(torch.zeros(2, 1, dtype=torch.int64) for _ in range(3))
    groups = [
        NS(manager_cls=FullAttentionManager, layer_names=[]),
        NS(manager_cls=HiSparseDeviceManager, layer_names=["layer0"]),
        NS(manager_cls=HiSparseHotManager, layer_names=["layer0"]),
    ]
    underlying = NS(
        connector_worker=NS(
            cache_handles=[cache],
            _group_leaders=[("layer0", cache)],
            request_state_indices=cache.runtime.request_state_indices,
            kv_cache_config=NS(kv_cache_groups=groups),
        ),
        handle_preemptions=Mock(),
        bind_connector_metadata=Mock(),
    )
    active = ActiveKVConnector.__new__(ActiveKVConnector)
    active.kv_connector = underlying
    active._disabled = False
    active._pending_load_kwargs = None
    if not vllm_version_is("0.35.0"):
        active.kv_checksum_worker = None
    active._start_load_kv = Mock()
    gathered_slots = torch.full((3, padded_tokens * 2), -1)
    manager = NS(
        global_batch=global_batch,
        shard_decode_requests=False,
        _gathered_kv_slot_mappings=gathered_slots,
        _local_block_tables=original_tables,
    )
    connector = PCPHiSparseConnector(
        active,
        manager,
        NS(slot_mappings=original_slots, input_block_tables=original_tables),
        0,
        hisparse_worker=underlying.connector_worker,
    )
    return connector, cache, meta, local, global_batch, manager


def test_host_mirror_mapping_shared_across_groups_and_scheduling_steps(monkeypatch):
    connector, cache, meta, local, batch, manager = make_connector()
    follower, draft = handle(), handle()
    follower.runtime.is_group_leader = False
    draft.draft_layer = True
    cache.index_group_caches.append(follower)
    follower.mirror_slot_mapping = cache.mirror_slot_mapping
    worker = connector.kv_connector.connector_worker
    worker.cache_handles.extend([follower, draft])
    worker._group_leaders.append(("draft", draft))
    connector._pcp_bindings.append((draft, 1, 2))
    del connector._start_load_kv
    monkeypatch.setattr(ActiveKVConnector, "_start_load_kv", Mock())
    worker._per_layer_mirrored = set()
    worker._submitted_mirror_layers = set()
    manager._gathered_kv_write_mask = torch.tensor([True, True, False, True, True, False])
    scheduler = NS(kv_connector_metadata=object(), has_sync_kv_loads=True, has_pending_kv_transfers=False)
    draft_meta = metadata(decode=False)
    for md in (meta, draft_meta):
        md.hisparse_num_write_tokens = 6
        md.pcp_has_global_prefill = True
    # Step 1 uses global prefill; step 2 uses sharded decode with no prefill.
    for is_prefill, requests, states, starts, indices, expected in [
        (True, ["A", "B"], [7, 9], [0, 4, 7], [0, 3, 0, 1, 4, 0], [0, 0, -1, 0, 1, -1]),
        (False, ["B", "C"], [9, 7], [0, 3, 7], [4, 0, 0, 3, 1, 0], [1, 0, -1, 1, 0, -1]),
    ]:
        batch.is_prefilling_np[:] = is_prefill
        manager.shard_decode_requests = not is_prefill
        batch.req_ids = requests
        batch.idx_mapping.copy_(torch.tensor(states))
        batch.query_start_loc = torch.tensor(starts, dtype=torch.int32)
        manager._padded_gather_idx = torch.tensor(indices)
        connector.prepare_draft_decode()
        connector.pre_forward(scheduler, local, {"layer0": meta, "draft": draft_meta})
        connector.prepare_host_mirror()
        host_block_table = draft.source_block_table if vllm_version_is("0.35.0") else draft.host_block_table
        assert host_block_table is manager._local_block_tables[0]
        assert draft.runtime.hot_block_table is manager._local_block_tables[2]
        for member in worker.cache_handles:
            assert member.mirror_slot_mapping.data_ptr() == cache.mirror_slot_mapping.data_ptr()
            assert member.req_id_per_token is cache.req_id_per_token
            assert member.req_id_per_token.tolist() == expected
            assert member.num_actual_tokens == 6 and member.host_mirror_required
        HiSparseConnectorWorker._clear_forward_mirror_state(worker)
        assert all(member.req_id_per_token is None for member in worker.cache_handles)


def test_capture_and_real_forward_keep_query_and_scatter_input_addresses():
    connector, cache, meta, local, batch, manager = make_connector(padded_tokens=8)
    manager._gathered_kv_slot_mappings.fill_(-1)
    manager._gathered_kv_slot_mappings[1, :3] = torch.tensor([100, 101, 102])
    assert cache.slot_mapping.data_ptr() == manager._gathered_kv_slot_mappings[1].data_ptr()
    assert cache.mirror_slot_mapping.data_ptr() == manager._gathered_kv_slot_mappings[0].data_ptr()
    meta.num_input_tokens = 8
    # The decode graph has replicated queries, not gathered prefill rows.
    meta.pcp_has_global_prefill = False
    batch.is_prefilling_np[:] = False
    local.idx_mapping = batch.idx_mapping
    local.num_tokens_after_padding = 8
    meta.req_id_per_token = torch.tensor([0, 1, 1, 0, 0, 0, 0, 0], dtype=torch.int32)
    states = torch.empty(8, dtype=torch.int32)
    prepare_pcp_query_metadata(meta, states, torch.zeros(2, dtype=torch.int64), 1)
    cache._prepare_for_batch(meta)
    prepare_pcp_query_states(cache, meta)
    captured_states = cache.runtime.request_state_indices
    # Workspace capacity can exceed this batch's Hot/Source request rows.
    assert captured_states.shape == local.idx_mapping.shape
    captured_slots = cache.slot_mapping
    prepare_pcp_query_metadata(meta, states, local.idx_mapping, 1)
    scheduler = NS(kv_connector_metadata=object(), has_sync_kv_loads=True, has_pending_kv_transfers=False)
    connector.pre_forward(scheduler, local, {"layer0": meta, "indexer": NS()})
    assert captured_states.data_ptr() == meta.hisparse_request_state_indices.data_ptr()
    assert captured_states.tolist() == [7, 9]
    assert meta.hisparse_num_valid_write_rows is None
    connector.prepare_host_mirror()
    assert cache.req_id_per_token is meta.req_id_per_token
    assert cache.slot_mapping[:8].tolist() == [100, 101, 102, -1, -1, -1, -1, -1]
    assert connector._pending_load_kwargs["num_tokens"] == 8
    assert captured_slots.data_ptr() == cache.slot_mapping.data_ptr()


def test_pcp_builder_reuses_state_input_without_per_draft_buffers(monkeypatch):
    from vllm_ascend.attention import sfa_hisparse
    from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder

    def init(builder, *args, **kwargs):
        builder.device = torch.device("cpu")
        builder.is_pcp_decode_sharded = False

    def build(builder, common, draft_index):
        return NS(
            query_start_loc=common.query_start_loc_cpu,
            num_input_tokens=4,
            num_prefills=0,
            pcp_partitioned=draft_index is None and common.pcp_partitioned,
        )

    monkeypatch.setattr(AscendSFAMetadataBuilder, "__init__", init)
    monkeypatch.setattr(AscendSFAMetadataBuilder, "_build", build)
    monkeypatch.setattr(sfa_hisparse, "get_pcp_group", lambda: NS(world_size=2))
    monkeypatch.setattr(sfa_hisparse, "needs_pcp_kv_gather", lambda *args: True)
    monkeypatch.setattr(sfa_hisparse, "compute_token_to_req_indices", lambda q, out, n, size: out[:size].zero_())
    config = NS(
        scheduler_config=NS(max_num_seqs=2, max_num_batched_tokens=8),
        compilation_config=NS(max_cudagraph_capture_size=8),
        parallel_config=NS(prefill_context_parallel_size=2),
    )
    builder = sfa_hisparse.AscendHiSparseMetadataBuilder(None, [], config, torch.device("cpu"))
    context = NS(local_request_state_indices=torch.zeros(3, dtype=torch.int64))
    common = NS(
        num_reqs=3,
        query_start_loc_cpu=torch.tensor([0, 2, 3, 4], dtype=torch.int32),
        pcp_context=context,
        pcp_partitioned=True,
    )
    capture = builder._build(common)
    states = capture.hisparse_request_state_indices
    context.local_request_state_indices = torch.tensor([7, 7, 9])
    real = builder._build(common)
    assert real.hisparse_request_state_indices.data_ptr() == states.data_ptr()
    assert states.dtype == torch.int32 and states.tolist() == [7, 7, 9]
    assert real.hisparse_num_write_tokens == 8 and real.hisparse_num_valid_write_rows is None
    draft = builder._build(common, draft_index=1)
    assert not hasattr(draft, "hisparse_request_state_indices")
    assert states.tolist() == [7, 7, 9]
    context.local_request_state_indices = torch.tensor([9])
    builder._build(common)
    assert states.tolist() == [9, -1, -1]


@pytest.mark.parametrize("use_pcp", [False, True])
@pytest.mark.parametrize(
    "num_decodes,prefill_lens,padding",
    [(3, (4, 4), 1), (0, (4, 4), 1), (3, (), 1)],
)
def test_builder_padding_uses_safe_prefill_request_without_forward_ops(
    monkeypatch, use_pcp, num_decodes, prefill_lens, padding
):
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

    from vllm_ascend.attention import sfa_hisparse
    from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder

    query_lens = torch.tensor([1] * num_decodes + list(prefill_lens), dtype=torch.int32)
    starts = torch.cat((torch.zeros(1, dtype=torch.int32), query_lens.cumsum(0).to(torch.int32)))
    actual = int(starts[-1])
    padded = actual + padding
    num_reqs = query_lens.numel()
    meta = NS(
        query_start_loc=starts,
        num_actual_tokens=actual,
        num_input_tokens=padded,
        num_decodes=num_decodes,
        num_decode_tokens=num_decodes,
        num_prefills=len(prefill_lens),
        pcp_has_global_prefill=bool(prefill_lens),
        pcp_partitioned=use_pcp,
        seq_lens_cpu=query_lens,
        seq_lens=query_lens,
        block_table=torch.zeros(num_reqs, 1, dtype=torch.int32),
        block_size=128,
    )
    builder = sfa_hisparse.AscendHiSparseMetadataBuilder.__new__(sfa_hisparse.AscendHiSparseMetadataBuilder)
    builder.device = torch.device("cpu")
    builder.is_pcp_decode_sharded = True
    builder._share_masked_topk = False
    builder._row_capacity = padded
    builder._request_row_buffers = {}
    builder._pcp_request_state_indices = torch.empty(num_reqs, dtype=torch.int32)
    context = NS(local_request_state_indices=torch.arange(num_reqs)) if use_pcp else None
    common = NS(num_reqs=num_reqs, query_start_loc_cpu=starts, pcp_context=context)
    calls = []

    def map_requests(offsets, out, num_mapped, num_tokens):
        calls.append((num_mapped, num_tokens))
        tokens = torch.arange(num_tokens, dtype=offsets.dtype)
        rows = torch.searchsorted(offsets[1:], tokens, right=True).clamp_max(num_reqs - 1)
        out[:num_tokens].copy_(torch.where(tokens < num_mapped, rows, 0))
        return out[:num_tokens]

    monkeypatch.setattr(AscendSFAMetadataBuilder, "_build", lambda *args: meta)
    monkeypatch.setattr(sfa_hisparse, "compute_token_to_req_indices", map_requests)
    monkeypatch.setattr(sfa_hisparse, "get_pcp_group", lambda: NS(world_size=2))
    monkeypatch.setattr(
        sfa_hisparse,
        "build_hisparse_prefill_staging_plan",
        lambda table, _lengths, block_size, _capacity, first_request: NS(
            block_table=table, block_size=block_size, first_request=first_request
        ),
    )
    built = builder._build(common)
    assert calls == [(padded, padded)]
    expected_real = torch.repeat_interleave(torch.arange(num_reqs), query_lens.long()).to(torch.int32)
    torch.testing.assert_close(built.req_id_per_token[:actual], expected_real)
    if padding:
        assert built.req_id_per_token[-1].item() == num_reqs - 1
    if prefill_lens:
        assert built.prefill.host_staging_plan.first_request == num_decodes
        source = torch.zeros(1, 128, 2)
        cache = NS(
            view=None,
            block_table=None,
            runtime=NS(gather_prefill_cache=lambda *args, **kwargs: source),
            stage_prefill_rows=lambda *args: source,
        )
        group = NS(cache=lambda index: cache)
        _, table, request_rows = HiSparseMLAIndexGroup.stage_prefill_rows(group, 0, source, built)
        # This lookup used to fail for PCP's [3 decode, 2 prefill, 1 pad] layout.
        selected_tables = table[request_rows.long()]
        assert selected_tables.shape[0] == padded - num_decodes


@pytest.mark.parametrize("pooled", [False, True], ids=["direct", "multi-connector"])
def test_pcp_adapts_ascend_hisparse_connector(monkeypatch, pooled):
    from vllm_ascend.hisparse import pcp
    from vllm_ascend.hisparse.connector import HiSparseConnector

    connector = ActiveKVConnector.__new__(ActiveKVConnector)
    source = HiSparseConnector.__new__(HiSparseConnector)
    worker = object()
    monkeypatch.setattr(source, "connector_worker", worker, raising=False)
    connector.kv_connector = source
    if pooled:
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector

        parent = AscendMultiConnector.__new__(AscendMultiConnector)
        parent._hisparse_store_shutdown_order = (1, 0)
        parent._connectors = [source, AscendStoreConnector.__new__(AscendStoreConnector)]
        connector.kv_connector = parent
    runner = NS(
        kv_connector=connector,
        pcp_manager=object(),
        kv_cache_config=NS(host_group_ids=[0]),
        block_tables=object(),
        speculator=NS(),
    )
    prepare_staging = Mock()
    wrapper = Mock()
    monkeypatch.setattr(pcp, "prepare_pcp_mirror_staging", prepare_staging)
    monkeypatch.setattr(pcp, "PCPHiSparseConnector", wrapper)

    assert pcp.adapt_pcp_hisparse_connector(runner) is wrapper.return_value
    prepare_staging.assert_called_once_with(worker)
    wrapper.assert_called_once_with(connector, runner.pcp_manager, runner.block_tables, 0, hisparse_worker=worker)
    assert runner.speculator.hisparse_pcp_connector is wrapper.return_value


def test_empty_query_rank_still_prepares_host_mirror(monkeypatch):
    from vllm_ascend.hisparse.host_mirror import HostMirrorConnector

    connector, cache, meta, _, _, _ = make_connector()
    cache.num_actual_tokens = 0  # Other PCP ranks still produce gathered KV.
    meta.hisparse_num_write_tokens = 6
    write_request_ids = torch.tensor([0, -1, -1, 1, -1, -1], dtype=torch.int32)
    meta.pcp_has_global_prefill = False
    connector._pcp_group_metadata = [(cache, meta)]
    connector._pcp_write_request_ids = write_request_ids
    cache.runtime.eager_host_mirror = True
    finish = Mock()
    monkeypatch.setattr(ActiveKVConnector, "finish_forward", finish)
    wrapper = HostMirrorConnector(connector, connector.kv_connector.connector_worker, None, None)
    wrapper.finish_forward()
    finish.assert_called_once()
    assert cache.num_actual_tokens == 6
    assert cache.req_id_per_token is write_request_ids
    assert cache.host_mirror_required


@pytest.mark.parametrize(
    "prefill,pcp_world_size,capture,dtype",
    [
        (False, 2, False, torch.float8_e4m3fn),
        (True, 2, False, torch.int8),
        (True, 4, True, torch.float8_e4m3fn),
    ],
)
def test_pcp_prolog_gathers_local_scratch_before_resident_write(monkeypatch, capture, pcp_world_size, prefill, dtype):
    from vllm.config.compilation import CUDAGraphMode

    import vllm_ascend.attention.sfa_hisparse as module
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
    from vllm_ascend.hisparse import cache_ops

    impl = module.AscendHiSparseImpl.__new__(module.AscendHiSparseImpl)
    impl.use_pcp = True
    impl.is_pcp_decode_sharded = not prefill
    impl.c8_cache_dtype = dtype
    impl._kv_staging_capacity = 256
    impl.index_group = NS(logical_topk_indices=torch.empty(1))
    impl.hisparse_cache = handle()
    impl.hisparse_cache.finish_kv_update = Mock()
    meta = metadata(decode=not prefill)
    meta.pcp_partitioned = True
    meta.num_prefills = int(prefill)
    meta.num_input_tokens = 3
    meta.pcp_has_global_prefill = prefill
    prepare_pcp_query_metadata(
        meta,
        torch.empty(2, dtype=torch.int32),
        impl.hisparse_cache.runtime.request_state_indices,
        pcp_world_size,
    )
    meta.hisparse_for_capture = capture
    num_write_rows = meta.num_input_tokens * pcp_world_size
    meta.hisparse_num_write_tokens = num_write_rows
    impl.hisparse_cache._prepare_for_batch(meta)
    impl.hisparse_cache.submit_layer_mirror = Mock()
    monkeypatch.setattr(module, "get_forward_context", lambda: NS(cudagraph_runtime_mode=CUDAGraphMode.NONE))
    resources: dict[Any, Any] = {}
    monkeypatch.setattr(
        module,
        "current_workspace_manager",
        lambda: NS(get_persistent_resource=lambda key, allocate: resources.setdefault(key, allocate())),
    )
    impl.hisparse_cache.slot_mapping = torch.arange(num_write_rows) + 10
    impl.hisparse_cache.slot_mapping[2::3] = -1
    impl.hisparse_cache.view.cache = torch.zeros(num_write_rows, 656, dtype=torch.uint8)

    def fused(self, hidden, caches, cos, sin, mapping, **kwargs):
        assert caches[0].shape == (2, 128, 1, module.C8_ROW_BYTES)
        assert caches[0].dtype == dtype
        assert mapping.tolist() == [0, 1, 2]
        assert torch.count_nonzero(impl.hisparse_cache.view.cache) == 0
        caches[0].view(torch.uint8).view(-1, 656)[:3] = torch.arange(1, 4)[:, None]
        return "queries-ready"

    def gather(payload, dim):
        assert payload.shape == (3, 656) and payload.dtype == torch.int8 and dim == 0
        return torch.cat([payload + 10 * rank for rank in range(pcp_world_size)], dim=0)

    def scatter(payload, rope, destination, mapping, valid):
        assert payload[:, 0].tolist() == [10 * rank + row for rank in range(pcp_world_size) for row in (1, 2, 3)]
        assert valid is None
        for row, slot in enumerate(mapping.tolist()):
            if slot >= 0:
                destination[slot - 10].fill_(int(payload[row, 0]))

    monkeypatch.setattr(AscendSFAImpl, "_sfa_preprocess_prolog_v3", fused)
    monkeypatch.setattr(module, "get_pcp_group", lambda: NS(all_gather=gather))
    monkeypatch.setattr(cache_ops, "scatter_packed_kv", scatter)
    assert (
        impl._sfa_preprocess_prolog_v3(
            torch.zeros(3, 8), (), None, None, torch.arange(3, dtype=torch.int64), attn_metadata=meta
        )
        == "queries-ready"
    )
    impl._sync_pcp_kv_cache((), meta)
    expected = [10 * rank + row if row else 0 for rank in range(pcp_world_size) for row in (1, 2, 0)]
    assert impl.hisparse_cache.view.cache[:, 0].tolist() == expected
    impl.hisparse_cache.finish_kv_update.assert_not_called()
    assert impl.hisparse_cache.submit_layer_mirror.call_count == int(prefill and not capture)


def test_pcp_empty_load_keeps_core_lifecycle_without_rebinding(monkeypatch):
    connector = PCPHiSparseConnector.__new__(PCPHiSparseConnector)
    connector.kv_connector = Mock()
    connector._pending_load_kwargs = {}
    rebind = Mock()
    monkeypatch.setattr(connector, "prepare_draft_prefill", rebind)
    context = NS(attn_metadata=None)
    monkeypatch.setattr(core_step, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(core_step, "get_forward_context", lambda: context)

    connector._start_load_kv()

    connector.kv_connector.start_load_kv.assert_called_once_with(context)
    rebind.assert_not_called()


def _make_prefill_case(
    monkeypatch,
    *,
    c8: bool,
    block_size: int = 128,
    stride_rows: int = 128,
    all_resident: bool = False,
    num_decodes: int = 0,
    pad_tokens: int = 2,
    dtype=torch.int8,
    offset_rows: int = 0,
):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_ascend.attention import sfa_hisparse
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl

    pages = 4
    row_width = C8_ROW_BYTES if c8 else 12
    impl = sfa_hisparse.AscendHiSparseImpl.__new__(sfa_hisparse.AscendHiSparseImpl)
    impl.enable_sparse_sfa_c8 = c8
    impl.kv_lora_rank, impl.qk_rope_head_dim, impl.index_group_index = 8, 4, 0

    backing = torch.zeros(offset_rows + pages * stride_rows, row_width, dtype=dtype)
    cache_view = torch.as_strided(
        backing,
        (pages, block_size, row_width),
        (stride_rows * row_width, row_width, 1),
        storage_offset=offset_rows * row_width,
    )
    cache = handle()
    host_block_table = torch.tensor([[0, 1]], dtype=torch.int32)
    if vllm_version_is("0.35.0"):
        cache.all_context_pages_resident = all_resident
        cache.source_block_table = host_block_table
    else:
        cache.all_context_pages_on_device = all_resident
        cache.host_block_table = host_block_table
    cache.dummy_batch = cache.draft_layer = False
    cache.block_table = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32)
    resolve = Mock(return_value=torch.zeros(max(num_decodes, 1), 4, dtype=torch.int32))
    if vllm_version_is("0.35.0"):
        cache.swap_in = resolve
    else:
        cache.resolve_residency = resolve
    cache.view = NS(cache=cache_view, block_size=block_size)
    cache.runtime.host_cache = torch.zeros(2, block_size, row_width, dtype=dtype)
    cache.runtime.request_state_indices = torch.tensor([0, 1][: num_decodes + 1], dtype=torch.int32)
    cache.runtime.cache_ops = NS(
        attention_lengths=(torch.tensor([0, 1, 2], dtype=torch.int32), torch.tensor([10], dtype=torch.int32)),
        attention_capacity=0,
    )
    impl.hisparse_cache = cache

    actual_tokens = num_decodes + 2
    total_rows = actual_tokens + pad_tokens
    staged = torch.zeros(2, block_size, row_width, dtype=dtype)
    staged_table = torch.tensor([[0, 1]], dtype=torch.int32)
    impl.index_group = NS(
        set_logical_topk_ready=Mock(),
        physical_kv_cache=Mock(return_value=cache_view),
        stage_prefill_rows=Mock(
            return_value=(staged, staged_table, torch.zeros(total_rows - num_decodes, dtype=torch.int32))
        ),
    )
    meta = NS(
        num_decodes=num_decodes,
        num_decode_tokens=num_decodes,
        num_prefills=1,
        num_reqs=num_decodes + 1,
        num_actual_tokens=actual_tokens,
        hisparse_for_capture=False,
        req_id_per_token=torch.zeros(total_rows, dtype=torch.int32),
        query_start_loc=torch.tensor([actual_tokens], dtype=torch.int32),
        prefill_valid_token_mask=torch.tensor([[i < actual_tokens] for i in range(total_rows)]),
        prefill=NS(host_staging_plan=NS(block_size=block_size), share_masked_topk=False),
        block_size=block_size,
    )
    query_ends = torch.tensor([1, 3] if num_decodes else [2], dtype=torch.int32)
    key_lengths = torch.tensor([10, 20] if num_decodes else [20], dtype=torch.int32)
    monkeypatch.setattr(sfa_hisparse, "get_forward_context", lambda: NS(cudagraph_runtime_mode=CUDAGraphMode.NONE))
    monkeypatch.setattr(sfa_hisparse.torch, "npu", NS(is_current_stream_capturing=lambda: False), raising=False)
    pa_bsnd = Mock(return_value=torch.ones(2, 1, 8))
    monkeypatch.setattr(AscendSFAImpl, "_execute_sparse_flash_attention_process", pa_bsnd)
    return impl, meta, query_ends, key_lengths, pa_bsnd


@pytest.mark.parametrize("mode", ["resident", "staged", "capture", "piecewise", "stride", "width"])
def test_c8_unpadded_prefill_checks_runtime_once_per_forward(monkeypatch, mode):
    from vllm_ascend.attention import sfa_hisparse

    impl, meta, ends, lengths, attention = _make_prefill_case(
        monkeypatch,
        c8=True,
        block_size=128,
        stride_rows=128,
        all_resident=mode != "staged",
        num_decodes=1,
        pad_tokens=0,
        dtype=torch.float8_e4m3fn,
    )
    impl.topk = 8 if mode == "width" else 4
    monkeypatch.setattr(impl, "_attention_physical", lambda query, *args, **kwargs: query)
    meta.num_input_tokens = meta.num_actual_tokens
    meta.prefill_valid_token_mask = None
    graph = sfa_hisparse.CUDAGraphMode
    context = Mock(return_value=NS(cudagraph_runtime_mode=graph.PIECEWISE if mode == "piecewise" else graph.NONE))
    capturing = Mock(return_value=mode == "capture")
    monkeypatch.setattr(sfa_hisparse, "get_forward_context", context)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", capturing)
    topk = torch.arange(24, dtype=torch.int32).view(3, 8)
    topk = topk[:, ::2] if mode == "stride" else topk[:, :4]
    impl._execute_sparse_flash_attention_process(
        torch.zeros(3, 1, 8), torch.zeros(3, 1, 4), (), topk, meta, ends, lengths
    )
    selected = attention.call_args.args[3]
    torch.testing.assert_close(selected, topk[1:, None])
    assert (selected.data_ptr() == topk[1:].data_ptr()) == (mode in ("resident", "staged"))
    assert impl.index_group.stage_prefill_rows.called == (mode in ("capture", "piecewise", "staged"))
    context.assert_called_once()
    assert capturing.call_count == (mode != "piecewise")


@pytest.mark.parametrize("stride_rows", [128, 256, 576, 544, 528, 568])
def test_c8_resident_prefill_handles_hma_stride_and_pcp_padding(monkeypatch, stride_rows):
    block_size = 128
    impl, meta, query_ends, key_lengths, pa_bsnd = _make_prefill_case(
        monkeypatch,
        c8=True,
        block_size=block_size,
        stride_rows=stride_rows,
        all_resident=True,
        num_decodes=1,
        offset_rows=16,
    )
    cache_view = impl.hisparse_cache.view.cache
    out = impl._try_c8_resident_prefill(
        torch.zeros(4, 1, 8),
        torch.zeros(4, 1, 4),
        torch.zeros(4, 128, dtype=torch.int32),
        meta,
        query_ends,
        key_lengths,
    )
    pa_bs = math.gcd(stride_rows, block_size)
    if pa_bs % 16 == 0:
        sub_pages = block_size // pa_bs
        page_stride = stride_rows // pa_bs
        assert out is pa_bsnd.return_value
        q, q_rope, kv_cache, topk, _, q_ends, k_lens = pa_bsnd.call_args.args
        assert len(kv_cache) == 1
        storage = kv_cache[0]
        assert storage.shape == ((cache_view.shape[0] - 1) * page_stride + sub_pages, pa_bs, 1, C8_ROW_BYTES)
        assert storage.is_contiguous() and storage.data_ptr() == cache_view.data_ptr()
        assert (q.shape, q_rope.shape, topk.shape) == ((2, 1, 8), (2, 1, 4), (2, 1, 128))
        assert q_ends.tolist() == [2] and k_lens.tolist() == [20]
        expected_table = [[2 * page_stride + k for k in range(sub_pages)] + list(range(sub_pages))]
        assert pa_bsnd.call_args.kwargs["block_table"].tolist() == expected_table
    else:
        assert out is None
        pa_bsnd.assert_not_called()


@pytest.mark.parametrize("case", ["empty", "bad_shape", "unaligned_stride"])
def test_c8_resident_prefill_degrades_on_invalid_cache_view(monkeypatch, case):
    impl, meta, query_ends, key_lengths, pa_bsnd = _make_prefill_case(
        monkeypatch, c8=True, all_resident=True, num_decodes=1
    )
    if case == "empty":
        impl.hisparse_cache.view.cache = torch.empty(0, 128, C8_ROW_BYTES, dtype=torch.int8)
    elif case == "bad_shape":
        impl.hisparse_cache.view.cache = torch.zeros(2, 128, 8, dtype=torch.uint8)
    else:
        raw = torch.zeros(2 * 128 * C8_ROW_BYTES + 1, dtype=torch.int8)
        impl.hisparse_cache.view.cache = raw.as_strided(
            (2, 128, C8_ROW_BYTES), (128 * C8_ROW_BYTES + 1, C8_ROW_BYTES, 1)
        )
    out = impl._try_c8_resident_prefill(
        torch.zeros(4, 1, 8),
        torch.zeros(4, 1, 4),
        torch.zeros(4, 128, dtype=torch.int32),
        meta,
        query_ends,
        key_lengths,
    )
    assert out is None
    pa_bsnd.assert_not_called()


@pytest.mark.parametrize(
    ("all_resident", "stride_rows", "block_size", "num_decodes", "dtype", "expect_paged"),
    [
        (True, 568, 128, 0, torch.float8_e4m3fn, True),
        (False, 576, 128, 1, torch.int8, True),
        (False, 8, 8, 0, torch.int8, False),
    ],
)
def test_c8_staged_prefill_routes_pa_bsnd_and_tnd_fallback(
    monkeypatch, all_resident, stride_rows, block_size, num_decodes, dtype, expect_paged
):
    pad_tokens = 2 if expect_paged else 0
    impl, meta, query_ends, key_lengths, pa_bsnd = _make_prefill_case(
        monkeypatch,
        c8=True,
        block_size=block_size,
        stride_rows=stride_rows,
        all_resident=all_resident,
        num_decodes=num_decodes,
        pad_tokens=pad_tokens,
        dtype=dtype,
    )
    actual_tokens = num_decodes + 2
    total_rows = actual_tokens + pad_tokens
    tnd_rows = num_decodes if expect_paged else total_rows
    tnd_fallback = Mock(return_value=torch.full((max(tnd_rows, 1), 1, 8), 2.0))
    monkeypatch.setattr(impl, "_attention_physical", tnd_fallback)

    out = impl._execute_sparse_flash_attention_process(
        torch.zeros(total_rows, 1, 8),
        torch.zeros(total_rows, 1, 4),
        (),
        torch.zeros(total_rows, 1, 4, dtype=torch.int32),
        meta,
        query_ends,
        key_lengths,
    )
    assert out.shape == (total_rows, 1, 8) and (out[actual_tokens:] == 0).all()
    if expect_paged:
        assert (out[:num_decodes] == 2.0).all() and (out[num_decodes:actual_tokens] == 1.0).all()
        assert tnd_fallback.call_count == num_decodes
        pa_bsnd.assert_called_once()
        q, q_rope, kv_cache, topk, _, q_ends, k_lens = pa_bsnd.call_args.args
        assert (q.shape, q_rope.shape, topk.shape) == ((2, 1, 8), (2, 1, 4), (2, 1, 4))
        assert len(kv_cache) == 1
        staged_4d = kv_cache[0]
        assert staged_4d.shape == (2, block_size, 1, C8_ROW_BYTES)
        assert staged_4d.dtype == dtype and staged_4d.is_contiguous()
        assert q_ends.tolist() == [2] and k_lens.tolist() == [20]
        assert pa_bsnd.call_args.kwargs["block_table"] is impl.index_group.stage_prefill_rows.return_value[1]
    else:
        assert (out == 2.0).all()
        pa_bsnd.assert_not_called()
        tnd_fallback.assert_called_once()


@pytest.mark.parametrize(("rope_dim", "expect_paged"), [(4, True), (0, False)])
def test_bf16_staged_prefill_reuses_paged_sfa_with_pcp_padding(monkeypatch, rope_dim, expect_paged):
    impl, meta, query_ends, key_lengths, pa_bsnd = _make_prefill_case(
        monkeypatch, c8=False, block_size=16, stride_rows=16, dtype=torch.bfloat16
    )
    impl.qk_rope_head_dim = rope_dim
    tnd_fallback = Mock(return_value=torch.full((4, 1, 8), 2.0))
    monkeypatch.setattr(impl, "_attention_physical", tnd_fallback)

    out = impl._execute_sparse_flash_attention_process(
        torch.zeros(4, 1, 8),
        torch.zeros(4, 1, rope_dim),
        (),
        torch.zeros(4, 1, 4, dtype=torch.int32),
        meta,
        query_ends,
        key_lengths,
    )
    assert out.shape == (4, 1, 8)
    if expect_paged:
        assert (out[:2] == 1.0).all() and (out[2:] == 0).all()
        tnd_fallback.assert_not_called()
        pa_bsnd.assert_called_once()
        q, q_rope, (latent, rope), topk, _, q_ends, k_lens = pa_bsnd.call_args.args
        assert (q.shape, q_rope.shape, topk.shape) == ((2, 1, 8), (2, 1, 4), (2, 1, 4))
        assert (latent.shape, rope.shape) == ((2, 16, 1, 8), (2, 16, 1, 4))
        assert latent.is_contiguous() and rope.is_contiguous()
        assert q_ends.tolist() == [2] and k_lens.tolist() == [20]
        assert pa_bsnd.call_args.kwargs["block_table"] is impl.index_group.stage_prefill_rows.return_value[1]
    else:
        assert out is tnd_fallback.return_value
        pa_bsnd.assert_not_called()
        tnd_fallback.assert_called_once()
