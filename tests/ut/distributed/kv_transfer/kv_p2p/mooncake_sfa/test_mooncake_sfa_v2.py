# SPDX-License-Identifier: Apache-2.0
"""Persistent cache mapping, pipelined landing and PD-to-SFA request handoff."""

import ctypes
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import RequestStatus

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.heartbeat import MooncakeHeartbeatThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa import worker as sfa_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.adapter import (
    MooncakeSFAHostKV,
    MooncakeSFAPDState,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.connector import (
    MooncakeSFACompatibleConnector,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.metadata import (
    MooncakeSFAConnectorMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.staging import MooncakeSFAStagingReader
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.transfer_targets import DSAPDMooncakeTransferTarget
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.worker import (
    MooncakeSFAConnectorWorker,
    MooncakeSFAPullRecvingThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import CopySfaTailDest
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler import SFAPDRD2HScheduler
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import sparse_kv_offload_manager as manager_module
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.copy_sfa_topk_slots import (
    CopySfaTopkSlotAllocator,
    copy_sfa_prefill_dest_geometry,
)

from ..mooncake.helpers import (
    make_blocks,
    make_full_spec,
    make_kv_cache_tensor,
    make_pp_metadata,
    make_request,
    make_sfa_indexer_spec,
)
from ..mooncake.test_pull_scheduler import heartbeat_request
from ..mooncake.test_pull_worker import make_thread as make_base_thread
from ..sfa_pd_rd2h.test_sfa_pd_rd2h_connector import _make_layer, _make_tail_read_thread
from .helpers import make_pull_scheduler, make_thread
from .test_dsa_pd_mooncake_connector_v2 import make_reader

MAIN = "model.layers.0.self_attn.attn"
INDEXER = "model.layers.0.self_attn.indexer.k_cache"


def make_manager(*, rank=0, size=2, blocks=4, k_dim=4):
    k = torch.zeros((blocks, 128, 1, k_dim), dtype=torch.bfloat16)
    v = torch.zeros((blocks, 128, 1, 2), dtype=torch.bfloat16)
    indexer = torch.zeros((blocks, 128, 1, 4), dtype=torch.int8)
    scales = torch.zeros((blocks, 128, 1, 1), dtype=torch.float16)
    main_spec = AscendMLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=k_dim + 2, dtype=torch.bfloat16)
    indexer_spec = make_sfa_indexer_spec(block_size=128)
    hot_k = torch.zeros((4, 2304, 1, k_dim), dtype=torch.bfloat16)
    hot_v = torch.zeros((4, 2304, 1, 2), dtype=torch.bfloat16)
    caches = {
        INDEXER: (indexer, scales),
        MAIN: (torch.empty(0), torch.empty(0), k, v, hot_k, hot_v),
    }
    kv_config = KVCacheConfig(
        num_blocks=blocks,
        kv_cache_tensors=[
            make_kv_cache_tensor(
                size=blocks * spec.page_size_bytes,
                layers=[name],
                layer_stride=blocks * spec.page_size_bytes,
                block_stride=spec.page_size_bytes,
            )
            for name, spec in [(INDEXER, indexer_spec), (MAIN, main_spec)]
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=[INDEXER], kv_cache_spec=indexer_spec),
            KVCacheGroupSpec(layer_names=[MAIN], kv_cache_spec=main_spec),
        ],
    )
    manager: SimpleNamespace = SimpleNamespace(
        tp_rank=rank,
        tp_group=SimpleNamespace(world_size=size),
        offload_layer_names=[MAIN],
        k_caches_cpu=[k],
        topk_buffers_k=[hot_k],
        topk_buffers_v=[hot_v],
        topk_buffer_size=2048,
        v_caches_cpu=[v],
        kv_cache_config=kv_config,
        layer_name_to_offload_id={MAIN: 0},
        _get_offload_layer_id=lambda name: manager.layer_name_to_offload_id[name],
        copy_sfa_kv=MagicMock(),
        use_fused_copy_sfa=True,
    )
    return manager, caches


@pytest.fixture(autouse=True)
def cpu_streams(monkeypatch):
    monkeypatch.setattr(torch.npu, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.npu, "Event", MagicMock())
    monkeypatch.setattr(torch.npu, "synchronize", MagicMock())
    yield


@pytest.mark.parametrize("rank", [0, 1])
def test_projection_uses_manager_views_excludes_scratch_and_uses_an_isolated_borrowed_registry(rank):
    manager, caches = make_manager(rank=rank)
    # The host adapter only needs the group's logical block size and layer names.
    manager.kv_cache_config.kv_cache_groups[1] = SimpleNamespace(layer_names=[MAIN], block_size=128)
    if rank:
        # MRV2's non-owner tuple has placeholders; the manager restores its views.
        caches[MAIN] = (*caches[MAIN][:2], torch.empty(0), torch.empty(0), *caches[MAIN][4:])
    host = MooncakeSFAHostKV(manager, caches)
    assert host.transfer_caches[MAIN][0] is manager.k_caches_cpu[0]
    assert host.transfer_caches[MAIN][1] is manager.v_caches_cpu[0]
    assert host.transfer_caches[INDEXER] is caches[INDEXER]
    assert host.main_group_id == 1
    assert len(caches[MAIN]) == 6
    assert not hasattr(host.registry, "allocate")
    assert MooncakeSFAHostKV(manager, caches).registry is not host.registry


@pytest.mark.parametrize("rank", [0, 1])
def test_adapter_borrows_exact_registered_storage_without_allocating(monkeypatch, rank):
    manager, caches = make_manager(rank=rank)
    if rank:
        caches[MAIN] = (*caches[MAIN][:2], torch.empty(0), torch.empty(0), *caches[MAIN][4:])
    monkeypatch.setattr(torch, "empty", MagicMock(side_effect=AssertionError("unexpected allocation")))
    host = MooncakeSFAHostKV(manager, caches)
    assert (host.main_group_id, host.block_size, host.hot_tokens, host.rank, host.size) == (1, 128, 2048, rank, 2)
    assert host.transfer_caches[MAIN][0] is manager.k_caches_cpu[0]
    assert host.transfer_caches[MAIN][1] is manager.v_caches_cpu[0]
    assert host.hot_caches[MAIN][0] is manager.topk_buffers_k[0]
    assert host.hot_caches[MAIN][1] is manager.topk_buffers_v[0]


def test_adapter_rejects_unregistered_or_ambiguous_main_groups():
    manager = manager_module.SparseKVOffloadManager.__new__(manager_module.SparseKVOffloadManager)
    manager.use_fused_copy_sfa = True
    with pytest.raises(RuntimeError, match="registered Host and hot KV"):
        MooncakeSFAHostKV(manager, {})
    fixture, caches = make_manager()
    fixture.kv_cache_config.kv_cache_groups.append(fixture.kv_cache_config.kv_cache_groups[1])
    with pytest.raises(ValueError, match="one main KV cache group"):
        MooncakeSFAHostKV(fixture, caches)


@pytest.mark.parametrize("invalid", ["backend", "incomplete", "layer-index"])
def test_adapter_preserves_manager_registration_checks(invalid):
    manager, caches = make_manager()
    if invalid == "backend":
        manager.use_fused_copy_sfa = False
    elif invalid == "incomplete":
        manager.topk_buffers_v = []
    else:
        manager.layer_name_to_offload_id[MAIN] = 1
    with pytest.raises((ValueError, RuntimeError)):
        MooncakeSFAHostKV(manager, caches)


def test_v2_registration_publishes_only_persistent_components(monkeypatch):
    manager, caches = make_manager()
    monkeypatch.setattr(manager_module, "get_sparse_kv_offload_manager", lambda: manager)
    engine = MagicMock()
    monkeypatch.setattr(base_worker, "global_te", engine)
    monkeypatch.setattr(sfa_worker, "global_te", engine)
    engine.registered_buffers = []
    engine.register_buffer.side_effect = lambda ptrs, sizes: engine.registered_buffers.extend(zip(ptrs, sizes))
    reader = MagicMock()
    reader.get_register_region.return_value = (0x100000000000000, 32 << 20)
    monkeypatch.setattr(sfa_worker, "MooncakeSFAStagingReader", MagicMock(return_value=reader))
    worker = MooncakeSFAConnectorWorker.__new__(MooncakeSFAConnectorWorker)
    worker.engine = object()
    worker.kv_cache_config = manager.kv_cache_config
    worker.kv_transfer_config = SimpleNamespace(is_kv_consumer=True)
    worker.ascend_config = SimpleNamespace(
        kvpp_config=SimpleNamespace(size=1), sparse_kv_offload_config=SimpleNamespace(enabled=True)
    )
    worker.pcp_rank = worker.tp_rank = 0
    worker.tp_size = 2
    worker.dcp_size = 1
    worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=16))
    worker.engine_id, worker.te_rpc_port = "consumer", 9000
    worker.block_size, worker.side_channel_host, worker.handshake_port = 128, "127.0.0.1", 5000
    monkeypatch.setattr(
        sfa_worker.MooncakePullConnectorWorker,
        "register_kv_caches",
        MooncakeBaseConnectorWorker.register_kv_caches,
    )
    worker.register_kv_caches(caches)
    meta = worker.xfer_handshake_metadata
    assert meta.layer_names == [INDEXER, MAIN]
    assert meta.layer_dcp_sizes == [1, 1]
    assert meta.kv_caches_base_addr == [
        [tensor.data_ptr() for tensor in caches[INDEXER]],
        [manager.k_caches_cpu[0].data_ptr(), manager.v_caches_cpu[0].data_ptr()],
    ]
    assert meta.block_lens[1] == [128 * 4 * 2, 128 * 2 * 2]
    registered, lengths = engine.register_buffer.call_args.args
    for tensor in caches[INDEXER]:
        assert any(ptr <= tensor.data_ptr() < ptr + length for ptr, length in zip(registered, lengths))
    for tensor in caches[MAIN][4:]:
        assert any(ptr <= tensor.data_ptr() < ptr + length for ptr, length in zip(registered, lengths))
    for tensor in caches[MAIN][2:4]:
        assert not any(ptr <= tensor.data_ptr() < ptr + length for ptr, length in zip(registered, lengths))


@pytest.mark.parametrize("tp_size", [1, 2, 8])
def test_main_blocks_are_partitioned_once_while_indexer_stays_replicated(tp_size):
    all_main = []
    for rank in range(tp_size):
        manager, caches = make_manager(rank=rank, size=tp_size)
        host = MooncakeSFAHostKV(manager, caches)
        names = [INDEXER, MAIN]
        pairs = [host.transfer_caches[name] for name in names]
        block_lens = [[tensor[0].numel() * tensor.element_size() for tensor in pair] for pair in pairs]
        thread = make_thread(
            tp_rank=rank,
            tp_size=tp_size,
            layer_names=names,
            kv_cache_specs=[group.kv_cache_spec for group in manager.kv_cache_config.kv_cache_groups],
            kv_caches_base_addr=[[tensor.data_ptr() for tensor in pair] for pair in pairs],
            block_strides=block_lens,
            block_lens=block_lens,
            _sfa_host_kv=host,
        )
        remote = make_pp_metadata(
            layer_names=names,
            block_strides=block_lens,
            block_lens=block_lens,
            tp_base_addrs={0: [[0x10000000, 0x20000000], [0x30000000, 0x40000000]]},
        )
        with patch.object(
            sfa_worker, "partition_shared_block_groups", wraps=sfa_worker.partition_shared_block_groups
        ) as partition:
            for layer, name in enumerate(names):
                src: list[int] = []
                dst: list[int] = []
                lengths: list[int] = []
                thread._append_sfa_spec_transfer_addresses(
                    layer,
                    0,
                    0,
                    1,
                    1,
                    1,
                    {(layer, layer): [("request", [0, 1, 2, 3], [4, 5, 6, 7])]},
                    remote,
                    src,
                    dst,
                    lengths,
                )
                if name == MAIN:
                    all_main.append(sum(lengths))
                else:
                    assert lengths == [4 * size for size in block_lens[layer]]
            assert partition.call_count == 1
    assert sum(all_main) == 4 * sum(block_lens[1])


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("metadata_targets", [False, True])
def test_real_bytes_land_through_manager_with_existing_pipeline(monkeypatch, pipeline, metadata_targets):
    manager, caches = make_manager(blocks=4, k_dim=8192)
    host = MooncakeSFAHostKV(manager, caches)
    engine = MagicMock()
    runtime = make_reader(engine, pipeline=pipeline, window=4).__dict__
    monkeypatch.setattr(
        MooncakeSFAStagingReader,
        "_init_dsa_pd_mooncake_staging",
        lambda reader: reader.__dict__.update({key: value for key, value in runtime.items() if key.startswith("_")}),
    )
    reader = MooncakeSFAStagingReader(engine, host, [[128 * 8192 * 2], [128 * 4]])
    tensors = [*host.transfer_caches[MAIN], *host.transfer_caches[INDEXER]]
    sources = [torch.full((tensor.nbytes,), i + 1, dtype=torch.int8) for i, tensor in enumerate(tensors)]
    reads: list[tuple[int, int]] = []

    def read(_session, local, remote, lengths):
        reads.extend(zip(remote, lengths))
        for dst, src, length in zip(local, remote, lengths):
            ctypes.memmove(dst, src, length)
        return 0

    def land(src, dst, lengths, count):
        assert src.dtype == dst.dtype == torch.int64
        assert lengths.dtype == count.dtype == torch.int32
        for a, b, length in zip(src.tolist(), dst.tolist(), lengths.tolist()):
            ctypes.memmove(b, a, length)

    engine.batch_transfer_sync_read.side_effect = read
    manager.copy_sfa_kv.side_effect = land
    kwargs = {}
    if metadata_targets:
        table = reader.get_transfer_targets(
            [MAIN, INDEXER], [[t.data_ptr() for t in host.transfer_caches[n]] for n in [MAIN, INDEXER]]
        )
        assert table is not None
        kwargs["transfer_targets"] = [*table[0], *table[1]]
    assert (
        reader.batch_transfer_sync_read(
            "peer",
            [t.data_ptr() for t in tensors],
            [t.data_ptr() for t in sources],
            [t.nbytes for t in tensors],
            "request",
            **kwargs,
        )
        == 0
    )
    assert sum(length for _, length in reads) == sum(t.nbytes for t in tensors)
    for source, tensor in zip(sources, tensors):
        assert torch.equal(source, tensor.view(torch.int8).reshape(-1))
    assert manager.copy_sfa_kv.called
    assert all(
        not bank.completion_pending and not bank.inflight_owners for bank in reader._dsa_pd_mooncake_staging_banks
    )


@pytest.mark.parametrize("tokens", [0, 1, 127, 128, 129, 2047, 2048, 2049, 2176, 2177])
def test_first_decode_preparation_is_local_and_once_per_request(tokens):
    state = MooncakeSFAPDState(main_group_id=1)
    computed = max(tokens - 1, 0)
    state.update({"r": 2}, {"r": tokens})
    with pytest.raises(RuntimeError, match="receive completed"):
        state.prepare(["r"], [2], [computed], block_size=128, hot_tokens=2048)
    state.record_received({"r"}, set())
    restore, dense, initialized = state.prepare(["r"], [2], [computed], block_size=128, hot_tokens=2048)
    assert restore == (tokens > 2048 and tokens % 128 == 0)
    assert dense == {}
    assert initialized == {"r"}
    # Preparation is committed only after metadata/copy submission succeeds.
    assert state.pending == {"r"}
    state.commit(initialized)
    assert state.prepare(["r"], [2], [tokens + 1], block_size=128, hot_tokens=2048) == (False, {}, set())


def test_receive_failure_cancellation_and_row_reuse_do_not_publish_stale_readiness():
    state = MooncakeSFAPDState(0)
    state.update({"old": 0}, {"old": 128})
    state.record_received({"old"}, {"old"})
    assert not state.received
    state.update({}, {})
    state.record_received({"old"}, set())
    state.update({"new": 0}, {"new": 128})
    assert state.pending == {"new"} and not state.received
    with pytest.raises(RuntimeError, match="receive completed"):
        state.prepare(["new"], [0], [128], block_size=128, hot_tokens=2048)


def test_complete_local_prefix_hit_initializes_its_new_row_without_read():
    state = MooncakeSFAPDState(0)
    state.update({"hit": 1}, {})
    assert state.prepare(["hit"], [1], [128], block_size=128, hot_tokens=2048) == (False, {1: (0, 128)}, {"hit"})


def test_scheduler_reserves_defers_and_releases_existing_sfa_slots():
    scheduler = make_pull_scheduler()
    scheduler._copy_sfa_slot_allocator = CopySfaTopkSlotAllocator(1)
    request = make_request(
        kv_transfer_params={
            "do_remote_prefill": True,
            "remote_block_ids": ([4, 5],),
            "remote_engine_id": "p",
            "remote_host": "127.0.0.1",
            "remote_port": 5000,
            "remote_request_id": "p-r",
            "remote_num_prompt_tokens": 32,
        }
    )
    assert scheduler.get_num_new_matched_tokens(request, 0) == (32, True)
    scheduler.update_state_after_alloc(request, make_blocks(), 32)
    meta = scheduler.build_connector_meta(MagicMock())
    assert meta.copy_sfa_slots == {request.request_id: 0}
    assert meta.requests[request.request_id].copy_sfa_slot == 0
    waiter = make_request(request_id="waiter", kv_transfer_params={"do_remote_prefill": True})
    assert scheduler.get_num_new_matched_tokens(waiter, 0) == (None, False)
    scheduler.request_finished(request, ([0, 1],))
    assert scheduler.get_num_new_matched_tokens(waiter, 0) == (None, False)
    scheduler._recving_thread = MagicMock()
    scheduler.update_connector_output(
        SimpleNamespace(finished_recving={request.request_id}, failed_recving=set(), finished_sending=None)
    )
    assert scheduler.get_num_new_matched_tokens(waiter, 0) == (32, True)


def test_early_mrv2_metadata_preparation_is_idempotent_with_late_start_load():
    worker = MooncakeSFAConnectorWorker.__new__(MooncakeSFAConnectorWorker)
    worker._sfa_pd_state = MooncakeSFAPDState(0)
    worker._recving_thread = MagicMock()
    worker.kv_transfer_config = SimpleNamespace(is_kv_consumer=True)
    meta = MooncakeSFAConnectorMetadata()
    meta.copy_sfa_slots = {"hit": 0}
    facade = object.__new__(MooncakeSFACompatibleConnector)
    facade.connector_worker = worker
    facade.prepare_sparse_kv_offload(meta)
    assert facade.get_copy_sfa_slot_bindings() == {"hit": 0}
    worker._sfa_pd_state.commit({"hit"})
    worker.start_load_kv(meta)
    assert not worker._sfa_pd_state.pending
    worker._recving_thread.add_requests.assert_not_called()


def sfa_prefill_destination(tokens, blocks, slot):
    """Use the unchanged SFA scheduler, not a separately chosen test prefix."""
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    scheduler.main_group_idx, scheduler.indexer_group_idx = 1, 0
    scheduler.engine_id, scheduler.side_channel_host, scheduler.side_channel_port = "d", "host", 9
    scheduler.block_size, scheduler.main_block_size = [128, 128], 128
    scheduler.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
        )
    )
    scheduler._request_trackers, scheduler._copy_sfa_bindings = {}, {}
    scheduler._reqs_need_recv, scheduler._dspark_context_groups = set(), ()
    scheduler._copy_sfa_hot_tokens = 2048
    scheduler._copy_sfa_slot_allocator = CopySfaTopkSlotAllocator(4)
    for i in range(slot):
        scheduler._copy_sfa_slot_allocator.bind("occupied-" + str(i))
    request = SimpleNamespace(
        request_id="req-0",
        num_computed_tokens=0,
        prompt_token_ids=list(range(tokens)),
        kv_transfer_params={"do_remote_prefill": True, "do_virtual": True},
    )
    allocation = MagicMock()
    allocation.get_block_ids.return_value = ([], blocks)
    scheduler.update_state_after_alloc(request, allocation, num_external_tokens=tokens)
    meta = scheduler.build_connector_meta(MagicMock()).requests[0]
    assert meta.kv_tokens == tokens and meta.pool_slot == slot
    return CopySfaTailDest(meta.pool_slot, meta.tail_tokens, meta.tail_block_index, meta.dense, meta.kv_tokens)


@pytest.mark.parametrize("tokens", [0, 1, 127, 128, 129, 2047, 2048, 2049, 2176, 2177, 2303, 2304, 4095, 4096, 4097])
@pytest.mark.parametrize("tp_size", [1, 2, 8])
@pytest.mark.parametrize("continuation", [False, True])
def test_direct_hbm_reads_match_unchanged_sfa_dense_and_circular_tail(tokens, tp_size, continuation):
    blocks = list(range(8, 16)) + list(range(8)) + list(range(16, 40))
    for rank in range(tp_size):
        manager, caches = make_manager(rank=rank, size=tp_size, blocks=40)
        host = MooncakeSFAHostKV(manager, caches)
        pair = host.hot_caches[MAIN]
        request = SimpleNamespace(
            copy_sfa_slot=3,
            num_computed_tokens=0,
            num_external_tokens=tokens + int(continuation),
            local_num_prompt_tokens=tokens + int(continuation),
            remote_num_prompt_tokens=tokens,
            remote_block_ids=([], blocks),
        )
        local: list[int] = []
        peer: list[int] = []
        lengths: list[int] = []
        targets: list[DSAPDMooncakeTransferTarget] = []
        host.append_prefill_reads(MAIN, request, (1000, 2000), (1024, 512), (1024, 512), local, peer, lengths, targets)
        thread = _make_tail_read_thread(tp_rank=rank, tp_size=tp_size)
        dense, tail_tokens, tail_block = copy_sfa_prefill_dest_geometry(tokens, 128, 2048)
        thread._state.copy_sfa_tail_by_req["req-0"] = sfa_prefill_destination(tokens, blocks, 3)
        thread._state.dest_blocks_by_req["req-0"] = (list(range(40)), [])
        thread._state.topk_k_bases = [pair[0].data_ptr()]
        thread._state.topk_v_bases = [pair[1].data_ptr()]
        thread._state.topk_row_tokens = 2304
        thread._state.topk_hot_tokens = 2048
        layer = _make_layer(k_cpu_ptr=None, v_cpu_ptr=None, has_indexer=False)
        layer["p_k_len"], layer["p_v_len"] = 1024, 512
        expected_local, expected_peer, expected_lengths, _ = thread._build_req_descriptors(
            layer, "req-0", p_main_block_ids=blocks, p_indexer_block_ids=[], want_info=False
        )
        assert (local, peer, lengths) == (expected_local, expected_peer, expected_lengths)
        assert len(targets) == len(lengths)
        assert all(not target.offloaded for target in targets)
        assert sum(lengths) == (tokens if dense else tail_tokens) * 12


@pytest.mark.parametrize("tokens", [128, 2048, 2049, 2175, 2176, 2177, 2304, 4096, 4097])
@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("rank,size", [(0, 1), (7, 8)])
@pytest.mark.parametrize("fail_direct", [False, True])
def test_real_bucket_direct_hbm_and_host_landing_share_completion(tokens, pipeline, rank, size, fail_direct):
    manager, caches = make_manager(rank=rank, size=size, blocks=40)
    host = MooncakeSFAHostKV(manager, caches)
    engine = MagicMock()
    reader = MooncakeSFAStagingReader.__new__(MooncakeSFAStagingReader)
    reader.__dict__.update(make_reader(engine, pipeline=pipeline, window=4).__dict__)
    reader.host_kv, reader.kv_caches = host, host.transfer_caches
    reader.kv_registry = host.registry
    reader.block_len_per_addr = [[1024, 512]]
    source_k = torch.arange(40 * 128 * 4, dtype=torch.float32).to(torch.bfloat16).reshape(40, 128, 1, 4)
    source_v = torch.arange(40 * 128 * 2, dtype=torch.float32).neg().to(torch.bfloat16).reshape(40, 128, 1, 2)
    reads: list[tuple[int, int, int]] = []

    def read(_session, local, remote, lengths):
        reads.extend(zip(local, remote, lengths))
        if fail_direct:
            return -1
        for dst, src, length in zip(local, remote, lengths):
            ctypes.memmove(dst, src, length)
        return 0

    def land(src, dst, lengths, count):
        assert lengths.dtype == count.dtype == torch.int32
        for a, b, length in zip(src.tolist(), dst.tolist(), lengths.tolist()):
            ctypes.memmove(b, a, length)

    engine.batch_transfer_sync_read.side_effect = read
    manager.copy_sfa_kv.side_effect = land
    count = (tokens + 127) // 128
    blocks = list(range(8, 16)) + list(range(8)) + list(range(16, 40))
    request = SimpleNamespace(
        copy_sfa_slot=2,
        num_computed_tokens=0,
        num_external_tokens=tokens,
        local_num_prompt_tokens=tokens,
        remote_num_prompt_tokens=tokens,
        remote_block_ids=([], blocks),
    )
    thread = MooncakeSFAPullRecvingThread.__new__(MooncakeSFAPullRecvingThread)
    thread.staging_reader, thread.engine, thread._sfa_host_kv = reader, engine, host
    thread._transfer_targets = [host.registry.create_transfer_targets([list(host.transfer_caches[MAIN])])[0]]
    thread.kv_cache_config = manager.kv_cache_config
    thread.group_indices = [1]
    thread.kv_cache_specs = [manager.kv_cache_config.kv_cache_groups[1].kv_cache_spec]
    thread.layer_names = [MAIN]
    thread.kv_caches_base_addr = [[t.data_ptr() for t in host.transfer_caches[MAIN]]]
    thread.block_strides = thread.block_lens = [[1024, 512]]
    thread.block_shapes = [[(128, 1, 4), (128, 1, 2)]]
    thread.tp_rank, thread.tp_size = rank, size
    thread.local_metadata = SimpleNamespace(local_ip="local")
    peer = SimpleNamespace(
        local_ip="peer", te_rpc_port=9, kv_caches_base_addr=[[source_k.data_ptr(), source_v.data_ptr()]]
    )
    metadata = SimpleNamespace(
        layer_dcp_sizes=[1],
        metadata_by_pcp_rank={0: SimpleNamespace(metadata_by_tp_rank={0: peer})},
        block_strides=[[1024, 512]],
        block_lens=[[1024, 512]],
    )
    args = (0, 0, 0, 1, 1, 1, metadata, {0: {(0, 0): [("r", list(range(count)), blocks[:count])]}})
    if fail_direct:
        with pytest.raises(RuntimeError, match="KV transfer failed"):
            thread._execute_tp_transfer_bucket(*args, requests={"r": request})
        manager.copy_sfa_kv.assert_not_called()
        return
    thread._execute_tp_transfer_bucket(*args, requests={"r": request})
    dense = tokens <= 2048
    tail = tokens % 128
    start = 0 if dense else 2048 + ((tokens // 128) % 2) * 128
    length = tokens if dense else tail
    for source, hot in zip((source_k, source_v), host.hot_caches[MAIN]):
        expected = source[blocks].reshape(-1, 1, source.shape[-1])[:tokens]
        if not dense:
            expected = expected[-tail:] if tail else expected[:0]
        assert torch.equal(hot[2, start : start + length], expected)
        assert not torch.count_nonzero(hot[:2])
        assert not torch.count_nonzero(hot[3:])
    hot_bytes = sum(
        length
        for dst, _, length in reads
        if any(t.data_ptr() <= dst < t.data_ptr() + t.nbytes for t in host.hot_caches[MAIN])
    )
    assert hot_bytes == length * 12
    assert all(not bank.completion_pending for bank in getattr(reader, "_dsa_pd_mooncake_staging_banks", []))


@pytest.mark.parametrize(
    "factory,invalid",
    [(make_thread, None), (make_thread, "count"), (make_thread, "same_width"), (make_base_thread, None)],
)
def test_bucket_groups_remote_dcp_layouts_with_real_addresses(factory, invalid):
    names = [f"model.layers.{i}.self_attn" for i in range(3)]
    local = [torch.full((10, 4, 16, 4), -1, dtype=torch.bfloat16) for _ in names]
    remote = [
        (torch.arange(12 * heads * 16 * 4).remainder(127) + i).bfloat16().view(12, heads, 16, 4)
        for i, heads in enumerate([1, 4, 1])
    ]
    local_bases = [t.data_ptr() for t in local]
    remote_bases = [t.data_ptr() for t in remote]
    reader = MagicMock()
    thread = factory(
        staging_reader=reader,
        engine=MagicMock(),
        kv_cache_specs=[make_full_spec(num_kv_heads=4)],
        layer_names=names,
        spec_indices=[0, 0, 0],
        kv_caches_base_addr=[[p] for p in local_bases],
        block_shapes=[[(4, 16, 4)] for _ in names],
        block_strides=[[512] for _ in names],
        block_lens=[[512] for _ in names],
    )
    metadata = make_pp_metadata(
        layer_names=names,
        layer_dcp_sizes=[1, 4, 1],
        block_shapes=[[(heads, 16, 4)] for heads in [1, 4, 1]],
        block_strides=[[128], [512], [128]],
        block_lens=[[128], [512], [128]],
        tp_base_addrs={0: [[p] for p in remote_bases]},
    )
    entries = {
        0: {
            (0, 0): [("r", [1, 2], [3, 4])],
            (1, 1): [("r", [5, 6], [8, 9])],
            (2, 2): [("r", [1, 2], [3, 4])],
        }
    }
    if invalid is not None:
        if invalid == "count":
            entries[0][(1, 1)] = [("r", [5, 6], [8])]
        else:
            entries[0][(2, 2)] = [("r", [2, 3], [4, 5])]
        message = "block ID count mismatch" if invalid == "count" else "block IDs differ within spec"
        with pytest.raises(ValueError, match=message):
            thread._execute_tp_transfer_bucket(0, 0, 0, 1, 4, 1, metadata, entries)
        reader.batch_transfer_sync_read.assert_not_called()
        return

    # Width-one layers share cached block groups; width four uses different
    # block IDs, head geometry and a coalesced full-block transfer.
    expected_local = [local_bases[i] + b * 512 for i in (0, 2) for b in (1, 2)] + [local_bases[1] + 5 * 512]
    expected_remote = [remote_bases[i] + b * 128 for i in (0, 2) for b in (3, 4)] + [remote_bases[1] + 8 * 512]
    expected_lengths = [128] * 4 + [1024]

    def read(session, destinations, sources, lengths, *request):
        assert (destinations, sources, lengths) == (expected_local, expected_remote, expected_lengths)
        for dst, src, length in zip(destinations, sources, lengths, strict=True):
            ctypes.memmove(dst, src, length)
        return 0

    transfer = reader.batch_transfer_sync_read if factory is make_thread else thread.engine.batch_transfer_sync_read
    transfer.side_effect = read
    thread._execute_tp_transfer_bucket(0, 0, 0, 1, 4, 1, metadata, entries)
    args = ("10.0.0.1:9000", expected_local, expected_remote, expected_lengths)
    transfer.assert_called_once_with(*args, *(("r",) if factory is make_thread else ()))
    for i in (0, 2):
        expected = torch.full_like(local[i], -1)
        expected[1:3, :1] = remote[i][3:5]
        torch.testing.assert_close(local[i], expected, rtol=0, atol=0)
    expected = torch.full_like(local[1], -1)
    expected[5:7] = remote[1][8:10]
    torch.testing.assert_close(local[1], expected, rtol=0, atol=0)


def test_remote_pd_prefix_must_match_first_decode_and_cancel_releases_it():
    state = MooncakeSFAPDState(1)
    state.update({"r": 0}, {"r": 2176})
    state.record_received({"r"}, set())
    with pytest.raises(RuntimeError, match="prefix differs"):
        state.prepare(["r"], [0], [2176], block_size=128, hot_tokens=2048)
    assert state.prepare(["r"], [0], [2175], block_size=128, hot_tokens=2048) == (True, {}, {"r"})
    state.update({}, {})
    assert not state.remote_prefill_tokens


def test_partial_local_prefix_still_primes_whole_dense_row_from_producer():
    manager, caches = make_manager()
    host = MooncakeSFAHostKV(manager, caches)
    req = SimpleNamespace(
        copy_sfa_slot=0,
        num_computed_tokens=128,
        num_external_tokens=73,
        local_num_prompt_tokens=201,
        remote_num_prompt_tokens=201,
        remote_block_ids=([], [5, 9]),
    )
    local: list[int] = []
    peer: list[int] = []
    lengths: list[int] = []
    host.append_prefill_reads(MAIN, req, (1000, 2000), (1024, 512), (1024, 512), local, peer, lengths)
    assert peer[0] == 1000 + 5 * 1024
    assert sum(lengths) == 201 * 12


@pytest.mark.parametrize("slot", [None, -1, 4])
def test_direct_hot_reads_require_valid_reserved_row(slot):
    manager, caches = make_manager()
    host = MooncakeSFAHostKV(manager, caches)
    req = SimpleNamespace(
        copy_sfa_slot=slot,
        num_computed_tokens=0,
        num_external_tokens=130,
        local_num_prompt_tokens=130,
        remote_num_prompt_tokens=130,
        remote_block_ids=([], [0, 1]),
    )
    with pytest.raises(ValueError, match="hot row"):
        host.append_prefill_reads(MAIN, req, (1000, 2000), (1024, 512), (1024, 512), [], [], [])


@pytest.mark.parametrize("failed", [False, True])
def test_cancelled_pd_holds_hot_row_until_all_receivers_finish(failed):
    scheduler = make_pull_scheduler()
    scheduler._copy_sfa_slot_allocator = CopySfaTopkSlotAllocator(1)
    scheduler._heartbeat_thread = MooncakeHeartbeatThread(5)
    scheduler._recving_thread = MagicMock()

    def acknowledge_after_release(*_args):
        assert not scheduler._copy_sfa_slot_allocator.bound_slots()

    scheduler._recving_thread.add_request.side_effect = acknowledge_after_release
    scheduler.kv_transfer_config = SimpleNamespace(kv_load_failure_policy="fail")
    request = heartbeat_request(request_id="cancelled", remote_num_prompt_tokens=32)
    scheduler.on_new_request(request)
    scheduler.update_state_after_alloc(request, make_blocks(), 32)
    scheduler.build_connector_meta(MagicMock())
    request.status = RequestStatus.FINISHED_ABORTED
    scheduler.request_finished(request, ([0],))
    scheduler.request_finished(request, ([0],))
    scheduler.update_connector_output(
        SimpleNamespace(finished_recving=set(), failed_recving=set(), finished_sending=None)
    )
    assert scheduler._copy_sfa_slot_allocator.bound_slots() == {"cancelled": 0}
    assert not scheduler._copy_sfa_slot_allocator.can_bind("next")
    assert scheduler._heartbeat_thread.requests == {"cancelled": ("127.0.0.1", 6000, "request-p")}
    scheduler._recving_thread.add_request.assert_not_called()
    scheduler.update_connector_output(
        SimpleNamespace(
            finished_recving={"cancelled"}, failed_recving={"cancelled"} if failed else set(), finished_sending=None
        )
    )
    assert not scheduler._copy_sfa_deferred_releases
    assert not scheduler._heartbeat_thread.requests
    scheduler._recving_thread.add_request.assert_called_once_with("127.0.0.1", 6000, "request-p")
    assert scheduler._copy_sfa_slot_allocator.bind("next") == 0


def test_waiting_for_sfa_row_keeps_lease_until_cancelled_before_allocation():
    scheduler = make_pull_scheduler()
    scheduler._copy_sfa_slot_allocator = CopySfaTopkSlotAllocator(1)
    scheduler._copy_sfa_slot_allocator.bind("busy")
    scheduler._heartbeat_thread = MooncakeHeartbeatThread(5)
    scheduler._recving_thread = MagicMock()
    request = heartbeat_request(remote_num_prompt_tokens=32)
    scheduler.on_new_request(request)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
    assert scheduler._heartbeat_thread.requests == {"request-d": ("127.0.0.1", 6000, "request-p")}
    assert not scheduler._reqs_recv_info
    request.status = RequestStatus.FINISHED_ABORTED
    scheduler.request_finished(request, ())
    assert not scheduler._heartbeat_thread.requests
    assert scheduler._copy_sfa_slot_allocator.bound_slots() == {"busy": 0}
    scheduler._recving_thread.add_request.assert_called_once_with("127.0.0.1", 6000, "request-p")


@pytest.mark.parametrize("tokens", [1, 128, 129, 2048, 2049, 2175, 2176, 2177, 2304, 2305, 4096, 4097])
def test_received_extent_and_first_execution_prefix_have_separate_lifetimes(tokens):
    state = MooncakeSFAPDState(1)
    computed = tokens - 1
    state.update({"r": 0}, {"r": tokens})
    state.record_received({"r"}, set())
    restore, dense, initialized = state.prepare(["r"], [0], [computed], block_size=128, hot_tokens=2048)
    assert restore == (tokens > 2048 and tokens % 128 == 0)
    assert dense == {} and initialized == {"r"}
    state.commit(initialized)
    assert not state.remote_prefill_tokens
    assert state.prepare(["r"], [0], [computed + 1], block_size=128, hot_tokens=2048) == (False, {}, set())
    state.update({"cancelled": 0}, {"cancelled": 2176})
    state.update({}, {})
    assert not state.remote_prefill_tokens


def test_worker_rejects_appended_producer_first_token_before_binding():
    worker = MooncakeSFAConnectorWorker.__new__(MooncakeSFAConnectorWorker)
    worker._sfa_pd_state = MooncakeSFAPDState(1)
    meta = MooncakeSFAConnectorMetadata()
    meta.copy_sfa_slots = {"r": 0}
    meta.requests["r"] = SimpleNamespace(
        num_computed_tokens=0, num_external_tokens=2177, local_num_prompt_tokens=2177, remote_num_prompt_tokens=2176
    )
    with pytest.raises(ValueError, match="same original prompt"):
        worker.prepare_sparse_kv_offload(meta)
    assert not worker._sfa_pd_state.bindings and not worker._sfa_pd_state.pending


@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize("append_token", [False, True])
def test_first_token_policy_is_limited_to_sparse_offload(offload, append_token):
    scheduler = make_pull_scheduler()
    scheduler._copy_sfa_slot_allocator = CopySfaTopkSlotAllocator(1) if offload else None
    tokens = list(range(32)) + ([777] if append_token else [])
    request = make_request(
        prompt_token_ids=tokens,
        kv_transfer_params={"do_remote_prefill": True, "remote_num_prompt_tokens": 32, "last_token_id": 777},
    )
    if offload and append_token:
        with pytest.raises(ValueError, match="producer's first output token"):
            scheduler.get_num_new_matched_tokens(request, 0)
        assert not scheduler._copy_sfa_slot_allocator.bound_slots()
    else:
        assert scheduler.get_num_new_matched_tokens(request, 0) == (len(tokens), True)


def test_handoff_commit_retains_pending_on_missing_tail_and_rejects_failed_receive():
    state = MooncakeSFAPDState(1)
    meta = MooncakeSFAConnectorMetadata()
    meta.copy_sfa_slots = {"r": 0}
    meta.requests["r"] = SimpleNamespace(
        num_computed_tokens=0, num_external_tokens=2176, local_num_prompt_tokens=2176, remote_num_prompt_tokens=2176
    )
    state.bind_metadata(meta)
    state.record_received({"r"}, set())
    restore, _, initialized = state.prepare(["r"], [0], [2175], block_size=128, hot_tokens=2048)
    with pytest.raises(RuntimeError, match="missing its tail-copy metadata"):
        state.commit(initialized, tail_restore_required=restore)
    assert state.pending == state.received == {"r"}
    state.record_received({"r"}, {"r"})
    with pytest.raises(RuntimeError, match="before successful receive"):
        state.commit(initialized, tail_restore_required=restore, tails_restored=True)
    assert state.pending == {"r"} and not state.received
    # Cancellation removes the binding; late completion cannot initialize its replacement.
    replacement = MooncakeSFAConnectorMetadata()
    replacement.copy_sfa_slots = {"next": 0}
    state.bind_metadata(replacement)
    state.record_received({"r"}, set())
    assert state.pending == state.received == {"next"}
    assert not state.remote_prefill_tokens


def test_sfa_submit_passes_metadata_snapshot_and_invalidates_on_read_failure():
    import threading

    thread = MooncakeSFAPullRecvingThread.__new__(MooncakeSFAPullRecvingThread)
    thread.remote_metadata_lock = threading.Lock()
    peer = SimpleNamespace(local_ip="peer", te_rpc_port=9)
    pp_meta = SimpleNamespace(
        layer_dcp_sizes={0: 1},
        metadata_by_pcp_rank={0: SimpleNamespace(metadata_by_tp_rank={0: peer})},
    )
    stale_meta = SimpleNamespace(
        engine_id="p0",
        pcp_size=1,
        tp_size=1,
        dcp_size=1,
        metadata_by_pp_rank={0: pp_meta},
    )
    thread.remote_metadata = {"p0": stale_meta}
    thread.remote_endpoints = {"p0": ("127.0.0.1", 10001)}
    thread.remote_tp_rank_groups = {"p0": {0: {(0, 0): [[0]]}}}
    thread.remote_layer_index_pairs = {"p0": {0: [(0, 0)]}}
    thread._build_transfer_block_buckets = MagicMock(
        return_value=({(0, 0): {0: {(0, 0): [("r1", [0], [0])]}}}, {(0, 0): {"r1"}})
    )
    thread.executor = MagicMock()
    futures, err = thread._submit_transfer_group(
        "p0",
        stale_meta,
        {"r1": SimpleNamespace()},
        remote_tp_rank_groups=thread.remote_tp_rank_groups["p0"],
        remote_layer_index_pairs=thread.remote_layer_index_pairs["p0"],
    )
    assert err is None and len(futures) == 1
    submitted_fn = thread.executor.submit.call_args.args[0]
    assert submitted_fn.keywords["metadata_snapshot"] is stale_meta

    # Negative status from _read_transfer_bucket invalidates matching stale snapshot.
    def _append_addrs(*, src_list, dst_list, length_list, **_kwargs):
        src_list.append(1)
        dst_list.append(2)
        length_list.append(16)

    thread._create_transfer_targets = MagicMock(return_value=None)
    thread._append_sfa_spec_transfer_addresses = _append_addrs
    thread._append_additional_reads = MagicMock(return_value=None)
    thread._read_transfer_bucket = MagicMock(return_value=-1)
    pp_meta = stale_meta.metadata_by_pp_rank[0]
    with pytest.raises(RuntimeError, match="KV transfer failed"):
        thread._execute_tp_transfer_bucket(
            0, 0, 0, 1, 1, 1, pp_meta, {0: {(0, 0): [("r1", [0], [0])]}}, metadata_snapshot=stale_meta
        )
    assert "p0" not in thread.remote_metadata
    assert "p0" not in thread.remote_endpoints
    assert "p0" not in thread.remote_tp_rank_groups
    assert "p0" not in thread.remote_layer_index_pairs

    # Identity-checked invalidation preserves a newer replacement snapshot.
    fresh_meta = SimpleNamespace(engine_id="p0")
    thread.remote_metadata["p0"] = fresh_meta
    thread.remote_endpoints["p0"] = ("127.0.0.1", 10002)
    with pytest.raises(RuntimeError, match="KV transfer failed"):
        thread._execute_tp_transfer_bucket(
            0, 0, 0, 1, 1, 1, pp_meta, {0: {(0, 0): [("r1", [0], [0])]}}, metadata_snapshot=stale_meta
        )
    assert thread.remote_metadata["p0"] is fresh_meta
    assert thread.remote_endpoints["p0"] == ("127.0.0.1", 10002)
