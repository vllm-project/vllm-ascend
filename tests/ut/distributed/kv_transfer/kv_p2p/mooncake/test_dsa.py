# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU integration of shared target and MTP Host KV with the V2 planner."""

import ctypes
import queue
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.distributed.kv_transfer import register_connector
from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p import mooncake_dsa
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakePCPTransferMetadata,
    MooncakeTPTransferMetadata,
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_dsa import (
    MooncakeDsaConnector,
    MooncakeDsaRecvingThread,
    MooncakeDsaWorker,
    validate_dsa_config,
    validate_shared_host_views,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.mooncake_host_pool import (
    HostMemoryRegion,
    HostPoolTopology,
    MooncakeHostPool,
)
from vllm_ascend.distributed.kv_transfer.utils.utils import MAX_HCCL_REGISTER_REGIONS, RegisterRegions
from vllm_ascend.worker.v2.attn_utils import _reshape_combined_mla_kv_cache

from .helpers import (
    make_kv_cache_tensor,
    make_metadata_groups,
    make_pp_metadata,
    make_sfa_indexer_spec,
    make_transfer_metadata,
    vllm_dcp_ranks_by_worker,
)

MAIN = "model.layers.0.self_attn"
INDEXER = MAIN + ".indexer"
DRAFT = "mtp.layers.0.self_attn"
BLOCK = 4
CAPACITY = 32


def main_spec(*, host=False, block_size=BLOCK):
    return AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=12,
        dtype=torch.bfloat16,
        store_on_host=host,
    )


def make_host_pool():
    sizes = [CAPACITY * BLOCK * dim * 2 for dim in (8, 4)]
    pool = MooncakeHostPool(
        HostMemoryRegion(torch.zeros(2 * sum(sizes) + 256, dtype=torch.int8)),
        HostPoolTopology(tp_rank=0, tp_size=1),
    )
    pair = tuple(
        raw.view(torch.bfloat16).reshape(CAPACITY, BLOCK, 1, dim)
        for raw, dim in zip(pool.allocate_tensors(sizes, 1), (8, 4), strict=True)
    )
    return pool, pair


def make_worker(monkeypatch, rank, pool, pair, *, producer=False):
    specs = [
        main_spec(host=not producer),
        make_sfa_indexer_spec(BLOCK, 1),
        replace(main_spec(host=not producer), is_draft=True),
    ]
    names = [MAIN, INDEXER, DRAFT]
    caches = {
        MAIN: pair if producer else [torch.empty((1, BLOCK, 1, 8), dtype=torch.bfloat16)] * 6,
        INDEXER: [torch.zeros((CAPACITY, BLOCK, 1, 8), dtype=torch.float16)],
        DRAFT: [torch.zeros((CAPACITY, BLOCK, 1, dim), dtype=torch.bfloat16) for dim in (8, 4)],
    }
    config = KVCacheConfig(
        num_blocks=CAPACITY,
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec) for name, spec in zip(names, specs, strict=True)
        ],
        kv_cache_tensors=[
            make_kv_cache_tensor(
                size=CAPACITY * spec.page_size_bytes,
                layers=[name],
                layer_stride=CAPACITY * spec.page_size_bytes,
                block_stride=spec.page_size_bytes,
            )
            for name, spec in zip(names, specs, strict=True)
        ],
    )
    host_pairs = {MAIN: pair}
    if not producer:
        sizes = [CAPACITY * BLOCK * dim * 2 for dim in (8, 4)]
        host_pairs[DRAFT] = tuple(
            raw.view(torch.bfloat16).reshape(CAPACITY, BLOCK, 1, dim)
            for raw, dim in zip(pool.allocate_tensors(sizes, 1), (8, 4), strict=True)
        )
    manager = SimpleNamespace(
        offload_layer_names=list(host_pairs),
        kv_cache_config=config,
        tp_size=1,
        get_mooncake_host_pool=lambda: pool,
        get_local_host_kv_views=lambda name: host_pairs[name],
    )
    monkeypatch.setattr(mooncake_dsa, "get_sparse_kv_offload_manager", lambda: manager)
    monkeypatch.setattr(base_worker, "global_te", MagicMock())
    worker = MooncakeDsaWorker.__new__(MooncakeDsaWorker)
    worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=BLOCK))
    worker.ascend_config = SimpleNamespace(kvpp_config=SimpleNamespace(size=1))
    worker.kv_transfer_config = SimpleNamespace(is_kv_consumer=not producer, is_kv_producer=producer)
    worker.kv_cache_config = config
    worker.tp_rank, worker.tp_size, worker.pcp_rank = rank, 2, 0
    worker.dcp_size = 1
    worker.engine_id, worker.te_rpc_port = "engine-d", 9000
    worker.block_size, worker.side_channel_host, worker.handshake_port = BLOCK, "127.0.0.1", 5000 + rank
    worker._recving_thread = None
    monkeypatch.setattr(
        worker,
        "_build_recving_thread",
        MagicMock(
            side_effect=lambda cls, event, **kwargs: MagicMock(
                start=MagicMock(side_effect=event.set), is_alive=MagicMock(return_value=True)
            )
        ),
    )
    return worker, caches, manager


def make_connector_config(kv_role, *, dsa_offload=True):
    return SimpleNamespace(
        kv_transfer_config=KVTransferConfig(
            kv_connector="MooncakeConnectorV2",
            kv_role=kv_role,
            kv_connector_extra_config={"dsa_pd_offload": dsa_offload},
        ),
        additional_config={
            "sparse_kv_offload_config": {
                "enabled": kv_role == "kv_consumer",
                "host_backend": "mooncake",
                "use_fused_overlap": True,
                "keep_device_kv_cache": False,
            }
        },
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048)),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1, pipeline_parallel_size=1
        ),
        speculative_config=None,
    )


@pytest.mark.parametrize("kv_role", ["kv_producer", "kv_consumer"])
@pytest.mark.parametrize("role", [KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER])
@pytest.mark.parametrize("wrapped", [False, True])
def test_direct_and_multi_connector_select_dsa_through_common_factory(monkeypatch, kv_role, role, wrapped):
    monkeypatch.setattr(KVConnectorFactory, "_registry", {})
    register_connector()
    config = make_connector_config(kv_role)
    if wrapped:
        child = {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": kv_role,
            "kv_connector_extra_config": {"dsa_pd_offload": True},
        }
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role=kv_role,
            kv_connector_extra_config={"connectors": [child]},
        )
        children = AscendMultiConnector._get_connector_classes_and_configs(config)
        assert len(children) == 1
        connector_cls, config = children[0]
        assert connector_cls is MooncakeDsaConnector
        assert KVConnectorFactory.get_connector_class_by_name("MooncakeDsaConnector") is MooncakeDsaConnector
    with patch.object(MooncakeDsaConnector, "__init__", return_value=None):
        connector = KVConnectorFactory.create_connector(config, role, MagicMock())
    assert type(connector) is MooncakeDsaConnector


@pytest.mark.parametrize("dsa_offload", [None, 0, 1, "true"])
def test_registered_entry_rejects_nonboolean_dsa_flag(monkeypatch, dsa_offload):
    monkeypatch.setattr(KVConnectorFactory, "_registry", {})
    register_connector()
    config = make_connector_config("kv_consumer", dsa_offload=dsa_offload)
    with (
        patch.object(MooncakeDsaConnector, "__init__", return_value=None) as initialize,
        pytest.raises(ValueError, match="dsa_pd_offload must be bool"),
    ):
        KVConnectorFactory.create_connector(config, KVConnectorRole.WORKER, MagicMock())
    initialize.assert_not_called()


@pytest.mark.parametrize("other", ["MooncakeConnectorV2", "MooncakePullConnector", "MultiConnector"])
def test_multi_dsa_keeps_staging_policy_for_other_mooncake_children(monkeypatch, other):
    monkeypatch.setattr(KVConnectorFactory, "_registry", {})
    register_connector()
    config = make_connector_config("kv_consumer")
    child = {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer"}
    other_child: dict[str, object] = {"kv_connector": other, "kv_role": "kv_consumer"}
    if other == "MultiConnector":
        other_child["kv_connector_extra_config"] = {"connectors": [child]}
    dsa_child = dict(child, kv_connector_extra_config={"dsa_pd_offload": True})
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={"connectors": [dsa_child, other_child]},
    )
    with pytest.raises(ValueError, match="direct connector"):
        AscendMultiConnector._get_connector_classes_and_configs(config)


@pytest.mark.parametrize("rank", [0, 1])
def test_registration_only_tp0_receives_target_and_mtp_each_rank_keeps_indexer(monkeypatch, rank):
    pool, pair = make_host_pool()
    worker, caches, manager = make_worker(monkeypatch, rank, pool, pair)
    draft_pair = manager.get_local_host_kv_views(DRAFT)
    assert pair[0].data_ptr() != draft_pair[0].data_ptr()
    original_config = worker.kv_cache_config
    worker.register_kv_caches(caches)
    metadata = worker.xfer_handshake_metadata
    register = base_worker.global_te.register_buffer
    assert isinstance(register, MagicMock)
    register.assert_called_once()
    ptrs, lengths = register.call_args.args
    for tensor in caches[INDEXER]:
        assert any(
            ptr <= tensor.data_ptr() and tensor.data_ptr() + tensor.nbytes <= ptr + length
            for ptr, length in zip(ptrs, lengths, strict=True)
        )
    assert metadata.layer_names == ([MAIN, INDEXER, DRAFT] if rank == 0 else [INDEXER])
    assert metadata.group_indices == ([0, 1, 2] if rank == 0 else [1])
    assert worker.kv_cache_config is original_config
    assert original_config.kv_cache_groups[0].layer_names == [MAIN]
    assert original_config.kv_cache_groups[2].kv_cache_spec.store_on_host
    indexer_index = metadata.layer_names.index(INDEXER)
    assert metadata.kv_caches_base_addr[indexer_index] == [caches[INDEXER][0].data_ptr()]
    if rank == 0:
        assert metadata.kv_caches_base_addr[0] == [tensor.data_ptr() for tensor in pair]
        assert metadata.kv_caches_base_addr[-1] == [tensor.data_ptr() for tensor in draft_pair]
    for ptr, length in zip(ptrs, lengths, strict=True):
        assert ptr + length <= pool.data_ptr or ptr >= pool.data_ptr + pool.nbytes
    assert worker._build_recving_thread.call_args.args[0] is MooncakeDsaRecvingThread


def test_source_keeps_components_separate_and_registers_device_buffers(monkeypatch):
    pool, pair = make_host_pool()
    worker, caches, _ = make_worker(monkeypatch, 0, pool, pair, producer=True)
    worker.register_kv_caches(caches)
    metadata = worker.xfer_handshake_metadata
    assert metadata.kv_caches_base_addr[0] == [tensor.data_ptr() for tensor in pair]
    base_worker.global_te.register_buffer.assert_called_once()
    assert worker._recving_thread is None


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("extra_regions", [0, 1])
def test_registration_checks_final_device_region_count(monkeypatch, rank, extra_regions):
    pool, pair = make_host_pool()
    worker, caches, manager = make_worker(monkeypatch, rank, pool, pair)
    original_config = worker.kv_cache_config
    device_count = MAX_HCCL_REGISTER_REGIONS + extra_regions
    device_layers = [INDEXER] + [f"model.layers.{i}.self_attn.indexer" for i in range(1, device_count)]
    indexer_group = original_config.kv_cache_groups[1]
    original_config.kv_cache_groups[1] = replace(indexer_group, layer_names=device_layers)
    indexer_tensor = original_config.kv_cache_tensors[1]
    original_config.kv_cache_tensors = [
        original_config.kv_cache_tensors[0],
        *(replace(indexer_tensor, layers=[name]) for name in device_layers),
        original_config.kv_cache_tensors[2],
    ]
    for name in device_layers[1:]:
        caches[name] = [torch.empty_like(caches[INDEXER][0])]

    register = base_worker.global_te.register_buffer
    if extra_regions:
        with pytest.raises(RuntimeError, match="exceeds HCCL per-process limit"):
            worker.register_kv_caches(caches)
        register.assert_not_called()
        worker._build_recving_thread.assert_not_called()
        assert not hasattr(worker, "transfer_metadata")
    else:
        worker.register_kv_caches(caches)
        register.assert_called_once()
        ptrs, lengths = register.call_args.args
        assert ptrs == [caches[name][0].data_ptr() for name in device_layers]
        assert lengths == [caches[name][0].nbytes for name in device_layers]
        assert len(ptrs) == MAX_HCCL_REGISTER_REGIONS
        for ptr, length in zip(ptrs, lengths, strict=True):
            assert ptr + length <= pool.data_ptr or ptr >= pool.data_ptr + pool.nbytes
        metadata = worker.xfer_handshake_metadata
        assert metadata.layer_names == ([MAIN, *device_layers, DRAFT] if rank == 0 else device_layers)
        if rank == 0:
            assert metadata.kv_caches_base_addr[0] == [tensor.data_ptr() for tensor in pair]
            draft_pair = manager.get_local_host_kv_views(DRAFT)
            assert metadata.kv_caches_base_addr[-1] == [tensor.data_ptr() for tensor in draft_pair]
    assert worker.kv_cache_config is original_config


@pytest.mark.parametrize("producer", [False, True])
def test_registration_preserves_allocations_larger_than_64_gib(monkeypatch, producer):
    pool, pair = make_host_pool()
    worker, caches, _ = make_worker(monkeypatch, 0, pool, pair, producer=producer)
    ptrs, lengths = [1 << 40], [64 * 1024**3 + 4096]
    monkeypatch.setattr(
        base_worker, "collect_configured_register_regions", lambda *args: RegisterRegions(ptrs=ptrs, lengths=lengths)
    )
    worker.register_kv_caches(caches)
    base_worker.global_te.register_buffer.assert_called_once_with(ptrs, lengths)


@pytest.mark.parametrize("host_layer", [MAIN, DRAFT])
@pytest.mark.parametrize("remote_tp,remote_pcp", [(8, 1), (4, 2), (8, 2), (2, 4), (1, 8)])
@pytest.mark.parametrize("producer_pp", [1, 2])
@pytest.mark.parametrize("computed", [0, 5, 32])
@pytest.mark.parametrize("transfer_mode", ["batch", "request"])
def test_real_v2_mapper_reassembles_p_dcp8_into_tp0_shared_host(
    monkeypatch, remote_tp, remote_pcp, producer_pp, computed, transfer_mode, host_layer
):
    """Reconstruct real bytes with the inherited planner, buckets and executor.

    Only the hardware READ is replaced with CPU memmove. Source fixtures retain
    their storage while PP/PCP/DCP and prefix offsets are mapped by V2 itself.
    """
    pool, host_pair = make_host_pool()
    spec = replace(main_spec(host=True), is_draft=host_layer == DRAFT)
    for tensor in host_pair:
        tensor.fill_(-1)
    source_owners: list[torch.Tensor] = []
    pcp_metadata = {}
    token_count = 96
    remote_blocks, source_scale = 4, 8
    source_slot_elements = BLOCK * (8 + 4) + 16
    dcp_ranks = vllm_dcp_ranks_by_worker(remote_tp, remote_pcp, 8)
    for pcp in range(remote_pcp):
        ranks = {}
        for tp in range(remote_tp):
            shard = dcp_ranks[tp * remote_pcp + pcp]
            # Use the actual allocator's page-strided FIA layout, including
            # padding and both components sharing the same physical backing.
            raw = torch.empty(remote_blocks * source_scale * source_slot_elements, dtype=torch.bfloat16)
            pair = _reshape_combined_mla_kv_cache(
                raw,
                (remote_blocks * source_scale, BLOCK, 1, 8),
                (remote_blocks * source_scale, BLOCK, 1, 4),
                torch.bfloat16,
                source_slot_elements * 2 * source_scale,
                source_scale,
            )
            for tensor in pair:
                for token in range(tensor.shape[0] * BLOCK):
                    global_token = (token // BLOCK * 8 + shard) * BLOCK + token % BLOCK
                    tensor[token // BLOCK, token % BLOCK].fill_(global_token)
            source_owners.extend((raw, *pair))
            ranks[tp] = MooncakeTPTransferMetadata(
                te_rpc_port=9000 + tp,
                local_ip=f"p{pcp}",
                handshake_port=5000 + tp,
                layer_indices=[0],
                kv_caches_base_addr=[[tensor.data_ptr() for tensor in pair]],
            )
        pcp_metadata[pcp] = MooncakePCPTransferMetadata(metadata_by_tp_rank=ranks)
    pp = replace(
        make_pp_metadata(
            layer_names=[host_layer],
            layer_dcp_sizes=[8],
            layer_block_sizes=[BLOCK * source_scale],
            block_size_scales=[[source_scale, source_scale]],
            block_lens=[[BLOCK * dim * 2 for dim in (8, 4)]],
            block_strides=[[source_slot_elements * 2] * 2],
            block_shapes=[[(BLOCK, 1, dim) for dim in (8, 4)]],
        ),
        num_blocks=remote_blocks,
        metadata_by_pcp_rank=pcp_metadata,
        cp_kv_cache_interleave_size=BLOCK,
    )
    remote = replace(make_metadata_groups(tp_size=remote_tp, pcp_size=remote_pcp, pp_metadata=pp), dcp_size=8)
    if producer_pp > 1:
        remote = replace(
            remote,
            pp_size=producer_pp,
            metadata_by_pp_rank={
                0: replace(pp, layer_names=["model.layers.99.self_attn"]),
                1: pp,
            },
        )
    metadata = replace(
        make_transfer_metadata(
            layer_names=[host_layer],
            layer_block_sizes=[BLOCK],
            base_addrs=[[t.data_ptr() for t in host_pair]],
            block_lens=[[BLOCK * dim * 2 for dim in (8, 4)]],
            block_strides=[[BLOCK * dim * 2 for dim in (8, 4)]],
            block_shapes=[[(BLOCK, 1, dim) for dim in (8, 4)]],
            block_size_scales=[[1, 1]],
        ),
        num_blocks=CAPACITY,
        cp_kv_cache_interleave_size=BLOCK,
    )
    config = KVCacheConfig(
        num_blocks=CAPACITY,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[host_layer], kv_cache_spec=spec)],
    )
    engine = MagicMock()

    def read(session, local_addrs, remote_addrs, lengths):
        for local, source, length in zip(local_addrs, remote_addrs, lengths, strict=True):
            ctypes.memmove(local, source, length)
        return 0

    engine.batch_transfer_sync_read.side_effect = read
    thread = MooncakeDsaRecvingThread(
        engine=engine,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(is_deepseek_mla=True, hf_text_config=SimpleNamespace()),
            speculative_config=None,
            parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=BLOCK),
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config={"pull_transfer_mode": transfer_mode},
                get_from_extra_config=lambda key, default: {"pull_transfer_mode": transfer_mode}.get(key, default),
            ),
        ),
        kv_cache_config=config,
        kv_cache_specs=[spec],
        layer_name_to_group_index={host_layer: 0},
        layer_name_to_spec_index={host_layer: 0},
        local_metadata=metadata,
        tp_rank=0,
        tp_size=2,
        pp_rank=0,
        pp_size=1,
        dp_rank=0,
        dp_size=1,
        pcp_rank=0,
        pcp_size=1,
        dcp_rank=0,
        dcp_size=1,
        device=0,
        ready_event=threading.Event(),
    )
    groups, pairs = thread._build_remote_transfer_layout(remote)
    thread.remote_tp_rank_groups["engine-p"] = groups
    thread.remote_layer_index_pairs["engine-p"] = pairs
    monkeypatch.setattr(thread, "_get_remote_metadata", lambda *args: remote)
    request = ReqMeta(
        local_block_ids=([*range(computed // BLOCK, token_count // BLOCK)],),
        local_full_block_ids=([*range(token_count // BLOCK)],),
        remote_block_ids=([*range(remote_blocks)],),
        local_num_prompt_tokens=token_count + 1,
        remote_num_prompt_tokens=token_count,
        num_computed_tokens=computed,
        num_external_tokens=token_count - computed,
        remote_host="p",
        remote_port=6000,
        remote_engine_id="engine-p",
        remote_request_id="p-request",
    )
    try:
        thread.request_queue.put(("engine-p", {"request": request}))
        thread._process_next()
        assert thread.finished_requests.get(timeout=5) == ("request", False)
        assert thread.request_queue.unfinished_tasks == 0
    finally:
        thread.executor.shutdown(wait=True)
    for tensor in host_pair:
        rows = tensor.reshape(-1, tensor.shape[-1])
        start = computed // BLOCK * BLOCK
        assert torch.all(rows[:start] == -1)
        assert torch.all(rows[token_count:] == -1)
        actual = rows[start:token_count]
        expected = torch.arange(start, token_count, dtype=torch.bfloat16).unsqueeze(1).expand_as(actual)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    expected_calls = min(8, (token_count - computed // BLOCK * BLOCK + BLOCK - 1) // BLOCK)
    assert engine.batch_transfer_sync_read.call_count == expected_calls
    assert (
        sum(sum(call.args[3]) for call in engine.batch_transfer_sync_read.call_args_list)
        == (token_count - computed // BLOCK * BLOCK) * 12 * 2
    )


def test_shared_offsets_compare_local_mappings_not_virtual_addresses(monkeypatch):
    pool, pair = make_host_pool()
    descriptor = pool.describe_local_views([(MAIN, i, tensor) for i, tensor in enumerate(pair)], CAPACITY)
    manager = MagicMock(
        offload_layer_names=[MAIN],
        kv_cache_config=SimpleNamespace(num_blocks=CAPACITY),
        tp_size=2,
        tp_group=SimpleNamespace(cpu_group="tp"),
        get_local_host_kv_views=lambda name: pair,
    )

    def gather(output, value, group):
        assert group == "tp"
        output[:] = [value, (descriptor, None)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    validate_shared_host_views(manager, pool)

    def mismatch(output, value, group):
        output[:] = [value, ((1, *descriptor[1:]), None)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", mismatch)
    with pytest.raises(ValueError, match="layout mismatch"):
        validate_shared_host_views(manager, pool)


@pytest.mark.parametrize("side", ["local", "local_full", "remote"])
@pytest.mark.parametrize("transfer_mode", ["batch", "request"])
def test_rejects_out_of_capacity_blocks_before_read(monkeypatch, side, transfer_mode):
    thread = MooncakeDsaRecvingThread.__new__(MooncakeDsaRecvingThread)
    thread.local_metadata = make_transfer_metadata()
    remote = make_metadata_groups()
    monkeypatch.setattr(thread, "_get_remote_metadata", lambda *args: remote)
    request = SimpleNamespace(
        local_block_ids=([32] if side == "local" else [0],),
        local_full_block_ids=([32] if side == "local_full" else [0],),
        remote_block_ids=([32] if side == "remote" else [0],),
        remote_host="p",
        remote_port=6000,
    )
    thread.engine = MagicMock()
    thread.executor = MagicMock()
    thread.can_report_invalid_block_ids = False
    thread.request_queue = queue.Queue()
    thread.finished_requests = queue.SimpleQueue()
    thread.request_queue.put(("engine-p", {"request": request}))
    process_next = thread._process_next_request if transfer_mode == "request" else thread._process_next_batch
    process_next()
    assert thread.finished_requests.get(timeout=5) == ("request", True)
    assert thread.finished_requests.empty()
    assert thread.request_queue.unfinished_tasks == 0
    thread.executor.submit.assert_not_called()
    thread.engine.batch_transfer_sync_read.assert_not_called()


@pytest.mark.parametrize("producer", [False, True])
@pytest.mark.parametrize("invalid", ["layerwise", "role", "offload", "policy", "dcp", "pcp"])
def test_configuration_rejected_before_threads_start(monkeypatch, producer, invalid):
    transfer = SimpleNamespace(
        is_kv_producer=producer,
        is_kv_consumer=not producer,
        kv_load_failure_policy="fail",
        kv_connector_extra_config={},
    )
    sparse = SimpleNamespace(enabled=not producer, host_backend="mooncake", use_fused_overlap=True)
    parallel = SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1)
    if invalid == "layerwise":
        transfer.kv_connector_extra_config["use_layerwise"] = True
    elif invalid == "role":
        transfer.is_kv_consumer = transfer.is_kv_producer
    elif invalid == "offload":
        sparse.enabled = producer
    elif invalid == "policy":
        transfer.kv_load_failure_policy = "recompute"
    elif invalid == "dcp":
        parallel.decode_context_parallel_size = 8
    elif invalid == "pcp":
        parallel.prefill_context_parallel_size = 2
    monkeypatch.setattr(
        mooncake_dsa, "init_ascend_config", lambda config: SimpleNamespace(sparse_kv_offload_config=sparse)
    )
    config = SimpleNamespace(kv_transfer_config=transfer, parallel_config=parallel)
    if producer and invalid in ("policy", "dcp", "pcp"):
        validate_dsa_config(config)
    else:
        with pytest.raises(ValueError):
            validate_dsa_config(config)


@pytest.mark.parametrize("failed_rank", [None, 0, 1])
def test_core_aggregation_waits_for_tp0_main_before_scheduler_ack(failed_rank):
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
    from vllm.v1.outputs import KVConnectorOutput

    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import MooncakePullConnectorScheduler

    connector = MooncakeDsaConnector.__new__(MooncakeDsaConnector)
    aggregate = KVOutputAggregator.from_connector(connector, world_size=2)
    scheduler = MooncakePullConnectorScheduler.__new__(MooncakePullConnectorScheduler)
    scheduler._heartbeat_thread = scheduler._sending_thread = None
    scheduler._recving_thread = MagicMock()
    scheduler._reqs_recv_info = {"request": ("p", 6000, "p-request")}
    scheduler.kv_transfer_config = SimpleNamespace(kv_load_failure_policy="fail")

    def output(rank, finished):
        return MagicMock(
            kv_connector_output=KVConnectorOutput(
                finished_recving={"request"} if finished else None,
                failed_recving={"request"} if finished and failed_rank == rank else set(),
            )
        )

    early = aggregate.aggregate([output(0, False), output(1, True)])
    assert early.kv_connector_output.finished_recving is None
    assert not early.kv_connector_output.failed_recving
    scheduler.update_connector_output(early.kv_connector_output)
    scheduler._recving_thread.add_request.assert_not_called()
    final = aggregate.aggregate([output(0, True), output(1, False)])
    assert final.kv_connector_output.finished_recving == {"request"}
    assert final.kv_connector_output.failed_recving == (set() if failed_rank is None else {"request"})
    scheduler.update_connector_output(final.kv_connector_output)
    scheduler._recving_thread.add_request.assert_called_once_with("p", 6000, "p-request")
