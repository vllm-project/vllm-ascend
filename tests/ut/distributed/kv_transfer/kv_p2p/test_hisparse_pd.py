# SPDX-License-Identifier: Apache-2.0
import ctypes
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import numpy as np
import numpy.typing as npt
import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor, MambaSpec, MLAAttentionSpec

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import (
    _HiSparsePDWorker,
    _HiSparsePullThread,
    _MemFabricPushWorker,
    _unpack_raw_mamba_cache,
    validate_hisparse_pd_config,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import transport
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import MooncakePushConnectorWorker
from vllm_ascend.distributed.kv_transfer.utils.utils import concat_uint64_chunks

from .mooncake.helpers import make_full_spec, make_metadata_groups, make_pp_metadata, make_sfa_indexer_spec
from .mooncake.test_pull_worker import make_thread


@pytest.mark.parametrize("stage_layers", [("layer0",), ("layer1",)])
def test_layerwise_push_prefill_pipeline_to_tp8(monkeypatch, stage_layers):
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import MooncakePushConnectorWorker

    worker = _MemFabricPushWorker.__new__(_MemFabricPushWorker)
    worker.tp_size, worker.pcp_size, worker.pp_size, worker.dcp_size = 1, 8, 2, 1
    worker._layer_indices = dict.fromkeys(stage_layers, 0)
    pp = NS(hisparse_host_layers=("layer0", "layer1"), layer_names=("layer0", "layer1"))
    remote = NS(tp_size=8, pcp_size=1, pp_size=1, dcp_size=1, metadata_by_pp_rank={0: pp})
    monkeypatch.setattr(MooncakePushConnectorWorker, "_get_remote_metadata", lambda self, params: remote)
    assert worker._get_remote_metadata({}) is remote
    worker._layer_indices = {"unknown": 0}
    with pytest.raises(ValueError, match="transfer layers differ"):
        worker._get_remote_metadata({})
    remote.dcp_size = 2
    with pytest.raises(ValueError, match="DCP=1"):
        worker._get_remote_metadata({})


def _flatten_chunks(
    local: list[npt.NDArray[np.uint64]],
    peer: list[npt.NDArray[np.uint64]],
    sizes: list[npt.NDArray[np.uint64]],
) -> tuple[list[int], list[int], list[int]]:
    return (
        concat_uint64_chunks(local).tolist(),
        concat_uint64_chunks(peer).tolist(),
        concat_uint64_chunks(sizes).tolist(),
    )


@pytest.mark.parametrize("shared,rank,expected", [(True, 0, [0, 1]), (True, 1, [1]), (False, 1, [0, 1])])
def test_shared_host_is_imported_once_while_each_rank_keeps_indexer(monkeypatch, shared, rank, expected):
    source = torch.zeros((5, 1, 16, 8), dtype=torch.float16)
    indexer = torch.zeros((2, 1, 16, 8), dtype=torch.float16)
    spec = make_full_spec()
    worker = _HiSparsePDWorker.__new__(_HiSparsePDWorker)
    worker.kv_transfer_config = NS(is_kv_consumer=True)
    worker.tp_rank, worker.tp_size, worker.pcp_rank = rank, 2, 0
    worker.dcp_size = 1
    worker.vllm_config = NS(
        parallel_config=NS(cp_kv_cache_interleave_size=16),
        compilation_config=NS(static_forward_context={"indexer": NS()}),
    )
    worker.ascend_config = NS(kvpp_config=NS(size=1))
    worker.engine_id, worker.te_rpc_port = "consumer", 9000
    worker.block_size, worker.side_channel_host, worker.handshake_port = 16, "127.0.0.1", 5000
    config = KVCacheConfig(
        num_blocks=2,
        hisparse_host_num_blocks=5,
        hisparse_shared_host_pool=shared,
        kv_cache_tensors=[
            KVCacheTensor(source.nbytes, ["source"], source.nbytes, spec.page_size_bytes, host_resident=True),
            KVCacheTensor(indexer.nbytes, ["indexer"], indexer.nbytes, spec.page_size_bytes),
            KVCacheTensor(indexer.nbytes, ["local_only"], indexer.nbytes, spec.page_size_bytes),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(["source"], spec, host_resident=True),
            KVCacheGroupSpec(["indexer"], spec, role="hisparse_indexer"),
            KVCacheGroupSpec(["local_only"], spec, enable_kv_transfer=False),
        ],
    )
    worker.kv_cache_config = config
    engine, thread = MagicMock(), MagicMock()
    monkeypatch.setattr(transport, "global_memfabric_te", engine)

    def build_thread(thread_cls, ready_event):
        assert thread_cls is _HiSparsePullThread
        assert worker.xfer_handshake_metadata.block_size_scales == [[1]] * len(expected)
        thread.start.side_effect = ready_event.set
        return thread

    monkeypatch.setattr(worker, "_build_recving_thread", build_thread)
    worker.register_kv_caches({"source": source, "indexer": indexer})
    assert worker.xfer_handshake_metadata.group_indices == expected
    assert len(engine.register_buffer.call_args.args[0]) == len(expected)
    assert worker.kv_cache_config is config


def test_hisparse_pd_worker_slices_indexer_and_keeps_host_address():
    worker = _HiSparsePDWorker.__new__(_HiSparsePDWorker)
    worker.kv_transfer_config = NS(is_kv_consumer=True)
    spec = make_full_spec()
    worker.kv_cache_config = KVCacheConfig(
        num_blocks=2,
        hisparse_host_num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["source"], spec, host_resident=True, role="hisparse_source"),
            KVCacheGroupSpec(["indexer"], spec, role="hisparse_indexer"),
        ],
    )
    worker.vllm_config = NS(compilation_config=NS(static_forward_context={"indexer": NS(hisparse_block_stride=2)}))
    indexer = torch.arange(16).reshape(4, 4)
    source_backing = torch.zeros(128, dtype=torch.uint8)
    source = source_backing[32:48].view(4, 4)
    with patch.object(MooncakePullConnectorWorker, "register_kv_caches") as register:
        worker.register_kv_caches({"source": source, "indexer": indexer})
    assert torch.equal(register.call_args.args[0]["indexer"][0], indexer[::2])
    assert register.call_args.args[0]["source"].data_ptr() == source.data_ptr()
    assert worker._host_pool_regions == {source_backing.data_ptr(): source_backing.nbytes}


def pull_layout():
    thread = _HiSparsePullThread.__new__(_HiSparsePullThread)
    thread.tp_size = 2
    thread.pcp_size = 1
    thread.group_indices = [0]
    thread.kv_cache_config = NS(kv_cache_groups=[NS(host_resident=True)])
    thread.kv_cache_specs = [NS(block_size=2)]
    thread.kv_caches_base_addr = [[100]]
    thread.block_lens = [[6]]
    thread.block_strides = [[6]]
    peer = NS(kv_caches_base_addr=[[1000, 2000]])
    remote = NS(
        block_lens=[[4, 2]], block_strides=[[4, 2]], metadata_by_pcp_rank={0: NS(metadata_by_tp_rank={0: peer})}
    )
    return thread, remote


@pytest.mark.parametrize("local_stride,remote_stride", [(6, 6), (8, 6), (6, 8)])
def test_pull_coalesces_only_byte_contiguous_host_pages(local_stride, remote_stride):
    thread, remote = pull_layout()
    thread.block_strides = [[local_stride]]
    remote.block_lens = [[6]]
    remote.block_strides = [[remote_stride]]
    remote.block_shapes = [[(1, 2, 3)]]
    remote.metadata_by_pcp_rank[0].metadata_by_tp_rank[0].kv_caches_base_addr = [[1000]]
    local: list[npt.NDArray[np.uint64]] = []
    peer: list[npt.NDArray[np.uint64]] = []
    sizes: list[npt.NDArray[np.uint64]] = []
    entries = [("r1", [1, 2, 4, 5], [3, 4, 5, 7]), ("r2", [6], [8])]

    after_read = thread._append_spec_transfer_addresses(0, 0, 0, 1, 2, 1, {(0, 0): entries}, remote, local, peer, sizes)

    assert after_read is None
    local_addrs, peer_addrs, lengths = _flatten_chunks(local, peer, sizes)
    if local_stride == remote_stride == 6:
        assert list(zip(local_addrs, peer_addrs, lengths, strict=True)) == [
            (106, 1018, 12),
            (124, 1030, 6),
            (130, 1042, 6),
            (136, 1048, 6),
        ]
    else:
        assert local_addrs == [100 + block * local_stride for block in (1, 2, 4, 5, 6)]
        assert peer_addrs == [1000 + block * remote_stride for block in (3, 4, 5, 7, 8)]
        assert lengths == [6] * 5


def test_pull_coalesces_matching_descending_host_pages():
    thread, remote = pull_layout()
    thread.block_strides = [[6]]
    remote.block_lens = remote.block_strides = [[6]]
    remote.block_shapes = [[(1, 2, 3)]]
    remote.metadata_by_pcp_rank[0].metadata_by_tp_rank[0].kv_caches_base_addr = [[1000]]
    local: list[npt.NDArray[np.uint64]] = []
    peer: list[npt.NDArray[np.uint64]] = []
    sizes: list[npt.NDArray[np.uint64]] = []
    entries = [("r", [5, 4, 3, 8, 9, 11, 10], [12, 11, 10, 18, 19, 25, 26])]

    thread._append_spec_transfer_addresses(0, 0, 0, 1, 2, 1, {(0, 0): entries}, remote, local, peer, sizes)

    assert list(zip(*_flatten_chunks(local, peer, sizes), strict=True)) == [
        (118, 1060, 18),
        (148, 1108, 12),
        (166, 1150, 6),
        (160, 1156, 6),
    ]


def test_pull_reads_split_mla_components_into_one_host_page():
    thread, remote = pull_layout()
    local: list[npt.NDArray[np.uint64]] = []
    peer: list[npt.NDArray[np.uint64]] = []
    sizes: list[npt.NDArray[np.uint64]] = []
    thread._append_spec_transfer_addresses(
        0, 0, 0, 1, 2, 1, {(0, 0): [("r", [1, 3], [1, 4])]}, remote, local, peer, sizes
    )
    assert _flatten_chunks(local, peer, sizes) == ([106, 110, 118, 122], [1004, 2002, 1016, 2008], [4, 2, 4, 2])


@pytest.mark.parametrize("api_mode", ["arrays", "list"])
@pytest.mark.parametrize("tokens,nope_bytes,rope_bytes", [(2, 2, 1), (128, 512, 144)])
@pytest.mark.parametrize("duplicate_page", [False, True])
def test_pull_reorders_split_mla_page_before_bucket_completes(api_mode, tokens, nope_bytes, rope_bytes, duplicate_page):
    thread, remote = pull_layout()
    page_bytes = tokens * (nope_bytes + rope_bytes)
    nope_page_bytes = tokens * nope_bytes
    rope_page_bytes = tokens * rope_bytes
    local_pages = ctypes.create_string_buffer(2 * page_bytes)
    nope_data = bytes(i % 251 for i in range(2 * nope_page_bytes))
    rope_data = bytes((i + 17) % 251 for i in range(2 * rope_page_bytes))
    remote_nope = ctypes.create_string_buffer(nope_data)
    remote_rope = ctypes.create_string_buffer(rope_data)
    thread.kv_cache_specs[0].block_size = tokens
    thread.kv_caches_base_addr = [[ctypes.addressof(local_pages)]]
    thread.block_lens = [[page_bytes]]
    thread.block_strides = [[page_bytes]]
    remote.block_lens = [[nope_page_bytes, rope_page_bytes]]
    remote.layer_dcp_sizes = [1]
    remote.block_strides = [[nope_page_bytes, rope_page_bytes]]
    peer = remote.metadata_by_pcp_rank[0].metadata_by_tp_rank[0]
    peer.kv_caches_base_addr = [[ctypes.addressof(remote_nope), ctypes.addressof(remote_rope)]]
    peer.local_ip, peer.te_rpc_port = "127.0.0.1", 9000
    thread.local_metadata = NS(local_ip="127.0.0.1")
    thread.tp_rank = 0

    def read(_session, local, remote_addrs, sizes):
        expected_sizes = [nope_page_bytes, rope_page_bytes] * (3 if duplicate_page else 2)
        if api_mode == "arrays":
            for col in (local, remote_addrs, sizes):
                assert (
                    isinstance(col, np.ndarray) and col.dtype == np.uint64 and col.ndim == 1 and col.flags.c_contiguous
                )
            assert sizes.tolist() == expected_sizes
        else:
            assert sizes == expected_sizes
        for dst, src, size in zip(local, remote_addrs, sizes, strict=True):
            ctypes.memmove(int(dst), int(src), int(size))
        return 0

    thread.engine = (
        NS(batch_transfer_sync_read_arrays=read) if api_mode == "arrays" else NS(batch_transfer_sync_read=read)
    )
    blocks = [0, 1, 0] if duplicate_page else [0, 1]
    thread._execute_tp_transfer_bucket(0, 0, 0, 1, 2, 1, remote, {0: {(0, 0): [("req", blocks, blocks)]}})
    expected = b"".join(
        nope_data[page * nope_page_bytes + token * nope_bytes : page * nope_page_bytes + (token + 1) * nope_bytes]
        + rope_data[page * rope_page_bytes + token * rope_bytes : page * rope_page_bytes + (token + 1) * rope_bytes]
        for page in range(2)
        for token in range(tokens)
    )
    assert local_pages.raw[: 2 * page_bytes] == expected


def test_pull_reads_one_descriptor_per_packed_mla_page():
    thread, remote = pull_layout()
    thread.block_strides = [[8]]
    remote.block_lens = [[6]]
    remote.block_strides = [[10]]
    remote.block_shapes = [[(2, 3)]]
    remote.metadata_by_pcp_rank[0].metadata_by_tp_rank[0].kv_caches_base_addr = [[1000]]
    local: list[npt.NDArray[np.uint64]] = []
    peer: list[npt.NDArray[np.uint64]] = []
    sizes: list[npt.NDArray[np.uint64]] = []
    thread._append_spec_transfer_addresses(
        0, 0, 0, 1, 2, 1, {(0, 0): [("r", [1, 3], [2, 5])]}, remote, local, peer, sizes
    )

    assert _flatten_chunks(local, peer, sizes) == ([108, 124], [1020, 1050], [6, 6])


@pytest.mark.parametrize(
    "local_scale,remote_scale,error",
    [
        (2, 1, "local kernel block size == Host Source page size"),
        (1, 2, r"remote kernel block size \(remote_layer_block_size / remote_scale\) == Host Source page size"),
        (1, 0, r"remote kernel block size \(remote_layer_block_size / remote_scale\) == Host Source page size"),
    ],
)
def test_dcp_pull_rejects_subpage_host_mapping(local_scale, remote_scale, error):
    thread = make_thread(thread_cls=_HiSparsePullThread, block_size_scales=[[local_scale]])
    thread.kv_cache_config.kv_cache_groups[0].host_resident = True
    pp = make_pp_metadata(block_size_scales=[[remote_scale]], tp_base_addrs={0: [[5000]], 1: [[6000]]})
    remote = replace(make_metadata_groups(tp_size=2, pp_metadata=pp), dcp_size=2)

    with pytest.raises(ValueError, match=error):
        thread._build_remote_transfer_layout(remote)


def test_pull_uses_selected_prefill_pcp_rank():
    thread, remote = pull_layout()
    remote.metadata_by_pcp_rank[1] = NS(metadata_by_tp_rank={0: NS(kv_caches_base_addr=[[3000, 4000]])})
    local: list[npt.NDArray[np.uint64]] = []
    peer: list[npt.NDArray[np.uint64]] = []
    sizes: list[npt.NDArray[np.uint64]] = []
    thread._append_spec_transfer_addresses(0, 1, 0, 2, 2, 1, {(0, 0): [("r", [1], [1])]}, remote, local, peer, sizes)
    assert _flatten_chunks(local, peer, sizes) == ([106, 110], [3004, 4002], [4, 2])


def test_pull_rejects_different_component_sizes():
    thread, remote = pull_layout()
    remote.block_lens = [[4, 4]]
    with pytest.raises(ValueError, match="component sizes"):
        thread._append_spec_transfer_addresses(0, 0, 0, 1, 2, 1, {(0, 0): [("r", [1], [1])]}, remote, [], [], [])


@pytest.mark.parametrize(
    "decode_pcp,decode_dcp,prefill_dcp,error",
    [(2, 1, 1, "D PCP=1"), (1, 2, 2, "HiSparse Pull from a DCP producer requires D DCP=1")],
)
def test_pull_rejects_unsupported_decode_topology(decode_pcp, decode_dcp, prefill_dcp, error):
    thread = make_thread(thread_cls=_HiSparsePullThread, pcp_size=decode_pcp, dcp_size=decode_dcp, tp_size=2)
    remote = replace(make_metadata_groups(tp_size=2), dcp_size=prefill_dcp)
    with pytest.raises(ValueError, match=error):
        thread._build_remote_transfer_layout(remote)


def test_pull_registers_producer_sources_and_consumer_destinations():
    worker = _HiSparsePDWorker.__new__(_HiSparsePDWorker)
    worker.kv_transfer_config = NS(is_kv_producer=False)
    with patch.object(transport, "global_memfabric_te") as engine:
        worker._register_transfer_buffers([10], [20])
        engine.register_buffer.assert_called_once_with([10], [20])
        engine.register_buffer.reset_mock()
        worker.kv_transfer_config.is_kv_producer = True
        worker._register_transfer_buffers([10], [20])
        engine.register_buffer.assert_called_once_with([10], [20])


def test_memfabric_layout_validation_distinguishes_p_and_d():
    cache = NS(hisparse_host_num_blocks=None)
    validate_hisparse_pd_config(NS(is_kv_consumer=False), cache)
    with pytest.raises(ValueError, match="requires HiSparse Host Source"):
        validate_hisparse_pd_config(NS(is_kv_consumer=True), cache)
    cache.hisparse_host_num_blocks = 32
    cache.kv_cache_groups = [
        NS(enable_kv_transfer=True, host_resident=True, role="hisparse_source"),
        NS(enable_kv_transfer=True, host_resident=False, role="hisparse_indexer"),
    ]
    validate_hisparse_pd_config(NS(is_kv_consumer=True), cache)
    with pytest.raises(ValueError, match="ordinary Prefill KV"):
        validate_hisparse_pd_config(NS(is_kv_consumer=False), cache)
    cache.kv_cache_groups.pop()
    with pytest.raises(ValueError, match="transfer groups"):
        validate_hisparse_pd_config(NS(is_kv_consumer=True), cache)


@pytest.mark.parametrize(
    "extra,protocol,server_role",
    [
        ({}, "device_urma", "Prefill"),
        ({"memfabric_transfer_protocol": "device_rdma"}, "device_rdma", "Prefill"),
        ({"memfabric_transfer_protocol": "sdma"}, "sdma", "Prefill"),
        ({"use_layerwise": True, "memfabric_transfer_protocol": "device_urma"}, "device_urma", "Decode"),
    ],
)
@pytest.mark.parametrize("is_consumer,role", [(False, "Prefill"), (True, "Decode")])
def test_memfabric_worker_configures_direct_engine(monkeypatch, extra, protocol, server_role, is_consumer, role):
    worker_cls = _MemFabricPushWorker if extra.get("use_layerwise") else _HiSparsePDWorker
    worker = worker_cls.__new__(worker_cls)
    worker.kv_transfer_config = NS(kv_connector_extra_config=extra, is_kv_consumer=is_consumer)
    worker.side_channel_host = "192.0.2.1"
    monkeypatch.setattr(torch.npu, "current_device", lambda: 3)
    with patch.object(transport, "global_memfabric_te") as engine:
        assert worker._get_transfer_engine(None) is engine.get_transfer_engine.return_value
        engine.configure.assert_called_once_with(
            role=role, device_id=3, transfer_protocol=protocol, store_server_role=server_role
        )
        engine.get_transfer_engine.assert_called_once_with("192.0.2.1")


def test_hisparse_pd_registers_full_host_pool_once_and_preserves_indexer():
    worker = _HiSparsePDWorker.__new__(_HiSparsePDWorker)
    worker._host_pool_regions = {1000: 1000}
    with patch.object(transport, "global_memfabric_te") as engine:
        worker._register_transfer_buffers([1100, 1500, 3000], [100, 200, 400])
        engine.register_buffer.assert_called_once_with([1000, 3000], [1000, 400])


def test_hisparse_pd_rejects_registration_crossing_host_pool_boundary():
    worker = _HiSparsePDWorker.__new__(_HiSparsePDWorker)
    worker._host_pool_regions = {1000: 1000}
    with pytest.raises(ValueError, match="exceeds its Host pool"):
        worker._register_transfer_buffers([1900], [101])


def test_pull_unpacks_flat_component_major_mla_slot():
    thread, remote = pull_layout()
    thread.model_config = NS(hf_text_config=NS(kv_lora_rank=2, qk_rope_head_dim=1))
    thread.kv_cache_specs[0].dtype = torch.uint8
    remote.block_lens = [[6]]
    remote.block_strides = [[6]]
    remote.block_shapes = [[(6,)]]
    remote.metadata_by_pcp_rank[0].metadata_by_tp_rank[0].kv_caches_base_addr = [[1000]]
    local: list[npt.NDArray[np.uint64]] = []
    peer: list[npt.NDArray[np.uint64]] = []
    sizes: list[npt.NDArray[np.uint64]] = []
    thread._append_spec_transfer_addresses(0, 0, 0, 1, 2, 1, {(0, 0): [("r", [1], [1])]}, remote, local, peer, sizes)
    assert _flatten_chunks(local, peer, sizes) == ([106, 110], [1006, 1010], [4, 2])


@pytest.mark.parametrize("packed", [False, True])
def test_push_writes_only_valid_host_rows(packed):
    worker = _MemFabricPushWorker.__new__(_MemFabricPushWorker)
    width = 3
    tokens = 4
    target = ctypes.create_string_buffer(bytes([255]) * 48)
    nope = bytes(range(16))
    rope = bytes(range(80, 88))
    rows = [nope[2 * i : 2 * i + 2] + rope[i : i + 1] for i in range(8)]
    buffers = (
        [ctypes.create_string_buffer(b"".join(rows))]
        if packed
        else [ctypes.create_string_buffer(nope), ctypes.create_string_buffer(rope)]
    )
    worker._layer_indices = {"main": 0}
    worker.layer_name_to_spec_index = {"main": 0}
    worker.kv_cache_specs = [NS(block_size=tokens)]
    worker.vllm_config = NS(model_config=NS())
    worker.transfer_metadata = NS(
        kv_caches_base_addr=[[ctypes.addressof(buf) for buf in buffers]],
        block_lens=[[12] if packed else [8, 4]],
        block_strides=[[12] if packed else [8, 4]],
        block_shapes=[[(4, 3)] if packed else [(4, 2), (4, 1)]],
        layer_block_sizes=[tokens],
        block_size_scales=[[1]],
    )
    pp = NS(layer_names=["main"], hisparse_host_layers=("main",), block_lens=[[12]], block_strides=[[16]])
    dest = NS(kv_caches_base_addr=[[ctypes.addressof(target)]])
    req = NS(
        local_block_ids=np.asarray([1, 0], dtype=np.uint64),
        remote_block_ids=np.asarray([2, 1], dtype=np.uint64),
        start_token=2,
        end_token=5,
    )
    addresses = worker._build_attention_transfer_arrays(
        NS(layer_name="main", requests=[req]), 0, 0, pp, dest, worker.kv_cache_specs[0]
    )
    for src, dst, size in zip(*addresses, strict=True):
        ctypes.memmove(int(dst), int(src), int(size))
    expected = bytearray([255] * 48)
    expected[32 + 2 * width : 32 + 4 * width] = rows[6] + rows[7]
    expected[16 : 16 + width] = rows[0]
    assert target.raw[:48] == expected


def _push_addresses(layer, spec, requests, src, dst, sizes_p, sizes_d, strides_p, strides_d):
    for req in requests:
        req.local_block_ids = np.asarray(req.local_block_ids, dtype=np.uint64)
        req.remote_block_ids = np.asarray(req.remote_block_ids, dtype=np.uint64)
    worker = _MemFabricPushWorker.__new__(_MemFabricPushWorker)
    worker.tp_size = worker.pcp_size = worker.dcp_size = 1
    worker.tp_rank = worker.pcp_rank = 0
    worker.kvpp_layer_owners = {}
    worker._layer_indices = {layer: 0}
    worker.layer_name_to_spec_index = {layer: 0}
    worker.kv_cache_specs = [spec]
    worker.vllm_config = NS(model_config=NS())
    worker.transfer_metadata = NS(
        kv_caches_base_addr=[[ctypes.addressof(buf) for buf in src]],
        block_lens=[sizes_p],
        block_shapes=[[(spec.block_size, size // spec.block_size) for size in sizes_p]],
        block_strides=[strides_p],
        layer_block_sizes=[spec.block_size],
        block_size_scales=[[1]],
    )
    pp = make_pp_metadata(
        layer_names=[layer],
        block_lens=[sizes_d],
        block_strides=[strides_d],
        tp_base_addrs={0: [[ctypes.addressof(buf) for buf in dst]]},
    )
    pp = replace(pp, hisparse_host_layers=("main",))
    batch = NS(
        layer_name=layer, requests=requests, remote_rank=(0, 0, 0), remote_metadata=make_metadata_groups(pp_metadata=pp)
    )
    peer = pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[0]
    src_addrs, dst_addrs, lengths = worker._build_attention_transfer_arrays(batch, 0, 0, pp, peer, spec)
    assert all(a.dtype == np.uint64 and a.flags.c_contiguous for a in (src_addrs, dst_addrs, lengths))
    return src_addrs.tolist(), dst_addrs.tolist(), lengths.tolist()


@pytest.mark.parametrize(
    "component_sizes,host_bytes,error",
    [
        ([8, 4], 16, "total 12 bytes, but the Host Source page size is 16 bytes"),
        ([6, 2], 8, "must each be divisible by 4 tokens per page"),
    ],
)
def test_push_reports_mla_layout_mismatch(component_sizes: list[int], host_bytes: int, error: str) -> None:
    spec = MLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float16)
    src = [ctypes.create_string_buffer(size) for size in component_sizes]
    dst = [ctypes.create_string_buffer(host_bytes)]
    with pytest.raises(ValueError) as exc_info:
        _push_addresses("main", spec, [], src, dst, component_sizes, [host_bytes], component_sizes, [host_bytes])
    assert str(exc_info.value) == f"HiSparse MLA component sizes {component_sizes} {error}"


@pytest.fixture(params=["main", "indexer"])
def push_layer(request):
    if request.param == "main":
        return "main", MLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float16)
    return "indexer", replace(make_sfa_indexer_spec(4, 1), head_size=1)


@pytest.mark.parametrize(
    "p_ids,d_ids,start,end,p_stride,d_stride,expected_lengths",
    [
        ((1, 2, 3), (2, 3, 4), 0, 12, 8, 8, [24]),  # Full pages
        ((1, 2, 3), (2, 3, 4), 5, 14, 8, 8, [18]),  # Partial first and last pages, nonzero logical page
        ((1, 2, 3), (2, 4, 5), 1, 10, 8, 8, [6, 12]),  # D page ID gap
        ((1, 2, 3), (2, 3, 4), 1, 10, 8, 10, [6, 8, 4]),  # D padding
        ((1, 2, 3), (2, 3, 4), 1, 10, 10, 8, [6, 8, 4]),  # P padding
        ((3, 2, 1), (4, 3, 2), 0, 12, 8, 8, [24]),  # Both descend
        ((1, 2, 3), (4, 3, 2), 0, 12, 8, 8, [8, 8, 8]),  # Opposite directions
        ((1, 2, 4, 3), (2, 3, 5, 4), 0, 16, 8, 8, [16, 16]),  # Two runs with different directions
        ((3, 2, 1), (4, 3, 2), 1, 10, 8, 8, [6, 8, 4]),  # Descending partial edges do not touch
        ((1,), (2,), 5, 7, 8, 8, [4]),  # Both edges in one page
    ],
)
def test_push_coalesces_byte_contiguous_pages(
    push_layer, p_ids, d_ids, start, end, p_stride, d_stride, expected_lengths
):
    tokens, width = 4, 2
    src = ctypes.create_string_buffer(bytes(range(64)))
    dst = ctypes.create_string_buffer(bytes([255]) * 64)
    expected = bytearray(dst.raw)
    for token in range(start, end):
        page = token // tokens - start // tokens
        row = token % tokens
        p = p_ids[page] * p_stride + row * width
        d = d_ids[page] * d_stride + row * width
        expected[d : d + width] = src.raw[p : p + width]

    layer, spec = push_layer
    req = NS(local_block_ids=p_ids, remote_block_ids=d_ids, start_token=start, end_token=end)
    addresses = _push_addresses(layer, spec, [req], [src], [dst], [8], [8], [p_stride], [d_stride])
    assert addresses[2] == expected_lengths
    for p, d, size in zip(*addresses, strict=True):
        ctypes.memmove(d, p, size)
    assert dst.raw == expected


@pytest.mark.parametrize("p_packed,d_packed", [(False, False), (True, True), (True, False), (False, True)])
@pytest.mark.parametrize("start,end", [(0, 12), (1, 10)])
def test_push_indexer_key_and_scale(p_packed, d_packed, start, end):
    tokens = 4
    spec = replace(
        make_sfa_indexer_spec(tokens, 1),
        head_size=2,
        dtype=torch.float8_e4m3fn,
        scale_dim=1,
        scale_dtype=torch.float32,
        cache_sparse_li_c8=True,
    )
    sizes = [8, 16]
    p_sizes = [sum(sizes)] if p_packed else sizes
    d_sizes = [sum(sizes)] if d_packed else sizes
    src = [ctypes.create_string_buffer(bytes(range(80 * plane, 80 * plane + n * 4))) for plane, n in enumerate(p_sizes)]
    dst = [ctypes.create_string_buffer(bytes([255]) * (n * 4)) for n in d_sizes]
    expected = [bytearray(buf.raw) for buf in dst]
    for plane, width in enumerate((2, 4)):
        for token in range(start, end):
            page, row = divmod(token, tokens)
            p = page * sum(sizes) + sum(sizes[:plane]) + row * width if p_packed else token * width
            d = page * sum(sizes) + sum(sizes[:plane]) + row * width if d_packed else token * width
            expected[0 if d_packed else plane][d : d + width] = src[0 if p_packed else plane].raw[p : p + width]

    req = NS(local_block_ids=(0, 1, 2), remote_block_ids=(0, 1, 2), start_token=start, end_token=end)
    addresses = _push_addresses("indexer", spec, [req], src, dst, p_sizes, d_sizes, p_sizes, d_sizes)
    if p_packed and d_packed:
        assert addresses[2] == ([72] if start == 0 else [6, 40, 8])
    elif not p_packed and not d_packed:
        assert addresses[2] == [(end - start) * width for width in (2, 4)]
    else:
        assert len(addresses[2]) == 6
    for p, d, size in zip(*addresses, strict=True):
        ctypes.memmove(d, p, size)
    assert [buf.raw for buf in dst] == expected


def test_push_keeps_adjacent_requests_separate(push_layer):
    buf = ctypes.create_string_buffer(32)
    layer, spec = push_layer
    requests = [NS(local_block_ids=(i,), remote_block_ids=(i,), start_token=0, end_token=4) for i in (1, 2)]
    addresses = _push_addresses(layer, spec, requests, [buf], [buf], [8], [8], [8], [8])
    assert addresses[2] == [8, 8]
    # NumPy uint64 IDs must not promote scalar address arithmetic to float64.
    base = (1 << 53) + 1
    large_addresses = _MemFabricPushWorker._host_write_addresses(requests, 4, [(base, 8, 2, 0)], 2, base + 32, 8)
    assert all(isinstance(value, int) for values in large_addresses for value in values)
    assert large_addresses == (
        [base + 8, base + 16],
        [base + 40, base + 48],
        [8, 8],
    )


def test_memfabric_layout_validation_allows_hybrid_mamba_groups():
    mamba_spec = MambaSpec(
        shapes=((4, 2), (2, 4)),
        dtypes=(torch.float16, torch.float16),
        block_size=16,
    )
    cache = NS(
        hisparse_host_num_blocks=32,
        kv_cache_groups=[
            NS(enable_kv_transfer=True, host_resident=True, role="hisparse_source"),
            NS(enable_kv_transfer=True, host_resident=False, role="hisparse_indexer"),
            KVCacheGroupSpec(["kda.0"], mamba_spec),
        ],
    )
    validate_hisparse_pd_config(NS(is_kv_consumer=True), cache)

    cache.kv_cache_groups.append(KVCacheGroupSpec(["unexpected"], make_full_spec()))
    with pytest.raises(ValueError, match="transfer groups"):
        validate_hisparse_pd_config(NS(is_kv_consumer=True), cache)


@pytest.mark.parametrize("tp_rank,expected_groups", [(0, [0, 1, 2]), (1, [1, 2])])
def test_hisparse_pd_worker_unpacks_raw_mamba_pages_and_keeps_kda_on_all_tp_ranks(
    monkeypatch, tp_rank, expected_groups
):
    source = torch.zeros((5, 1, 16, 8), dtype=torch.float16)
    indexer = torch.zeros((2, 1, 16, 8), dtype=torch.float16)
    mamba_spec = MambaSpec(
        shapes=((2, 4), (4, 4)),
        dtypes=(torch.float16, torch.float16),
        block_size=16,
    )
    # Simulate a HiSparse strided raw device slab where stride > state bytes.
    slab = torch.zeros((2, 64), dtype=torch.uint8)
    raw_kda = slab[:, : mamba_spec.page_size_bytes].view(2, 1, 1, mamba_spec.page_size_bytes)
    spec = make_full_spec()

    worker = _HiSparsePDWorker.__new__(_HiSparsePDWorker)
    worker.kv_transfer_config = NS(is_kv_consumer=True)
    worker.tp_rank, worker.tp_size, worker.pcp_rank = tp_rank, 2, 0
    worker.dcp_size = 1
    worker.vllm_config = NS(
        parallel_config=NS(cp_kv_cache_interleave_size=16),
        compilation_config=NS(static_forward_context={"indexer": NS(), "kda.0": NS(state_alignment=1)}),
    )
    worker.ascend_config = NS(kvpp_config=NS(size=1))
    worker.engine_id, worker.te_rpc_port = "consumer", 9000
    worker.block_size, worker.side_channel_host, worker.handshake_port = 16, "127.0.0.1", 5000
    config = KVCacheConfig(
        num_blocks=2,
        hisparse_host_num_blocks=5,
        hisparse_shared_host_pool=True,
        kv_cache_tensors=[
            KVCacheTensor(source.nbytes, ["source"], source.nbytes, spec.page_size_bytes, host_resident=True),
            KVCacheTensor(indexer.nbytes, ["indexer"], indexer.nbytes, spec.page_size_bytes),
            KVCacheTensor(slab.nbytes, ["kda.0"], slab.nbytes, 64),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(["source"], spec, host_resident=True),
            KVCacheGroupSpec(["indexer"], spec, role="hisparse_indexer"),
            KVCacheGroupSpec(["kda.0"], mamba_spec),
        ],
    )
    worker.kv_cache_config = config
    engine, thread = MagicMock(), MagicMock()
    monkeypatch.setattr(transport, "global_memfabric_te", engine)

    def build_thread(thread_cls, ready_event):
        thread.start.side_effect = ready_event.set
        return thread

    monkeypatch.setattr(worker, "_build_recving_thread", build_thread)
    worker.register_kv_caches({"source": source, "indexer": indexer, "kda.0": raw_kda})
    assert worker.xfer_handshake_metadata.group_indices == expected_groups
    kda_idx = worker.xfer_handshake_metadata.layer_names.index("kda.0")
    assert len(worker.xfer_handshake_metadata.kv_caches_base_addr[kda_idx]) == 2
    assert worker.xfer_handshake_metadata.block_strides[kda_idx] == [64, 64]
    assert worker.xfer_handshake_metadata.block_lens[kda_idx] == [16, 32]


@pytest.mark.parametrize("has_layer", [True, False])
def test_kda_uses_actual_page_offset_and_aligned_states(has_layer):
    spec = NS(shapes=((3,), (2,)), dtypes=(torch.float16, torch.float32), component_alignment=8)
    slab = torch.zeros((3, 48), dtype=torch.uint8)
    other = (slab[:, :6].view(torch.float16), slab[:, 8:16].view(torch.float32))
    layer = NS(kv_cache=other, state_alignment=8) if has_layer else None
    raw = slab[:, 16:32].view(3, 1, 1, 16)
    conv, ssm = _unpack_raw_mamba_cache(raw, spec, layer)
    assert conv.data_ptr() == raw.data_ptr()
    assert ssm.data_ptr() == raw.data_ptr() + 8
    assert conv.stride(0) == 24 and ssm.stride(0) == 12
    ssm.fill_(1)
    assert torch.all(slab[:, 24:32].view(torch.float32) == 1)
    assert not slab[:, :24].any() and not slab[:, 32:].any()
    with pytest.raises(ValueError, match="exceeds"):
        _unpack_raw_mamba_cache(raw[..., :12], spec, layer)


def test_layerwise_push_allows_prefill_dcp_to_hisparse_decode(monkeypatch):
    worker = _MemFabricPushWorker.__new__(_MemFabricPushWorker)
    worker.tp_size, worker.pcp_size, worker.pp_size, worker.dcp_size = 2, 1, 2, 2
    worker._layer_indices = {"layer0": 0}
    worker.transfer_metadata = NS(layer_block_sizes=[128], block_size_scales=[[1]])
    pp = NS(
        hisparse_host_layers=("layer0", "layer1"),
        layer_names=("layer0", "layer1"),
        layer_name_to_index={"layer0": 0, "layer1": 1},
        layer_block_sizes=[128, 128],
        block_size_scales=[[1], [1]],
    )
    remote = NS(tp_size=2, pcp_size=1, pp_size=1, dcp_size=1, metadata_by_pp_rank={0: pp})
    monkeypatch.setattr(MooncakePushConnectorWorker, "_get_remote_metadata", lambda self, params: remote)
    assert worker._get_remote_metadata({}) is remote

    pp.block_size_scales[0] = [2]
    with pytest.raises(ValueError, match="Host Source scale == 1"):
        worker._get_remote_metadata({})

    pp.block_size_scales[0] = [1]
    worker.transfer_metadata.layer_block_sizes = [64]
    with pytest.raises(ValueError, match="local kernel block size"):
        worker._get_remote_metadata({})


@pytest.mark.parametrize("packed", [False, True])
def test_push_dcp_interleaved_partial_pages(packed):
    """P(DCP=2) ranks own alternating kernel blocks and must clip only true head/tail pages."""
    tokens, width = 4, 3
    # 3 global blocks (12 token slots), valid prompt range is tokens [2, 10).
    # Global block 0 -> tokens [0..3], valid [2..3] (owned by DCP rank 0)
    # Global block 1 -> tokens [4..7], valid [0..3] (owned by DCP rank 1)
    # Global block 2 -> tokens [8..11], valid [0..1] (owned by DCP rank 0)
    nope = bytes(range(1, 25))
    rope = bytes(range(101, 113))
    rows = [nope[2 * i : 2 * i + 2] + rope[i : i + 1] for i in range(12)]
    target = ctypes.create_string_buffer(bytes([255]) * 48)
    dest = NS(kv_caches_base_addr=[[ctypes.addressof(target)]])
    pp = NS(layer_names=["main"], hisparse_host_layers=("main",), block_lens=[[12]], block_strides=[[16]])

    def make_worker(block_rows):
        w = _MemFabricPushWorker.__new__(_MemFabricPushWorker)
        if packed:
            bufs = [ctypes.create_string_buffer(b"".join(block_rows))]
        else:
            p_nope = b"".join(r[:2] for r in block_rows)
            p_rope = b"".join(r[2:] for r in block_rows)
            bufs = [ctypes.create_string_buffer(p_nope), ctypes.create_string_buffer(p_rope)]
        w._layer_indices = {"main": 0}
        w.layer_name_to_spec_index = {"main": 0}
        w.kv_cache_specs = [NS(block_size=tokens)]
        w.vllm_config = NS(model_config=NS())
        w.transfer_metadata = NS(
            kv_caches_base_addr=[[ctypes.addressof(buf) for buf in bufs]],
            block_lens=[[12] if packed else [8, 4]],
            block_strides=[[12] if packed else [8, 4]],
            block_shapes=[[(4, 3)] if packed else [(4, 2), (4, 1)]],
            layer_block_sizes=[tokens],
            block_size_scales=[[1]],
        )
        return w, bufs

    # Rank 0 owns global blocks 0 and 2 stored in local blocks [0, 1] -> D blocks [2, 0].
    w0, _bufs0 = make_worker(rows[0:4] + rows[8:12])
    req0 = NS(
        local_block_ids=np.asarray([0, 1], dtype=np.uint64),
        remote_block_ids=np.asarray([2, 0], dtype=np.uint64),
        start_token=2,
        end_token=10,
        owned_block_indices=np.asarray([0, 2], dtype=np.int64),
    )
    # Rank 1 owns global block 1 stored in local block [0] -> D block [1].
    w1, _bufs1 = make_worker(rows[4:8])
    req1 = NS(
        local_block_ids=np.asarray([0], dtype=np.uint64),
        remote_block_ids=np.asarray([1], dtype=np.uint64),
        start_token=2,
        end_token=10,
        owned_block_indices=np.asarray([1], dtype=np.int64),
    )

    for worker, req in ((w0, req0), (w1, req1)):
        addresses = worker._build_attention_transfer_arrays(
            NS(layer_name="main", requests=[req]), 0, 0, pp, dest, worker.kv_cache_specs[0]
        )
        for src, dst, size in zip(*addresses, strict=True):
            ctypes.memmove(int(dst), int(src), int(size))

    expected = bytearray([255] * 48)
    # Global block 0 -> D block 2 (offset 32), rows 2..3
    expected[32 + 2 * width : 32 + 4 * width] = rows[2] + rows[3]
    # Global block 1 -> D block 1 (offset 16), rows 0..3 (full page!)
    expected[16 : 16 + 4 * width] = b"".join(rows[4:8])
    # Global block 2 -> D block 0 (offset 0), rows 0..1
    expected[0 : 2 * width] = rows[8] + rows[9]
    assert target.raw[:48] == expected
