# SPDX-License-Identifier: Apache-2.0
import ctypes
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import numpy as np
import numpy.typing as npt
import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor, MLAAttentionSpec

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import (
    _HiSparseMooncakePullConnector,
    _HiSparsePDWorker,
    _HiSparsePullThread,
    _MemFabricPushWorker,
    _QSAC8Layer,
    validate_hisparse_pd_config,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import transport
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullConnectorWorker
from vllm_ascend.distributed.kv_transfer.utils.utils import concat_uint64_chunks
from vllm_ascend.models.qwen4_exp.c8_formats import (
    QSAKVCacheFormat,
    qsa_c8_key_scale_bytes,
    qsa_c8_row_width,
)

from .helpers import (
    make_circular_spec,
    make_full_spec,
    make_mamba_spec,
    make_metadata_groups,
    make_pp_metadata,
    make_sfa_indexer_spec,
)

QSA_MODEL = NS(hf_config=NS(model_type="qwen4_exp"), use_mla=False)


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

    def build_thread(thread_cls, ready_event, *, qsa):
        assert thread_cls is _HiSparsePullThread
        assert not qsa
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
    thread._qsa = False
    thread._qsa_c8_layers = {}
    thread.tp_rank, thread.tp_size = 0, 2
    thread.dcp_size = 1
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
@pytest.mark.parametrize(
    "tokens,first_head_bytes,second_head_bytes,qsa_heads",
    [(2, 2, 1, None), (128, 512, 144, None), (128, 512, 512, 2)],
)
@pytest.mark.parametrize("duplicate_page", [False, True])
def test_pull_reorders_split_page_before_bucket_completes(
    api_mode, tokens, first_head_bytes, second_head_bytes, qsa_heads, duplicate_page
):
    thread, remote = pull_layout()
    heads = qsa_heads or 1
    first_page_bytes = heads * tokens * first_head_bytes
    second_page_bytes = heads * tokens * second_head_bytes
    page_bytes = first_page_bytes + second_page_bytes
    local_pages = ctypes.create_string_buffer(2 * page_bytes)
    first_data = bytes(i % 251 for i in range(2 * first_page_bytes))
    second_data = bytes((i + 17) % 251 for i in range(2 * second_page_bytes))
    remote_first = ctypes.create_string_buffer(first_data)
    remote_second = ctypes.create_string_buffer(second_data)
    thread.kv_cache_specs[0].block_size = tokens
    thread.kv_caches_base_addr = [[ctypes.addressof(local_pages)]]
    thread.block_lens = [[page_bytes]]
    thread.block_strides = [[page_bytes]]
    remote.block_lens = [[first_page_bytes, second_page_bytes]]
    remote.block_strides = [[first_page_bytes, second_page_bytes]]
    if qsa_heads:
        thread._qsa = True
        spec = thread.kv_cache_specs[0]
        spec.num_kv_heads, spec.head_size, spec.dtype = qsa_heads, first_head_bytes // 2, torch.bfloat16
        remote.block_shapes = [[(qsa_heads, tokens, spec.head_size)] * 2]
        thread.tp_size = 2 // qsa_heads
    peer = remote.metadata_by_pcp_rank[0].metadata_by_tp_rank[0]
    peer.kv_caches_base_addr = [[ctypes.addressof(remote_first), ctypes.addressof(remote_second)]]
    peer.local_ip, peer.te_rpc_port = "127.0.0.1", 9000
    thread.local_metadata = NS(local_ip="127.0.0.1")
    thread.tp_rank = 0

    def read(_session, local, remote_addrs, sizes):
        expected_sizes = [first_page_bytes, second_page_bytes] * (3 if duplicate_page else 2)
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
    thread._execute_tp_transfer_bucket(0, 0, 0, 1, thread.tp_size, 1, remote, {0: {(0, 0): [("req", blocks, blocks)]}})
    expected = bytearray()
    for page in range(2):
        for token in range(tokens):
            for head in range(heads):
                source_row = (page * heads + head) * tokens + token
                expected.extend(first_data[source_row * first_head_bytes : (source_row + 1) * first_head_bytes])
                expected.extend(second_data[source_row * second_head_bytes : (source_row + 1) * second_head_bytes])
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


def test_pull_rejects_decode_pcp():
    thread, remote = pull_layout()
    thread.pcp_size = 2
    with pytest.raises(ValueError, match="D PCP=1"):
        thread._append_spec_transfer_addresses(0, 0, 0, 1, 2, 1, {}, remote, [], [], [])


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


@pytest.fixture
def qsa_pd_groups():
    return [
        KVCacheGroupSpec(["source"], make_full_spec(), host_resident=True, role="hisparse_source"),
        KVCacheGroupSpec(["indexer"], make_sfa_indexer_spec(), role="hisparse_indexer"),
        KVCacheGroupSpec(["ring"], make_circular_spec()),
        KVCacheGroupSpec(["gdn"], make_mamba_spec()),
    ]


@pytest.mark.parametrize("missing_state", ["ring", "gdn"])
def test_qsa_pd_requires_transferable_ring_and_gdn(qsa_pd_groups, missing_state):
    groups = [group for group in qsa_pd_groups if missing_state not in group.layer_names]
    groups.append(KVCacheGroupSpec(["unrelated"], make_full_spec()))
    config = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        hisparse_host_num_blocks=4,
        hisparse_shared_host_pool=False,
    )
    with pytest.raises(ValueError, match="raw-key ring and GDN state"):
        validate_hisparse_pd_config(NS(is_kv_consumer=True), config, qsa=True)


@pytest.mark.parametrize("has_indexer_layer", [True, False])
def test_qsa_pd_registers_rank_local_side_cache_views(qsa_pd_groups, has_indexer_layer):
    worker = _HiSparsePDWorker.__new__(_HiSparsePDWorker)
    worker._qsa = True
    source, ring = torch.empty(4, 1, 128, 16), torch.empty(2, 4, 1, 8)
    recurrent = (torch.empty(2, 8), torch.empty(2, 4))
    indexer = torch.empty(8, 32, 1, 8)
    worker.kv_cache_config = NS(
        host_group_ids=(0,),
        kv_cache_groups=qsa_pd_groups,
        hisparse_host_num_blocks=4,
        hisparse_shared_host_pool=False,
    )
    worker.vllm_config = NS(
        compilation_config=NS(
            static_forward_context={
                "indexer": NS(kv_cache=indexer),
                "ring": NS(kv_cache=ring),
                "gdn": NS(kv_cache=recurrent),
            }
        ),
    )
    # The connector receives manager allocation views by default.
    caches = {
        "source": source,
        "indexer": indexer.reshape(2, 128, 1, 8),
        "ring": ring.transpose(1, 2),
        "gdn": torch.empty(2, 8),
    }
    if not has_indexer_layer:
        del worker.vllm_config.compilation_config.static_forward_context["indexer"]
        with pytest.raises(RuntimeError, match="requires bound KV views for layer 'indexer'"):
            worker._prepare_destination_caches(caches, {0, 1, 2, 3})
        return
    worker._prepare_destination_caches(caches, {0, 1, 2, 3})

    assert caches["source"] is source
    assert caches["indexer"][0] is indexer
    assert caches["ring"][0] is ring
    assert caches["gdn"] is recurrent


def test_qsa_hisparse_pull_leaves_decode_layout_to_attention_backend():
    config = NS(model_config=QSA_MODEL, attention_config=NS(hisparse_config=object()))

    assert _HiSparseMooncakePullConnector.get_required_kvcache_layout(config) is None
    config.attention_config.hisparse_config = None
    assert _HiSparseMooncakePullConnector.get_required_kvcache_layout(config) == "HND"


def test_qsa_hisparse_pull_accepts_tp1_with_dp4(qsa_pd_groups):
    connector = _HiSparseMooncakePullConnector.__new__(_HiSparseMooncakePullConnector)
    connector.engine_id = "consumer"
    connector.kv_transfer_config = NS(is_kv_consumer=True)
    config = NS(
        model_config=QSA_MODEL,
        attention_config=NS(hisparse_config=object()),
        parallel_config=NS(tensor_parallel_size=1, data_parallel_size=4),
    )
    cache = NS(kv_cache_groups=qsa_pd_groups, hisparse_host_num_blocks=4, hisparse_shared_host_pool=False)
    with patch.object(_HiSparsePDWorker, "__init__", return_value=None):
        assert isinstance(connector._create_worker(config, cache), _HiSparsePDWorker)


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


@pytest.mark.parametrize(
    "kv_format,head_dim",
    [(QSAKVCacheFormat.INT8_C8, 256), (QSAKVCacheFormat.MXFP8_C8, 192), (QSAKVCacheFormat.MXFP8_C8, 256)],
)
def test_qsa_c8_pull_interleaves_native_pages_from_matching_tp_and_pp(kv_format, head_dim):
    thread, _ = pull_layout()
    thread._qsa = True
    thread.tp_rank = 1
    thread.layer_names = [f"layer{4 * pp_rank}" for pp_rank in range(4)]
    thread.group_indices = [0] * 4
    thread.spec_indices = [0] * 4
    thread.kv_cache_specs = [make_full_spec(block_size=256)]
    thread._qsa_c8_layers = dict.fromkeys(range(4), _QSAC8Layer(kv_format, head_dim, 1))
    thread.kv_cache_config.hisparse_host_num_blocks = 2

    tokens = 128
    k_scale_bytes = qsa_c8_key_scale_bytes(kv_format, head_dim)
    row_bytes = qsa_c8_row_width(kv_format, 1, head_dim)
    page_bytes = tokens * row_bytes
    dest_stride = page_bytes + 23
    sentinel = bytes([255])
    destinations = [ctypes.create_string_buffer(sentinel * (4 * dest_stride)) for _ in range(4)]
    thread.kv_caches_base_addr = [[ctypes.addressof(dest)] for dest in destinations]
    thread.block_lens = [[page_bytes]] * 4
    thread.block_strides = [[dest_stride]] * 4
    thread.layer_block_sizes = [256] * 4
    thread.block_size_scales = [[2]] * 4

    component_widths = (head_dim, head_dim, k_scale_bytes)
    kv_shape = (1, tokens, head_dim)
    shapes = [kv_shape, kv_shape]
    sizes = [tokens * width for width in component_widths]
    if kv_format is QSAKVCacheFormat.INT8_C8:
        shapes.append((1, tokens))
    else:
        shapes.extend(((1, tokens, k_scale_bytes), (1, 2, head_dim * 2)))
        sizes.append(head_dim * 4)
    strides = [size + 19 * (index + 1) for index, size in enumerate(sizes)]
    buffers = {}
    producer_stages = {}
    for pp_rank, name in enumerate(thread.layer_names):
        # P has four physical pages per scheduler page, while D has two.
        # Both ranks own one local KV head with distinct bytes to expose wrong routing.
        for tp_rank in (0, 1):
            buffers[pp_rank, tp_rank] = [
                ctypes.create_string_buffer(
                    bytes((i + pp_rank * 9 + tp_rank * 37 + component * 13) % 251 for i in range(4 * stride))
                )
                for component, stride in enumerate(strides)
            ]
        producer_stages[pp_rank] = replace(
            make_pp_metadata(
                layer_names=[name],
                layer_block_sizes=[512],
                block_shapes=[shapes],
                block_lens=[sizes],
                block_strides=[strides],
                block_size_scales=[[4] * len(shapes)],
                tp_base_addrs={
                    tp_rank: [[ctypes.addressof(buf) for buf in buffers[pp_rank, tp_rank]]] for tp_rank in (0, 1)
                },
            ),
            num_blocks=1,
        )
    remote = replace(make_metadata_groups(tp_size=2), pp_size=4, metadata_by_pp_rank=producer_stages)
    groups, pairs = thread._build_remote_transfer_layout(remote)
    assert pairs == {rank: [(rank, 0)] for rank in range(4)}
    assert groups == {rank: {(rank, 0): [[1]]} for rank in range(4)}
    for pp_rank in range(4):
        local, peer, lens = [], [], []
        entries = {(pp_rank, 0): [("request", [1, 2], [2, 3])]}
        reorder = thread._append_spec_transfer_addresses(
            0, 0, 1, 1, 2, 1, entries, producer_stages[pp_rank], local, peer, lens
        )
        assert reorder is not None
        local_addrs, remote_addrs, byte_counts = _flatten_chunks(local, peer, lens)
        assert byte_counts == sizes[:3] * 2
        for local_addr, peer_addr, size in zip(local_addrs, remote_addrs, byte_counts, strict=True):
            ctypes.memmove(local_addr, peer_addr, size)
        reorder()

        expected = bytearray(sentinel * (4 * dest_stride))
        peer_planes = [buf.raw for buf in buffers[pp_rank, 1]]
        for dest_block, source_block in ((1, 2), (2, 3)):
            for token in range(tokens):
                row_start = dest_block * dest_stride + token * row_bytes
                row_parts = []
                for i, width in enumerate(component_widths):
                    byte_start = source_block * strides[i] + token * width
                    row_parts.append(peer_planes[i][byte_start : byte_start + width])
                expected[row_start : row_start + row_bytes] = b"".join(row_parts).ljust(row_bytes, bytes(1))
        assert destinations[pp_rank].raw[: len(expected)] == expected

    with pytest.raises(ValueError, match="outside the advertised page pool"):
        thread._append_spec_transfer_addresses(
            0, 0, 1, 1, 2, 1, {(0, 0): [("request", [4], [0])]}, producer_stages[0], [], [], []
        )
    with pytest.raises(ValueError, match="matching P/D TP"):
        thread._build_remote_transfer_layout(replace(remote, tp_size=4))
    with pytest.raises(ValueError, match="producer components"):
        bad_remote = replace(producer_stages[0], block_strides=[[1, *strides[1:]]])
        thread._append_spec_transfer_addresses(
            0, 0, 1, 1, 2, 1, {(0, 0): [("request", [1], [2])]}, bad_remote, [], [], []
        )


@pytest.mark.parametrize("kv_format", [QSAKVCacheFormat.INT8_C8, QSAKVCacheFormat.MXFP8_C8])
def test_qsa_c8_pd_registers_indexer_components_without_rebinding(kv_format):
    worker = _HiSparsePDWorker.__new__(_HiSparsePDWorker)
    worker._qsa = True
    name = "model.layers.3.self_attn.indexer.compressed_key_cache"
    dtype = torch.int8 if kv_format is QSAKVCacheFormat.INT8_C8 else torch.uint8
    packet = torch.arange(2 * 32 * 132).to(dtype).view(2, 32, 1, 132)
    spec = MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=132, dtype=dtype, tokens_per_state=4)
    worker.kv_cache_config = KVCacheConfig(
        num_blocks=2,
        kv_cache_groups=[KVCacheGroupSpec([name], spec, role="hisparse_indexer")],
        kv_cache_tensors=[KVCacheTensor(packet.nbytes, [name], packet.nbytes, packet[0].nbytes)],
    )
    layer = NS(kv_cache=packet)
    worker.vllm_config = NS(
        compilation_config=NS(static_forward_context={name: layer}),
        parallel_config=NS(cp_kv_cache_interleave_size=128),
    )
    worker.ascend_config = NS(kvpp_config=NS(size=1))
    worker.pcp_rank, worker.tp_rank, worker.tp_size = 0, 0, 2
    worker.engine_id, worker.te_rpc_port = "consumer", 9000
    worker.block_size, worker.side_channel_host, worker.handshake_port = 128, "127.0.0.1", 5000
    worker._register_transfer_buffers = MagicMock()
    caches = {name: packet}

    worker._prepare_destination_caches(caches, {0})
    MooncakeBaseConnectorWorker.register_kv_caches(worker, caches)
    metadata = worker.xfer_handshake_metadata
    assert layer.kv_cache is packet
    assert metadata.layer_block_sizes == [128]
    worker._register_transfer_buffers.assert_called_once_with([packet.data_ptr()], [packet.nbytes])
    if kv_format is QSAKVCacheFormat.INT8_C8:
        assert caches[name] == (packet,)
        assert metadata.block_lens == [[32 * 132]]
        return
    keys, scales = caches[name]
    assert keys.shape == (2, 32, 1, 128) and keys.dtype == torch.float8_e4m3fn
    assert scales.shape == (2, 32, 1, 1) and scales.dtype == torch.float32
    assert keys.data_ptr() == packet.data_ptr()
    assert scales.data_ptr() == packet.data_ptr() + 32 * 128
    assert metadata.kv_caches_base_addr == [[keys.data_ptr(), scales.data_ptr()]]
    assert metadata.block_lens == [[32 * 128, 32 * 4]]
    assert metadata.block_strides == [[32 * 132, 32 * 132]]
    assert metadata.block_size_scales == [[1, 1]]
