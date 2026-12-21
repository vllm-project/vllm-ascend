# SPDX-License-Identifier: Apache-2.0
import ctypes
from collections.abc import Sequence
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
    _BlockRegion,
    _contiguous_page_ranges,
    _HiSparseMooncakePullConnector,
    _HiSparseMooncakePushConnector,
    _HiSparsePDWorker,
    _HiSparsePullThread,
    _HiSparsePushWorker,
    _MemFabricPushWorker,
    _MLAComponent,
    _QSAHiSparsePullThread,
    validate_hisparse_pd_config,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import transport
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakeConnectorV2
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import (
    LayerTransferBatch,
    LayerTransferRequest,
    MooncakePushConnectorWorker,
)

from .mooncake.helpers import (
    make_circular_spec,
    make_full_spec,
    make_mamba_spec,
    make_metadata_groups,
    make_pp_metadata,
    make_sfa_indexer_spec,
    make_transfer_metadata,
)
from .mooncake.test_pull_worker import _flatten_chunks, make_req_meta, make_thread

QSA_CONFIG = NS(
    model_config=NS(hf_config=NS(model_type="qwen4_exp"), use_mla=False),
    attention_config=NS(hisparse_config=object()),
    kv_transfer_config=NS(is_kv_consumer=True),
)


@pytest.mark.parametrize("stage_layers", [("layer0",), ("layer1",)])
def test_layerwise_push_prefill_pipeline_to_tp8(monkeypatch, stage_layers):
    worker = _MemFabricPushWorker.__new__(_MemFabricPushWorker)
    worker.tp_size, worker.pcp_size, worker.pp_size, worker.dcp_size = 1, 8, 2, 1
    worker._layer_indices = worker.layer_name_to_spec_index = dict.fromkeys(stage_layers, 0)
    worker.kv_cache_specs = [MLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.float16)]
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


def make_consumer_worker(config, context, *, qsa=False, rank=0, tp_size=1, push=False):
    vllm_config = NS(
        parallel_config=NS(cp_kv_cache_interleave_size=16),
        compilation_config=NS(static_forward_context=context),
    )
    if qsa:
        vllm_config.model_config = QSA_CONFIG.model_config
        vllm_config.attention_config = QSA_CONFIG.attention_config
    if push:
        worker = _HiSparsePushWorker.__new__(_HiSparsePushWorker)
        worker._transfer_partition_cache = {}
    else:
        with patch.object(MooncakePullConnectorWorker, "__init__", return_value=None):
            worker = _HiSparsePDWorker(vllm_config, "consumer", config, is_qsa=qsa)
    worker.vllm_config = vllm_config
    worker.kv_transfer_config = NS(is_kv_consumer=True, is_kv_producer=False)
    worker.tp_rank, worker.tp_size, worker.pcp_rank = rank, tp_size, 0
    worker.dcp_size = 1
    worker.ascend_config = NS(kvpp_config=NS(size=1))
    worker.engine_id, worker.te_rpc_port = "consumer", 9000
    worker.block_size, worker.side_channel_host, worker.handshake_port = 16, "127.0.0.1", 5000
    worker.kv_cache_config = config
    return worker


@pytest.mark.parametrize("shared,rank,expected", [(True, 0, [0, 1]), (True, 1, [1]), (False, 1, [0, 1])])
def test_shared_host_is_imported_once_while_each_rank_keeps_indexer(monkeypatch, shared, rank, expected):
    source = torch.zeros((5, 1, 16, 8), dtype=torch.float16)
    indexer = torch.zeros((2, 1, 16, 8), dtype=torch.float16)
    spec = make_full_spec()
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
    worker = make_consumer_worker(config, {"indexer": NS()}, rank=rank, tp_size=2)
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
    spec = make_full_spec()
    config = KVCacheConfig(
        num_blocks=2,
        hisparse_host_num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["source"], spec, host_resident=True, role="hisparse_source"),
            KVCacheGroupSpec(["indexer"], spec, role="hisparse_indexer"),
        ],
    )
    worker = make_consumer_worker(config, {"indexer": NS(hisparse_block_stride=2)})
    indexer = torch.arange(16).reshape(4, 4)
    source_backing = torch.zeros(128, dtype=torch.uint8)
    source = source_backing[32:48].view(4, 4)
    with patch.object(MooncakePullConnectorWorker, "register_kv_caches") as register:
        worker.register_kv_caches({"source": source, "indexer": indexer})
    assert torch.equal(register.call_args.args[0]["indexer"][0], indexer[::2])
    assert register.call_args.args[0]["source"].data_ptr() == source.data_ptr()
    assert worker._host_pool_regions == {source_backing.data_ptr(): source_backing.nbytes}


def pull_layout(cls=_HiSparsePullThread):
    thread = cls.__new__(cls)
    thread.layer_names = ["attention"]
    thread.tp_size = 2
    thread.pcp_size = 1
    thread.group_indices = [0]
    thread.kv_cache_config = NS(kv_cache_groups=[NS(host_resident=True)])
    thread.kv_cache_specs = [NS(block_size=2, num_kv_heads=1)]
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


def _qsa_indexer_spec(block_size):
    return MLAAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16, tokens_per_state=4
    )


@pytest.fixture
def indexer_layout(qsa_pd_cache):
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSACompressedKeyBackend

    groups = qsa_pd_cache.kv_cache_groups
    groups[0] = KVCacheGroupSpec(["source"], make_full_spec(128), host_resident=True, role="hisparse_source")
    groups[1] = KVCacheGroupSpec(["indexer"], _qsa_indexer_spec(1024), role="hisparse_indexer")
    context = {"indexer": NS(get_attn_backend=lambda: AscendQSACompressedKeyBackend)}
    worker = make_consumer_worker(qsa_pd_cache, context, qsa=True)
    worker.xfer_handshake_metadata = make_transfer_metadata(
        layer_names=["indexer"], group_indices=[1], layer_block_sizes=[1024]
    )
    worker._set_host_handshake_layout()
    return worker.xfer_handshake_metadata


def test_qsa_push_maps_two_indexer_pages(indexer_layout):
    worker = _MemFabricPushWorker.__new__(_MemFabricPushWorker)
    worker._layer_indices = worker.layer_name_to_spec_index = {"indexer": 0}
    worker.dcp_size = 1
    worker.kv_cache_specs = [_qsa_indexer_spec(512)]
    worker.transfer_metadata = make_transfer_metadata(layer_block_sizes=[512])
    pp = make_pp_metadata(
        layer_names=["indexer"],
        layer_block_sizes=indexer_layout.layer_block_sizes,
        block_size_scales=indexer_layout.block_size_scales,
    )
    state = NS(
        metadata=NS(local_block_ids=([20, 21],), num_prompt_tokens=1024), available_layers={"indexer": (1024, None)}
    )
    params = dict(consumer_rank=(0, 0, 0), block_ids=([5],), num_computed_tokens=0, num_external_tokens=1024)
    dest = NS(transfer_params=params, sent_tokens={}, block_mapping_cache={})
    req, _ = worker._build_layer_transfer_request("req", state, dest, "indexer", make_metadata_groups(pp_metadata=pp))
    assert req.local_block_ids.tolist() == [20, 21]
    assert req.remote_block_ids.tolist() == [10, 11]


@pytest.mark.parametrize(
    "host, cached, local, expected",
    [(True, 16, [5, 6], ([5], [21])), (False, 0, [5], ([10, 11], [20, 21]))],
    ids=["host-prefix-hit", "packed-indexer"],
)
def test_qsa_pull_requires_all_uncached_pages(host, cached, local, expected, indexer_layout):
    thread = make_thread(thread_cls=_QSAHiSparsePullThread)
    group = thread.kv_cache_config.kv_cache_groups[0]
    group.host_resident = host
    group.role = "hisparse_source" if host else "hisparse_indexer"
    if not host:
        thread.layer_block_sizes = indexer_layout.layer_block_sizes
        thread.block_size_scales = indexer_layout.block_size_scales
        thread.kv_cache_specs = [_qsa_indexer_spec(1024)]
    # Both cases transfer two P pages, except for the Host prefix hit.
    page_size = 16 if host else 512
    req = replace(
        make_req_meta(local=(local,)),
        local_num_prompt_tokens=2 * page_size,
        remote_num_prompt_tokens=2 * page_size,
        num_computed_tokens=cached,
        num_external_tokens=2 * page_size - cached,
    )
    meta = make_metadata_groups(pp_metadata=make_pp_metadata(layer_block_sizes=[page_size]))
    thread.remote_layer_index_pairs = {meta.engine_id: {0: [(0, 0)]}}
    thread.remote_tp_rank_groups = {meta.engine_id: {0: {(0, 0): [[0]]}}}
    thread.executor = MagicMock()
    _, error = thread._submit_transfer_group(meta.engine_id, meta, {"req": req})
    assert error is None
    buckets = thread.executor.submit.call_args.args[-1]
    assert buckets[0][(0, 0)] == [("req", *expected)]

    for truncated in (replace(req, remote_block_ids=([20],)), replace(req, local_block_ids=([],))):
        futures, error = thread._submit_transfer_group(meta.engine_id, meta, {"req": truncated})
        assert not futures and isinstance(error, ValueError) and "do not cover" in str(error)
    thread.executor.submit.assert_called_once()


def test_pull_rejects_block_count_mismatch_before_split_reads():
    thread, remote = pull_layout()
    entries = {(0, 0): [("req", [1], [2, 3])]}
    with pytest.raises(ValueError, match="block count mismatch.*req.*attention.*local=1, remote=2"):
        thread._append_spec_transfer_addresses(0, 0, 0, 1, 2, 1, entries, remote, [], [], [])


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
    [(2, 2, 1, None), (128, 512, 144, None), (128, 512, 512, 2), (3, 4, 2, 2)],
)
@pytest.mark.parametrize("duplicate_page", [False, True])
def test_pull_reorders_split_page_before_bucket_completes(
    api_mode, tokens, first_head_bytes, second_head_bytes, qsa_heads, duplicate_page
):
    thread, remote = pull_layout(_QSAHiSparsePullThread if qsa_heads else _HiSparsePullThread)
    heads = qsa_heads or 1
    # Start with the expected token-major Host layout, then split it into P's head-major buffers.
    shape = (2, tokens, heads, first_head_bytes + second_head_bytes)
    pages = np.random.default_rng(0).integers(256, size=shape, dtype=np.uint8)
    first, second = np.split(pages, [first_head_bytes], axis=-1)
    first = first.swapaxes(1, 2).copy()
    second = second.swapaxes(1, 2).copy()
    page_bytes = pages[0].nbytes
    # Leave a guard after each Host page to detect writes into inter-page padding.
    padding = b"\xa5" * 32
    local_stride = page_bytes + len(padding)
    local_pages = ctypes.create_string_buffer((bytes(page_bytes) + padding) * 2)
    thread.kv_cache_specs[0].block_size = tokens
    thread.kv_caches_base_addr = [[ctypes.addressof(local_pages)]]
    thread.block_lens = [[page_bytes]]
    thread.block_strides = [[local_stride]]
    component_bytes = [first[0].nbytes, second[0].nbytes]
    remote.block_lens = remote.block_strides = [component_bytes]
    if qsa_heads:
        spec = thread.kv_cache_specs[0]
        spec.num_kv_heads, spec.head_size, spec.dtype = qsa_heads, first_head_bytes // 2, torch.bfloat16
        spec.head_size_v = second_head_bytes // 2
        remote.block_shapes = [[(qsa_heads, tokens, n) for n in (spec.head_size, spec.head_size_v)]]
        thread.tp_size = 2 // qsa_heads
    remote.layer_dcp_sizes = [1]
    thread.block_size_scales = remote.block_size_scales = [[1]]
    peer = remote.metadata_by_pcp_rank[0].metadata_by_tp_rank[0]
    peer.kv_caches_base_addr = [[first.ctypes.data, second.ctypes.data]]
    peer.local_ip, peer.te_rpc_port = "127.0.0.1", 9000
    thread.local_metadata = NS(local_ip="127.0.0.1")
    thread.tp_rank = 0
    blocks = [0, 1, 0] if duplicate_page else [0, 1]
    fail_read = bool(qsa_heads and duplicate_page)

    def read(_session, local, remote_addrs, sizes):
        expected_sizes = component_bytes * len(pages)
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
            if fail_read:
                return -1  # Only K reached the first Host page.
        return 0

    thread.engine = (
        NS(batch_transfer_sync_read_arrays=read) if api_mode == "arrays" else NS(batch_transfer_sync_read=read)
    )
    remote_blocks = [1 - block for block in blocks]
    bucket = (0, 0, 0, 1, thread.tp_size, 1, remote, {0: {(0, 0): [("req", blocks, remote_blocks)]}})
    with patch.object(thread, "_reorder_host_pages", wraps=thread._reorder_host_pages) as reorder:
        if fail_read:
            thread.vllm_config = NS(parallel_config=NS(enable_fault_tolerance=False))
            with pytest.raises(RuntimeError, match="Mooncake KV transfer failed"):
                thread._execute_tp_transfer_bucket(*bucket)
            reorder.assert_not_called()
            fail_read = False
        thread._execute_tp_transfer_bucket(*bucket)
        reorder.assert_called_once()
    expected = b"".join(page.tobytes() + padding for page in pages[::-1])
    assert local_pages.raw[: 2 * local_stride] == expected


def test_pull_rejects_conflicting_host_page_sources():
    thread, remote = pull_layout()
    entries = {(0, 0): [("a", [1], [2]), ("b", [1], [3])]}
    with pytest.raises(ValueError, match="conflicting"):
        thread._append_spec_transfer_addresses(0, 0, 0, 1, 2, 1, entries, remote, [], [], [])


@pytest.mark.parametrize(
    "host_bytes,host_stride,peer_strides,error",
    [
        (16, 15, [8, 8], "stride"),
        (16, 16, [7, 8], "stride"),
        (16, 16, [8, 7], "stride"),
        (6, 16, [8, 8], "Host page size"),
    ],
)
def test_qsa_pull_rejects_invalid_page_layout(host_bytes, host_stride, peer_strides, error):
    thread = make_thread(
        thread_cls=_QSAHiSparsePullThread,
        tp_size=2,
        num_key_value_heads=2,
        kv_cache_specs=[replace(make_full_spec(2), head_size=2, head_size_v=2)],
        block_shapes=[[(1, 2, 4)]],
        block_lens=[[host_bytes]],
        block_strides=[[host_stride]],
    )
    thread.kv_cache_config.kv_cache_groups[0].host_resident = True
    pp = make_pp_metadata(
        layer_block_sizes=[2],
        block_shapes=[[(1, 2, 2)] * 2],
        block_lens=[[8, 8]],
        block_strides=[peer_strides],
        block_size_scales=[[1, 1]],
        tp_base_addrs={r: [[1000, 2000]] for r in range(2)},
    )
    with pytest.raises(ValueError, match=error):
        thread._build_remote_transfer_layout(make_metadata_groups(tp_size=2, pp_metadata=pp))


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


@pytest.mark.parametrize("block_size, scales", [(16, [1, 2]), (16, [0, 0]), (49, [3, 3])])
def test_qsa_pull_rejects_incompatible_kv_scales(block_size, scales):
    thread = make_thread(thread_cls=_QSAHiSparsePullThread)
    thread.kv_cache_config.kv_cache_groups[0].host_resident = True
    pp = make_pp_metadata(layer_block_sizes=[block_size], block_size_scales=[scales], tp_base_addrs={0: [[5000, 6000]]})
    with pytest.raises(ValueError, match="remote kernel block size"):
        thread._build_remote_transfer_layout(make_metadata_groups(tp_size=1, pp_metadata=pp))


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


QSA_TP_CASES = [
    (4, 2, 2),
    (2, 4, 2),
    (1, 2, 2),
    (1, 4, 2),
    (2, 1, 2),
    (4, 1, 2),
    (2, 2, 2),
    (4, 4, 2),
    (8, 4, 2),
    (4, 8, 2),
    (1, 2, 4),
    (2, 1, 4),
]


@pytest.mark.parametrize("prefill_tp,decode_tp,total_heads", QSA_TP_CASES)
@pytest.mark.parametrize("use_model_heads", [True, False])
def test_qsa_pull_splits_and_merges_kv_heads(prefill_tp, decode_tp, total_heads, use_model_heads):
    local_heads, remote_heads = max(1, total_heads // decode_tp), max(1, total_heads // prefill_tp)
    # [K/V, page, head, token]. Leave one extra head as padding after each page.
    planes = np.arange(2 * 2 * (total_heads + 1) * 3, dtype=np.uint32).reshape(2, 2, total_heads + 1, 3)
    head_bytes = planes.strides[2]
    page_bytes = 2 * head_bytes * local_heads
    thread = make_thread(
        thread_cls=_QSAHiSparsePullThread,
        tp_size=decode_tp,
        num_key_value_heads=total_heads if use_model_heads else 0,
        kv_cache_specs=[replace(make_full_spec(3, local_heads), head_size=2, head_size_v=2)],
        block_shapes=[[(local_heads, 3, 4)]],
        block_lens=[[page_bytes]],
        block_strides=[[page_bytes + 8]],
    )
    thread.kv_cache_config.kv_cache_groups[0].host_resident = True
    remote = make_pp_metadata(
        layer_block_sizes=[3],
        block_shapes=[[(remote_heads, 3, 2)] * 2],
        block_lens=[[head_bytes * remote_heads] * 2],
        block_strides=[[planes.strides[1]] * 2],
        block_size_scales=[[1, 1]],
        tp_base_addrs={
            r: [[plane[0, r * total_heads // prefill_tp].ctypes.data for plane in planes]] for r in range(prefill_tp)
        },
    )
    for rank in range(decode_tp):
        thread.tp_rank = rank
        dst = np.full((2, 6 * local_heads + 2), 99, dtype=np.uint32)
        thread.kv_caches_base_addr = [[dst.ctypes.data]]
        head = rank * total_heads // decode_tp
        groups, _ = thread._build_remote_transfer_layout(make_metadata_groups(tp_size=prefill_tp, pp_metadata=remote))
        for replicas in reversed(groups[0][(0, 0)]):
            # Mooncake may choose a subset of the replicas when both sides replicate.
            assert len({r * total_heads // prefill_tp for r in replicas}) == 1
            if (prefill_tp, decode_tp) == (4, 2):
                assert replicas == [2 * rank, 2 * rank + 1]
            src_rank = replicas[-1]
            local, peer, sizes = [], [], []
            callback = thread._append_spec_transfer_addresses(
                0, 0, src_rank, 1, prefill_tp, 1, {(0, 0): [("r", [1, 0], [0, 1])]}, remote, local, peer, sizes
            )
            targets, sources, lengths = _flatten_chunks(local, peer, sizes)
            if local_heads <= remote_heads:
                assert lengths == [head_bytes * local_heads] * 4  # Two pages, one READ per K/V plane.
            else:
                assert callback is None  # Another producer owns the other head in this page.
            for target, source, size in zip(targets, sources, lengths, strict=True):
                ctypes.memmove(int(target), int(source), int(size))
            if callback:
                callback()
        expected = planes[:, ::-1, head : head + local_heads].transpose(1, 3, 2, 0).reshape(2, -1)
        np.testing.assert_array_equal(dst[:, :-2], expected)
        assert (dst[:, -2:] == 99).all()


@pytest.mark.parametrize("tp,pcp,dcp", [(3, 1, 1), (2, 2, 1), (2, 1, 2)])
def test_qsa_pull_checks_producer_topology_at_handshake(tp, pcp, dcp):
    thread = make_thread(thread_cls=_QSAHiSparsePullThread, tp_size=2)
    remote = replace(make_metadata_groups(tp_size=tp, pcp_size=pcp), dcp_size=dcp)
    with pytest.raises(ValueError, match="QSA HiSparse Pull requires"):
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


@pytest.fixture
def qsa_pd_cache():
    groups = [
        KVCacheGroupSpec(["source"], make_full_spec(), host_resident=True, role="hisparse_source"),
        KVCacheGroupSpec(["indexer"], make_sfa_indexer_spec(), role="hisparse_indexer"),
        KVCacheGroupSpec(["ring"], make_circular_spec()),
        KVCacheGroupSpec(["gdn"], make_mamba_spec()),
    ]
    return NS(kv_cache_groups=groups, host_group_ids=(0,), hisparse_host_num_blocks=4, hisparse_shared_host_pool=False)


@pytest.mark.parametrize("state", ["ring", "gdn"])
@pytest.mark.parametrize("missing", [True, False], ids=["missing", "disabled-owner"])
def test_qsa_pd_requires_all_state_owners(qsa_pd_cache, state, missing):
    groups = qsa_pd_cache.kv_cache_groups
    owner = next(group for group in groups if state in group.layer_names)
    if missing:
        groups.remove(owner)
        groups.append(KVCacheGroupSpec(["unrelated"], make_full_spec()))
        error = "raw-key ring and GDN state"
    else:
        groups.append(replace(owner, layer_names=["other"], enable_kv_transfer=False))
        error = "state transfer for layer 'other'"
    with pytest.raises(ValueError, match=error):
        validate_hisparse_pd_config(NS(is_kv_consumer=True), qsa_pd_cache, qsa=True)


@pytest.mark.parametrize("has_indexer_layer", [True, False])
def test_qsa_pd_keeps_host_source_and_indexer_manager_blocks(qsa_pd_cache, has_indexer_layer):
    source = torch.empty(4, 128, 2, 16).transpose(1, 2)
    # Four pages per block, separated by another layer's four pages.
    indexer = torch.empty(12, 32, 1, 8)
    manager = indexer.view(3, 1, 128, 8)[::2]
    context = {"indexer": NS(kv_cache=indexer)} if has_indexer_layer else {}
    worker = make_consumer_worker(qsa_pd_cache, context, qsa=True)
    caches = {"source": source, "indexer": manager}
    if not has_indexer_layer:
        with pytest.raises(RuntimeError, match="requires bound KV views for layer 'indexer'"):
            worker._prepare_destination_caches(caches, {0, 1})
        return

    worker._prepare_destination_caches(caches, {0, 1})
    assert caches["source"] is source
    assert caches["indexer"] is manager


@pytest.mark.parametrize("push", [False, True])
def test_qsa_pd_registers_indexer_manager_stride(qsa_pd_cache, push):
    from vllm.v1.worker.utils import AttentionGroup, bind_kv_cache_to_layers, map_kv_caches_to_kernel_blocks

    from vllm_ascend.hisparse.binding import prepare_hisparse_cache_views
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSACompressedKeyCache

    # Each manager block spans two kernel pages, then skips another layer's two pages.
    spec = _qsa_indexer_spec(1024)
    slab = torch.empty(4, 1, 256, 8, dtype=spec.dtype)
    manager = slab[::2]
    source = torch.empty(2, 128, 2, 16, dtype=spec.dtype).transpose(1, 2)
    groups = qsa_pd_cache.kv_cache_groups
    groups[0] = KVCacheGroupSpec(["source"], replace(make_full_spec(128, 2), dtype=spec.dtype), host_resident=True)
    groups[1] = KVCacheGroupSpec(["indexer"], spec, role="hisparse_indexer")
    ring = torch.empty(2, 16, 1, 8, dtype=torch.float32)
    state = make_mamba_spec()
    planes = [torch.empty(2, *shape, dtype=dtype) for shape, dtype in zip(state.shapes, state.dtypes, strict=True)]
    gdn = torch.empty(2, sum(plane[0].nbytes for plane in planes), dtype=torch.uint8)
    stride = manager.stride(0) * manager.element_size()
    config = KVCacheConfig(
        num_blocks=2,
        hisparse_host_num_blocks=2,
        kv_cache_groups=groups,
        kv_cache_tensors=[
            KVCacheTensor(source.nbytes, ["source"], source.nbytes, source[0].nbytes, host_resident=True),
            KVCacheTensor(slab.nbytes, ["indexer"], manager[0].nbytes, stride),
            KVCacheTensor(ring.nbytes, ["ring"], ring.nbytes, ring[0].nbytes),
            KVCacheTensor(gdn.nbytes, ["gdn"], gdn.nbytes, gdn[0].nbytes),
        ],
    )
    context = {"ring": NS(kv_cache=ring), "gdn": NS(kv_cache=planes)}
    worker = make_consumer_worker(config, context, qsa=True, push=push)
    layer = AscendQSACompressedKeyCache(
        vllm_config=worker.vllm_config,
        cache_config=NS(block_size=512),
        prefix="indexer",
        head_size=spec.head_size,
        dtype=spec.dtype,
        compress_ratio=4,
    )
    caches = {"source": source, "indexer": manager, "ring": ring, "gdn": gdn}
    prepare_hisparse_cache_views(config, caches, context)
    group = AttentionGroup(layer.get_attn_backend(), ["indexer"], spec, 1, kernel_block_size=512)
    mapped = map_kv_caches_to_kernel_blocks({"indexer": caches["indexer"]}, [group])
    bind_kv_cache_to_layers(mapped, context)
    assert layer.kv_cache.stride(0) * layer.kv_cache.element_size() == stride // 4

    worker._register_transfer_buffers = MagicMock()
    if push:
        with patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker.MooncakeDecodeListenerThread"):
            worker.register_kv_caches(caches)
    else:
        with patch.object(worker, "_build_recving_thread") as build:
            build.side_effect = lambda cls, ready: MagicMock(start=ready.set)
            worker.register_kv_caches(caches)
    index = worker.transfer_metadata.layer_names.index("indexer")
    assert worker.transfer_metadata.block_strides[index] == [stride]
    assert worker.transfer_metadata.block_lens[index] == [manager[0].nbytes]
    assert worker.xfer_handshake_metadata.block_strides[index] == [stride]
    assert worker.xfer_handshake_metadata.block_size_scales[index] == [2]


@pytest.mark.parametrize("name,spec", [("ring", make_circular_spec()), ("gdn", make_mamba_spec())])
def test_qsa_pull_registers_bound_state_strides(name, spec):
    # The allocator exposes one flat buffer. Bound components have distinct page gaps.
    shapes = spec.shapes if name == "gdn" else [(16, 1, 8)]
    dtypes = spec.dtypes if name == "gdn" else [spec.dtype]
    planes = tuple(
        torch.empty(2 * step, *shape, dtype=dtype)[::step]
        for step, (shape, dtype) in enumerate(zip(shapes, dtypes, strict=True), start=2)
    )
    page_bytes = sum(plane[0].nbytes for plane in planes)
    flat = torch.empty(2, page_bytes, dtype=torch.uint8)
    config = KVCacheConfig(
        num_blocks=2,
        kv_cache_groups=[KVCacheGroupSpec([name], spec)],
        kv_cache_tensors=[KVCacheTensor(flat.nbytes, [name], flat.nbytes, page_bytes)],
    )
    bound = planes if name == "gdn" else planes[0]
    worker = make_consumer_worker(config, {name: NS(kv_cache=bound)}, qsa=True)
    worker._register_transfer_buffers = MagicMock()
    caches = {name: flat}
    worker._prepare_destination_caches(caches, {0})
    MooncakeBaseConnectorWorker.register_kv_caches(worker, caches)

    metadata = worker.xfer_handshake_metadata
    assert metadata.kv_caches_base_addr[0] == [plane.data_ptr() for plane in planes]
    assert metadata.block_strides[0] == [plane.stride(0) * plane.element_size() for plane in planes]
    assert metadata.block_lens[0] == [plane[0].nbytes for plane in planes]


def test_qsa_pull_and_push_skip_gaps_between_packed_indexer_blocks(qsa_pd_cache):
    from vllm_ascend.models.qwen4_exp.qsa import QSAIndexerBackend

    spec = _qsa_indexer_spec(16)
    context = {"indexer": NS(get_attn_backend=lambda: QSAIndexerBackend)}
    consumer = make_consumer_worker(qsa_pd_cache, context, qsa=True)
    consumer.xfer_handshake_metadata = make_transfer_metadata(
        layer_names=["indexer"], group_indices=[1], layer_block_sizes=[32], block_lens=[[128]], block_strides=[[512]]
    )
    consumer._set_host_handshake_layout()
    layout = consumer.xfer_handshake_metadata
    assert layout.block_size_scales == [[2]]

    # Two 64-byte pages share each D block. Cross a gap, then jump back to block 1.
    p_ids, d_ids = [0, 1, 2], [5, 6, 2]
    src, dst = ctypes.create_string_buffer(3 * 128), ctypes.create_string_buffer(4 * 512)
    p_base, d_base = ctypes.addressof(src), ctypes.addressof(dst)
    producer = make_pp_metadata(block_lens=[[64]], block_strides=[[128]], tp_base_addrs={0: [[p_base]]})
    pull = make_thread(
        thread_cls=_QSAHiSparsePullThread,
        kv_cache_specs=[replace(spec, block_size=32)],
        block_size_scales=layout.block_size_scales,
        block_lens=layout.block_lens,
        block_strides=layout.block_strides,
        kv_caches_base_addr=[[d_base]],
    )
    local: list[npt.NDArray[np.uint64]] = []
    remote: list[npt.NDArray[np.uint64]] = []
    sizes: list[npt.NDArray[np.uint64]] = []
    entries = {(0, 0): [("r", d_ids, p_ids)]}
    pull._append_spec_transfer_addresses(0, 0, 0, 1, 1, 1, entries, producer, local, remote, sizes)
    reads = _flatten_chunks(remote, local, sizes)
    assert reads == (
        [p_base, p_base + 128, p_base + 256],
        [d_base + 2 * 512 + 64, d_base + 3 * 512, d_base + 512],
        [64] * 3,
    )
    req = _push_request(p_ids, d_ids, 0, len(p_ids) * spec.block_size)
    writes = _push_addresses(
        "indexer", spec, [req], [src], [dst], [64], [128], [128], [512], scales=layout.block_size_scales
    )
    assert writes == reads


def test_qsa_pd_rejects_gaps_inside_host_pages(qsa_pd_cache):
    worker = make_consumer_worker(qsa_pd_cache, {}, qsa=True)
    source = torch.empty(4, 128, 2, 32)[..., ::2].transpose(1, 2)
    with pytest.raises(ValueError, match="token-major"):
        worker._prepare_destination_caches({"source": source}, {0})


def test_qsa_pull_selects_hisparse_worker(qsa_pd_cache):
    connector = _HiSparseMooncakePullConnector.__new__(_HiSparseMooncakePullConnector)
    connector.engine_id = "consumer"
    assert connector.get_required_kvcache_layout(QSA_CONFIG) is None
    with patch.object(MooncakePullConnectorWorker, "__init__", return_value=None):
        worker = connector._create_worker(QSA_CONFIG, qsa_pd_cache)
    assert worker.receiving_thread_cls is _QSAHiSparsePullThread


def test_qsa_push_uses_hisparse_layout_and_requires_recurrent_state(qsa_pd_cache):
    worker = _HiSparsePushWorker.__new__(_HiSparsePushWorker)
    worker.vllm_config = QSA_CONFIG
    worker.kv_transfer_config = QSA_CONFIG.kv_transfer_config
    worker.kv_cache_config = qsa_pd_cache
    transfer = NS(kv_connector_extra_config={"use_layerwise": True})
    connector = MooncakeConnectorV2._get_connector_cls(transfer, use_hisparse=True)
    assert connector is _HiSparseMooncakePushConnector
    assert connector.get_required_kvcache_layout(worker.vllm_config) is None
    qsa_pd_cache.kv_cache_groups.pop()
    with pytest.raises(ValueError, match="raw-key ring and GDN state"):
        worker.register_kv_caches({})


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


def _push_request(p_ids, d_ids, start, end):
    return LayerTransferRequest(
        "req", np.asarray(p_ids, dtype=np.uint64), np.asarray(d_ids, dtype=np.uint64), start, end
    )


def _push_addresses(
    layer, spec, requests, src, dst, sizes_p, sizes_d, strides_p, strides_d, *, scales=None, host_shape=None
):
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
        block_shapes=[[(spec.num_kv_heads, spec.block_size, n) for n in (spec.head_size, spec.head_size_v)]]
        if host_shape
        else [[(spec.block_size, size // spec.block_size) for size in sizes_p]],
        block_strides=[strides_p],
        layer_block_sizes=[spec.block_size],
        block_size_scales=[[1]],
    )
    pp = make_pp_metadata(
        layer_names=[layer],
        block_shapes=[[host_shape]] if host_shape else None,
        block_lens=[sizes_d],
        block_strides=[strides_d],
        block_size_scales=scales,
        tp_base_addrs={0: [[ctypes.addressof(buf) for buf in dst]]},
    )
    pp = replace(pp, hisparse_host_layers=("main",))
    batch = LayerTransferBatch(
        layer_name=layer,
        remote_rank=(0, 0, 0),
        remote_metadata=make_metadata_groups(pp_metadata=pp),
        requests=tuple(requests),
        event=None,
        partition=(0, 0, 1),
    )
    if host_shape:
        with patch.object(MooncakePushConnectorWorker, "_get_remote_metadata", return_value=batch.remote_metadata):
            worker.pp_size = 1
            worker._get_remote_metadata({})
    peer = pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[0]
    src_addrs, dst_addrs, lengths = worker._build_attention_transfer_arrays(batch, 0, 0, pp, peer, spec)
    assert all(a.dtype == np.uint64 and a.flags.c_contiguous for a in (src_addrs, dst_addrs, lengths))
    return src_addrs.tolist(), dst_addrs.tolist(), lengths.tolist()


@pytest.mark.parametrize(
    "values,expected", [(b"V0V1V2V3", b"....K1V1K2V2...."), (b"val0val1val2val3", b"......K1val1K2val2......")]
)
def test_qsa_push_interleaves_partial_kv_rows_in_host_page(values, expected):
    spec = replace(make_full_spec(block_size=4), head_size=1, head_size_v=len(values) // 8)
    src = [ctypes.create_string_buffer(plane) for plane in (b"K0K1K2K3", values)]
    dst = ctypes.create_string_buffer(b"." * len(expected))
    req = _push_request([0], [0], 1, 3)
    sizes = [8, len(values)]
    page = [sum(sizes)]
    shape = (1, 4, 1 + spec.head_size_v)
    addresses = _push_addresses("main", spec, [req], src, [dst], sizes, page, sizes, page, host_shape=shape)
    for source, target, size in zip(*addresses, strict=True):
        ctypes.memmove(target, source, size)
    assert dst.value == expected


@pytest.mark.parametrize("p_tp,d_tp,total_heads", QSA_TP_CASES)
def test_qsa_push_writes_each_destination_head_once(p_tp, d_tp, total_heads):
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend

    p_heads, d_heads = max(1, total_heads // p_tp), max(1, total_heads // d_tp)
    spec = AscendQSABackend.customize_spec(replace(make_full_spec(4, p_heads), head_size=1, head_size_v=1))
    worker = _MemFabricPushWorker.__new__(_MemFabricPushWorker)
    worker.tp_size, worker.pcp_size, worker.dcp_size, worker.pcp_rank = p_tp, 1, 1, 0
    worker._layer_indices = worker.layer_name_to_spec_index = {"main": 0}
    worker.kv_cache_specs = [spec]
    worker.vllm_config = NS(model_config=None)
    # [K/V, page, head, token] with room for padding after the heads.
    planes = np.arange(2 * 2 * (total_heads + 1) * 4, dtype=np.uint16).reshape(2, 2, total_heads + 1, 4)
    host = np.empty((2, 4 * d_heads * 2 + 4), dtype=np.uint16)
    worker.transfer_metadata = make_transfer_metadata(
        layer_block_sizes=[4],
        block_shapes=[[(p_heads, 4, 1)] * 2],
        block_size_scales=[[1, 1]],
        base_addrs=[[plane.ctypes.data for plane in planes]],
        block_lens=[[8 * p_heads] * 2],
        block_strides=[[planes.strides[1]] * 2],
    )
    pp = make_pp_metadata(
        layer_names=["main"],
        layer_block_sizes=[4],
        block_shapes=[[(d_heads, 4, 2)]],
        block_lens=[[16 * d_heads]],
        block_strides=[[host.strides[0]]],
        tp_base_addrs={r: [[host.ctypes.data]] for r in range(d_tp)},
    )
    pp = replace(pp, hisparse_host_layers=("main",))
    remote = make_metadata_groups(tp_size=d_tp, pp_metadata=pp)
    worker.pp_size = 1
    with patch.object(MooncakePushConnectorWorker, "_get_remote_metadata", return_value=remote):
        worker._get_remote_metadata({})
    req = _push_request([1, 0], [0, 1], 3, 5)
    for rank, peer in pp.metadata_by_pcp_rank[0].metadata_by_tp_rank.items():
        host.fill(99)
        written = set()
        for src_rank in reversed(range(p_tp)):
            worker.tp_rank = src_rank
            first = src_rank * total_heads // p_tp
            worker.transfer_metadata.kv_caches_base_addr[0] = [plane[0, first].ctypes.data for plane in planes]
            part = worker._compute_transfer_partition("main", remote, (0, 0, rank))
            if part is None:
                continue
            batch = LayerTransferBatch("main", (0, 0, rank), remote, (req,), None, part)
            arrays = worker._build_attention_transfer_arrays(batch, 0, 0, pp, peer, spec)
            for src, dst, size in zip(*arrays, strict=True):
                assert size == 2 and dst not in written
                written.add(dst)
                ctypes.memmove(int(dst), int(src), int(size))
        expected = np.full_like(host, 99)
        heads = slice(rank * total_heads // d_tp, rank * total_heads // d_tp + d_heads)
        expected[0, 6 * d_heads : 8 * d_heads] = planes[:, 1, heads, 3].T.ravel()
        expected[1, : 2 * d_heads] = planes[:, 0, heads, 0].T.ravel()
        np.testing.assert_array_equal(host, expected)


@pytest.mark.parametrize(
    "sizes,shape,error",
    [
        ([8, 6], (1, 4, 2), "separate K and V"),
        ([8, 8], (1, 2, 4), "Host shape"),
        ([8, 8], (1, 2, 2, 2), "Host shape"),
        ([8, 8], (2, 4, 2), "Host page size"),
    ],
)
def test_qsa_push_rejects_incompatible_kv_layout_at_handshake(sizes, shape, error):
    spec = replace(make_full_spec(4), head_size=1, head_size_v=1)
    src = [ctypes.create_string_buffer(size) for size in sizes]
    dst = [ctypes.create_string_buffer(16)]
    with pytest.raises(ValueError, match=error):
        _push_addresses("main", spec, [], src, dst, sizes, [16], [8, 8], [16], host_shape=shape)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "local_block_ids,remote_block_ids,start_token,end_token",
    [
        ([3, 2, 0, 1], [4, 1, 3, 2], 1, 15),
        ([0, 1, 2, 3], [1, 2, 3, 4], 6, 17),
    ],
)
def test_push_writes_only_valid_host_rows(packed, local_block_ids, remote_block_ids, start_token, end_token):
    nope_bytes = 2
    rope_bytes = 1
    row_bytes = nope_bytes + rope_bytes
    kernel_block_size = 4
    nope_page_bytes = kernel_block_size * nope_bytes
    rope_page_bytes = kernel_block_size * rope_bytes
    page_bytes = kernel_block_size * row_bytes
    host_pad_bytes = 4
    host_stride = page_bytes + host_pad_bytes
    local_page_count = 4
    remote_page_count = 5
    total_rows = local_page_count * kernel_block_size
    target_bytes = remote_page_count * host_stride
    sentinel = 255
    target = ctypes.create_string_buffer(bytes([sentinel]) * target_bytes)
    nope = bytes(range(total_rows * nope_bytes))
    rope = bytes(range(80, 80 + total_rows * rope_bytes))
    rows = [
        nope[i * nope_bytes : (i + 1) * nope_bytes] + rope[i * rope_bytes : (i + 1) * rope_bytes]
        for i in range(total_rows)
    ]
    buffers = (
        [ctypes.create_string_buffer(b"".join(rows))]
        if packed
        else [ctypes.create_string_buffer(nope), ctypes.create_string_buffer(rope)]
    )
    spec = MLAAttentionSpec(block_size=kernel_block_size, num_kv_heads=1, head_size=row_bytes, dtype=torch.uint8)
    sizes_p = [page_bytes] if packed else [nope_page_bytes, rope_page_bytes]
    req = _push_request(local_block_ids, remote_block_ids, start_token, end_token)
    addresses = _push_addresses("main", spec, [req], buffers, [target], sizes_p, [page_bytes], sizes_p, [host_stride])
    for src_addr, dst_addr, size in zip(*addresses, strict=True):
        ctypes.memmove(dst_addr, src_addr, size)
    expected = bytearray([sentinel] * target_bytes)
    start_page = start_token // kernel_block_size
    for token in range(start_token, end_token):
        page_idx = token // kernel_block_size - start_page
        row_idx = token % kernel_block_size
        src_row = local_block_ids[page_idx] * kernel_block_size + row_idx
        dst_offset = remote_block_ids[page_idx] * host_stride + row_idx * row_bytes
        expected[dst_offset : dst_offset + row_bytes] = rows[src_row]
    assert target.raw[:target_bytes] == expected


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
        ((1,), (2,), 1, 3, 8, 8, [4]),  # Partial range within one page
        ((1, 2, 3), (2, 3, 4), 1, 12, 8, 8, [22]),  # Partial first page and two full pages
        ((1, 2, 3, 4), (2, 3, 4, 5), 0, 15, 8, 8, [30]),  # Full pages followed by a partial last page
        ((1, 2, 3, 4), (2, 3, 4, 5), 1, 15, 8, 8, [28]),  # Partial edges with two full pages between
        ((1, 3), (2, 4), 1, 7, 8, 8, [6, 6]),  # Partial first and last pages with no full middle page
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
    req = _push_request(p_ids, d_ids, start, end)
    addresses = _push_addresses(layer, spec, [req], [src], [dst], [8], [8], [p_stride], [d_stride])
    assert addresses[2] == expected_lengths
    for p, d, size in zip(*addresses, strict=True):
        ctypes.memmove(d, p, size)
    assert dst.raw == expected


def _assert_push_indexer_key_and_scale(
    p_packed: bool,
    d_packed: bool,
    local_block_ids: Sequence[int],
    remote_block_ids: Sequence[int],
    start_token: int,
    end_token: int,
    expected_lengths: list[int],
    *,
    p_pad_bytes: Sequence[int] | None = None,
    d_pad_bytes: Sequence[int] | None = None,
) -> None:
    kernel_block_size = 4
    key_bytes = 2
    scale_bytes = 4
    sizes = [kernel_block_size * key_bytes, kernel_block_size * scale_bytes]
    spec = replace(
        make_sfa_indexer_spec(kernel_block_size, 1),
        head_size=key_bytes,
        dtype=torch.float8_e4m3fn,
        scale_dim=1,
        scale_dtype=torch.float32,
        cache_sparse_li_c8=True,
    )
    p_sizes = [sum(sizes)] if p_packed else sizes
    d_sizes = [sum(sizes)] if d_packed else sizes
    p_strides = [size + pad for size, pad in zip(p_sizes, p_pad_bytes or (0,) * len(p_sizes), strict=True)]
    d_strides = [size + pad for size, pad in zip(d_sizes, d_pad_bytes or (0,) * len(d_sizes), strict=True)]
    local_page_count = max(local_block_ids) + 1
    remote_page_count = max(remote_block_ids) + 2
    sentinel = 255
    src = [
        ctypes.create_string_buffer(bytes(range(80 * plane, 80 * plane + local_page_count * stride)))
        for plane, stride in enumerate(p_strides)
    ]
    dst = [ctypes.create_string_buffer(bytes([sentinel]) * (remote_page_count * stride)) for stride in d_strides]
    expected = [bytearray(buf.raw) for buf in dst]

    start_page = start_token // kernel_block_size
    for plane, comp_bytes in enumerate((key_bytes, scale_bytes)):
        p_plane = 0 if p_packed else plane
        d_plane = 0 if d_packed else plane
        p_comp_offset = sum(sizes[:plane]) if p_packed else 0
        d_comp_offset = sum(sizes[:plane]) if d_packed else 0
        for token in range(start_token, end_token):
            page_idx = token // kernel_block_size - start_page
            row_idx = token % kernel_block_size
            p_offset = local_block_ids[page_idx] * p_strides[p_plane] + p_comp_offset + row_idx * comp_bytes
            d_offset = remote_block_ids[page_idx] * d_strides[d_plane] + d_comp_offset + row_idx * comp_bytes
            expected[d_plane][d_offset : d_offset + comp_bytes] = src[p_plane].raw[p_offset : p_offset + comp_bytes]

    req = _push_request(local_block_ids, remote_block_ids, start_token, end_token)
    addresses = _push_addresses("indexer", spec, [req], src, dst, p_sizes, d_sizes, p_strides, d_strides)
    assert addresses[2] == expected_lengths
    for src_addr, dst_addr, size in zip(*addresses, strict=True):
        ctypes.memmove(dst_addr, src_addr, size)
    assert [buf.raw for buf in dst] == expected


@pytest.mark.parametrize(
    "p_packed,d_packed,start,end,expected_lengths",
    [
        # 4 tokens/page: Key=2B/tok (8B/page), Scale=4B/tok (16B/page), Packed=24B/page.
        (False, False, 0, 12, [24, 48]),  # Coalesced K and S
        (False, False, 1, 10, [18, 36]),  # Coalesced partial K and S
        (True, True, 0, 12, [72]),  # 3 packed pages coalesced
        (True, True, 1, 10, [6, 40, 8]),  # 3K; 3S + 1 packed + 2K; 2S
        (True, False, 0, 12, [8, 8, 8, 16, 16, 16]),  # (4, 4, 4) rows of K then S
        (True, False, 1, 10, [6, 8, 4, 12, 16, 8]),  # (3, 4, 2) rows of K then S
        (False, True, 0, 12, [8, 8, 8, 16, 16, 16]),  # (4, 4, 4) rows of K then S
        (False, True, 1, 10, [6, 8, 4, 12, 16, 8]),  # (3, 4, 2) rows of K then S
    ],
)
def test_push_indexer_key_and_scale(p_packed, d_packed, start, end, expected_lengths):
    _assert_push_indexer_key_and_scale(p_packed, d_packed, (0, 1, 2), (0, 1, 2), start, end, expected_lengths)


@pytest.mark.parametrize(
    "local_block_ids,remote_block_ids,start_token,end_token,expected_lengths",
    [
        ((3, 2, 0, 1), (4, 1, 3, 2), 1, 15, [6, 8, 8, 6, 12, 16, 16, 12]),  # (3, 4, 4, 3) rows of K then S
        ((0, 1, 2, 3), (1, 2, 3, 4), 6, 17, [4, 8, 8, 2, 8, 16, 16, 4]),  # (2, 4, 4, 1) rows of K then S
    ],
)
def test_push_indexer_packed_to_split_permuted_padded_scale(
    local_block_ids, remote_block_ids, start_token, end_token, expected_lengths
):
    _assert_push_indexer_key_and_scale(
        p_packed=True,
        d_packed=False,
        local_block_ids=local_block_ids,
        remote_block_ids=remote_block_ids,
        start_token=start_token,
        end_token=end_token,
        expected_lengths=expected_lengths,
        d_pad_bytes=(0, 4),
    )


def test_push_keeps_adjacent_requests_separate(push_layer):
    buf = ctypes.create_string_buffer(32)
    layer, spec = push_layer
    requests = [_push_request((i,), (i,), 0, 4) for i in (1, 2)]
    addresses = _push_addresses(layer, spec, requests, [buf], [buf], [8], [8], [8], [8])
    assert addresses[2] == [8, 8]
    # NumPy uint64 IDs must not promote scalar address arithmetic to float64.
    base = (1 << 53) + 1
    large_addresses = _MemFabricPushWorker._host_write_addresses(
        requests,
        4,
        [_MLAComponent(_BlockRegion(base, 8), bytes_per_token=2, host_row_offset_bytes=0)],
        2,
        _BlockRegion(base_addr=base + 32, block_stride_bytes=8),
    )
    assert all(
        isinstance(value, int)
        for values in (large_addresses.src_addrs, large_addresses.dst_addrs, large_addresses.lengths)
        for value in values
    )
    assert (large_addresses.src_addrs, large_addresses.dst_addrs, large_addresses.lengths) == (
        [base + 8, base + 16],
        [base + 40, base + 48],
        [8, 8],
    )


@pytest.mark.parametrize(
    "local_ids,remote_ids,expected",
    [
        ([7], [12], ([7], [12], [1])),  # Single page
        ([1, 2, 3], [10, 11, 12], ([1], [10], [3])),  # Ascending run
        ([5, 4, 3], [12, 11, 10], ([3], [10], [3])),  # Descending run
        ([1, 2, 4, 5], [10, 11, 12, 14], ([1, 4, 5], [10, 12, 14], [2, 1, 1])),  # Gaps on local/remote
        ([1, 2, 3], [12, 11, 10], ([1, 2, 3], [12, 11, 10], [1, 1, 1])),  # Opposite directions
        ([4, 4], [10, 10], ([4, 4], [10, 10], [1, 1])),  # Duplicate page (step 0)
        ([1, 2, 1], [10, 11, 10], ([1, 1], [10, 10], [2, 1])),  # Ascending-to-descending turn
        ([3, 2, 3], [12, 11, 12], ([2, 3], [11, 12], [2, 1])),  # Descending-to-ascending turn
        ([1, 2, 1, 2], [10, 11, 10, 11], ([1, 1, 2], [10, 10, 11], [2, 1, 1])),  # Consecutive zigzag turns
        (
            [5, 4, 3, 8, 9, 11, 10],
            [12, 11, 10, 18, 19, 25, 26],
            ([3, 8, 11, 10], [10, 18, 25, 26], [3, 2, 1, 1]),
        ),  # Mixed descending, ascending, and opposite-direction runs
    ],
)
def test_contiguous_page_ranges(
    local_ids: list[int],
    remote_ids: list[int],
    expected: tuple[list[int], list[int], list[int]],
) -> None:
    local_starts, remote_starts, counts = _contiguous_page_ranges(local_ids, remote_ids)
    assert all(arr.dtype == np.uint64 for arr in (local_starts, remote_starts, counts))
    assert (local_starts.tolist(), remote_starts.tolist(), counts.tolist()) == expected
