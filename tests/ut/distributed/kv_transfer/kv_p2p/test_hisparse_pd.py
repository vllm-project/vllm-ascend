# SPDX-License-Identifier: Apache-2.0
import ctypes
import threading
from collections.abc import Sequence
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import numpy as np
import numpy.typing as npt
import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheGroupRole,
    KVCacheTensor,
    MLAAttentionSpec,
    SparseCacheRole,
)

from tests.ut.cache_fixtures import make_cache_group
from vllm_ascend.attention.kv_cache_interface import (
    AscendIndexerKPoolSpec,
    AscendIndexerKPoolTailSpec,
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
)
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
    _PushDcpStripe,
    _QSAHiSparsePullThread,
    _resolve_hisparse_cache_kind,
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
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.stats import MooncakeKVConnectorStats
from vllm_ascend.hisparse.binding import _bind_indexer_views
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

from .mooncake.helpers import (
    make_attention_spec,
    make_circular_spec,
    make_full_spec,
    make_group,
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


def test_host_allocator_view_keeps_its_contract_with_nhd_npu_layout():
    spec = make_full_spec(num_kv_heads=2)
    heads = spec.num_kv_heads
    physical = torch.empty((3, spec.block_size, heads, 2 * spec.head_size), dtype=spec.dtype)
    host = physical.transpose(1, 2)
    config = KVCacheConfig(
        num_blocks=3,
        hisparse_host_num_blocks=3,
        kv_cache_groups=[
            KVCacheGroup.from_layers({"source": FullAttentionManager.layer_config(spec)}, host_resident=True)
        ],
        kv_cache_tensors=[
            KVCacheTensor(host.nbytes, ["source"], host.nbytes, spec.page_size_bytes, host_resident=True)
        ],
    )
    config.kv_cache_layout = "BLNHC"
    worker = make_consumer_worker(config, {}, qsa=True)
    worker._register_transfer_buffers = MagicMock()
    MooncakeBaseConnectorWorker.register_kv_caches(worker, {"source": host})
    worker._set_host_handshake_layout()
    metadata = worker.xfer_handshake_metadata
    assert metadata.block_shapes == [[(heads, spec.block_size, 2 * spec.head_size)]]
    assert metadata.block_lens == [[spec.page_size_bytes]]
    assert metadata.hisparse_host_layers == ("source",)
    assert metadata.nhd_layers == ()  # Host has its own row contract, not ordinary NPU NHD.


@pytest.mark.parametrize("stage_layers", [("layer0",), ("layer1",)])
def test_layerwise_push_prefill_pipeline_to_tp8(monkeypatch, stage_layers):
    worker = _MemFabricPushWorker.__new__(_MemFabricPushWorker)
    worker.tp_size, worker.pcp_size, worker.pp_size, worker.dcp_size = 1, 8, 2, 1
    worker._layer_indices = dict.fromkeys(stage_layers, 0)
    pp = NS(hisparse_host_layers=("layer0", "layer1"), layer_names=("layer0", "layer1"))
    remote = NS(tp_size=8, pcp_size=1, pp_size=1, dcp_size=1, metadata_by_pp_rank={0: pp})
    monkeypatch.setattr(MooncakePushConnectorWorker, "_get_remote_metadata", lambda self, params: remote)
    worker.dcp_size = 2
    assert worker._get_remote_metadata({}) is remote
    worker.dcp_size = 1
    worker._layer_indices = {"unknown": 0}
    with pytest.raises(ValueError, match="transfer layers differ"):
        worker._get_remote_metadata({})
    for field in ("dcp_size", "pcp_size", "pp_size"):
        setattr(remote, field, 2)
        with pytest.raises(ValueError, match="on Decode"):
            worker._get_remote_metadata({})
        setattr(remote, field, 1)


def make_consumer_worker(config, context, *, qsa=False, rank=0, tp_size=1):
    vllm_config = NS(
        parallel_config=NS(cp_kv_cache_interleave_size=16),
        compilation_config=NS(static_forward_context=context),
    )
    with patch.object(MooncakePullConnectorWorker, "__init__", return_value=None):
        cache_kind = _resolve_hisparse_cache_kind(config, is_qsa=qsa)
        worker = _HiSparsePDWorker(vllm_config, "consumer", config, cache_kind=cache_kind)
    worker.vllm_config = vllm_config
    worker.kv_transfer_config = NS(is_kv_consumer=True)
    worker.tp_rank, worker.tp_size, worker.pcp_rank = rank, tp_size, 0
    worker.dcp_size = 1
    worker.ascend_config = NS(kvpp_config=NS(size=1))
    worker.engine_id, worker.te_rpc_port = "consumer", 9000
    worker.block_size, worker.side_channel_host, worker.handshake_port = 16, "127.0.0.1", 5000
    worker.kv_cache_config = config
    return worker


@pytest.mark.parametrize(
    "shared,rank,expected", [(True, 0, [0, 1]), (True, 1, [1]), (False, 0, [0, 1]), (False, 1, [0, 1])]
)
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
            KVCacheGroup.from_layers({"source": FullAttentionManager.layer_config(spec)}, host_resident=True),
            KVCacheGroup.from_layers(
                {"indexer": FullAttentionManager.layer_config(spec)}, role=KVCacheGroupRole.HISPARSE_INDEXER
            ),
            KVCacheGroup.from_layers({"local_only": FullAttentionManager.layer_config(spec)}, enable_kv_transfer=False),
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


def _packed_window_spec(dtype):
    return AscendMLAAttentionSpec(
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_size=128,
        num_kv_heads=1,
        head_size=C8_ROW_BYTES,
        dtype=dtype,
        cache_sparse_sfa_c8=True,
    )


@pytest.mark.parametrize("role", ["hisparse_indexer", "window"])
def test_hisparse_pd_worker_registers_logical_pages_and_keeps_host_address(role):
    spec = make_full_spec()
    device_spec = spec if role == "hisparse_indexer" else _packed_window_spec(torch.float8_e4m3fn)
    config = KVCacheConfig(
        num_blocks=2,
        hisparse_host_num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"source": FullAttentionManager.layer_config(spec)}, host_resident=True),
            KVCacheGroup.from_layers(
                {"layer": FullAttentionManager.layer_config(device_spec)}, role=KVCacheGroupRole.HISPARSE_INDEXER
            )
            if role == "hisparse_indexer"
            else KVCacheGroup.from_layers(
                {"layer": SlidingWindowManager.layer_config(device_spec, sliding_window=128)}
            ),
        ],
    )
    worker = make_consumer_worker(config, {"layer": NS(hisparse_block_stride=2)})
    pages = torch.arange(16).reshape(4, 4)
    source_backing = torch.zeros(128, dtype=torch.uint8)
    source = source_backing[32:48].view(4, 4)
    with patch.object(MooncakePullConnectorWorker, "register_kv_caches") as register:
        worker.register_kv_caches({"source": source, "layer": pages})
    assert torch.equal(register.call_args.args[0]["layer"][0], pages[::2])
    assert register.call_args.args[0]["source"].data_ptr() == source.data_ptr()
    assert worker._host_pool_regions == {source_backing.data_ptr(): source_backing.nbytes}


@pytest.mark.parametrize("kind", ["dense_indexer", "expanded_c8_indexer", "packed_window"])
def test_hisparse_pd_worker_registers_raw_core_pages_from_bound_layers(kind):
    from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend
    from vllm_ascend.models.glm54.loop import Glm54WindowBackend

    num_blocks, stride = 3, 3
    source_spec = make_full_spec()
    source = torch.zeros((4, 1, source_spec.block_size, 2 * source_spec.head_size), dtype=source_spec.dtype)
    if kind == "dense_indexer":
        device_spec = AscendSFAIndexerCacheSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
        slab = torch.arange(num_blocks * stride * 128 * 128, dtype=torch.float32).to(torch.bfloat16)
        page = slab.view(num_blocks, stride, 1, 128, 128)[:, 0]
        layer = NS(kv_cache=page)
        AscendHiSparseIndexerBackend.bind_kv_cache(layer, page, device_spec)
        device_group = KVCacheGroup.from_layers(
            {"layer": FullAttentionManager.layer_config(device_spec)}, role=KVCacheGroupRole.HISPARSE_INDEXER
        )
        expected_parts, expected_scale = 1, None
    elif kind == "expanded_c8_indexer":
        row_bytes = 128 + torch.float32.itemsize
        device_spec = AscendSFAIndexerCacheSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            scale_dtype=torch.float32,
            scale_dim=1,
            cache_sparse_li_c8=True,
        )
        slab = torch.zeros((num_blocks, 4, 128 * row_bytes), dtype=torch.uint8)
        page = slab[:, :2].view(torch.float8_e4m3fn).view(num_blocks, 1, 256, row_bytes)
        layer = NS(kv_cache=page)
        AscendHiSparseIndexerBackend.bind_kv_cache(layer, page, device_spec)
        device_group = KVCacheGroup.from_layers(
            {"layer": FullAttentionManager.layer_config(device_spec)}, role=KVCacheGroupRole.HISPARSE_INDEXER
        )
        expected_parts, expected_scale = 2, 2
    else:
        device_spec = _packed_window_spec(torch.float8_e4m3fn)
        slab = torch.zeros((num_blocks, stride, 128 * C8_ROW_BYTES), dtype=torch.uint8)
        page = slab[:, 0].view(torch.float8_e4m3fn).view(num_blocks, 1, 128, C8_ROW_BYTES)
        layer = NS(kv_cache=page, impl=NS(uses_physical_c8_window_pages=True))
        Glm54WindowBackend.bind_kv_cache(layer, page, device_spec)
        device_group = KVCacheGroup.from_layers(
            {"layer": SlidingWindowManager.layer_config(device_spec, sliding_window=128)}
        )
        expected_parts, expected_scale = 1, None

    config = KVCacheConfig(
        num_blocks=num_blocks,
        hisparse_host_num_blocks=4,
        kv_cache_tensors=[
            KVCacheTensor(source.nbytes, ["source"], source.nbytes, source_spec.page_size_bytes, host_resident=True),
            KVCacheTensor(
                page.untyped_storage().nbytes(),
                ["layer"],
                page.untyped_storage().nbytes(),
                page.stride(0) * page.element_size(),
            ),
        ],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"source": FullAttentionManager.layer_config(source_spec)}, host_resident=True),
            device_group,
        ],
    )
    worker = make_consumer_worker(config, {"layer": layer})
    with patch.object(MooncakePullConnectorWorker, "register_kv_caches") as register:
        worker.register_kv_caches({"source": source, "layer": page})
    registered = register.call_args.args[0]["layer"]
    assert len(registered) == expected_parts
    assert all(part.shape[0] == num_blocks for part in registered)
    assert [part.data_ptr() for part in registered] == [part.data_ptr() for part in layer.kv_cache]
    assert worker._indexer_pages_per_block.get("layer") == expected_scale


@pytest.mark.parametrize("heads", [2, 4])
def test_hisparse_registers_token_major_attention_planes(heads):
    spec = make_full_spec(16, heads)
    planes = tuple(torch.empty(4, 16, heads, 8, dtype=spec.dtype)[::2] for _ in range(2))
    page_bytes = sum(plane[0].nbytes for plane in planes)
    flat = torch.empty(2, page_bytes, dtype=torch.uint8)
    config = KVCacheConfig(
        num_blocks=2,
        kv_cache_groups=[make_cache_group(["attention"], spec)],
        kv_cache_tensors=[KVCacheTensor(flat.nbytes, ["attention"], flat.nbytes, page_bytes)],
    )
    worker = make_consumer_worker(config, {"attention": NS(kv_cache=planes)}, qsa=True)
    worker._register_transfer_buffers = MagicMock()
    caches = {"attention": flat}
    worker._prepare_destination_caches(caches, {0})
    config.kv_cache_layout = "BLNHC"
    MooncakeBaseConnectorWorker.register_kv_caches(worker, caches)
    assert worker.xfer_handshake_metadata.block_shapes == [[(16, heads, 8)] * 2]
    assert worker.xfer_handshake_metadata.block_strides == [
        [plane.stride(0) * plane.element_size() for plane in planes]
    ]


@pytest.mark.parametrize("heads", [2, 4])
@pytest.mark.parametrize("mode", ["pull", "push"])
def test_hisparse_token_major_attention_bytes(heads, mode):
    tokens, width = 4, 8
    spec = make_full_spec(tokens, heads)
    source = [
        torch.arange(4 * heads * tokens * width, dtype=spec.dtype).reshape(4, tokens, heads, width) + n * 1000
        for n in range(2)
    ]
    backing = [torch.full((8, tokens, heads, width), -1, dtype=spec.dtype) for _ in range(2)]
    target = [plane[::2] for plane in backing]
    source_meta = make_transfer_metadata(
        layer_names=["attention"],
        layer_block_sizes=[tokens],
        block_size_scales=[[1, 1]],
        block_shapes=[[tuple(plane.shape[1:]) for plane in source]],
        block_lens=[[plane[0].nbytes for plane in source]],
        block_strides=[[plane.stride(0) * plane.element_size() for plane in source]],
        base_addrs=[[plane.data_ptr() for plane in source]],
    )
    source_meta = replace(source_meta, nhd_layers=("attention",))
    dest_meta = make_pp_metadata(
        layer_names=["attention"],
        layer_block_sizes=[tokens],
        block_size_scales=[[1, 1]],
        block_shapes=[[(tokens, heads, width)] * 2],
        block_lens=[[plane[0].nbytes for plane in target]],
        block_strides=[[plane.stride(0) * plane.element_size() for plane in target]],
    )
    dest_meta = replace(dest_meta, hisparse_host_layers=("host-source",), nhd_layers=("attention",))
    if mode == "push":
        worker = _MemFabricPushWorker.__new__(_MemFabricPushWorker)
        worker.transfer_metadata = source_meta
        worker._layer_indices = {"attention": 0}
        worker.nhd_layers = ("attention",)
        worker.layer_name_to_spec_index = {"attention": 0}
        worker.kv_cache_specs = [spec]
        worker.kv_cache_config = NS(kv_cache_groups=[make_group(spec)])
        worker.tp_size = worker.pcp_size = worker.dcp_size = 1
        worker.tp_rank = worker.pcp_rank = worker.dcp_rank = 0
        remote_meta = make_metadata_groups(pp_metadata=dest_meta)
        assert worker._compute_transfer_partition("attention", remote_meta, (0, 0, 0)) == (0, 0, heads)
        batch = LayerTransferBatch(
            layer_name="attention",
            remote_rank=(0, 0, 0),
            remote_metadata=remote_meta,
            requests=(_push_request((2, 0), (1, 3), 0, 8),),
            event=None,
            partition=(0, 0, heads),
        )
        src, dst, lengths = worker._build_attention_transfer_arrays(
            batch, 0, 0, dest_meta, NS(kv_caches_base_addr=[[plane.data_ptr() for plane in target]]), spec
        )
        row_ranges = [(0, 4), (0, 4)]
    else:
        thread = make_thread(thread_cls=_QSAHiSparsePullThread)
        thread.tp_size, thread.tp_rank = 1, 0
        thread.kv_cache_specs = [spec]
        thread.layer_names = ["attention"]
        thread.nhd_layers = ("attention",)
        thread.kv_cache_config.kv_cache_groups[0].host_resident = False
        thread.block_shapes = dest_meta.block_shapes
        thread.block_lens = dest_meta.block_lens
        thread.block_strides = dest_meta.block_strides
        thread.kv_caches_base_addr = [[plane.data_ptr() for plane in target]]
        peer = make_pp_metadata(
            layer_names=source_meta.layer_names,
            layer_block_sizes=[tokens],
            block_size_scales=[[1, 1]],
            block_shapes=source_meta.block_shapes,
            block_lens=source_meta.block_lens,
            block_strides=source_meta.block_strides,
            tp_base_addrs={0: source_meta.kv_caches_base_addr},
        )
        peer = replace(peer, nhd_layers=source_meta.nhd_layers)
        assert thread._get_layer_remote_tp_rank_groups(0, 0, spec, peer, 1, 1, 1) == [[0]]
        local: list[npt.NDArray[np.uint64]] = []
        remote: list[npt.NDArray[np.uint64]] = []
        sizes: list[npt.NDArray[np.uint64]] = []
        thread._append_spec_transfer_addresses(
            0, 0, 0, 1, 1, 1, {(0, 0): [("r", [1, 3], [2, 0])]}, peer, local, remote, sizes
        )
        dst, src, lengths = _flatten_chunks(local, remote, sizes)
        row_ranges = [(0, 4), (0, 4)]
    for src_addr, dst_addr, length in zip(src, dst, lengths, strict=True):
        ctypes.memmove(int(dst_addr), int(src_addr), int(length))
    for original, actual in zip(source, backing, strict=True):
        expected = torch.full_like(actual, -1)
        for src_id, dst_id, (start, stop) in zip((2, 0), (1, 3), row_ranges, strict=True):
            expected[2 * dst_id, start:stop] = original[src_id, start:stop]
        assert torch.equal(actual, expected)


def pull_layout(cls=_HiSparsePullThread):
    thread = cls.__new__(cls)
    thread.layer_names = ["attention"]
    thread.transfer_stats = MooncakeKVConnectorStats()
    thread.transfer_stats_lock = threading.Lock()
    thread.tp_size = 2
    thread.pcp_size = 1
    thread.group_indices = [0]
    thread.kv_cache_config = NS(kv_cache_groups=[NS(host_resident=True, manager_cls=FullAttentionManager)])
    thread.kv_cache_specs = [NS(block_size=2, num_kv_heads=1)]
    thread.kv_caches_base_addr = [[100]]
    thread.block_lens = [[6]]
    thread.block_strides = [[6]]
    peer = NS(kv_caches_base_addr=[[1000, 2000]])
    remote = NS(
        layer_names=thread.layer_names,
        nhd_layers=(),
        block_lens=[[4, 2]],
        block_strides=[[4, 2]],
        kv_transforms={},
        metadata_by_pcp_rank={0: NS(metadata_by_tp_rank={0: peer})},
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
    groups[0] = KVCacheGroup.from_layers(
        {"source": FullAttentionManager.layer_config(make_full_spec(128))}, host_resident=True
    )
    groups[1] = KVCacheGroup.from_layers(
        {"indexer": FullAttentionManager.layer_config(_qsa_indexer_spec(1024))}, role=KVCacheGroupRole.HISPARSE_INDEXER
    )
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
    worker.kv_cache_config = NS(kv_cache_groups=[make_group(worker.kv_cache_specs[0])])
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
    "tokens,first_head_bytes,second_head_bytes,qsa_heads,token_major",
    [
        (2, 2, 1, None, False),
        (128, 512, 144, None, False),
        (128, 512, 512, 2, False),
        (128, 512, 512, 2, True),
        (7, 8, 8, 5, True),
    ],
)
@pytest.mark.parametrize("duplicate_page", [False, True])
def test_pull_reorders_split_page_before_bucket_completes(
    api_mode, tokens, first_head_bytes, second_head_bytes, qsa_heads, token_major, duplicate_page
):
    thread, remote = pull_layout(_QSAHiSparsePullThread if qsa_heads else _HiSparsePullThread)
    heads = qsa_heads or 1
    # Start with the expected token-major Host layout, then split it into P's head-major buffers.
    shape = (2, tokens, heads, first_head_bytes + second_head_bytes)
    pages = np.random.default_rng(0).integers(256, size=shape, dtype=np.uint8)
    first, second = np.split(pages, [first_head_bytes], axis=-1)
    first = first.copy() if token_major else first.swapaxes(1, 2).copy()
    second = second.copy() if token_major else second.swapaxes(1, 2).copy()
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
        block_shape = (tokens, qsa_heads, spec.head_size) if token_major else (qsa_heads, tokens, spec.head_size)
        remote.block_shapes = [[block_shape] * 2]
        remote.nhd_layers = tuple(remote.layer_names) if token_major else ()
        thread.tp_size = 1
    remote.layer_dcp_sizes = [1]
    thread.block_size_scales = remote.block_size_scales = [[1]]
    peer = remote.metadata_by_pcp_rank[0].metadata_by_tp_rank[0]
    peer.kv_caches_base_addr = [[first.ctypes.data, second.ctypes.data]]
    peer.local_ip, peer.te_rpc_port = "127.0.0.1", 9000
    thread.local_metadata = NS(local_ip="127.0.0.1", kv_transforms={})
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
        (6, 16, [8, 8], r"attention.*Host bytes=16.*Host bytes=6"),
    ],
)
def test_qsa_pull_rejects_invalid_page_layout(host_bytes, host_stride, peer_strides, error):
    thread, remote = pull_layout(_QSAHiSparsePullThread)
    spec = NS(block_size=2, num_kv_heads=1, head_size=2, dtype=torch.bfloat16)
    thread.block_lens, thread.block_strides = [[host_bytes]], [[host_stride]]
    remote.block_shapes = [[(1, 2, 2)] * 2]
    remote.block_lens, remote.block_strides = [[8, 8]], [peer_strides]
    with pytest.raises(ValueError, match=error):
        thread._host_pull_components(spec, 0, 0, [1000, 2000], remote)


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


@pytest.mark.parametrize("p_tp,d_tp,replicas", [(4, 2, [2, 3]), (2, 4, [1])])
def test_qsa_pull_unequal_tp_replicas(p_tp, d_tp, replicas):
    thread = make_thread(thread_cls=_QSAHiSparsePullThread, tp_size=d_tp, tp_rank=d_tp - 1, num_key_value_heads=2)
    thread.kv_cache_config.kv_cache_groups[0].host_resident = True
    groups, _ = thread._build_remote_transfer_layout(make_metadata_groups(tp_size=p_tp))
    assert groups[0][(0, 0)] == [replicas]


@pytest.mark.parametrize("tp,pcp,dcp", [(1, 1, 1), (3, 1, 1), (2, 2, 1), (2, 1, 2)])
def test_qsa_pull_checks_producer_topology_at_handshake(tp, pcp, dcp):
    thread = make_thread(thread_cls=_QSAHiSparsePullThread, tp_size=2, num_key_value_heads=2)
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
        make_cache_group(["source"], make_full_spec(), host_resident=True, role="hisparse_source"),
        make_cache_group(["indexer"], make_sfa_indexer_spec(), role="hisparse_indexer"),
    ]
    validate_hisparse_pd_config(NS(is_kv_consumer=True), cache)
    with pytest.raises(ValueError, match="ordinary Prefill KV"):
        validate_hisparse_pd_config(NS(is_kv_consumer=False), cache)
    source, indexer = cache.kv_cache_groups
    for dtype in (torch.int8, torch.float8_e4m3fn):
        window = SlidingWindowManager.layer_config(_packed_window_spec(dtype), sliding_window=128)
        cache.kv_cache_groups = [source, indexer, KVCacheGroup.from_layers({"loop2": window})]
        validate_hisparse_pd_config(NS(is_kv_consumer=True), cache)
    unrelated = KVCacheGroup.from_layers({"unrelated": FullAttentionManager.layer_config(make_full_spec())})
    cache.kv_cache_groups = [source, indexer, unrelated]
    with pytest.raises(ValueError, match="packed C8 window"):
        validate_hisparse_pd_config(NS(is_kv_consumer=True), cache)
    cache.kv_cache_groups = [source]
    with pytest.raises(ValueError, match="transfer groups"):
        validate_hisparse_pd_config(NS(is_kv_consumer=True), cache)


@pytest.mark.parametrize(
    "indexer,pages,dtype,scale_dtype",
    [
        (False, 1, torch.float8_e4m3fn, torch.float32),
        (True, 1, torch.int8, torch.float16),
        (True, 2, torch.float8_e4m3fn, torch.float32),
        (True, 2, torch.int8, torch.float16),
    ],
)
def test_pull_c8_pages_preserves_shared_slab_padding(indexer, pages, dtype, scale_dtype):
    thread, remote = pull_layout()
    thread.layer_names = ["layer"]
    tokens = 128
    width = 128 + scale_dtype.itemsize if indexer else C8_ROW_BYTES
    backing = torch.full((4, pages + 1, tokens * width), 255, dtype=torch.uint8)
    cache = backing[:, :pages].view(dtype)
    thread.block_size_scales = [[1]]
    if indexer:
        spec = AscendSFAIndexerCacheSpec(
            block_size=tokens * pages,
            num_kv_heads=1,
            head_size=128,
            dtype=cache.dtype,
            scale_dtype=scale_dtype,
            scale_dim=1,
            cache_sparse_li_c8=True,
        )
        caches = {"layer": cache.view(4, 1, tokens * pages, width)}
        context = {"layer": NS()}
        _bind_indexer_views(caches, {"layer": spec}, context)
        worker = _HiSparsePDWorker.__new__(_HiSparsePDWorker)
        worker._indexer_pages_per_block = {}
        worker._bind_indexer_caches(caches, [NS(role="hisparse_indexer", layer_names=["layer"])], context)
        thread.block_size_scales = [[worker._indexer_pages_per_block.get("layer", 1)] * 2]
        destination = caches["layer"]
    else:
        spec = _packed_window_spec(dtype)
        destination = (cache.view(4, tokens, 1, width),)
    layer = (
        FullAttentionManager.layer_config(spec)
        if indexer
        else SlidingWindowManager.layer_config(spec, sliding_window=tokens)
    )
    thread.kv_cache_config.kv_cache_groups = [KVCacheGroup.from_layers({"layer": layer})]
    thread.kv_cache_specs = [spec]
    thread.kv_caches_base_addr = [[part.data_ptr() for part in destination]]
    thread.block_strides = [[part.stride(0) * part.element_size() for part in destination]]
    thread.block_lens = [[part[0].numel() * part.element_size() for part in destination]]
    source = [(torch.arange(5 * size) % 251).to(torch.uint8).reshape(5, size) for size in thread.block_lens[0]]
    remote.block_lens = remote.block_strides = thread.block_lens
    peer = remote.metadata_by_pcp_rank[0].metadata_by_tp_rank[0]
    peer.kv_caches_base_addr = [[part.data_ptr() for part in source]]

    local: list[npt.NDArray[np.uint64]] = []
    peer_addrs: list[npt.NDArray[np.uint64]] = []
    sizes: list[npt.NDArray[np.uint64]] = []
    callback = thread._append_spec_transfer_addresses(
        0, 0, 0, 1, 2, 1, {(0, 0): [("r", [1, 2], [2, 4])]}, remote, local, peer_addrs, sizes
    )
    assert callback is None
    for dst, src, size in zip(*_flatten_chunks(local, peer_addrs, sizes), strict=True):
        ctypes.memmove(dst, src, size)
    expected = torch.full_like(backing, 255)
    # The read crosses a manager boundary. Leave the padding page untouched.
    expected[divmod(1, pages)] = torch.cat([part[2] for part in source])
    expected[divmod(2, pages)] = torch.cat([part[4] for part in source])
    torch.testing.assert_close(backing, expected)


@pytest.fixture
def qsa_pd_cache():
    groups = [
        KVCacheGroup.from_layers({"source": FullAttentionManager.layer_config(make_full_spec())}, host_resident=True),
        KVCacheGroup.from_layers(
            {"indexer": FullAttentionManager.layer_config(make_sfa_indexer_spec())},
            role=KVCacheGroupRole.HISPARSE_INDEXER,
        ),
        KVCacheGroup.from_layers({"ring": CircularBufferManager.layer_config(make_attention_spec())}),
        KVCacheGroup.from_layers({"gdn": MambaManager.layer_config(make_mamba_spec())}),
    ]
    return NS(kv_cache_groups=groups, host_group_ids=(0,), hisparse_host_num_blocks=4, hisparse_shared_host_pool=False)


@pytest.mark.parametrize("state", ["ring", "gdn"])
@pytest.mark.parametrize("missing", [True, False], ids=["missing", "disabled-owner"])
def test_qsa_pd_requires_all_state_owners(qsa_pd_cache, state, missing):
    groups = qsa_pd_cache.kv_cache_groups
    owner = next(group for group in groups if state in group.layer_names)
    if missing:
        groups.remove(owner)
        groups.append(KVCacheGroup.from_layers({"unrelated": FullAttentionManager.layer_config(make_full_spec())}))
        error = "raw-key ring and GDN state"
    else:
        groups.append(replace(owner, kv_cache_specs={"other": owner.kv_cache_specs[state]}, enable_kv_transfer=False))
        error = "state transfer for layer 'other'"
    with pytest.raises(ValueError, match=error):
        validate_hisparse_pd_config(NS(is_kv_consumer=True), qsa_pd_cache, qsa=True)


def test_qsa_pd_requires_ring_policy_even_with_the_same_attention_layout(qsa_pd_cache):
    ring = qsa_pd_cache.kv_cache_groups[2]
    validate_hisparse_pd_config(NS(is_kv_consumer=True), qsa_pd_cache, qsa=True)
    qsa_pd_cache.kv_cache_groups[2] = replace(ring, manager_config=FullAttentionManager.config())
    with pytest.raises(ValueError, match="raw-key ring and GDN state"):
        validate_hisparse_pd_config(NS(is_kv_consumer=True), qsa_pd_cache, qsa=True)


@pytest.mark.parametrize("has_indexer_layer", [True, False])
def test_qsa_pd_keeps_host_source_and_indexer_manager_blocks(qsa_pd_cache, has_indexer_layer):
    # The allocator exposes heads first and packs several indexer pages together.
    source = torch.empty(4, 128, 2, 16).transpose(1, 2)
    indexer = torch.empty(16, 32, 1, 8)
    manager = indexer.view(4, 1, 128, 8)[::2]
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
        kv_cache_groups=[make_cache_group([name], spec)],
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


def _push_addresses(layer, spec, requests, src, dst, sizes_p, sizes_d, strides_p, strides_d, *, scales=None, nhd=False):
    worker = _MemFabricPushWorker.__new__(_MemFabricPushWorker)
    worker.tp_size = worker.pcp_size = worker.dcp_size = 1
    worker.tp_rank = worker.pcp_rank = worker.dcp_rank = 0
    worker.kvpp_layer_owners = {}
    worker._layer_indices = {layer: 0}
    worker.layer_name_to_spec_index = {layer: 0}
    worker.kv_cache_specs = [spec]
    worker.kv_cache_config = NS(kv_cache_groups=[make_group(spec)])
    worker.vllm_config = NS(model_config=NS())
    worker.transfer_metadata = NS(
        layer_names=[layer],
        nhd_layers=(layer,) if nhd else (),
        group_indices=[0],
        cp_kv_cache_interleave_size=spec.block_size,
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
    peer = pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[0]
    src_addrs, dst_addrs, lengths = worker._build_attention_transfer_arrays(batch, 0, 0, pp, peer, spec)
    assert all(a.dtype == np.uint64 and a.flags.c_contiguous for a in (src_addrs, dst_addrs, lengths))
    return src_addrs.tolist(), dst_addrs.tolist(), lengths.tolist()


@pytest.mark.parametrize("heads", [1, 2, 4])
@pytest.mark.parametrize("start,end", [(0, 8), (1, 7), (1, 3)])
@pytest.mark.parametrize("nhd", [False, True])
def test_qsa_push_interleaves_partial_kv_rows_in_host_page(heads, start, end, nhd):
    tokens, width, padding = 4, 2, 16
    spec = replace(make_attention_spec(block_size=tokens), num_kv_heads=heads, head_size=1, head_size_v=1)
    # Reference data is token-major [page, token, head, component, byte].
    rows = np.random.default_rng(42).integers(256, size=(2, tokens, heads, 2, width), dtype=np.uint8)
    planes = [rows[:, :, :, component] for component in range(2)]
    planes = [plane.copy() if nhd else plane.swapaxes(1, 2).copy() for plane in planes]
    component_bytes = planes[0][0].nbytes
    page_bytes = rows[0].nbytes
    p_stride, d_stride = component_bytes + padding, page_bytes + padding
    src = [ctypes.create_string_buffer(b"".join(page.tobytes() + b"!" * padding for page in plane)) for plane in planes]
    dst = ctypes.create_string_buffer(b"." * (3 * d_stride))
    page_count = (end - 1) // tokens + 1
    req = _push_request(list(range(page_count)), [2, 0][:page_count], start, end)
    addresses = _push_addresses(
        "main", spec, [req], src, [dst], [component_bytes] * 2, [page_bytes], [p_stride] * 2, [d_stride], nhd=nhd
    )
    for source, target, size in zip(*addresses, strict=True):
        ctypes.memmove(target, source, size)
    expected = bytearray(b"." * (3 * d_stride))
    row_bytes = heads * 2 * width
    for token in range(start, end):
        page, row = divmod(token, tokens)
        offset = [2, 0][page] * d_stride + row * row_bytes
        expected[offset : offset + row_bytes] = rows[page, row].tobytes()
    assert dst.raw[: len(expected)] == expected


def test_qsa_push_rejects_invalid_native_layout():
    spec = replace(make_attention_spec(block_size=4), num_kv_heads=1, head_size=1, head_size_v=1)
    src = [ctypes.create_string_buffer(16)]
    dst = [ctypes.create_string_buffer(16)]
    with pytest.raises(ValueError, match="separate K and V planes for full attention"):
        _push_addresses("main", spec, [], src, dst, [16], [16], [16], [16])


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
        _PushDcpStripe(),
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


@pytest.mark.parametrize("dtype,scale_dtype", [(torch.int8, torch.float16), (torch.float8_e4m3fn, torch.float32)])
def test_push_writes_k_and_scale_across_expanded_indexer_pages(dtype, scale_dtype):
    worker = _MemFabricPushWorker.__new__(_MemFabricPushWorker)
    tokens = 128
    spec = replace(make_sfa_indexer_spec(tokens, 1), head_size=128, dtype=dtype, scale_dim=1, scale_dtype=scale_dtype)
    sizes = [128 * tokens, scale_dtype.itemsize * tokens]
    page_bytes = sum(sizes)
    source = [ctypes.create_string_buffer(bytes([33 + i]) * (3 * size)) for i, size in enumerate(sizes)]
    target = ctypes.create_string_buffer(bytes([255]) * (7 * page_bytes))
    base = ctypes.addressof(target)
    worker.transfer_metadata = NS(
        kv_caches_base_addr=[[ctypes.addressof(buf) for buf in source]],
        block_lens=[sizes],
        block_strides=[sizes],
    )
    peer = NS(block_lens=[sizes], block_strides=[[5 * page_bytes] * 2], block_size_scales=[[2, 2]])
    request = _push_request((0, 1, 2), (0, 1, 2), 127, 257)
    writes = worker._indexer_write_addresses(
        (request,), tokens, spec, 0, peer, 0, [base, base + sizes[0]], _PushDcpStripe()
    )
    for src, dst, moved in zip(writes.src_addrs, writes.dst_addrs, writes.lengths, strict=True):
        ctypes.memmove(int(dst), int(src), int(moved))
    expected = bytearray([255]) * (7 * page_bytes)
    for page, start, stop in ((0, 127, 128), (1, 0, 128), (5, 0, 1)):
        offset = page * page_bytes
        for i, size in enumerate(sizes):
            width = size // tokens
            expected[offset + start * width : offset + stop * width] = bytes([33 + i]) * ((stop - start) * width)
            offset += size
    assert target.raw[: len(expected)] == expected


def _pooled_kpool_spec(
    block_size: int = 128,
    *,
    dtype: torch.dtype = torch.int8,
    scale_dtype: torch.dtype = torch.float16,
    head_size: int = 128,
) -> AscendIndexerKPoolSpec:
    return AscendIndexerKPoolSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=head_size,
        dtype=dtype,
        scale_dim=1,
        scale_dtype=scale_dtype,
        tokens_per_state=4,
        cache_role=SparseCacheRole.INDEXER,
        state_content_bytes=head_size + scale_dtype.itemsize,
    )


def _pooled_pd_cache():
    groups = [
        make_cache_group(["source"], make_full_spec(block_size=128), host_resident=True, role="hisparse_source"),
        make_cache_group(["indexer"], _pooled_kpool_spec(2048), role="hisparse_indexer"),
        make_cache_group(
            ["tail"],
            AscendIndexerKPoolTailSpec(
                block_size=4,
                ring_capacity=9,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.float32,
                sliding_window=4,
                compress_ratio=4,
            ),
        ),
        make_cache_group(["kda"], make_mamba_spec()),
    ]
    return NS(kv_cache_groups=groups, host_group_ids=(0,), hisparse_host_num_blocks=4, hisparse_shared_host_pool=False)


def test_pooled_hisparse_pd_validation_and_state_binding():
    cache = _pooled_pd_cache()
    validate_hisparse_pd_config(NS(is_kv_consumer=True), cache)

    # Disabling KDA or tail state transfer must be rejected.
    for idx, layer in ((2, "tail"), (3, "kda")):
        bad = replace(cache.kv_cache_groups[idx], enable_kv_transfer=False)
        bad_cache = NS(
            **(
                vars(cache)
                | {"kv_cache_groups": [*cache.kv_cache_groups[:idx], bad, *cache.kv_cache_groups[idx + 1 :]]}
            )
        )
        with pytest.raises(ValueError, match=f"state transfer for layer '{layer}'"):
            validate_hisparse_pd_config(NS(is_kv_consumer=True), bad_cache)

    # Bound views for KDA and tail replace raw slab buffers while preserving KPool indexer views.
    worker = make_consumer_worker(cache, {}, qsa=False)
    indexer_views = (torch.empty(2, 512, 1, 128, dtype=torch.int8), torch.empty(2, 512, 1, 1, dtype=torch.float16))
    tail_views = (torch.empty(2, 9, 256, dtype=torch.float32),)
    kda_views = (torch.empty(2, 8, 32, dtype=torch.bfloat16), torch.empty(2, 2, 4, 4, dtype=torch.bfloat16))
    worker.vllm_config = NS(
        compilation_config=NS(
            static_forward_context={
                "tail": NS(kv_cache=tail_views),
                "kda": NS(kv_cache=kda_views),
            }
        )
    )
    source = torch.empty(4, 128, 1, 64, dtype=torch.int8)
    caches = {"source": source, "indexer": indexer_views, "tail": torch.empty(2, 64), "kda": torch.empty(2, 64)}
    worker._prepare_destination_caches(caches, {0, 1, 2, 3})
    assert caches["indexer"] is indexer_views
    assert caches["tail"] == tail_views
    assert caches["kda"] == kda_views


@pytest.mark.parametrize("p_split", [False, True], ids=["p_packed", "p_split"])
@pytest.mark.parametrize(
    "dtype,scale_dtype",
    [(torch.int8, torch.float16), (torch.float8_e4m3fn, torch.float32)],
    ids=["int8_fp16", "fp8_fp32"],
)
def test_pooled_hisparse_indexer_push_and_pull_components(p_split, dtype, scale_dtype):
    from vllm_ascend.attention.indexer_kpool import AscendIndexerKPoolBackend

    # 8-token kernel page -> 2 pooled states; D packs 2 pages (16 tokens, 4 states) per block.
    head_size = 8
    spec = _pooled_kpool_spec(block_size=8, dtype=dtype, scale_dtype=scale_dtype, head_size=head_size)
    key_page = 2 * head_size * dtype.itemsize
    scale_page = 2 * scale_dtype.itemsize
    page_bytes = key_page + scale_page
    d_block_bytes = 2 * page_bytes
    d_stride = d_block_bytes + 32

    cache = NS(
        kv_cache_groups=[
            make_cache_group(["source"], make_full_spec(block_size=8), host_resident=True, role="hisparse_source"),
            make_cache_group(
                ["indexer"],
                _pooled_kpool_spec(16, dtype=dtype, scale_dtype=scale_dtype, head_size=head_size),
                role="hisparse_indexer",
            ),
        ],
        host_group_ids=(0,),
        hisparse_host_num_blocks=4,
        hisparse_shared_host_pool=False,
    )
    consumer = make_consumer_worker(
        cache, {"indexer": NS(get_attn_backend=lambda: AscendIndexerKPoolBackend)}, qsa=False
    )
    consumer.xfer_handshake_metadata = make_transfer_metadata(
        layer_names=["indexer"],
        group_indices=[1],
        layer_block_sizes=[16],
        block_lens=[[d_block_bytes]],
        block_strides=[[d_stride]],
    )
    consumer._set_host_handshake_layout()
    layout = consumer.xfer_handshake_metadata
    assert layout.block_size_scales == [[2]]

    p_ids, d_ids = [0, 1, 2], [3, 4, 1]
    if p_split:
        p_key_buf = ctypes.create_string_buffer(3 * (key_page + 8))
        p_scale_buf = ctypes.create_string_buffer(3 * (scale_page + 4))
        p_bufs = [p_key_buf, p_scale_buf]
        p_lens = [key_page, scale_page]
        p_strides = [key_page + 8, scale_page + 4]
    else:
        p_buf = ctypes.create_string_buffer(3 * (page_bytes + 16))
        p_bufs = [p_buf]
        p_lens = [page_bytes]
        p_strides = [page_bytes + 16]
    d_buf = ctypes.create_string_buffer(3 * d_stride)
    d_base = ctypes.addressof(d_buf)

    req = _push_request(p_ids, d_ids, 0, len(p_ids) * spec.block_size)
    writes = _push_addresses(
        "indexer", spec, [req], p_bufs, [d_buf], p_lens, [d_block_bytes], p_strides, [d_stride], scales=[[2]]
    )

    p_bases = [ctypes.addressof(b) for b in p_bufs]
    expected_src_k = [p_bases[0] + i * p_strides[0] for i in p_ids]
    expected_src_s = (
        [p_bases[1] + i * p_strides[1] for i in p_ids]
        if p_split
        else [p_bases[0] + key_page + i * p_strides[0] for i in p_ids]
    )
    expected_dst_k = [d_base + (p // 2) * d_stride + (p % 2) * key_page for p in d_ids]
    expected_dst_s = [d_base + (p // 2) * d_stride + 2 * key_page + (p % 2) * scale_page for p in d_ids]
    expected = (
        expected_src_k + expected_src_s,
        expected_dst_k + expected_dst_s,
        [key_page] * 3 + [scale_page] * 3,
    )
    assert writes == expected

    producer = make_pp_metadata(block_lens=[p_lens], block_strides=[p_strides], tp_base_addrs={0: [p_bases]})
    pull = make_thread(
        thread_cls=_HiSparsePullThread,
        kv_cache_specs=[replace(spec, block_size=16)],
        layer_block_sizes=[16],
        block_size_scales=[[2]],
        block_lens=[[d_block_bytes]],
        block_strides=[[d_stride]],
        kv_caches_base_addr=[[d_base]],
    )
    local_chunks: list[npt.NDArray[np.uint64]] = []
    remote_chunks: list[npt.NDArray[np.uint64]] = []
    len_chunks: list[npt.NDArray[np.uint64]] = []
    pull._append_spec_transfer_addresses(
        0, 0, 0, 1, 1, 1, {(0, 0): [("r", d_ids, p_ids)]}, producer, local_chunks, remote_chunks, len_chunks
    )
    assert _flatten_chunks(remote_chunks, local_chunks, len_chunks) == expected
