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
    _HiSparsePDWorker,
    _HiSparsePullThread,
    _MemFabricPushWorker,
    validate_hisparse_pd_config,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import transport
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullConnectorWorker
from vllm_ascend.distributed.kv_transfer.utils.utils import concat_uint64_chunks

from .helpers import make_full_spec, make_metadata_groups, make_pp_metadata, make_sfa_indexer_spec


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


class TestHiSparseDCPPull:
    BLOCK_SIZE = 128
    NOPE_PAGE_BYTES = 2 * BLOCK_SIZE
    ROPE_PAGE_BYTES = BLOCK_SIZE
    HOST_PAGE_BYTES = NOPE_PAGE_BYTES + ROPE_PAGE_BYTES
    INDEXER_PAGE_BYTES = 16 * BLOCK_SIZE
    P_MAIN_BLOCK_IDS = (1, 2)
    P_INDEXER_BLOCK_IDS = (3, 5)

    @pytest.mark.parametrize("dcp_size", [2, 3], ids=["dcp2", "dcp3"])
    @pytest.mark.parametrize("num_main_layers", [1, 3])
    @pytest.mark.parametrize("cached_pages", [0, 1])
    def test_hisparse_pull_from_dcp_producer(self, dcp_size, num_main_layers, cached_pages):
        # One full stripe per P rank, then a single token at the start of the next rank-0 page.
        num_pages = dcp_size + 1
        prompt_tokens = dcp_size * self.BLOCK_SIZE + 1
        cached_tokens = cached_pages * self.BLOCK_SIZE
        host_layers = [f"layer.{i}.main" for i in range(num_main_layers)]
        local_blocks = (list(range(1, num_pages + 1)), list(range(num_pages + 1, 2 * num_pages + 1)))
        host = [bytearray((num_pages + 1) * self.HOST_PAGE_BYTES) for _ in host_layers]
        indexer = bytearray((2 * num_pages + 1) * self.INDEXER_PAGE_BYTES)
        destinations = [*host, indexer]

        # Different Main markers expose page and layer swaps; all Indexer replicas are identical.
        main_markers = [
            [(11 + 40 * layer + page, 21 + 40 * layer + page) for page in range(num_pages)]
            for layer in range(num_main_layers)
        ]
        indexer_markers = list(range(31, 31 + num_pages))
        handshake, remote_buffers = self._make_prefill(dcp_size, host_layers, main_markers, indexer_markers)
        thread = self._make_decode_thread(host_layers, destinations)
        request = ReqMeta(
            local_block_ids=tuple(group[cached_pages:] for group in local_blocks),
            local_num_prompt_tokens=prompt_tokens,
            num_external_tokens=prompt_tokens - cached_tokens,
            num_computed_tokens=cached_tokens,
            remote_block_ids=(list(self.P_MAIN_BLOCK_IDS), list(self.P_INDEXER_BLOCK_IDS)),
            remote_host=handshake.scheduler_host,
            remote_port=handshake.scheduler_port,
            remote_engine_id=handshake.engine_id,
            remote_request_id="prefill",
            remote_num_prompt_tokens=prompt_tokens,
            local_full_block_ids=local_blocks,
        )

        main_read_sessions, indexer_bytes_by_session = self._pull(
            thread, handshake, request, remote_buffers, destinations
        )

        for destination, markers in zip(host, main_markers, strict=True):
            expected = b"".join(bytes((nope, nope, rope)) * self.BLOCK_SIZE for nope, rope in markers[cached_pages:])
            assert destination == bytes((1 + cached_pages) * self.HOST_PAGE_BYTES) + expected
        expected_indexer = self._pack_pages(self.INDEXER_PAGE_BYTES, indexer_markers[cached_pages:])
        assert indexer == bytes((num_pages + 1 + cached_pages) * self.INDEXER_PAGE_BYTES) + expected_indexer
        # Identical Indexer replicas would hide duplicate READs in the final bytes.
        assert len(main_read_sessions) == dcp_size
        assert len(indexer_bytes_by_session) == 1
        assert sum(indexer_bytes_by_session.values()) == len(expected_indexer)

    @staticmethod
    def _pack_pages(page_bytes, markers):
        return b"".join(bytes((marker,)) * page_bytes for marker in markers)

    def _make_prefill(self, dcp_size, host_layers, main_markers, indexer_markers):
        block_size = self.BLOCK_SIZE
        first_indexer_block, tail_indexer_block = self.P_INDEXER_BLOCK_IDS
        # Each Indexer scheduler block expands to dcp_size physical pages on every P rank.
        indexer_slots = [0] * ((tail_indexer_block + 1) * dcp_size)
        indexer_slots[first_indexer_block * dcp_size : (first_indexer_block + 1) * dcp_size] = indexer_markers[:-1]
        indexer_slots[tail_indexer_block * dcp_size] = indexer_markers[-1]
        indexer_data = self._pack_pages(self.INDEXER_PAGE_BYTES, indexer_slots)

        first_main_block, tail_main_block = self.P_MAIN_BLOCK_IDS
        remote_buffers = []
        for rank in range(dcp_size):
            # P publishes the Indexer first and Main layers in reverse order.
            layers = [[ctypes.create_string_buffer(indexer_data)]]
            for markers in reversed(main_markers):
                slots = [(0, 0)] * (tail_main_block + 1)
                slots[first_main_block] = markers[rank]
                if rank == 0:
                    slots[tail_main_block] = markers[-1]
                nope, rope = zip(*slots, strict=True)
                layers.append(
                    [
                        ctypes.create_string_buffer(self._pack_pages(self.NOPE_PAGE_BYTES, nope)),
                        ctypes.create_string_buffer(self._pack_pages(self.ROPE_PAGE_BYTES, rope)),
                    ]
                )
            remote_buffers.append(layers)

        num_layers = len(host_layers)
        page_bytes = [[self.INDEXER_PAGE_BYTES]] + [[self.NOPE_PAGE_BYTES, self.ROPE_PAGE_BYTES]] * num_layers
        remote = replace(
            make_pp_metadata(
                layer_names=["indexer", *reversed(host_layers)],
                layer_block_sizes=[dcp_size * block_size] + [block_size] * num_layers,
                block_size_scales=[[dcp_size]] + [[1, 1]] * num_layers,
                block_lens=page_bytes,
                block_strides=page_bytes,
                tp_base_addrs={
                    rank: [list(map(ctypes.addressof, layer)) for layer in buffers]
                    for rank, buffers in enumerate(remote_buffers)
                },
            ),
            block_size=block_size,
            group_indices=[1] + [0] * num_layers,
            cp_kv_cache_interleave_size=block_size,
            indexer_replication_sizes=[dcp_size] + [0] * num_layers,
        )
        return replace(make_metadata_groups(tp_size=dcp_size, pp_metadata=remote), dcp_size=dcp_size), remote_buffers

    def _make_decode_thread(self, host_layers, destinations):
        block_size = self.BLOCK_SIZE
        thread, _ = pull_layout()
        thread.tp_rank = thread.dcp_rank = 0
        thread.dcp_size = 1
        thread.layer_names = [*host_layers, "indexer"]
        thread.group_indices = thread.spec_indices = [0] * len(host_layers) + [1]
        thread.layer_block_sizes = [block_size] * len(destinations)
        thread.kv_cache_specs = [
            MLAAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=3, dtype=torch.uint8),
            make_sfa_indexer_spec(block_size, replication_size=1),
        ]
        thread.kv_cache_config.kv_cache_groups.append(NS(host_resident=False))
        thread.local_metadata = NS(local_ip="127.0.0.1")
        thread.kv_caches_base_addr = [[ctypes.addressof(ctypes.c_char.from_buffer(buf))] for buf in destinations]
        thread.block_lens = thread.block_strides = [[self.HOST_PAGE_BYTES]] * len(host_layers) + [
            [self.INDEXER_PAGE_BYTES]
        ]
        thread.block_size_scales = [[1]] * len(destinations)
        return thread

    @staticmethod
    def _pull(thread, handshake, request, remote_buffers, destinations):
        remote = handshake.metadata_by_pp_rank[0]
        rank_groups, layer_pairs = thread._build_remote_transfer_layout(handshake)
        buckets, _ = thread._build_transfer_block_buckets(
            remote, layer_pairs[0], rank_groups[0], handshake.pcp_size, handshake.dcp_size, {"decode": request}, {}
        )
        local_ranges = [
            (base, base + len(buf)) for (base,), buf in zip(thread.kv_caches_base_addr, destinations, strict=True)
        ]
        peers = remote.metadata_by_pcp_rank[0].metadata_by_tp_rank
        remote_ranges = {
            f"{peers[rank].local_ip}:{peers[rank].te_rpc_port}": [
                (ctypes.addressof(buf), ctypes.addressof(buf) + len(buf) - 1) for layer in buffers for buf in layer
            ]
            for rank, buffers in enumerate(remote_buffers)
        }
        indexer_start, indexer_end = local_ranges[-1]
        main_read_sessions: set[str] = set()
        indexer_bytes_by_session: dict[str, int] = {}

        def read(session, local_ptrs, remote_ptrs, lengths):
            peer_ranges = remote_ranges[session]
            for dst, src, length in zip(local_ptrs, remote_ptrs, lengths, strict=True):
                assert any(start <= dst < dst + length <= end for start, end in local_ranges)
                assert any(start <= src < src + length <= end for start, end in peer_ranges)
                if indexer_start <= dst < indexer_end:
                    indexer_bytes_by_session[session] = indexer_bytes_by_session.get(session, 0) + length
                else:
                    main_read_sessions.add(session)
                ctypes.memmove(dst, src, length)
            return 0

        thread.engine = NS(batch_transfer_sync_read=read)
        for (pcp_rank, tp_rank), bucket in buckets.items():
            thread._execute_tp_transfer_bucket(
                0, pcp_rank, tp_rank, handshake.pcp_size, handshake.tp_size, handshake.dcp_size, remote, bucket
            )
        return main_read_sessions, indexer_bytes_by_session


def test_dcp_pull_rejects_subpage_host_mapping():
    thread, remote = pull_layout()
    thread.dcp_size = 1
    thread.block_size_scales = [[2]]
    with pytest.raises(ValueError, match="one kernel block per Host Source page"):
        thread._append_spec_transfer_addresses(0, 0, 0, 1, 2, 2, {(0, 0): [("r", [1], [1])]}, remote, [], [], [])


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


def test_pull_rejects_decode_dcp_from_dcp_producer():
    thread, remote = pull_layout()
    thread.dcp_size = 2
    with pytest.raises(ValueError, match="HiSparse Pull from a DCP producer requires D DCP=1"):
        thread._append_spec_transfer_addresses(0, 0, 0, 1, 2, 2, {}, remote, [], [], [])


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
    req = NS(local_block_ids=(1, 0), remote_block_ids=(2, 1), start_token=2, end_token=5)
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
