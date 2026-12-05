# SPDX-License-Identifier: Apache-2.0
"""Mooncake Pull from P DCP to D HiSparse, from cache registration through DONE/ACK.

CPU tensors stand in for the model's caches. The connector uses its real
handshake and completion protocol on a private IPC socket, and READ copies
registered addresses in process. No model forward, device DMA, or NPU kernels.
"""

import ctypes
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, replace
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from typing import Literal, cast

import pytest
import torch
import zmq
from vllm.config import KVTransferConfig, VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupRole, KVCacheTensor, MLAAttentionSpec
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import _HiSparsePDWorker, _HiSparsePullThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_scheduler, pull_scheduler, pull_worker, transport
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import MooncakePullConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import _MemFabricPullWorker

from .helpers import make_request, make_sfa_indexer_spec

B = 128
NOPE_WIDTH = 2
ROPE_WIDTH = 1
MAIN_SPEC = MLAAttentionSpec(block_size=B, num_kv_heads=1, head_size=NOPE_WIDTH + ROPE_WIDTH, dtype=torch.uint8)
INDEXER = "indexer"
DEVICE_BLOCKS = 8
HOST_BLOCKS = 2 * DEVICE_BLOCKS
P_MAIN_BLOCKS = (5, 2, 6)
P_INDEXER_BLOCKS = (3, 1, 7)
D_MAIN_BLOCKS = (9, 2, 11, 4, 13, 1)
D_INDEXER_BLOCKS = (5, 1, 7, 3, 2, 6)
UNWRITTEN = 255
CACHED_PREFIX = 254
LOCALHOST = "127.0.0.1"
P_REQUEST = "prefill"
D_REQUEST = "decode"


@dataclass(frozen=True)
class PullCase:
    dcp_size: int
    prompt_tokens: int
    cached_pages: int = 0
    main_layers: int = 1
    packed_main: bool = False
    indexer_layout: Literal["unquantized", "split-to-packed", "packed-to-packed"] = "unquantized"
    pull_mode: Literal["request", "batch"] = "request"

    @property
    def pages(self) -> int:
        return cdiv(self.prompt_tokens, B)


@pytest.mark.usefixtures("cpu_control")
class TestHiSparseDCPPull:
    @pytest.mark.parametrize(
        "case",
        [
            pytest.param(PullCase(2, 2 * B + 1), id="dcp2-single-token-tail"),
            pytest.param(PullCase(2, 2 * B + 1, cached_pages=1), id="dcp2-single-token-tail-with-prefix"),
            pytest.param(PullCase(2, 2 * B + 1, main_layers=3), id="dcp2-multilayer-single-token-tail"),
            pytest.param(PullCase(2, 2 * B + 1, cached_pages=1, main_layers=3), id="dcp2-multilayer-tail-with-prefix"),
            pytest.param(PullCase(3, 3 * B + 1), id="dcp3-single-token-tail"),
            pytest.param(PullCase(3, 3 * B + 1, cached_pages=1), id="dcp3-single-token-tail-with-prefix"),
            pytest.param(PullCase(3, 3 * B + 1, main_layers=3), id="dcp3-multilayer-single-token-tail"),
            pytest.param(PullCase(3, 3 * B + 1, cached_pages=1, main_layers=3), id="dcp3-multilayer-tail-with-prefix"),
            pytest.param(PullCase(2, 4 * B, cached_pages=2, pull_mode="batch"), id="aligned-prefix-after-wrap"),
            pytest.param(PullCase(2, 5 * B + 17, cached_pages=1), id="dcp2-three-rounds-partial-tail"),
            pytest.param(PullCase(3, 3 * B + 1, cached_pages=3), id="dcp3-prefix-leaves-only-tail"),
            pytest.param(PullCase(3, B + 2), id="dcp3-short-partial-tail-idle-rank"),
            pytest.param(PullCase(2, 1), id="dcp2-single-token-prompt"),
            pytest.param(PullCase(2, B), id="dcp2-aligned-single-page"),
            pytest.param(
                PullCase(2, 2 * B + 1, packed_main=True, indexer_layout="split-to-packed"),
                id="packed-main-c8-indexer-split-to-packed",
            ),
            pytest.param(
                PullCase(3, 3 * B + 2, cached_pages=1, indexer_layout="packed-to-packed"),
                id="c8-indexer-packed-to-packed-with-prefix",
            ),
        ],
    )
    def test_hisparse_pull_from_dcp_producer(self, case: PullCase, monkeypatch: pytest.MonkeyPatch) -> None:
        caches, payloads, engine, result = _run_pull(case, monkeypatch)
        assert result.finished_recving == {D_REQUEST}
        assert not result.failed_recving
        _assert_destination_bytes(case, caches, payloads)
        _assert_read_routing(case, caches, engine)

    @pytest.mark.parametrize("pull_mode", ["request", "batch"])
    def test_read_failure_on_one_prefill_rank(
        self, pull_mode: Literal["request", "batch"], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        failed_rank = 1
        case = PullCase(2, 2 * B + 1, pull_mode=pull_mode)
        caches, payloads, engine, result = _run_pull(case, monkeypatch, failed_rank)
        assert result.finished_recving == result.failed_recving == {D_REQUEST}
        assert engine.failures == [_session(failed_rank)]
        assert {session for session, _, _ in engine.reads} == {_session(0)}
        main = caches["layer.0.main"][0]
        assert torch.all(main[D_MAIN_BLOCKS[failed_rank]] == UNWRITTEN)
        assert torch.equal(main[[D_MAIN_BLOCKS[0], D_MAIN_BLOCKS[2]]], payloads["layer.0.main"][0][[0, 2]])

    def test_literal_golden_p_dcp_to_d_hisparse_bytes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Small self-contained case for manual review:
        # B=2, DCP=2, prompt=5 tokens (3 pages: 0, 1, 2), cached_pages=1 (page 0).
        # P rank 0 owns pages 0 (block 5) and 2 (block 2); P rank 1 owns page 1 (block 5).
        # D Host receives pages 1 and 2 into blocks 2 and 11, reordered from [NoPE, RoPE] to [NoPE_t, RoPE_t].
        tokens_per_page = 2
        main_spec = MLAAttentionSpec(
            block_size=tokens_per_page, num_kv_heads=1, head_size=NOPE_WIDTH + ROPE_WIDTH, dtype=torch.uint8
        )
        d_indexer_spec = make_sfa_indexer_spec(tokens_per_page, replication_size=1)
        p_indexer_spec = replace(d_indexer_spec, sfa_dcp_replicated_indexer_size=2)

        p0_nope = torch.full((DEVICE_BLOCKS, tokens_per_page, 1, NOPE_WIDTH), UNWRITTEN, dtype=torch.uint8)
        p0_rope = torch.full((DEVICE_BLOCKS, tokens_per_page, 1, ROPE_WIDTH), UNWRITTEN, dtype=torch.uint8)
        p1_nope = torch.full((DEVICE_BLOCKS, tokens_per_page, 1, NOPE_WIDTH), UNWRITTEN, dtype=torch.uint8)
        p1_rope = torch.full((DEVICE_BLOCKS, tokens_per_page, 1, ROPE_WIDTH), UNWRITTEN, dtype=torch.uint8)
        # Page 0 on P rank 0 block 5 (cached on D, must not be read)
        p0_nope[5] = torch.tensor([[[1, 2]], [[3, 4]]], dtype=torch.uint8)
        p0_rope[5] = torch.tensor([[[10]], [[11]]], dtype=torch.uint8)
        # Page 2 (single-token tail page) on P rank 0 block 2 -> D Host block 11
        p0_nope[2] = torch.tensor([[[41, 42]], [[43, 44]]], dtype=torch.uint8)
        p0_rope[2] = torch.tensor([[[50]], [[51]]], dtype=torch.uint8)
        # Page 1 on P rank 1 block 5 -> D Host block 2
        p1_nope[5] = torch.tensor([[[21, 22]], [[23, 24]]], dtype=torch.uint8)
        p1_rope[5] = torch.tensor([[[30]], [[31]]], dtype=torch.uint8)

        # Replicated SFA Indexer on both P ranks: logical block 3 -> physical pages 6, 7; block 1 -> physical page 2.
        idx_page0 = torch.full((tokens_per_page, 1, d_indexer_spec.head_size), 100, dtype=d_indexer_spec.dtype)
        idx_page1 = torch.full((tokens_per_page, 1, d_indexer_spec.head_size), 101, dtype=d_indexer_spec.dtype)
        idx_page2 = torch.full((tokens_per_page, 1, d_indexer_spec.head_size), 102, dtype=d_indexer_spec.dtype)
        p_indexers = []
        for _ in range(2):
            idx = torch.zeros((DEVICE_BLOCKS * 2, tokens_per_page, 1, d_indexer_spec.head_size), dtype=d_indexer_spec.dtype)
            idx[6] = idx_page0
            idx[7] = idx_page1
            idx[2] = idx_page2
            p_indexers.append(idx)

        sources = [
            {INDEXER: [p_indexers[0]], "layer.0.main": [p0_nope, p0_rope]},
            {INDEXER: [p_indexers[1]], "layer.0.main": [p1_nope, p1_rope]},
        ]
        d_main = torch.full((HOST_BLOCKS, tokens_per_page, 1, NOPE_WIDTH + ROPE_WIDTH), UNWRITTEN, dtype=torch.uint8)
        d_indexer = torch.zeros((DEVICE_BLOCKS, tokens_per_page, 1, d_indexer_spec.head_size), dtype=d_indexer_spec.dtype)
        d_main[9] = CACHED_PREFIX
        d_indexer[5] = CACHED_PREFIX
        destinations = {"layer.0.main": [d_main], INDEXER: [d_indexer]}

        blocks = KVCacheBlocks(
            (
                [
                    KVCacheBlock(9, block_hash=BlockHashWithGroupId(b"cached")),
                    KVCacheBlock(2, block_hash=None),
                    KVCacheBlock(11, block_hash=None),
                ],
                [
                    KVCacheBlock(5, block_hash=BlockHashWithGroupId(b"cached")),
                    KVCacheBlock(1, block_hash=None),
                    KVCacheBlock(7, block_hash=None),
                ],
            )
        )
        case = PullCase(dcp_size=2, prompt_tokens=5, cached_pages=1)
        p_config = _cache_config(
            sources[0],
            [KVCacheGroupSpec([INDEXER], p_indexer_spec), KVCacheGroupSpec(["layer.0.main"], main_spec)],
        )
        d_config = _cache_config(
            destinations,
            [
                KVCacheGroupSpec(["layer.0.main"], main_spec, host_resident=True),
                KVCacheGroupSpec([INDEXER], d_indexer_spec, role=KVCacheGroupRole.HISPARSE_INDEXER),
            ],
            decode=True,
        )
        monkeypatch.setattr(f"{__name__}.B", tokens_per_page)
        engine = _CpuReads(None)
        with ExitStack() as cleanup:
            producer = _new_scheduler(p_config, case)
            cleanup.callback(producer.shutdown)
            peers = [
                _register_worker(producer, caches, engine, monkeypatch, rank=rank)
                for rank, caches in enumerate(sources)
            ]
            producer.set_xfer_handshake_metadata_from_workers(
                {rank: peer.get_handshake_metadata() for rank, peer in enumerate(peers)}
            )
            consumer = _new_scheduler(d_config, case, decode=True)
            cleanup.callback(consumer.shutdown)
            worker = _register_worker(consumer, destinations, engine, monkeypatch)
            result = _handoff(case, producer, consumer, worker, blocks)

        assert result.finished_recving == {D_REQUEST}
        assert not result.failed_recving
        assert torch.all(d_main[9] == CACHED_PREFIX)
        assert torch.all(d_main[0] == UNWRITTEN)
        assert torch.equal(d_main[2], torch.tensor([[[21, 22, 30]], [[23, 24, 31]]], dtype=torch.uint8))
        assert torch.equal(d_main[11], torch.tensor([[[41, 42, 50]], [[43, 44, 51]]], dtype=torch.uint8))
        assert torch.all(d_indexer[5] == CACHED_PREFIX)
        assert torch.equal(d_indexer[1], idx_page1)
        assert torch.equal(d_indexer[7], idx_page2)



def _assert_destination_bytes(case, caches, payloads):
    for layer, parts in caches.items():
        block_ids = D_INDEXER_BLOCKS if layer == INDEXER else D_MAIN_BLOCKS
        for component, (part, payload) in enumerate(zip(parts, payloads[layer], strict=True)):
            raw = part.view(torch.uint8)
            expected = torch.full_like(raw, UNWRITTEN)
            expected[list(block_ids[: case.cached_pages])] = CACHED_PREFIX
            expected[list(block_ids[case.cached_pages : case.pages])] = payload.view(torch.uint8)[case.cached_pages :]
            assert torch.equal(raw, expected), (layer, component)


def _assert_read_routing(case, caches, engine):
    indexer_regions = {_storage_range(part) for part in caches[INDEXER]}
    indexer_bytes: Counter[str] = Counter()
    main_bytes: Counter[str] = Counter()
    for session, dst, size in engine.reads:
        counts = indexer_bytes if _contains(indexer_regions, dst, size) else main_bytes
        counts[session] += size

    # Exact byte counts catch redundant reads that leave the right contents.
    main_page_bytes = case.main_layers * MAIN_SPEC.page_size_bytes
    misses = range(case.cached_pages, case.pages)
    pages_by_session = Counter(_session(page % case.dcp_size) for page in misses)
    assert main_bytes == {session: count * main_page_bytes for session, count in pages_by_session.items()}
    assert len(indexer_bytes) == 1
    assert sum(indexer_bytes.values()) == len(misses) * sum(part[0].nbytes for part in caches[INDEXER])


class _CpuReads:
    def __init__(self, failed_session: str | None):
        self.failed_session = failed_session
        self.regions: dict[str, set[tuple[int, int]]] = {}
        self.reads: list[tuple[str, int, int]] = []
        self.failures: list[str] = []

    def register_peer(self, worker, caches, monkeypatch):
        session = f"{worker.side_channel_host}:{worker.te_rpc_port}"
        storage = {_storage_range(part) for parts in caches.values() for part in parts}

        def register(ptrs, lengths):
            regions = {(ptr, ptr + size) for ptr, size in zip(ptrs, lengths, strict=True)}
            assert all(_contains(storage, start, end - start) for start, end in regions)
            self.regions[session] = regions

        with monkeypatch.context() as patch:
            patch.setattr(transport, "global_memfabric_te", NS(register_buffer=register))
            worker.register_kv_caches(caches)

    def batch_transfer_sync_read(self, session, destinations, sources, lengths):
        descriptors = list(zip(destinations, sources, lengths, strict=True))
        for dst, src, size in descriptors:
            assert _contains(self.regions[_session(None)], dst, size)
            assert _contains(self.regions[session], src, size)
        if session == self.failed_session:
            self.failures.append(session)
            return -1
        for dst, src, size in descriptors:
            ctypes.memmove(dst, src, size)
            self.reads.append((session, dst, size))
        return 0


def _storage_range(tensor):
    storage = tensor.untyped_storage()
    return storage.data_ptr(), storage.data_ptr() + storage.nbytes()


def _contains(regions, address, size):
    return any(start <= address < address + size <= end for start, end in regions)


def _session(rank: int | None) -> str:
    return f"{LOCALHOST}:{9000 + rank if rank is not None else 9100}"


def _allocate_planes(pages, planes, *, packed=False):
    if not packed:
        return [
            torch.full((pages, B, 1, width * dtype.itemsize), UNWRITTEN, dtype=torch.uint8).view(dtype)
            for width, dtype in planes
        ]
    sizes = [B * width * dtype.itemsize for width, dtype in planes]
    backing = torch.full((pages, sum(sizes)), UNWRITTEN, dtype=torch.uint8)
    views = []
    offset = 0
    for (width, dtype), size in zip(planes, sizes, strict=True):
        views.append(backing[:, offset : offset + size].view(dtype).view(pages, B, 1, width))
        offset += size
    return views


def _payloads(case, layers, indexer_planes):
    payloads = {layer: _allocate_planes(case.pages, [(MAIN_SPEC.head_size, MAIN_SPEC.dtype)]) for layer in layers}
    payloads[INDEXER] = _allocate_planes(case.pages, indexer_planes)
    # Distinct layers, pages, rows and components expose more than a rank swap.
    for layer_number, parts in enumerate(payloads.values()):
        for component, tensor in enumerate(parts):
            raw = tensor.view(torch.uint8)
            values = torch.arange(raw.numel(), dtype=torch.int32).view(raw.shape)
            raw.copy_(values.add_(37 * layer_number + 101 * component).remainder_(251).add_(1))
    return payloads


def _write_pages(dst, block_ids, src):
    for target, values in zip(dst, src, strict=True):
        target.view(torch.uint8)[list(block_ids)] = values.view(torch.uint8)


def _producer_caches(case, layers, payloads, indexer_planes, rank):
    indexer = _allocate_planes(
        DEVICE_BLOCKS * case.dcp_size, indexer_planes, packed=case.indexer_layout == "packed-to-packed"
    )
    # Each producer rank has every Indexer page, but a scheduler block spans
    # dcp_size consecutive physical pages in that replica's block table.
    indexer_ids = [block * case.dcp_size + page for block in P_INDEXER_BLOCKS for page in range(case.dcp_size)]
    _write_pages(indexer, indexer_ids[: case.pages], payloads[INDEXER])
    caches = {INDEXER: indexer}
    for layer in reversed(layers):
        parts = _allocate_planes(
            DEVICE_BLOCKS, [(NOPE_WIDTH, MAIN_SPEC.dtype), (ROPE_WIDTH, MAIN_SPEC.dtype)], packed=case.packed_main
        )
        stripes = payloads[layer][0][rank :: case.dcp_size]
        _write_pages(parts, P_MAIN_BLOCKS[: len(stripes)], [stripes[..., :NOPE_WIDTH], stripes[..., NOPE_WIDTH:]])
        caches[layer] = parts
    return caches


def _cache_config(caches, groups, *, decode=False):
    host_layers = {layer for group in groups if group.host_resident for layer in group.layer_names}
    tensors = []
    for layer, parts in caches.items():
        host_resident = layer in host_layers
        size = sum(part.nbytes for part in parts)
        tensors.append(
            KVCacheTensor(
                size=size,
                layers=[layer],
                layer_stride=size,
                block_stride=size // (HOST_BLOCKS if host_resident else DEVICE_BLOCKS),
                host_resident=host_resident,
            )
        )
    return KVCacheConfig(
        num_blocks=DEVICE_BLOCKS,
        hisparse_host_num_blocks=HOST_BLOCKS if decode else None,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
    )


def _register_worker(scheduler, caches, engine, monkeypatch, *, rank=None):
    decode = rank is None
    cls = _HiSparsePDWorker if decode else _MemFabricPullWorker
    worker = cls.__new__(cls)
    worker.vllm_config = scheduler.vllm_config
    worker.kv_transfer_config = scheduler.kv_transfer_config
    worker.kv_cache_config = scheduler.kv_cache_config
    worker.ascend_config = scheduler.ascend_config
    worker.engine_id = scheduler.engine_id
    worker.block_size = B
    worker.tp_rank = worker.dcp_rank = rank if rank is not None else 0
    worker.tp_size, worker.dcp_size = scheduler.tp_size, scheduler.dcp_size
    worker.dp_rank = worker.pp_rank = worker.pcp_rank = 0
    worker.dp_size = worker.pp_size = worker.pcp_size = 1
    worker.side_channel_host, port = _session(rank).split(":")
    worker.te_rpc_port = worker.handshake_port = int(port)
    worker.engine = engine
    engine.register_peer(worker, caches, monkeypatch)
    return worker


def _new_scheduler(config, case, *, decode=False):
    cp_size = 1 if decode else case.dcp_size
    role = "kv_consumer" if decode else "kv_producer"
    engine_id = "engine-d" if decode else "engine-p"
    vllm_config = NS(
        cache_config=NS(block_size=B),
        compilation_config=NS(static_forward_context={INDEXER: NS()}),
        model_config=NS(
            is_deepseek_mla=True,
            hf_config=NS(),
            hf_text_config=NS(kv_lora_rank=NOPE_WIDTH, qk_rope_head_dim=ROPE_WIDTH),
        ),
        parallel_config=NS(
            tensor_parallel_size=cp_size,
            decode_context_parallel_size=cp_size,
            prefill_context_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            data_parallel_index=0,
            cp_kv_cache_interleave_size=B,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MooncakeConnectorV2",
            kv_role=role,
            engine_id=engine_id,
            kv_connector_extra_config={"transfer_backend": "memfabric", "pull_transfer_mode": case.pull_mode},
        ),
        speculative_config=None,
    )
    return MooncakePullConnectorScheduler(cast(VllmConfig, vllm_config), engine_id, config)


@pytest.fixture
def cpu_control(monkeypatch):
    def ready_without_running(thread):
        thread.ready_event.set()

    # Only the P control loop runs in a background thread. Drive D's receive
    # and DONE processing explicitly, with no periodic heartbeat traffic.
    monkeypatch.setattr(base_scheduler, "init_ascend_config", lambda _config: None)
    monkeypatch.setattr(base_scheduler, "get_ascend_config", lambda: NS(kvpp_config=NS(size=1)))
    monkeypatch.setattr(base_scheduler, "get_ip", lambda: LOCALHOST)
    monkeypatch.setattr("torch.npu.set_device", lambda _device: None)
    monkeypatch.setattr("torch.npu.current_device", lambda: 0)
    monkeypatch.setattr(_HiSparsePullThread, "start", ready_without_running)
    monkeypatch.setattr(_HiSparsePullThread, "is_alive", lambda thread: thread.ready_event.is_set())
    monkeypatch.setattr(pull_scheduler.MooncakeSchedulerRecvingThread, "start", ready_without_running)
    monkeypatch.setattr(pull_scheduler.MooncakeHeartbeatThread, "start", lambda _thread: None)
    with TemporaryDirectory(prefix="mc-pull-") as directory:
        for module in (pull_scheduler, pull_worker):
            monkeypatch.setattr(module, "make_zmq_path", lambda *_: f"ipc://{directory}/control")
        yield


def _decode_blocks(case, caches):
    main_ids = D_MAIN_BLOCKS[: case.pages]
    indexer_ids = D_INDEXER_BLOCKS[: case.pages]
    for layer, parts in caches.items():
        prefix = (indexer_ids if layer == INDEXER else main_ids)[: case.cached_pages]
        for part in parts:
            part.view(torch.uint8)[list(prefix)] = CACHED_PREFIX
    return KVCacheBlocks(
        tuple(
            [
                KVCacheBlock(block_id, block_hash=BlockHashWithGroupId(b"cached") if page < case.cached_pages else None)
                for page, block_id in enumerate(ids)
            ]
            for ids in (main_ids, indexer_ids)
        )
    )


def _run_pull(case, monkeypatch, failed_rank=None):
    layers = [f"layer.{i}.main" for i in range(case.main_layers)]
    d_indexer = make_sfa_indexer_spec(B, replication_size=1)
    indexer_planes = [(d_indexer.head_size, d_indexer.dtype)]
    c8 = case.indexer_layout != "unquantized"
    if c8:
        d_indexer = replace(
            d_indexer,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            scale_dim=1,
            scale_dtype=torch.float32,
            cache_sparse_li_c8=True,
        )
        indexer_planes = [(d_indexer.head_size, d_indexer.dtype), (d_indexer.scale_dim, d_indexer.scale_dtype)]
    p_indexer = replace(d_indexer, sfa_dcp_replicated_indexer_size=case.dcp_size)
    payloads = _payloads(case, layers, indexer_planes)
    sources = [_producer_caches(case, layers, payloads, indexer_planes, rank) for rank in range(case.dcp_size)]
    destinations = {layer: _allocate_planes(HOST_BLOCKS, [(MAIN_SPEC.head_size, MAIN_SPEC.dtype)]) for layer in layers}
    destinations[INDEXER] = _allocate_planes(DEVICE_BLOCKS, indexer_planes, packed=c8)
    blocks = _decode_blocks(case, destinations)
    # P orders Indexer first, while D's first group is the Host Source.
    p_config = _cache_config(sources[0], [KVCacheGroupSpec([INDEXER], p_indexer), KVCacheGroupSpec(layers, MAIN_SPEC)])
    d_config = _cache_config(
        destinations,
        [
            KVCacheGroupSpec(layers, MAIN_SPEC, host_resident=True),
            KVCacheGroupSpec([INDEXER], d_indexer, role=KVCacheGroupRole.HISPARSE_INDEXER),
        ],
        decode=True,
    )
    engine = _CpuReads(None if failed_rank is None else _session(failed_rank))
    with ExitStack() as cleanup:
        producer = _new_scheduler(p_config, case)
        cleanup.callback(producer.shutdown)
        peers = [
            _register_worker(producer, caches, engine, monkeypatch, rank=rank) for rank, caches in enumerate(sources)
        ]
        producer.set_xfer_handshake_metadata_from_workers(
            {rank: peer.get_handshake_metadata() for rank, peer in enumerate(peers)}
        )
        consumer = _new_scheduler(d_config, case, decode=True)
        cleanup.callback(consumer.shutdown)
        worker = _register_worker(consumer, destinations, engine, monkeypatch)
        result = _handoff(case, producer, consumer, worker, blocks)
    return destinations, payloads, engine, result


def _handoff(case, producer, consumer, worker, blocks):
    prompt = list(range(case.prompt_tokens))
    request_p = make_request(
        request_id=P_REQUEST,
        prompt_token_ids=prompt,
        num_prompt_tokens=len(prompt),
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params={"do_remote_decode": True},
    )
    delay_free, params = producer.request_finished(request_p, (list(P_INDEXER_BLOCKS), list(P_MAIN_BLOCKS)))
    assert delay_free and params is not None
    assert not producer._sending_thread.get_and_clear_finished_requests()
    request_d = make_request(
        request_id=D_REQUEST, prompt_token_ids=prompt, num_prompt_tokens=len(prompt), kv_transfer_params=params
    )
    consumer.on_new_request(request_d)
    external, load_async = consumer.get_num_new_matched_tokens(request_d, case.cached_pages * B)
    assert external == case.prompt_tokens - case.cached_pages * B
    assert load_async and external > 0
    consumer.update_state_after_alloc(request_d, blocks, external)
    worker.start_load_kv(consumer.build_connector_meta(SchedulerOutput.make_empty()))
    thread = worker._recving_thread
    assert not thread.request_queue.empty()
    assert not producer._sending_thread.get_and_clear_finished_requests()
    with thread.executor:
        thread._process_next()
    assert thread.request_queue.empty()
    result = worker.get_transfer_results()
    consumer.update_connector_output(
        KVConnectorOutput(finished_recving=result.finished_recving, failed_recving=result.failed_recving)
    )
    # Deliver the queued DONE over the real control socket and require P's ACK.
    notifier = consumer._recving_thread
    notification = notifier.request_queue.get_nowait()
    assert notification is not None
    with zmq.Context() as context:
        notifier.zmq_context = context
        notifier._send_done_recving(*notification)
    notifier.request_queue.task_done()
    assert notifier.request_queue.empty()
    output = KVConnectorOutput()
    producer.update_connector_output(output)
    assert output.finished_sending == {P_REQUEST}
    assert not producer._reqs_need_send
    return result
