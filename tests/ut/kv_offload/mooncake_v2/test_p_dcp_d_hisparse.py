# SPDX-License-Identifier: Apache-2.0
"""CPU-only Pull integration tests for P DCP -> D HiSparse.

Runs real cache registration, handshake encoding/decoding, DCP stripe routing,
Host NoPE/RoPE reordering, and completion/failure reporting. Only the READ call
copies registered CPU buffers in process.
"""

import threading
from collections import Counter
from dataclasses import dataclass, replace
from types import SimpleNamespace as NS
from typing import Literal
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupRole, KVCacheTensor, MLAAttentionSpec

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake.test_kv_sharing import CopyingTransferEngine
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import _HiSparsePDWorker, _HiSparsePullThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_worker, transport
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import MooncakeSchedulerSendingThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import _MemFabricPullWorker

from .helpers import make_sfa_indexer_spec

BLOCK_SIZE = 128
NOPE_WIDTH = 2
ROPE_WIDTH = 1
INDEXER = "indexer"
DEVICE_BLOCKS = 8
HOST_BLOCKS = 2 * DEVICE_BLOCKS
P_MAIN_BLOCKS = (5, 2, 6)
P_INDEXER_BLOCKS = (3, 1, 7)
D_MAIN_BLOCKS = (9, 2, 11, 4, 13, 1)
D_INDEXER_BLOCKS = (5, 1, 7, 3, 2, 6)
UNWRITTEN = 255
CACHED_PREFIX = 254


@dataclass(frozen=True)
class PullCase:
    dcp_size: int
    prompt_tokens: int
    cached_pages: int = 0
    main_layers: int = 1
    packed_main: bool = False
    indexer_layout: Literal["unquantized", "split-to-packed", "packed-to-packed"] = "unquantized"
    pull_mode: Literal["request", "batch"] = "request"


class _BoundedCopyEngine(CopyingTransferEngine):
    """Extends CopyingTransferEngine with registered-range checks and fault injection."""

    def __init__(self, failed_session: str | None = None) -> None:
        super().__init__()
        self.failed_session = failed_session
        self.regions: dict[str, set[tuple[int, int]]] = {}
        self.reads: list[tuple[str, int, int]] = []
        self.failures: list[str] = []

    def register_peer(self, worker, caches, monkeypatch: pytest.MonkeyPatch) -> None:
        session = f"{worker.side_channel_host}:{worker.te_rpc_port}"
        storage = {_storage_range(part) for parts in caches.values() for part in parts}

        def register(ptrs: list[int], lengths: list[int]) -> None:
            regions = {(ptr, ptr + size) for ptr, size in zip(ptrs, lengths, strict=True)}
            assert all(_contains(storage, start, end - start) for start, end in regions)
            self.regions[session] = regions

        with monkeypatch.context() as patch:
            patch.setattr(transport, "global_memfabric_te", NS(register_buffer=register))
            worker.register_kv_caches(caches)

    def batch_transfer_sync_read(
        self, session_id: str, local_addrs: list[int], remote_addrs: list[int], lengths: list[int]
    ) -> int:
        for dst, src, size in zip(local_addrs, remote_addrs, lengths, strict=True):
            assert _contains(self.regions[_session(None)], dst, size)
            assert _contains(self.regions[session_id], src, size)
        if session_id == self.failed_session:
            self.failures.append(session_id)
            return -1
        ret = super().batch_transfer_sync_read(session_id, local_addrs, remote_addrs, lengths)
        with self._lock:
            self.reads.extend((session_id, dst, size) for dst, size in zip(local_addrs, lengths, strict=True))
        return ret


def _storage_range(tensor: torch.Tensor) -> tuple[int, int]:
    storage = tensor.untyped_storage()
    return storage.data_ptr(), storage.data_ptr() + storage.nbytes()


def _contains(regions: set[tuple[int, int]], address: int, size: int) -> bool:
    return any(start <= address < address + size <= end for start, end in regions)


def _session(rank: int | None) -> str:
    return f"127.0.0.1:{9000 + rank if rank is not None else 9100}"


def _allocate_planes(pages: int, block_size: int, planes: list[tuple[int, torch.dtype]], *, packed: bool = False):
    if not packed:
        return [
            torch.full((pages, block_size, 1, width * dtype.itemsize), UNWRITTEN, dtype=torch.uint8).view(dtype)
            for width, dtype in planes
        ]
    sizes = [block_size * width * dtype.itemsize for width, dtype in planes]
    backing = torch.full((pages, sum(sizes)), UNWRITTEN, dtype=torch.uint8)
    views, offset = [], 0
    for (width, dtype), size in zip(planes, sizes, strict=True):
        views.append(backing[:, offset : offset + size].view(dtype).view(pages, block_size, 1, width))
        offset += size
    return views


def _cache_config(caches, groups, *, decode: bool = False) -> KVCacheConfig:
    host_layers = {layer for group in groups if group.host_resident for layer in group.layer_names}
    tensors = [
        KVCacheTensor(
            size=sum(part.nbytes for part in parts),
            layers=[layer],
            layer_stride=sum(part.nbytes for part in parts),
            block_stride=sum(part.nbytes for part in parts) // (HOST_BLOCKS if layer in host_layers else DEVICE_BLOCKS),
            host_resident=layer in host_layers,
        )
        for layer, parts in caches.items()
    ]
    return KVCacheConfig(
        num_blocks=DEVICE_BLOCKS,
        hisparse_host_num_blocks=HOST_BLOCKS if decode else None,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
    )


def _register_worker(config, caches, engine, monkeypatch, *, block_size: int, cp_size: int, pull_mode: str, rank=None):
    decode = rank is None
    cls = _HiSparsePDWorker if decode else _MemFabricPullWorker
    worker = cls.__new__(cls)
    worker.vllm_config = NS(
        compilation_config=NS(static_forward_context={INDEXER: NS()}),
        model_config=NS(
            is_deepseek_mla=True,
            hf_text_config=NS(kv_lora_rank=NOPE_WIDTH, qk_rope_head_dim=ROPE_WIDTH),
        ),
        parallel_config=NS(cp_kv_cache_interleave_size=block_size),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MooncakeConnectorV2",
            kv_role="kv_consumer" if decode else "kv_producer",
            engine_id="engine-d" if decode else "engine-p",
            kv_connector_extra_config={"transfer_backend": "memfabric", "pull_transfer_mode": pull_mode},
        ),
        speculative_config=None,
    )
    worker.kv_transfer_config = worker.vllm_config.kv_transfer_config
    worker.kv_cache_config = config
    worker.ascend_config = NS(kvpp_config=NS(size=1))
    worker.engine_id = worker.kv_transfer_config.engine_id
    worker.block_size = block_size
    worker.tp_rank = worker.dcp_rank = rank if rank is not None else 0
    worker.tp_size = worker.dcp_size = cp_size
    worker.dp_rank = worker.pp_rank = worker.pcp_rank = 0
    worker.dp_size = worker.pp_size = worker.pcp_size = 1
    worker.side_channel_host, port = _session(rank).split(":")
    worker.te_rpc_port = worker.handshake_port = int(port)
    worker.engine = engine
    engine.register_peer(worker, caches, monkeypatch)
    return worker


def _execute_pull(
    *,
    monkeypatch: pytest.MonkeyPatch,
    dcp_size: int,
    block_size: int,
    prompt_tokens: int,
    cached_pages: int,
    sources: list[dict[str, list[torch.Tensor]]],
    destinations: dict[str, list[torch.Tensor]],
    p_groups: list[KVCacheGroupSpec],
    d_groups: list[KVCacheGroupSpec],
    pull_mode: str = "request",
    failed_rank: int | None = None,
):
    pages = cdiv(prompt_tokens, block_size)
    monkeypatch.setattr("torch.npu.set_device", lambda _device: None)
    monkeypatch.setattr("torch.npu.current_device", lambda: 0)
    monkeypatch.setattr(_HiSparsePullThread, "start", lambda thread: thread.ready_event.set())
    monkeypatch.setattr(_HiSparsePullThread, "is_alive", lambda thread: thread.ready_event.is_set())

    engine = _BoundedCopyEngine(None if failed_rank is None else _session(failed_rank))
    p_config = _cache_config(sources[0], p_groups)
    d_config = _cache_config(destinations, d_groups, decode=True)
    peers = [
        _register_worker(
            p_config, caches, engine, monkeypatch, block_size=block_size, cp_size=dcp_size, pull_mode=pull_mode, rank=r
        )
        for r, caches in enumerate(sources)
    ]
    sending = MooncakeSchedulerSendingThread(
        host="127.0.0.1",
        port=6000,
        engine_id="engine-p",
        metadata={r: peer.get_handshake_metadata() for r, peer in enumerate(peers)},
        tp_size=dcp_size,
        pp_size=1,
        pcp_size=1,
        dcp_size=dcp_size,
        use_kv_pp=False,
        ready_event=threading.Event(),
    )
    context = MagicMock()
    context.__enter__.return_value = MagicMock()
    monkeypatch.setattr(pull_worker, "zmq_ctx", MagicMock(return_value=context))
    monkeypatch.setattr(pull_worker, "ensure_zmq_send", MagicMock())
    monkeypatch.setattr(pull_worker, "ensure_zmq_recv", MagicMock(return_value=sending.encoded_metadata))

    worker = _register_worker(
        d_config, destinations, engine, monkeypatch, block_size=block_size, cp_size=1, pull_mode=pull_mode
    )
    local_full = (list(D_MAIN_BLOCKS[:pages]), list(D_INDEXER_BLOCKS[:pages]))
    remote_blocks = (list(P_INDEXER_BLOCKS[: cdiv(pages, dcp_size)]), list(P_MAIN_BLOCKS[: cdiv(pages, dcp_size)]))
    request = ReqMeta(
        local_block_ids=tuple(group[cached_pages:] for group in local_full),
        local_num_prompt_tokens=prompt_tokens,
        num_external_tokens=prompt_tokens - cached_pages * block_size,
        num_computed_tokens=cached_pages * block_size,
        remote_block_ids=remote_blocks,
        remote_host="127.0.0.1",
        remote_port=6000,
        remote_engine_id="engine-p",
        remote_request_id="prefill",
        remote_num_prompt_tokens=prompt_tokens,
        local_full_block_ids=local_full,
    )
    thread = worker._recving_thread
    assert thread is not None
    thread.add_requests("engine-p", {"decode": request})
    with thread.executor:
        thread._process_next()
    return engine, worker.get_transfer_results()


def _run_case(case: PullCase, monkeypatch: pytest.MonkeyPatch, failed_rank: int | None = None):
    pages = cdiv(case.prompt_tokens, BLOCK_SIZE)
    layers = [f"layer.{i}.main" for i in range(case.main_layers)]
    main_spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=NOPE_WIDTH + ROPE_WIDTH, dtype=torch.uint8
    )
    d_indexer = make_sfa_indexer_spec(BLOCK_SIZE, replication_size=1)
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
    indexer_planes = (
        [(d_indexer.head_size, d_indexer.dtype), (d_indexer.scale_dim, d_indexer.scale_dtype)]
        if c8
        else [(d_indexer.head_size, d_indexer.dtype)]
    )
    main_plane = [(main_spec.head_size, main_spec.dtype)]
    payloads = {layer: _allocate_planes(pages, BLOCK_SIZE, main_plane) for layer in layers}
    payloads[INDEXER] = _allocate_planes(pages, BLOCK_SIZE, indexer_planes)
    for layer_idx, parts in enumerate(payloads.values()):
        for comp_idx, tensor in enumerate(parts):
            raw = tensor.view(torch.uint8)
            values = torch.arange(raw.numel(), dtype=torch.int32).view(raw.shape)
            raw.copy_(values.add_(37 * layer_idx + 101 * comp_idx).remainder_(251).add_(1))

    indexer_ids = [block * case.dcp_size + page for block in P_INDEXER_BLOCKS for page in range(case.dcp_size)][:pages]
    sources = []
    for rank in range(case.dcp_size):
        indexer = _allocate_planes(
            DEVICE_BLOCKS * case.dcp_size, BLOCK_SIZE, indexer_planes, packed=case.indexer_layout == "packed-to-packed"
        )
        for dst, src in zip(indexer, payloads[INDEXER], strict=True):
            dst.view(torch.uint8)[indexer_ids] = src.view(torch.uint8)
        caches = {INDEXER: indexer}
        for layer in reversed(layers):
            parts = _allocate_planes(
                DEVICE_BLOCKS,
                BLOCK_SIZE,
                [(NOPE_WIDTH, main_spec.dtype), (ROPE_WIDTH, main_spec.dtype)],
                packed=case.packed_main,
            )
            stripes = payloads[layer][0][rank :: case.dcp_size]
            for dst, src in zip(parts, [stripes[..., :NOPE_WIDTH], stripes[..., NOPE_WIDTH:]], strict=True):
                dst.view(torch.uint8)[list(P_MAIN_BLOCKS[: len(stripes)])] = src.view(torch.uint8)
            caches[layer] = parts
        sources.append(caches)

    destinations = {
        layer: _allocate_planes(HOST_BLOCKS, BLOCK_SIZE, [(main_spec.head_size, main_spec.dtype)]) for layer in layers
    }
    destinations[INDEXER] = _allocate_planes(DEVICE_BLOCKS, BLOCK_SIZE, indexer_planes, packed=c8)
    for layer, parts in destinations.items():
        prefix = list((D_INDEXER_BLOCKS if layer == INDEXER else D_MAIN_BLOCKS)[: case.cached_pages])
        for part in parts:
            part.view(torch.uint8)[prefix] = CACHED_PREFIX

    p_indexer = replace(d_indexer, sfa_dcp_replicated_indexer_size=case.dcp_size)
    engine, result = _execute_pull(
        monkeypatch=monkeypatch,
        dcp_size=case.dcp_size,
        block_size=BLOCK_SIZE,
        prompt_tokens=case.prompt_tokens,
        cached_pages=case.cached_pages,
        sources=sources,
        destinations=destinations,
        p_groups=[KVCacheGroupSpec([INDEXER], p_indexer), KVCacheGroupSpec(layers, main_spec)],
        d_groups=[
            KVCacheGroupSpec(layers, main_spec, host_resident=True),
            KVCacheGroupSpec([INDEXER], d_indexer, role=KVCacheGroupRole.HISPARSE_INDEXER),
        ],
        pull_mode=case.pull_mode,
        failed_rank=failed_rank,
    )
    return destinations, payloads, engine, result


class TestHiSparseDCPPull:
    @pytest.mark.parametrize(
        "case",
        [
            pytest.param(PullCase(2, 2 * BLOCK_SIZE + 1), id="dcp2-single-token-tail"),
            pytest.param(PullCase(2, 2 * BLOCK_SIZE + 1, cached_pages=1, main_layers=3), id="dcp2-multilayer-prefix"),
            pytest.param(PullCase(3, 3 * BLOCK_SIZE + 1, cached_pages=1, main_layers=3), id="dcp3-multilayer-prefix"),
            pytest.param(
                PullCase(2, 4 * BLOCK_SIZE, cached_pages=2, pull_mode="batch"), id="aligned-prefix-after-wrap"
            ),
            pytest.param(PullCase(2, 5 * BLOCK_SIZE + 17, cached_pages=1), id="dcp2-three-rounds-partial-tail"),
            pytest.param(PullCase(3, 3 * BLOCK_SIZE + 1, cached_pages=3), id="dcp3-prefix-leaves-only-tail"),
            pytest.param(PullCase(3, BLOCK_SIZE + 2), id="dcp3-short-partial-tail-idle-rank"),
            pytest.param(PullCase(2, 1), id="dcp2-single-token-prompt"),
            pytest.param(
                PullCase(2, 2 * BLOCK_SIZE + 1, packed_main=True, indexer_layout="split-to-packed"),
                id="packed-main-c8-indexer-split-to-packed",
            ),
            pytest.param(
                PullCase(3, 3 * BLOCK_SIZE + 2, cached_pages=1, indexer_layout="packed-to-packed"),
                id="c8-indexer-packed-to-packed-with-prefix",
            ),
        ],
    )
    def test_hisparse_pull_from_dcp_producer(self, case: PullCase, monkeypatch: pytest.MonkeyPatch) -> None:
        caches, payloads, engine, result = _run_case(case, monkeypatch)
        pages = cdiv(case.prompt_tokens, BLOCK_SIZE)
        assert result.finished_recving == {"decode"}
        assert not result.failed_recving

        for layer, parts in caches.items():
            block_ids = D_INDEXER_BLOCKS if layer == INDEXER else D_MAIN_BLOCKS
            for comp_idx, (part, payload) in enumerate(zip(parts, payloads[layer], strict=True)):
                raw = part.view(torch.uint8)
                expected = torch.full_like(raw, UNWRITTEN)
                expected[list(block_ids[: case.cached_pages])] = CACHED_PREFIX
                expected[list(block_ids[case.cached_pages : pages])] = payload.view(torch.uint8)[case.cached_pages :]
                assert torch.equal(raw, expected), (layer, comp_idx)

        indexer_regions = {_storage_range(part) for part in caches[INDEXER]}
        indexer_bytes: Counter[str] = Counter()
        main_bytes: Counter[str] = Counter()
        for session, dst, size in engine.reads:
            (indexer_bytes if _contains(indexer_regions, dst, size) else main_bytes)[session] += size
        misses = range(case.cached_pages, pages)
        main_page_bytes = case.main_layers * BLOCK_SIZE * (NOPE_WIDTH + ROPE_WIDTH)
        pages_by_session = Counter(_session(page % case.dcp_size) for page in misses)
        assert main_bytes == {session: count * main_page_bytes for session, count in pages_by_session.items()}
        assert len(indexer_bytes) == 1
        assert sum(indexer_bytes.values()) == len(misses) * sum(part[0].nbytes for part in caches[INDEXER])

    @pytest.mark.parametrize("pull_mode", ["request", "batch"])
    def test_read_failure_on_one_prefill_rank(
        self, pull_mode: Literal["request", "batch"], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        failed_rank = 1
        caches, payloads, engine, result = _run_case(
            PullCase(2, 2 * BLOCK_SIZE + 1, pull_mode=pull_mode), monkeypatch, failed_rank=failed_rank
        )
        assert result.finished_recving == result.failed_recving == {"decode"}
        assert engine.failures == [_session(failed_rank)]
        assert {session for session, _, _ in engine.reads} == {_session(0)}
        main = caches["layer.0.main"][0]
        assert torch.all(main[D_MAIN_BLOCKS[failed_rank]] == UNWRITTEN)
        assert torch.equal(main[[D_MAIN_BLOCKS[0], D_MAIN_BLOCKS[2]]], payloads["layer.0.main"][0][[0, 2]])

    def test_literal_golden_p_dcp_to_d_hisparse_bytes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # block_size=2, DCP=2, prompt=5 tokens (pages 0, 1, 2), cached_pages=1 (page 0).
        # P rank 0 owns pages 0 (block 5) and 2 (block 2); P rank 1 owns page 1 (block 5).
        # D Host receives pages 1 and 2 into blocks 2 and 11, reordered from [NoPE, RoPE] to [NoPE_t, RoPE_t].
        bs = 2
        main_spec = MLAAttentionSpec(
            block_size=bs, num_kv_heads=1, head_size=NOPE_WIDTH + ROPE_WIDTH, dtype=torch.uint8
        )
        d_idx_spec = make_sfa_indexer_spec(bs, replication_size=1)
        p_idx_spec = replace(d_idx_spec, sfa_dcp_replicated_indexer_size=2)

        p0_nope = torch.full((DEVICE_BLOCKS, bs, 1, NOPE_WIDTH), UNWRITTEN, dtype=torch.uint8)
        p0_rope = torch.full((DEVICE_BLOCKS, bs, 1, ROPE_WIDTH), UNWRITTEN, dtype=torch.uint8)
        p1_nope = torch.full((DEVICE_BLOCKS, bs, 1, NOPE_WIDTH), UNWRITTEN, dtype=torch.uint8)
        p1_rope = torch.full((DEVICE_BLOCKS, bs, 1, ROPE_WIDTH), UNWRITTEN, dtype=torch.uint8)
        p0_nope[5] = torch.tensor([[[1, 2]], [[3, 4]]], dtype=torch.uint8)
        p0_rope[5] = torch.tensor([[[10]], [[11]]], dtype=torch.uint8)
        p0_nope[2] = torch.tensor([[[41, 42]], [[43, 44]]], dtype=torch.uint8)
        p0_rope[2] = torch.tensor([[[50]], [[51]]], dtype=torch.uint8)
        p1_nope[5] = torch.tensor([[[21, 22]], [[23, 24]]], dtype=torch.uint8)
        p1_rope[5] = torch.tensor([[[30]], [[31]]], dtype=torch.uint8)

        idx_pages = [torch.full((bs, 1, d_idx_spec.head_size), 100 + i, dtype=d_idx_spec.dtype) for i in range(3)]
        p_indexers = []
        for _ in range(2):
            idx = torch.zeros((DEVICE_BLOCKS * 2, bs, 1, d_idx_spec.head_size), dtype=d_idx_spec.dtype)
            idx[6], idx[7], idx[2] = idx_pages
            p_indexers.append(idx)

        d_main = torch.full((HOST_BLOCKS, bs, 1, NOPE_WIDTH + ROPE_WIDTH), UNWRITTEN, dtype=torch.uint8)
        d_indexer = torch.zeros((DEVICE_BLOCKS, bs, 1, d_idx_spec.head_size), dtype=d_idx_spec.dtype)
        d_main[9] = CACHED_PREFIX
        d_indexer[5] = CACHED_PREFIX

        _, result = _execute_pull(
            monkeypatch=monkeypatch,
            dcp_size=2,
            block_size=bs,
            prompt_tokens=5,
            cached_pages=1,
            sources=[
                {INDEXER: [p_indexers[0]], "layer.0.main": [p0_nope, p0_rope]},
                {INDEXER: [p_indexers[1]], "layer.0.main": [p1_nope, p1_rope]},
            ],
            destinations={"layer.0.main": [d_main], INDEXER: [d_indexer]},
            p_groups=[KVCacheGroupSpec([INDEXER], p_idx_spec), KVCacheGroupSpec(["layer.0.main"], main_spec)],
            d_groups=[
                KVCacheGroupSpec(["layer.0.main"], main_spec, host_resident=True),
                KVCacheGroupSpec([INDEXER], d_idx_spec, role=KVCacheGroupRole.HISPARSE_INDEXER),
            ],
        )

        assert result.finished_recving == {"decode"}
        assert not result.failed_recving
        assert torch.all(d_main[9] == CACHED_PREFIX)
        assert torch.all(d_main[0] == UNWRITTEN)
        assert torch.equal(d_main[2], torch.tensor([[[21, 22, 30]], [[23, 24, 31]]], dtype=torch.uint8))
        assert torch.equal(d_main[11], torch.tensor([[[41, 42, 50]], [[43, 44, 51]]], dtype=torch.uint8))
        assert torch.all(d_indexer[5] == CACHED_PREFIX)
        assert torch.equal(d_indexer[1], idx_pages[1])
        assert torch.equal(d_indexer[7], idx_pages[2])
