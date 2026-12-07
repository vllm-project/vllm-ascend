# SPDX-License-Identifier: Apache-2.0
"""CPU-only Pull integration tests for P DCP -> D HiSparse.

Runs real cache registration, handshake encoding/decoding, DCP stripe routing,
Host NoPE/RoPE reordering, and completion/failure reporting. Only the READ call
copies registered CPU buffers in process.
"""

from collections import Counter
from dataclasses import dataclass, replace
from types import SimpleNamespace as NS
from typing import Literal
from unittest.mock import patch

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import KVCacheGroupRole, MLAAttentionSpec

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake.test_kv_sharing import (
    CopyingTransferEngine,
    make_kv_cache_config,
    run_pull_request,
    serve_producer_metadata,
)
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import _HiSparsePullThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import transport
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import _MemFabricPullWorker

from .helpers import make_sfa_indexer_spec
from .test_hisparse_pd import make_pd_worker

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


_LayerCaches = dict[str, list[torch.Tensor]]


class _TestDCPToHiSparsePullEngine(CopyingTransferEngine):
    """Pull from DCP prefill ranks into the decode worker's HiSparse Host and Indexer caches."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        sources: list[_LayerCaches],
        destinations: _LayerCaches,
        main_spec: MLAAttentionSpec,
        indexer_spec: AscendSFAIndexerCacheSpec,
        *,
        pull_mode: Literal["request", "batch"] = "request",
        failed_rank: int | None = None,
    ) -> None:
        super().__init__()
        self._regions: dict[str, set[tuple[int, int]]] = {}
        self.reads: list[tuple[str, int, int]] = []
        self.failures: list[str] = []
        dcp_size = len(sources)
        layers = [name for name in destinations if name != INDEXER]
        p_groups = [
            KVCacheGroupSpec([INDEXER], replace(indexer_spec, sfa_dcp_replicated_indexer_size=dcp_size)),
            KVCacheGroupSpec(layers, main_spec),
        ]
        d_groups = [
            KVCacheGroupSpec(layers, main_spec, host_resident=True),
            KVCacheGroupSpec([INDEXER], indexer_spec, role=KVCacheGroupRole.HISPARSE_INDEXER),
        ]
        p_config = make_kv_cache_config(DEVICE_BLOCKS, p_groups, sources[0])
        # The workers keep the tensors behind the registered addresses alive through the READ.
        self._producers: list[_MemFabricPullWorker] = []
        self.producer_sessions: list[str] = []
        for rank, caches in enumerate(sources):
            producer = make_pd_worker(p_config, main_spec.block_size, tp_rank=rank, tp_size=dcp_size, producer=True)
            self.producer_sessions.append(self._register_worker(producer, caches))
            self._producers.append(producer)
        serve_producer_metadata(monkeypatch, *self._producers, dcp_size=dcp_size)
        self._failed_session = self.producer_sessions[failed_rank] if failed_rank is not None else None

        d_config = make_kv_cache_config(DEVICE_BLOCKS, d_groups, destinations, host_num_blocks=HOST_BLOCKS)
        model_config = NS(
            is_deepseek_mla=True, hf_text_config=NS(kv_lora_rank=NOPE_WIDTH, qk_rope_head_dim=ROPE_WIDTH)
        )
        self._consumer = make_pd_worker(d_config, main_spec.block_size, model_config=model_config, pull_mode=pull_mode)
        monkeypatch.setattr("torch.npu.set_device", lambda _device: None)
        monkeypatch.setattr("torch.npu.current_device", lambda: 0)
        monkeypatch.setattr(_HiSparsePullThread, "start", lambda thread: thread.ready_event.set())
        monkeypatch.setattr(_HiSparsePullThread, "is_alive", lambda thread: thread.ready_event.is_set())
        self._consumer_session = self._register_worker(self._consumer, destinations)

    @staticmethod
    def _storage_range(tensor: torch.Tensor) -> tuple[int, int]:
        storage = tensor.untyped_storage()
        return storage.data_ptr(), storage.data_ptr() + storage.nbytes()

    @staticmethod
    def _contains(regions: set[tuple[int, int]], address: int, size: int) -> bool:
        return any(start <= address < address + size <= end for start, end in regions)

    def _register_worker(self, worker: _MemFabricPullWorker, caches: _LayerCaches) -> str:
        worker.engine = self
        with patch.object(transport, "global_memfabric_te") as backend:
            worker.register_kv_caches(caches)
        storage = {self._storage_range(part) for parts in caches.values() for part in parts}
        regions = set()
        for call in backend.register_buffer.call_args_list:
            for ptr, size in zip(*call.args, strict=True):
                assert self._contains(storage, ptr, size)
                regions.add((ptr, ptr + size))
        session = f"{worker.side_channel_host}:{worker.te_rpc_port}"
        self._regions[session] = regions
        return session

    def batch_transfer_sync_read(
        self, session_id: str, local_addrs: list[int], remote_addrs: list[int], lengths: list[int]
    ) -> int:
        for dst, src, size in zip(local_addrs, remote_addrs, lengths, strict=True):
            assert self._contains(self._regions[self._consumer_session], dst, size)
            assert self._contains(self._regions[session_id], src, size)
        if session_id == self._failed_session:
            with self._lock:
                self.failures.append(session_id)
            return -1
        result = super().batch_transfer_sync_read(session_id, local_addrs, remote_addrs, lengths)
        with self._lock:
            self.reads.extend((session_id, dst, size) for dst, size in zip(local_addrs, lengths, strict=True))
        return result

    def read_bytes_by_session(self, indexer: list[torch.Tensor]) -> tuple[Counter[str], Counter[str]]:
        indexer_regions = {self._storage_range(part) for part in indexer}
        main_bytes: Counter[str] = Counter()
        indexer_bytes: Counter[str] = Counter()
        for session, dst, size in self.reads:
            counts = indexer_bytes if self._contains(indexer_regions, dst, size) else main_bytes
            counts[session] += size
        return main_bytes, indexer_bytes

    def pull_pages(
        self,
        *,
        local_blocks: BlockIds,
        remote_blocks: BlockIds,
        prompt_tokens: int,
        cached_pages: int = 0,
    ) -> KVConnectorTransferResults:
        receiver = self._consumer._recving_thread
        assert isinstance(receiver, _HiSparsePullThread)
        computed = cached_pages * receiver.block_size
        request = ReqMeta(
            local_full_block_ids=local_blocks,
            local_block_ids=tuple(blocks[cached_pages:] for blocks in local_blocks) if cached_pages else local_blocks,
            remote_block_ids=remote_blocks,
            local_num_prompt_tokens=prompt_tokens,
            remote_num_prompt_tokens=prompt_tokens,
            num_computed_tokens=computed,
            num_external_tokens=prompt_tokens - computed,
            remote_host="127.0.0.1",
            remote_port=6000,
            remote_engine_id="engine-p",
            remote_request_id="request-p",
        )
        return run_pull_request(receiver, request)


@dataclass(frozen=True)
class PullCase:
    dcp_size: int
    prompt_tokens: int
    cached_pages: int = 0
    main_layers: int = 1
    packed_main: bool = False
    indexer_layout: Literal["unquantized", "split-to-packed", "packed-to-packed"] = "unquantized"
    pull_mode: Literal["request", "batch"] = "request"

    @staticmethod
    def _allocate_planes(
        pages: int, planes: list[tuple[int, torch.dtype]], *, packed: bool = False
    ) -> list[torch.Tensor]:
        if not packed:
            return [
                torch.full((pages, BLOCK_SIZE, 1, width * dtype.itemsize), UNWRITTEN, dtype=torch.uint8).view(dtype)
                for width, dtype in planes
            ]
        sizes = [BLOCK_SIZE * width * dtype.itemsize for width, dtype in planes]
        backing = torch.full((pages, sum(sizes)), UNWRITTEN, dtype=torch.uint8)
        return [
            part.view(dtype).view(pages, BLOCK_SIZE, 1, width)
            for part, (width, dtype) in zip(backing.split(sizes, dim=1), planes, strict=True)
        ]

    def _make_payloads(
        self,
        pages: int,
        main_planes: list[tuple[int, torch.dtype]],
        indexer_planes: list[tuple[int, torch.dtype]],
    ) -> _LayerCaches:
        payloads = {
            f"layer.{i}.main": self._allocate_planes(pages, main_planes) for i in range(self.main_layers)
        }
        payloads[INDEXER] = self._allocate_planes(pages, indexer_planes)
        for layer_idx, parts in enumerate(payloads.values()):
            for comp_idx, tensor in enumerate(parts):
                raw = tensor.view(torch.uint8)
                values = torch.arange(raw.numel(), dtype=torch.int32).view(raw.shape)
                raw.copy_(values.add_(37 * layer_idx + 101 * comp_idx).remainder_(251).add_(1))
        return payloads

    def _make_source_caches(
        self,
        payloads: _LayerCaches,
        main_spec: MLAAttentionSpec,
        indexer_planes: list[tuple[int, torch.dtype]],
    ) -> list[_LayerCaches]:
        layers = [name for name in payloads if name != INDEXER]
        pages = payloads[INDEXER][0].shape[0]
        indexer_ids = [
            block * self.dcp_size + page for block in P_INDEXER_BLOCKS for page in range(self.dcp_size)
        ][:pages]
        packed_indexer = self.indexer_layout == "packed-to-packed"
        sources = []
        for rank in range(self.dcp_size):
            indexer = self._allocate_planes(
                DEVICE_BLOCKS * self.dcp_size, indexer_planes, packed=packed_indexer
            )
            for dst, src in zip(indexer, payloads[INDEXER], strict=True):
                dst.view(torch.uint8)[indexer_ids] = src.view(torch.uint8)
            caches = {INDEXER: indexer}
            for layer in reversed(layers):
                parts = self._allocate_planes(
                    DEVICE_BLOCKS,
                    [(NOPE_WIDTH, main_spec.dtype), (ROPE_WIDTH, main_spec.dtype)],
                    packed=self.packed_main,
                )
                stripes = payloads[layer][0][rank :: self.dcp_size]
                for dst, src in zip(parts, [stripes[..., :NOPE_WIDTH], stripes[..., NOPE_WIDTH:]], strict=True):
                    dst.view(torch.uint8)[list(P_MAIN_BLOCKS[: len(stripes)])] = src.view(torch.uint8)
                caches[layer] = parts
            sources.append(caches)
        return sources

    def _make_destination_caches(
        self,
        payloads: _LayerCaches,
        main_planes: list[tuple[int, torch.dtype]],
        indexer_planes: list[tuple[int, torch.dtype]],
        *,
        c8: bool,
    ) -> _LayerCaches:
        layers = [name for name in payloads if name != INDEXER]
        destinations = {layer: self._allocate_planes(HOST_BLOCKS, main_planes) for layer in layers}
        destinations[INDEXER] = self._allocate_planes(DEVICE_BLOCKS, indexer_planes, packed=c8)
        for layer, parts in destinations.items():
            block_ids = D_INDEXER_BLOCKS if layer == INDEXER else D_MAIN_BLOCKS
            prefix = list(block_ids[: self.cached_pages])
            for part in parts:
                part.view(torch.uint8)[prefix] = CACHED_PREFIX
        return destinations

    def run(
        self, monkeypatch: pytest.MonkeyPatch, *, failed_rank: int | None = None
    ) -> tuple[_LayerCaches, _LayerCaches, _TestDCPToHiSparsePullEngine, KVConnectorTransferResults]:
        pages = cdiv(self.prompt_tokens, BLOCK_SIZE)
        main_spec = MLAAttentionSpec(
            block_size=BLOCK_SIZE, num_kv_heads=1, head_size=NOPE_WIDTH + ROPE_WIDTH, dtype=torch.uint8
        )
        d_indexer = make_sfa_indexer_spec(BLOCK_SIZE, replication_size=1)
        c8 = self.indexer_layout != "unquantized"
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
        main_planes = [(main_spec.head_size, main_spec.dtype)]
        payloads = self._make_payloads(pages, main_planes, indexer_planes)
        sources = self._make_source_caches(payloads, main_spec, indexer_planes)
        destinations = self._make_destination_caches(payloads, main_planes, indexer_planes, c8=c8)

        engine = _TestDCPToHiSparsePullEngine(
            monkeypatch, sources, destinations, main_spec, d_indexer, pull_mode=self.pull_mode, failed_rank=failed_rank
        )
        stripes = cdiv(pages, self.dcp_size)
        result = engine.pull_pages(
            local_blocks=(list(D_MAIN_BLOCKS[:pages]), list(D_INDEXER_BLOCKS[:pages])),
            remote_blocks=(list(P_INDEXER_BLOCKS[:stripes]), list(P_MAIN_BLOCKS[:stripes])),
            prompt_tokens=self.prompt_tokens,
            cached_pages=self.cached_pages,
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
        caches, payloads, engine, result = case.run(monkeypatch)
        pages = cdiv(case.prompt_tokens, BLOCK_SIZE)
        assert result.finished_recving == {"request-d"}
        assert not result.failed_recving

        for layer, parts in caches.items():
            block_ids = D_INDEXER_BLOCKS if layer == INDEXER else D_MAIN_BLOCKS
            for comp_idx, (part, payload) in enumerate(zip(parts, payloads[layer], strict=True)):
                raw = part.view(torch.uint8)
                expected = torch.full_like(raw, UNWRITTEN)
                expected[list(block_ids[: case.cached_pages])] = CACHED_PREFIX
                expected[list(block_ids[case.cached_pages : pages])] = payload.view(torch.uint8)[case.cached_pages :]
                assert torch.equal(raw, expected), (layer, comp_idx)

        main_bytes, indexer_bytes = engine.read_bytes_by_session(caches[INDEXER])
        misses = range(case.cached_pages, pages)
        main_page_bytes = case.main_layers * BLOCK_SIZE * (NOPE_WIDTH + ROPE_WIDTH)
        pages_by_session = Counter(engine.producer_sessions[page % case.dcp_size] for page in misses)
        assert main_bytes == {session: count * main_page_bytes for session, count in pages_by_session.items()}
        assert len(indexer_bytes) == 1
        assert sum(indexer_bytes.values()) == len(misses) * sum(part[0].nbytes for part in caches[INDEXER])

    @pytest.mark.parametrize("pull_mode", ["request", "batch"])
    def test_read_failure_on_one_prefill_rank(
        self, pull_mode: Literal["request", "batch"], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        failed_rank = 1
        case = PullCase(2, 2 * BLOCK_SIZE + 1, pull_mode=pull_mode)
        caches, payloads, engine, result = case.run(monkeypatch, failed_rank=failed_rank)
        assert result.finished_recving == result.failed_recving == {"request-d"}
        assert engine.failures == [engine.producer_sessions[failed_rank]]
        assert {session for session, _, _ in engine.reads} == {engine.producer_sessions[0]}
        main = caches["layer.0.main"][0]
        assert torch.all(main[D_MAIN_BLOCKS[failed_rank]] == UNWRITTEN)
        assert torch.equal(main[[D_MAIN_BLOCKS[0], D_MAIN_BLOCKS[2]]], payloads["layer.0.main"][0][[0, 2]])

    @pytest.mark.parametrize("cached_pages", [0, 1], ids=["prefix-miss", "prefix-hit"])
    def test_literal_golden_p_dcp_to_d_hisparse_bytes(self, cached_pages: int, monkeypatch: pytest.MonkeyPatch) -> None:
        # block_size=2, DCP=2, prompt=5 tokens (pages 0, 1, 2).
        # P rank 0 owns pages 0 (block 5) and 2 (block 2); P rank 1 owns page 1 (block 5).
        # D Host maps the three pages to blocks 9, 2 and 11. Each token has one three-byte KV row.
        bs = 2
        main_spec = MLAAttentionSpec(block_size=bs, num_kv_heads=1, head_size=3, dtype=torch.uint8)
        d_idx_spec = make_sfa_indexer_spec(bs, replication_size=1)

        p0_main = torch.full((DEVICE_BLOCKS, bs, 1, main_spec.head_size), UNWRITTEN, dtype=main_spec.dtype)
        p1_main = torch.full_like(p0_main, UNWRITTEN)
        p0_main[5, :, 0] = torch.tensor([[1, 2, 10], [3, 4, 11]], dtype=torch.uint8)
        p1_main[5, :, 0] = torch.tensor([[21, 22, 30], [23, 24, 31]], dtype=torch.uint8)
        p0_main[2, :, 0] = torch.tensor([[41, 42, 50], [43, 44, 51]], dtype=torch.uint8)

        idx_pages = [torch.full((bs, 1, d_idx_spec.head_size), 100 + i, dtype=d_idx_spec.dtype) for i in range(3)]
        p_indexers = []
        for _ in range(2):
            idx = torch.zeros((DEVICE_BLOCKS * 2, bs, 1, d_idx_spec.head_size), dtype=d_idx_spec.dtype)
            idx[6], idx[7], idx[2] = idx_pages
            p_indexers.append(idx)

        d_main = torch.full((HOST_BLOCKS, bs, 1, main_spec.head_size), UNWRITTEN, dtype=main_spec.dtype)
        d_indexer = torch.zeros((DEVICE_BLOCKS, bs, 1, d_idx_spec.head_size), dtype=d_idx_spec.dtype)
        if cached_pages:
            d_main[9] = CACHED_PREFIX
            d_indexer[5] = CACHED_PREFIX

        engine = _TestDCPToHiSparsePullEngine(
            monkeypatch,
            sources=[
                {INDEXER: [p_indexers[0]], "layer.0.main": [p0_main]},
                {INDEXER: [p_indexers[1]], "layer.0.main": [p1_main]},
            ],
            destinations={"layer.0.main": [d_main], INDEXER: [d_indexer]},
            main_spec=main_spec,
            indexer_spec=d_idx_spec,
        )
        result = engine.pull_pages(
            local_blocks=([9, 2, 11], [5, 1, 7]),  # D: Main, Indexer
            remote_blocks=([3, 1], [5, 2]),  # P: Indexer, Main
            prompt_tokens=5,
            cached_pages=cached_pages,
        )

        assert result.finished_recving == {"request-d"}
        assert not result.failed_recving
        if cached_pages == 0:
            assert d_main[9, :, 0].tolist() == [[1, 2, 10], [3, 4, 11]]
            assert torch.equal(d_indexer[5], idx_pages[0])
        else:
            assert torch.all(d_main[9] == CACHED_PREFIX)
            assert torch.all(d_indexer[5] == CACHED_PREFIX)
        assert torch.all(d_main[0] == UNWRITTEN)
        assert d_main[2, :, 0].tolist() == [[21, 22, 30], [23, 24, 31]]
        assert d_main[11, :, 0].tolist() == [[41, 42, 50], [43, 44, 51]]
        assert torch.equal(d_indexer[1], idx_pages[1])
        assert torch.equal(d_indexer[7], idx_pages[2])
