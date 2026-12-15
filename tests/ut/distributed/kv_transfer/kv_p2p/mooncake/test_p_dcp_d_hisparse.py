# SPDX-License-Identifier: Apache-2.0
"""Byte-level P(DCP=2) -> D(HiSparse, DCP=1) pull tests over a CPU-copying transfer engine."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheGroupRole, MLAAttentionSpec

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake.test_kv_sharing import (
    CopyingTransferEngine,
    make_kv_cache_config,
    run_pull_request,
    serve_producer_metadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import _HiSparsePDWorker, _HiSparsePullThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_worker, transport
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import _MemFabricPullWorker

from .helpers import make_sfa_indexer_spec


class _ReadSummary(NamedTuple):
    sessions: set[str]
    total_bytes: int


class _TestDCPToHiSparsePullEngine(CopyingTransferEngine):
    """In-memory transfer engine that validates byte ranges and optionally fails one P rank."""

    def __init__(self, host: torch.Tensor, indexer: torch.Tensor) -> None:
        """Register Decode destination buffers: host (HiSparse Host Source) and indexer (Indexer cache)."""
        super().__init__()
        self.destinations = (host, indexer)
        self.sources: dict[str, tuple[torch.Tensor, ...]] = {}
        self.reads: list[tuple[str, list[tuple[int, int]]]] = []
        self.failed_session: str | None = None

    @staticmethod
    def contains(tensor: torch.Tensor, address: int, length: int) -> bool:
        return tensor.data_ptr() <= address < address + length <= tensor.data_ptr() + tensor.nbytes

    def reads_to(self, target: torch.Tensor) -> _ReadSummary:
        """Summarize unique P sessions and total bytes read into target."""
        matched = [
            (session, length)
            for session, ranges in self.reads
            for addr, length in ranges
            if self.contains(target, addr, length)
        ]
        return _ReadSummary(
            sessions={session for session, _ in matched},
            total_bytes=sum(length for _, length in matched),
        )

    def batch_transfer_sync_read(
        self, session_id: str, local_addrs: list[int], remote_addrs: list[int], lengths: list[int]
    ) -> int:
        self.reads.append((session_id, list(zip(local_addrs, lengths, strict=True))))
        # Validate that every [local_addr, local_addr + length) stays within D destinations (host/indexer)
        # and every [remote_addr, remote_addr + length) stays within session_id's registered sources before memmove.
        for local_addr, remote_addr, length in zip(local_addrs, remote_addrs, lengths, strict=True):
            assert any(self.contains(tensor, local_addr, length) for tensor in self.destinations)
            assert any(self.contains(tensor, remote_addr, length) for tensor in self.sources[session_id])
        if session_id == self.failed_session:
            return -1
        return super().batch_transfer_sync_read(session_id, local_addrs, remote_addrs, lengths)


class TestPrefillDCPToDecodeHiSparse:
    """End-to-end byte checks for P(DCP=2, split nope/rope + replicated Indexer) -> D(HiSparse)."""

    BLOCK_SIZE = 2
    NUM_PAGES = 3
    MAIN_LAYER = "layer.0.main"
    INDEXER_LAYER = "indexer"

    DECODE_NUM_BLOCKS = 32
    DECODE_HOST_NUM_BLOCKS = 64
    # Non-sequential physical block IDs on D (Host Source and NPU Indexer).
    HISPARSE_HOST_SOURCE_BLOCKS = (9, 2, 11)  # < DECODE_HOST_NUM_BLOCKS
    INDEXER_BLOCKS = (25, 21, 27)  # < DECODE_NUM_BLOCKS

    PREFILL_DCP_SIZE = 2
    PREFILL_NUM_BLOCKS = 8
    # P(DCP=2): rank 0 owns pages 0 & 2 at blocks [5, 2]; rank 1 owns page 1 at block [5].
    # P replicated Indexer (scale=2): logical [3, 1] -> kernel [6, 7, 2, 3] (ignore block 3 since NUM_PAGES=3).
    REMOTE_MAIN_BLOCKS = (5, 2)  # < PREFILL_NUM_BLOCKS
    REMOTE_INDEXER_LOGICAL_BLOCKS = (3, 1)  # < PREFILL_NUM_BLOCKS
    REMOTE_INDEXER_KERNEL_BLOCKS = (6, 7, 2)  # < PREFILL_NUM_BLOCKS * 2

    UNWRITTEN = 255
    CACHED = 254

    # Shape: (NUM_PAGES, BLOCK_SIZE, num_heads=1, width); Main MLA uses nope=2 + rope=1, Indexer uses width=1.
    MAIN_PAGES_IN_PREFILL = torch.tensor(
        [[[1, 2, 10], [3, 4, 11]], [[21, 22, 30], [23, 24, 31]], [[41, 42, 50], [43, 44, 51]]],
        dtype=torch.uint8,
    ).reshape(NUM_PAGES, BLOCK_SIZE, 1, 3)
    INDEXER_PAGES_IN_PREFILL = torch.tensor([[100, 101], [110, 111], [120, 121]], dtype=torch.uint8).reshape(
        NUM_PAGES, BLOCK_SIZE, 1, 1
    )

    @classmethod
    def _empty_pages(cls, count: int, width: int) -> torch.Tensor:
        return torch.full((count, cls.BLOCK_SIZE, 1, width), cls.UNWRITTEN, dtype=torch.uint8)

    @staticmethod
    def _make_pd_worker(
        config: KVCacheConfig,
        block_size: int,
        *,
        worker_cls: type[_MemFabricPullWorker] = _MemFabricPullWorker,
        tp_rank: int = 0,
        tp_size: int = 1,
        dcp_rank: int = 0,
        dcp_size: int = 1,
        producer: bool = False,
        model_config: SimpleNamespace | None = None,
        static_forward_context: dict[str, SimpleNamespace] | None = None,
    ) -> _MemFabricPullWorker:
        worker = object.__new__(worker_cls)
        worker.kv_cache_config = config
        worker.engine_id = "engine-p" if producer else "engine-d"
        worker.kv_transfer_config = KVTransferConfig(
            kv_connector="MooncakeConnectorV2",
            kv_role="kv_producer" if producer else "kv_consumer",
            engine_id=worker.engine_id,
        )
        forward_context = (
            static_forward_context
            if static_forward_context is not None
            else {name: SimpleNamespace() for group in config.kv_cache_groups for name in group.layer_names}
        )
        worker.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=block_size, enable_fault_tolerance=False),
            compilation_config=SimpleNamespace(static_forward_context=forward_context),
            kv_transfer_config=worker.kv_transfer_config,
            model_config=model_config,
            speculative_config=None,
        )
        worker.ascend_config = SimpleNamespace(kvpp_config=SimpleNamespace(size=1))
        worker.tp_rank, worker.tp_size = tp_rank, tp_size
        worker.dcp_rank, worker.dcp_size = dcp_rank, dcp_size
        worker.pp_rank = worker.dp_rank = worker.pcp_rank = 0
        worker.pp_size = worker.dp_size = worker.pcp_size = 1
        worker.block_size, worker.side_channel_host = block_size, "127.0.0.1"
        worker.handshake_port = worker.te_rpc_port = (9000 if producer else 9100) + tp_rank
        return worker

    @classmethod
    def _build_pd_pull_harness(
        cls,
        monkeypatch: pytest.MonkeyPatch,
        *,
        fail_p_rank: int | None = None,
        local_main_scale: int = 1,
        remote_main_scale: int = 1,
    ) -> tuple[_HiSparsePullThread, torch.Tensor, torch.Tensor, _TestDCPToHiSparsePullEngine]:
        monkeypatch.setattr(transport, "global_memfabric_te", MagicMock())
        monkeypatch.setattr("torch.npu.set_device", lambda _: None)
        monkeypatch.setattr("torch.npu.current_device", lambda: 0)
        monkeypatch.setattr(_HiSparsePullThread, "start", lambda thread: thread.ready_event.set())
        monkeypatch.setattr(_HiSparsePullThread, "is_alive", lambda thread: thread.ready_event.is_set())

        main_spec = MLAAttentionSpec(block_size=cls.BLOCK_SIZE, num_kv_heads=1, head_size=3, dtype=torch.uint8)
        indexer_spec = replace(
            make_sfa_indexer_spec(cls.BLOCK_SIZE, replication_size=1), head_size=1, dtype=torch.uint8
        )
        hisparse_host_source = cls._empty_pages(cls.DECODE_HOST_NUM_BLOCKS, 3)
        indexer = cls._empty_pages(cls.DECODE_NUM_BLOCKS, 1)
        engine = _TestDCPToHiSparsePullEngine(hisparse_host_source, indexer)

        # P group order [Indexer, Main] intentionally differs from D [Main, Indexer].
        p_indexer_spec = replace(indexer_spec, sfa_dcp_replicated_indexer_size=2)
        p_groups = [
            KVCacheGroup(
                kv_cache_specs={cls.INDEXER_LAYER: p_indexer_spec},
                manager_config=FullAttentionManager.config(),
                block_size=cls.BLOCK_SIZE,
                dcp_sharded=p_indexer_spec.dcp_sharded,
            ),
            KVCacheGroup(
                kv_cache_specs={cls.MAIN_LAYER: main_spec},
                manager_config=FullAttentionManager.config(),
                block_size=cls.BLOCK_SIZE,
                dcp_sharded=main_spec.dcp_sharded,
            ),
        ]
        producers = []
        for rank, blocks in enumerate((list(cls.REMOTE_MAIN_BLOCKS), [cls.REMOTE_MAIN_BLOCKS[0]])):
            main = cls._empty_pages(cls.PREFILL_NUM_BLOCKS, 3)
            replica = cls._empty_pages(cls.PREFILL_NUM_BLOCKS * 2, 1)
            main[blocks] = cls.MAIN_PAGES_IN_PREFILL[rank::2]
            replica[list(cls.REMOTE_INDEXER_KERNEL_BLOCKS)] = cls.INDEXER_PAGES_IN_PREFILL
            nope, rope = (part.contiguous() for part in main.split([2, 1], dim=-1))
            caches = {cls.INDEXER_LAYER: [replica], cls.MAIN_LAYER: [nope, rope]}
            producer = cls._make_pd_worker(
                make_kv_cache_config(cls.PREFILL_NUM_BLOCKS, p_groups, caches),
                cls.BLOCK_SIZE,
                tp_rank=rank,
                tp_size=2,
                dcp_rank=rank,
                dcp_size=2,
                producer=True,
            )
            producer.engine = engine
            producer.register_kv_caches(caches)
            if remote_main_scale != 1:
                meta = producer.xfer_handshake_metadata
                assert meta is not None
                main_idx = meta.layer_names.index(cls.MAIN_LAYER)
                meta.block_size_scales[main_idx] = [remote_main_scale] * len(meta.block_size_scales[main_idx])
            session = f"{producer.side_channel_host}:{producer.te_rpc_port}"
            engine.sources[session] = (nope, rope, replica)
            if rank == fail_p_rank:
                engine.failed_session = session
            producers.append(producer)
        serve_producer_metadata(monkeypatch, *producers, dcp_size=2)

        d_groups = [
            KVCacheGroup(
                kv_cache_specs={cls.MAIN_LAYER: main_spec},
                manager_config=FullAttentionManager.config(),
                block_size=cls.BLOCK_SIZE,
                dcp_sharded=main_spec.dcp_sharded,
                host_resident=True,
            ),
            KVCacheGroup(
                kv_cache_specs={cls.INDEXER_LAYER: indexer_spec},
                manager_config=FullAttentionManager.config(),
                block_size=cls.BLOCK_SIZE,
                dcp_sharded=indexer_spec.dcp_sharded,
                role=KVCacheGroupRole.HISPARSE_INDEXER,
            ),
        ]
        destinations = {cls.MAIN_LAYER: [hisparse_host_source], cls.INDEXER_LAYER: [indexer]}
        model_config = SimpleNamespace(
            is_deepseek_mla=True, hf_text_config=SimpleNamespace(kv_lora_rank=2, qk_rope_head_dim=1)
        )
        consumer = cls._make_pd_worker(
            make_kv_cache_config(
                cls.DECODE_NUM_BLOCKS, d_groups, destinations, host_num_blocks=cls.DECODE_HOST_NUM_BLOCKS
            ),
            cls.BLOCK_SIZE,
            worker_cls=_HiSparsePDWorker,
            model_config=model_config,
        )
        consumer.engine = engine
        consumer.register_kv_caches(destinations)
        pull_thread = consumer._recving_thread
        assert isinstance(pull_thread, _HiSparsePullThread)
        if local_main_scale != 1:
            pull_thread.block_size_scales[pull_thread.layer_names.index(cls.MAIN_LAYER)][0] = local_main_scale
        return pull_thread, hisparse_host_source, indexer, engine

    @classmethod
    def _make_req_meta(
        cls,
        *,
        local_num_prompt_tokens: int = 5,
        remote_num_prompt_tokens: int = 5,
        num_cached_pages: int = 0,
    ) -> ReqMeta:
        num_computed_tokens: int = num_cached_pages * cls.BLOCK_SIZE
        num_pages = cdiv(remote_num_prompt_tokens, cls.BLOCK_SIZE)
        num_remote_blocks = cdiv(remote_num_prompt_tokens, cls.BLOCK_SIZE * cls.PREFILL_DCP_SIZE)
        host_blocks = list(cls.HISPARSE_HOST_SOURCE_BLOCKS[:num_pages])
        indexer_blocks = list(cls.INDEXER_BLOCKS[:num_pages])
        return ReqMeta(
            local_full_block_ids=(host_blocks, indexer_blocks),
            local_block_ids=(host_blocks[num_cached_pages:], indexer_blocks[num_cached_pages:]),
            remote_block_ids=(
                list(cls.REMOTE_INDEXER_LOGICAL_BLOCKS[:num_remote_blocks]),
                list(cls.REMOTE_MAIN_BLOCKS[:num_remote_blocks]),
            ),
            local_num_prompt_tokens=local_num_prompt_tokens,
            remote_num_prompt_tokens=remote_num_prompt_tokens,
            num_computed_tokens=num_computed_tokens,
            num_external_tokens=remote_num_prompt_tokens - num_computed_tokens,
            remote_host="127.0.0.1",
            remote_port=6000,
            remote_engine_id="engine-p",
            remote_request_id="request-p",
        )

    @pytest.mark.parametrize(
        "num_cached_pages",
        [0, 1, 2],
        ids=["prefix-miss", "partial-prefix-hit", "prefix-hit-tail-only"],
    )
    def test_pull_restores_uncached_host_source_and_single_indexer_replica(
        self, monkeypatch: pytest.MonkeyPatch, num_cached_pages: int
    ) -> None:
        # Setup: mark leading cached prefix pages so we can verify they are not overwritten.
        pull_thread, hisparse_host_source, indexer, engine = self._build_pd_pull_harness(monkeypatch)
        hisparse_host_source[list(self.HISPARSE_HOST_SOURCE_BLOCKS[:num_cached_pages])] = self.CACHED
        indexer[list(self.INDEXER_BLOCKS[:num_cached_pages])] = self.CACHED
        expected_host, expected_indexer = hisparse_host_source.clone(), indexer.clone()

        # Execute pull request.
        result = run_pull_request(pull_thread, self._make_req_meta(num_cached_pages=num_cached_pages))
        assert result.finished_recving == {"request-d"}
        assert result.failed_recving == set()

        # Check bytes. [0, num_cached_pages) is CACHED
        expected_host[list(self.HISPARSE_HOST_SOURCE_BLOCKS[num_cached_pages:])] = self.MAIN_PAGES_IN_PREFILL[
            num_cached_pages:
        ]
        expected_indexer[list(self.INDEXER_BLOCKS[num_cached_pages:])] = self.INDEXER_PAGES_IN_PREFILL[
            num_cached_pages:
        ]
        assert torch.equal(hisparse_host_source, expected_host)
        assert torch.equal(indexer, expected_indexer)

        # Check Host Source transfer sessions
        host_source_reads: _ReadSummary = engine.reads_to(hisparse_host_source)
        expected_host_sessions = 1 if num_cached_pages == 2 else 2
        assert len(host_source_reads.sessions) == expected_host_sessions

        # Check replicated SFA Indexer transfers: pulled from a single P replica with exact missing-page byte count.
        indexer_reads: _ReadSummary = engine.reads_to(indexer)
        assert len(indexer_reads.sessions) == 1
        assert indexer_reads.total_bytes == (self.NUM_PAGES - num_cached_pages) * indexer[0].nbytes

    def test_pull_respects_truncated_prefill_prompt(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When P truncated the 5th token (remote=4, 2 pages), Host pull restores only the 2 computed pages."""
        # Setup harness and request where P truncated the 5th token (remote=4 -> 2 pages).
        remote_num_pages = 2
        pull_thread, host, indexer, engine = self._build_pd_pull_harness(monkeypatch)
        expected_host, expected_indexer = host.clone(), indexer.clone()
        request = self._make_req_meta(
            local_num_prompt_tokens=5,
            remote_num_prompt_tokens=remote_num_pages * self.BLOCK_SIZE,
        )

        # Execute pull request.
        result = run_pull_request(pull_thread, request)
        assert result.finished_recving == {"request-d"}
        assert result.failed_recving == set()

        # Check landed bytes: only the 2 remote-computed pages are restored; unwritten slots stay untouched.
        expected_host[list(self.HISPARSE_HOST_SOURCE_BLOCKS[:remote_num_pages])] = self.MAIN_PAGES_IN_PREFILL[
            :remote_num_pages
        ]
        expected_indexer[list(self.INDEXER_BLOCKS[:remote_num_pages])] = self.INDEXER_PAGES_IN_PREFILL[
            :remote_num_pages
        ]
        assert torch.equal(host, expected_host)
        assert torch.equal(indexer, expected_indexer)

        # Check replicated SFA Indexer transfers: pulled from a single P replica for 2 pages only.
        indexer_reads: _ReadSummary = engine.reads_to(indexer)
        assert len(indexer_reads.sessions) == 1
        assert indexer_reads.total_bytes == remote_num_pages * indexer[0].nbytes

    @staticmethod
    def _capture_logged_exceptions(monkeypatch: pytest.MonkeyPatch) -> list[BaseException]:
        exceptions: list[BaseException] = []

        def record(*_args: object, **_kwargs: object) -> None:
            exc = sys.exc_info()[1]
            if exc is not None:
                exceptions.append(exc)

        monkeypatch.setattr(pull_worker.logger, "exception", record)
        return exceptions

    @pytest.mark.parametrize(
        ("fail_p_rank", "landed_pages", "failed_pages"),
        [(0, [1], [0, 2]), (1, [0, 2], [1])],
        ids=["p0-fails", "p1-fails"],
    )
    def test_pull_reports_producer_read_failure(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fail_p_rank: int,
        landed_pages: list[int],
        failed_pages: list[int],
    ) -> None:
        # Setup harness with one P rank configured to fail its read.
        pull_thread, host, _, engine = self._build_pd_pull_harness(monkeypatch, fail_p_rank=fail_p_rank)
        exceptions = self._capture_logged_exceptions(monkeypatch)
        expected_host = host.clone()

        # Execute pull request and check that the request fails with the intended Mooncake read error.
        result = run_pull_request(pull_thread, self._make_req_meta())
        assert result.finished_recving == {"request-d"}
        assert result.failed_recving == {"request-d"}
        assert engine.failed_session in {session for session, _ in engine.reads}
        assert len(exceptions) == 1
        assert isinstance(exceptions[0], RuntimeError)
        assert f"Mooncake KV transfer failed for remote PP/PCP/TP rank 0/0/{fail_p_rank}, ret=-1" in str(exceptions[0])

        # Check landed bytes: the healthy P rank's pages landed; the failed P rank's pages remain UNWRITTEN.
        landed_blocks = [self.HISPARSE_HOST_SOURCE_BLOCKS[page] for page in landed_pages]
        failed_blocks = [self.HISPARSE_HOST_SOURCE_BLOCKS[page] for page in failed_pages]
        expected_host[landed_blocks] = self.MAIN_PAGES_IN_PREFILL[landed_pages]
        expected_host[failed_blocks] = self.UNWRITTEN
        assert torch.equal(host, expected_host)

    @pytest.mark.parametrize(
        ("local_main_scale", "remote_main_scale", "expected_error"),
        [
            (2, 1, "local_scale must be 1, got 2"),
            (1, 2, "remote kernel block size"),
        ],
        ids=["invalid-local-scale", "invalid-remote-scale"],
    )
    def test_pull_rejects_invalid_host_scale_before_transfer(
        self,
        monkeypatch: pytest.MonkeyPatch,
        local_main_scale: int,
        remote_main_scale: int,
        expected_error: str,
    ) -> None:
        # Setup harness with an invalid D or P main-layer block scale (kernel block size != Host Source page size).
        pull_thread, host, _, engine = self._build_pd_pull_harness(
            monkeypatch, local_main_scale=local_main_scale, remote_main_scale=remote_main_scale
        )
        exceptions = self._capture_logged_exceptions(monkeypatch)
        expected_host = host.clone()

        # Execute pull request and check that layout validation rejects it with the expected ValueError.
        result = run_pull_request(pull_thread, self._make_req_meta(num_cached_pages=2))
        assert result.finished_recving == {"request-d"}
        assert result.failed_recving == {"request-d"}
        assert len(exceptions) == 1
        assert isinstance(exceptions[0], ValueError)
        assert expected_error in str(exceptions[0])

        # Check side effects: zero transfers issued, bad remote metadata not cached, Host buffer untouched.
        assert engine.reads == []
        assert "engine-p" not in pull_thread.remote_metadata
        assert torch.equal(host, expected_host)
