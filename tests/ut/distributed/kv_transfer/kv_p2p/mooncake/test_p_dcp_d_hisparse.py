# SPDX-License-Identifier: Apache-2.0
"""Byte-level P(DCP/PCP) -> D(HiSparse, DCP=1) pull and layerwise push tests over CPU buffers."""

import ctypes
import sys
from dataclasses import replace
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheGroupRole,
    MambaSpec,
    MLAAttentionSpec,
)

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake import test_push_sending
from tests.ut.distributed.kv_transfer.kv_p2p.mooncake.test_kv_sharing import (
    CopyingTransferEngine,
    make_kv_cache_config,
    run_pull_request,
    serve_producer_metadata,
)
from tests.ut.distributed.kv_transfer.kv_p2p.mooncake.test_push_dcp import metadata as push_metadata
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import (
    _HiSparseDestinationCaches,
    _HiSparsePDWorker,
    _HiSparsePullThread,
    _MemFabricPushWorker,
    validate_hisparse_pd_config,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_worker, transport
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import MooncakeMetadataThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import _MemFabricPullWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import MooncakePushConnectorWorker
from vllm_ascend.hisparse.indexer_pool import IndexerManager

from .helpers import (
    make_group,
    make_metadata_groups,
    make_pp_metadata,
    make_sfa_indexer_spec,
    make_transfer_metadata,
    vllm_dcp_ranks_by_worker,
)

push_worker = test_push_sending.worker

# Sentinel byte values shared across pull and push CPU-buffer assertions.
UNWRITTEN = 255
CACHED = 254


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
        return torch.full((count, cls.BLOCK_SIZE, 1, width), UNWRITTEN, dtype=torch.uint8)

    @staticmethod
    def _make_pd_worker(
        config: KVCacheConfig,
        block_size: int,
        *,
        worker_cls: type[MooncakeBaseConnectorWorker] = _MemFabricPullWorker,
        tp_rank: int = 0,
        tp_size: int = 1,
        dcp_rank: int = 0,
        dcp_size: int = 1,
        producer: bool = False,
        model_config: SimpleNamespace | None = None,
        static_forward_context: dict[str, SimpleNamespace] | None = None,
    ) -> MooncakeBaseConnectorWorker:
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
        p_groups = [
            KVCacheGroupSpec([cls.INDEXER_LAYER], replace(indexer_spec, sfa_dcp_replicated_indexer_size=2)),
            KVCacheGroupSpec([cls.MAIN_LAYER], main_spec),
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
            KVCacheGroupSpec([cls.MAIN_LAYER], main_spec, host_resident=True),
            KVCacheGroupSpec([cls.INDEXER_LAYER], indexer_spec, role=KVCacheGroupRole.HISPARSE_INDEXER),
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
        hisparse_host_source[list(self.HISPARSE_HOST_SOURCE_BLOCKS[:num_cached_pages])] = CACHED
        indexer[list(self.INDEXER_BLOCKS[:num_cached_pages])] = CACHED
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
        expected_host[failed_blocks] = UNWRITTEN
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


@pytest.mark.parametrize(
    "pcp,tp,dcp,replication,split,chunks,prefix,prompt,external,interleave,layer_ids",
    [
        (2, 2, 2, 1, False, (22,), 1, 22, 20, 4, (1,)),  # TP replicas of the same DCP group
        (2, 2, 4, 1, True, (22,), 1, 22, 20, 4, (1,)),  # One group across PCP and TP
        (2, 2, 4, 1, True, (22,), 5, 22, 16, 4, (0, 1)),  # Cross-stripe prefix (dcp_rank=1) + rotating 2 layers
        (4, 1, 4, 4, False, (19, 22), 1, 22, 20, 4, (1,)),  # Replicated Indexer and empty final stripes
        (2, 2, 2, 2, True, (19, 22), 1, 22, 20, 4, (1,)),
        (2, 2, 4, 4, True, (19, 22), 1, 22, 20, 4, (1,)),  # Full PCP+DCP=4 with replicated Indexer and split KV
        (2, 2, 4, 1, False, (4,), 1, 4, 2, 4, (1,)),  # Single global page [1, 3) owned only by rank 0
        (2, 2, 2, 1, False, (22,), 1, 22, 20, 8, (1,)),  # Multi-block stripe: rank 0 boundaries, rank 1 interior
        (2, 2, 2, 1, False, (17,), 0, 17, 16, 4, (1,)),  # Block-aligned boundaries [0, 16)
    ],
)
def test_push_offloaded_dcp_to_hisparse(
    push_worker, monkeypatch, pcp, tp, dcp, replication, split, chunks, prefix, prompt, external, interleave, layer_ids
):
    """Push a restored prefix and new KV (including rotating shared layers) to one Host Source and both Indexers."""
    block_size = 4
    block_bytes = block_size * 2  # 2 bytes/token (merged main nope+rope or packed indexer k+scale)
    # Decode per layer (3 x 128 B): D0 Host [0, 128), D0 Indexer [128, 256), D1 Indexer [256, 384).
    dest_layer_stride = 384
    dest_d0_indexer_offset, dest_d1_indexer_offset = 128, 256
    # Prefill rotating source (4 x 128 B): main [0, 128/256), rope [128, 256), indexer k [256, 384), scale [384, 512).
    source_rope_offset, source_indexer_k_offset, source_indexer_scale_offset = 128, 256, 384
    # Distinct byte offsets so main nope/rope, indexer k/scale, and rotating layers cannot alias each other.
    layer_salt_step, main_rope_tag, indexer_k_tag, indexer_scale_tag = 16, 32, 64, 96

    stripe_pages = interleave // block_size
    p_blocks, host_blocks, index_blocks = (3, 1, 2), (5, 2, 1, 6, 3, 4), (2, 1, 4, 3, 6, 5)
    num_layers = len(layer_ids)
    layer_names = [f"model.layers.{i}.{kind}" for i in layer_ids for kind in ("attn", "indexer")]
    main_spec = MLAAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=2, dtype=torch.uint8)
    index_spec = replace(make_sfa_indexer_spec(block_size, replication), head_size=1, dtype=torch.uint8, scale_dim=1)
    main_sizes = [block_size, block_size] if split else [block_bytes]
    sizes = [main_sizes, [block_size, block_size]] * num_layers

    # D rank 1 shares rank 0's Host Source while each D rank keeps its own Indexer per layer.
    remote = make_metadata_groups(
        engine_id="d",
        tp_size=2,
        pp_metadata=make_pp_metadata(
            layer_names=layer_names,
            layer_block_sizes=[block_size] * (2 * num_layers),
            group_indices=[0, 1] * num_layers,
            block_lens=[[block_bytes]] * (2 * num_layers),
            block_strides=[[block_bytes]] * (2 * num_layers),
            hisparse_host_layers=tuple(f"model.layers.{i}.attn" for i in layer_ids),
            tp_base_addrs={
                0: [
                    addr
                    for idx in range(num_layers)
                    for addr in ([idx * dest_layer_stride], [idx * dest_layer_stride + dest_d0_indexer_offset])
                ],
                1: [
                    addr
                    for idx in range(num_layers)
                    for addr in ([], [idx * dest_layer_stride + dest_d1_indexer_offset])
                ],
            },
            tp_layer_indices={0: list(range(2 * num_layers)), 1: list(range(1, 2 * num_layers, 2))},
        ),
    )
    destination: np.ndarray = np.full(dest_layer_stride * num_layers, UNWRITTEN, dtype=np.uint8)
    source: np.ndarray = np.full(512, UNWRITTEN, dtype=np.uint8)
    writes: list[int] = []

    def mock_rdma_copy(session, src, dst, lengths):
        for start, target, size in zip(src, dst, lengths, strict=True):
            destination[target : target + size] = source[start : start + size]
            writes.append(size)
        return 0

    def fill_source(end: int, dcp_rank: int, salt: int) -> None:
        # The shared slot becomes valid only after the layer is restored and computed.
        for token in range(end):
            page, row = divmod(token, block_size)
            stripe, inner = divmod(page, stripe_pages)
            block = p_blocks[stripe // dcp]
            if stripe % dcp == dcp_rank:
                offset = (block * stripe_pages + inner) * block_size + row
                if split:
                    source[offset], source[source_rope_offset + offset] = (
                        token + salt,
                        token + main_rope_tag + salt,
                    )
                else:
                    source[2 * offset : 2 * offset + 2] = (token + salt, token + main_rope_tag + salt)
            if replication > 1 or stripe % dcp == dcp_rank:
                index_page = block * (stripe_pages * replication) + page % (stripe_pages * replication)
                offset = index_page * block_size + row
                source[source_indexer_k_offset + offset], source[source_indexer_scale_offset + offset] = (
                    token + indexer_k_tag + salt,
                    token + indexer_scale_tag + salt,
                )

    monkeypatch.setattr(MooncakePushConnectorWorker, "_get_remote_metadata", lambda _self, _params: remote)

    # Create and run tp*pcp push workers
    for rank, dcp_rank in enumerate(vllm_dcp_ranks_by_worker(tp, pcp, dcp)):
        sender = _MemFabricPushWorker(push_worker.vllm_config, "p", None)
        sender.tp_size, sender.pcp_size, sender.dcp_size = tp, pcp, dcp
        sender.tp_rank, sender.pcp_rank = divmod(rank, pcp)
        sender.dcp_rank = dcp_rank
        sender.delay_free = False
        sender._shared_layer_indices = {f"model.layers.{i}.{k}": i for i in layer_ids for k in ("attn", "indexer")}
        sender.kv_cache_specs = [main_spec, index_spec]
        sender.kv_cache_config = SimpleNamespace(kv_cache_groups=[make_group(main_spec)])
        sender.layer_name_to_spec_index = {name: idx % 2 for idx, name in enumerate(layer_names)}
        sender.transfer_metadata = make_transfer_metadata(
            layer_names=layer_names,
            layer_block_sizes=[block_size * stripe_pages, block_size * stripe_pages * replication] * num_layers,
            block_size_scales=[[stripe_pages] * len(main_sizes), [stripe_pages * replication] * 2] * num_layers,
            block_shapes=[[(block_size, size // block_size) for size in layer] for layer in sizes],
            # All layers share one rotating physical source buffer.
            base_addrs=[
                [0, source_rope_offset] if split else [0],
                [source_indexer_k_offset, source_indexer_scale_offset],
            ]
            * num_layers,
            block_lens=sizes,
            block_strides=sizes,
            cp_kv_cache_interleave_size=interleave,
            indexer_replication_sizes=[0, replication] * num_layers,
        )
        sender.engine.batch_transfer_sync_write.side_effect = mock_rdma_copy
        sender._send_done = MagicMock(return_value=True)
        sender.register_kv_caches({})
        try:
            restored = 16 if chunks[0] > 16 else 0
            computed = restored
            for end in chunks:  # Mock Chunked Prefill
                meta = push_metadata(computed, end, prompt=prompt, prefix=prefix)
                meta.push_send_requests["p-request"] = replace(
                    meta.push_send_requests["p-request"],
                    local_block_ids=(p_blocks,),
                    remote_block_ids=(host_blocks, index_blocks),
                    remote_num_external_tokens=external,  # D replays the last prompt token.
                    num_external_tokens=restored if computed == restored else 0,
                )
                sender.start_load_kv(meta)
                for idx, layer_id in enumerate(layer_ids):  # in one prefill step
                    fill_source(end, dcp_rank, idx * layer_salt_step)
                    sender.save_kv_layer(f"model.layers.{layer_id}.attn")  # push
                    sender.wait_for_layer_reuse(layer_id)
                    source.fill(UNWRITTEN)
                sender.wait_for_save()
                computed = end
            test_push_sending.wait_for_completions(sender)
            assert sender._send_done.call_count == 2
            assert all(call.args[1] is None for call in sender._send_done.call_args_list)
        finally:
            sender.shutdown()

    expected: np.ndarray = np.full(dest_layer_stride * num_layers, UNWRITTEN, dtype=np.uint8)
    for idx in range(num_layers):
        layer_base, salt = idx * dest_layer_stride, idx * layer_salt_step
        for token in range(prefix, prefix + external):
            page, row = divmod(token, block_size)
            host = layer_base + host_blocks[page] * block_bytes + row * 2
            expected[host : host + 2] = (token + salt, token + main_rope_tag + salt)
            for base in (dest_d0_indexer_offset, dest_d1_indexer_offset):
                key = layer_base + base + index_blocks[page] * block_bytes + row
                expected[key], expected[key + block_size] = (
                    token + indexer_k_tag + salt,
                    token + indexer_scale_tag + salt,
                )
    np.testing.assert_array_equal(destination, expected)
    assert sum(writes) == np.count_nonzero(expected != UNWRITTEN)


def test_push_dcp4_to_hisparse_packed_indexer_and_kda_end_to_end(request, monkeypatch):
    """Push two chunks to a shared Host, packed C8 pages and the final KDA checkpoint."""
    bs, pages_per_slab, num_blocks, page_stride = 4, 4, 2, 16
    pcp, tp, dcp, prefix, prompt, external = 2, 2, 4, 1, 22, 20
    layers = ["model.layers.0.attn", "model.layers.0.indexer", "model.layers.1.kda"]
    main, indexer, kda = layers
    host_spec = MLAAttentionSpec(block_size=bs, num_kv_heads=1, head_size=2, dtype=torch.uint8)
    idx_spec = replace(
        make_sfa_indexer_spec(bs, 1), head_size=1, dtype=torch.int8, scale_dim=1, scale_dtype=torch.float16
    )
    d_mamba = MambaSpec(block_size=bs, shapes=((2, 4, 2), (2, 2, 2)), dtypes=(torch.uint8, torch.uint8))
    p_mamba = replace(d_mamba, shapes=((1, 4, 2), (1, 2, 2)))

    def buffer(*shape):
        return torch.full(shape, UNWRITTEN, dtype=torch.uint8)

    d_host = buffer(7, 1, bs, 2)
    d_idx = [buffer(num_blocks * pages_per_slab, page_stride) for _ in range(tp)]
    d_states = [buffer(num_blocks, 64) for _ in range(tp)]
    packed = IndexerManager.config(blocks_per_slab=pages_per_slab, other_blocks=1)
    groups = [
        KVCacheGroupSpec([main], host_spec, host_resident=True, role="hisparse_source"),
        KVCacheGroup({indexer: idx_spec}, packed, bs, role="hisparse_indexer"),
        KVCacheGroup({kda: d_mamba}, MambaManager.config(), bs),
    ]
    storage = {main: d_host, indexer: d_idx[0], kda: d_states[0]}
    config = make_kv_cache_config(num_blocks, groups, storage, host_num_blocks=len(d_host))
    config.hisparse_shared_host_pool = True

    # Register real D views before the sender fixture stubs out base registration.
    metadata = {}
    for rank, pages in enumerate(d_idx):
        worker = TestPrefillDCPToDecodeHiSparse._make_pd_worker(
            config, bs, worker_cls=_HiSparseDestinationCaches, tp_rank=rank, tp_size=tp
        )
        worker.engine_id = "d"
        worker.kv_transfer_config.kv_connector_extra_config["use_layerwise"] = True
        worker._cache_kind = validate_hisparse_pd_config(worker.kv_transfer_config, config)
        worker._register_transfer_buffers = MagicMock()
        key = pages[:, :bs].view(torch.int8)
        scale = pages[:, bs : 3 * bs].view(torch.float16)
        state = d_states[rank][:, : d_mamba.page_size_bytes]
        worker.register_kv_caches(
            {main: d_host, indexer: (key[:, :, None, None], scale[:, :, None, None]), kda: state[:, None, None, :]}
        )
        worker._set_host_handshake_layout()
        metadata[rank] = worker.xfer_handshake_metadata

    thread = MooncakeMetadataThread.__new__(MooncakeMetadataThread)
    thread.engine_id, thread.pp_size, thread.pcp_size, thread.tp_size, thread.use_kv_pp = "d", 1, 1, tp, False
    pp = thread._merge_metadata_by_pp_rank(metadata)[0]
    assert (pp.num_blocks, pp.block_size, pp.cp_kv_cache_interleave_size) == (num_blocks, bs, bs)
    assert metadata[0].block_size_scales == [[1], [1, 1], [1, 1]]
    assert metadata[1].block_size_scales == [[1, 1], [1, 1]]
    assert pp.block_strides[1] == [page_stride, page_stride]
    assert pp.block_lens[1] == [bs, 2 * bs]
    remote = make_metadata_groups(engine_id="d", tp_size=tp, pp_metadata=pp)
    push_worker = request.getfixturevalue("push_worker")
    monkeypatch.setattr(MooncakePushConnectorWorker, "_get_remote_metadata", lambda _self, _params: remote)

    # Every logical Indexer ID is outside the physical ID range, across both slabs.
    p_blocks, host_blocks, index_blocks = (3, 1, 2), (5, 2, 1, 6, 3, 4), (2, 5, 3, 7, 4, 6)
    assert min(index_blocks) >= pp.num_blocks
    destinations = (d_host, *d_idx, *d_states)
    writes = []
    for rank, dcp_rank in enumerate(vllm_dcp_ranks_by_worker(tp, pcp, dcp)):
        p_main, p_key, p_scale = buffer(4, bs, 2), buffer(4, bs), buffer(4, bs, 2)
        conv, recurrent = buffer(2, 1, 4, 2), buffer(2, 1, 2, 2)
        sources = ((p_main,), (p_key, p_scale), (conv, recurrent))
        sizes = [[part[0].nbytes for part in layer] for layer in sources]

        def mock_rdma_copy(_session, src, dst, lengths, buffers=sources):
            contains = _TestDCPToHiSparsePullEngine.contains
            for s, t, n in zip(src, dst, lengths, strict=True):
                assert any(contains(buf, s, n) for layer in buffers for buf in layer)
                assert any(contains(buf, t, n) for buf in destinations)
                ctypes.memmove(int(t), int(s), int(n))
                writes.append(int(n))
            return 0

        sender = _MemFabricPushWorker(push_worker.vllm_config, "p", None)
        sender.tp_size, sender.pcp_size, sender.dcp_size = tp, pcp, dcp
        sender.tp_rank, sender.pcp_rank = divmod(rank, pcp)
        sender.dcp_rank, sender.delay_free = dcp_rank, False
        sender._shared_layer_indices = {main: 0, indexer: 0, kda: 1}
        sender.kv_cache_specs = [host_spec, idx_spec, p_mamba]
        sender.kv_cache_config = SimpleNamespace(
            kv_cache_groups=[make_group(host_spec), KVCacheGroup({kda: p_mamba}, MambaManager.config(), bs)]
        )
        sender.layer_name_to_spec_index = {name: i for i, name in enumerate(layers)}
        sender.transfer_metadata = make_transfer_metadata(
            layer_names=layers,
            group_indices=[0, 0, 1],
            layer_block_sizes=[bs] * 3,
            block_size_scales=[[1], [1, 1], [1, 1]],
            block_shapes=[[(bs, 2)], [(bs, 1), (bs, 1)], list(p_mamba.shapes)],
            base_addrs=[[part.data_ptr() for part in layer] for layer in sources],
            block_lens=sizes,
            block_strides=sizes,
            cp_kv_cache_interleave_size=bs,
            indexer_replication_sizes=[0, 1, 0],
        )
        sender.engine.batch_transfer_sync_write.side_effect = mock_rdma_copy
        sender._send_done = MagicMock(return_value=True)
        sender.register_kv_caches({})
        try:
            for start, end in ((0, 12), (12, prompt)):
                meta = push_metadata(start, end, prompt=prompt, prefix=prefix)
                meta.push_send_requests["p-request"] = replace(
                    meta.push_send_requests["p-request"],
                    local_block_ids=(p_blocks, (1,)),
                    remote_block_ids=(host_blocks, index_blocks, (1,)),
                    remote_num_external_tokens=external,
                    num_external_tokens=0,
                )
                sender.start_load_kv(meta)
                for tok in range(start, end):
                    page, row = divmod(tok, bs)
                    if page % dcp == dcp_rank:
                        blk = p_blocks[page // dcp]
                        p_main[blk, row, 0], p_main[blk, row, 1] = tok + 1, tok + 33
                        p_key[blk, row] = tok + 65
                        p_scale[blk, row, 0], p_scale[blk, row, 1] = tok + 97, tok + 129
                sender.save_kv_layer(main)
                before = [slab.clone() for slab in d_states]
                if end == prompt:
                    conv[1] = torch.arange(8, dtype=torch.uint8).view(1, 4, 2) + 128 + rank * 16
                    recurrent[1] = torch.arange(4, dtype=torch.uint8).view(1, 2, 2) + 192 + rank * 16
                sender.save_kv_layer(kda)
                sender.wait_for_layer_reuse(0)
                sender.wait_for_layer_reuse(1)
                sender.wait_for_save()
                if end < prompt:
                    assert all(torch.equal(s, b) for s, b in zip(d_states, before, strict=True))
            test_push_sending.wait_for_completions(sender)
            assert sender._send_done.call_count == 2
            assert all(call.args[1] is None for call in sender._send_done.call_args_list)
        finally:
            sender.shutdown()

    exp_host, exp_idx = torch.full_like(d_host, UNWRITTEN), torch.full_like(d_idx[0], UNWRITTEN)
    for tok in range(prefix, prefix + external):
        page, row = divmod(tok, bs)
        exp_host[host_blocks[page], 0, row, 0], exp_host[host_blocks[page], 0, row, 1] = tok + 1, tok + 33
        target = exp_idx[index_blocks[page]]
        target[row], target[bs + 2 * row], target[bs + 2 * row + 1] = tok + 65, tok + 97, tok + 129
    assert torch.equal(d_host, exp_host)
    assert all(torch.equal(pages, exp_idx) for pages in d_idx)

    for d_tp, state in enumerate(d_states):
        expected = torch.full_like(state, UNWRITTEN)
        for shard in range(pcp):
            rank = d_tp * pcp + shard
            expected[1, shard * 8 : (shard + 1) * 8] = torch.arange(8) + 128 + rank * 16
            expected[1, 16 + shard * 4 : 16 + (shard + 1) * 4] = torch.arange(4) + 192 + rank * 16
        assert torch.equal(state, expected)
    assert sum(writes) == sum(int((b != UNWRITTEN).sum()) for b in destinations)
