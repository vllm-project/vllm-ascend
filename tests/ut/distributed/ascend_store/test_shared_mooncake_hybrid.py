# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Comprehensive CPU unit tests for Mooncake SharedPoolTransfer cross-TP hybrid reuse."""

from __future__ import annotations

import ctypes
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, UniformTypeKVCacheSpecs
from vllm_ascend.core.kv_cache_compat import LegacyMambaSpec as MambaSpec
from vllm_ascend.core.kv_cache_compat import LegacyMLAAttentionSpec as MLAAttentionSpec
from vllm_ascend.utils import vllm_version_is

if not vllm_version_is("0.34.0"):
    from vllm.model_executor.layers.mamba.mamba_utils import create_conv_temporal_state_spec
from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    StoreCapacityError,
    TransferCompletionUnknown,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import (
    MooncakeBackend,
    SsdPrefetchConf,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.in_flight_save_blocks import InFlightSaveBlockTracker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    BoundaryPut,
    LoadSpec,
    ReqMeta,
    StoreLookupResult,
    block_hash_to_str,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metrics import AscendStoreKVConnectorStats
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.request_state import RequestTracker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import (
    SharedPoolTransfer,
    validate_shared_pool,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import GlobalTE
from vllm_ascend.distributed.kv_transfer.utils.utils import (
    align_register_start,
    collect_storage_merged_register_regions,
)
from vllm_ascend.worker.v2.kv_connector import MambaCopyKVConnector


class FakeMooncakeNativeStore:
    """In-memory MooncakeDistributedStore supporting multi-buffer byte-exact PUT/GET."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.objects: dict[str, bytes] = {}
        self.registered: dict[int, int] = {}
        self.exist_calls: list[list[str]] = []
        self.put_calls: list[list[str]] = []
        self.get_calls: list[list[str]] = []
        self.put_status_override: dict[str, int] = {}
        self.get_count_override: dict[str, int] = {}
        self.put_exception: Exception | None = None
        self.get_exception: Exception | None = None
        self.put_blocker: threading.Event | None = None
        self.put_entered: threading.Event | None = None
        self.get_blocker: threading.Event | None = None
        self.get_entered: threading.Event | None = None
        self.closed = False

    def register_buffer(self, ptr: int, size: int) -> int:
        with self._lock:
            self.registered[ptr] = size
        return 0

    def unregister_buffer(self, ptr: int) -> int:
        with self._lock:
            self.registered.pop(ptr, None)
        return 0

    def close(self) -> int:
        self.closed = True
        return 0

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        with self._lock:
            self.exist_calls.append(list(keys))
            return [1 if k in self.objects else 0 for k in keys]

    def batch_put_from_multi_buffers(
        self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]], _cfg: object
    ) -> list[int]:
        if self.put_entered is not None:
            self.put_entered.set()
        if self.put_blocker is not None:
            self.put_blocker.wait(timeout=5.0)
        if self.put_exception is not None:
            raise self.put_exception
        with self._lock:
            self.put_calls.append(list(keys))
            results: list[int] = []
            for key, part_addrs, part_sizes in zip(keys, addrs, sizes, strict=True):
                if key in self.put_status_override:
                    results.append(self.put_status_override[key])
                    continue
                payload = b"".join(
                    ctypes.string_at(addr, size) for addr, size in zip(part_addrs, part_sizes, strict=True)
                )
                self.objects[key] = payload
                results.append(0)
            return results

    def batch_get_into_multi_buffers(
        self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]
    ) -> list[int]:
        if self.get_entered is not None:
            self.get_entered.set()
        if self.get_blocker is not None:
            self.get_blocker.wait(timeout=5.0)
        if self.get_exception is not None:
            raise self.get_exception
        with self._lock:
            self.get_calls.append(list(keys))
            results: list[int] = []
            for key, part_addrs, part_sizes in zip(keys, addrs, sizes, strict=True):
                if key in self.get_count_override:
                    results.append(self.get_count_override[key])
                    continue
                payload = self.objects.get(key)
                if payload is None:
                    results.append(-704)
                    continue
                offset = 0
                for addr, size in zip(part_addrs, part_sizes, strict=True):
                    chunk = payload[offset : offset + size]
                    if chunk:
                        ctypes.memmove(addr, chunk, len(chunk))
                    offset += len(chunk)
                results.append(offset)
            return results


def _make_backend(
    native: FakeMooncakeNativeStore,
    *,
    replica_num: int = 1,
    with_soft_pin: bool = False,
) -> MooncakeBackend:
    backend = MooncakeBackend.__new__(MooncakeBackend)
    backend.store = native
    backend._device_regions = {}
    backend._released_regions = set()
    backend._completion_unknown = False
    backend._use_store_independent_te = True
    backend._use_fabric_mem = False
    backend._prefetch_conf = SsdPrefetchConf.disabled()
    backend._lazy_init = False
    backend._store_initialized = True
    backend._store_init_lock = threading.Lock()
    backend.local_seg = "127.0.0.1:0"
    backend.device_id = 0
    backend.set_device = lambda: None  # type: ignore[method-assign]
    backend._build_replicate_config = lambda: SimpleNamespace(  # type: ignore[method-assign]
        replica_num=replica_num,
        with_soft_pin=with_soft_pin,
    )
    return backend


def _make_hybrid_rank(
    native: FakeMooncakeNativeStore,
    *,
    local_tp: int,
    rank: int,
    store_tp: int = 4,
    num_kv_heads: int = 4,
    head_dim: int = 16,
    num_attn_target: int = 2,
    num_attn_draft: int = 1,
    num_gdn_groups: int = 3,
    layers_per_gdn: int = 2,
    gdn_k_heads: int = 4,
    gdn_v_heads: int = 8,
    gdn_head_dim: int = 8,
    conv_kernel: int = 4,
    block_size: int = 896,
    hash_block_size: int = 128,
    num_blocks: int = 4,
    lookahead: int = 1,
    source: bool = True,
    fill_seed: int = 17,
    kv_role: str = "kv_both",
    enable_lookup: bool | None = None,
) -> tuple[SharedPoolTransfer, dict[str, tuple[torch.Tensor, ...]], MooncakeBackend]:
    backend = _make_backend(native)
    caches: dict[str, tuple[torch.Tensor, ...]] = {}
    kv_cache_groups = []
    static_forward_context = {}

    # FullAttention group (target + MTP draft in one uniform group, HND layout).
    attn_local_heads = max(1, num_kv_heads // local_tp)
    attn_specs: dict[str, FullAttentionSpec] = {}
    kernel_block_size = hash_block_size
    kernels_per_block = block_size // kernel_block_size
    replicas = max(1, local_tp // num_kv_heads)
    logical_rank = rank // replicas
    for idx in range(num_attn_target + num_attn_draft):
        is_draft = idx >= num_attn_target
        name = f"mtp.layer.{idx}.attn" if is_draft else f"model.layers.{idx}.self_attn.attn"
        attn_specs[name] = FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=attn_local_heads,
            head_size=head_dim,
            dtype=torch.bfloat16,
            head_size_v=head_dim,
            max_tp_shards=num_kv_heads,
            is_draft=is_draft,
        )
        static_forward_context[name] = SimpleNamespace(is_draft_layer=is_draft)
        k_t = torch.zeros(
            (num_blocks * kernels_per_block, attn_local_heads, kernel_block_size, head_dim), dtype=torch.bfloat16
        )
        v_t = torch.zeros_like(k_t)
        if source:
            # Fill deterministically by global head index so TP1/TP2/TP4 match bit-for-bit.
            g_start = logical_rank * attn_local_heads
            for b in range(num_blocks):
                for kp in range(kernels_per_block):
                    for lh in range(attn_local_heads):
                        gh = g_start + lh
                        seq_kp = (b - 1) * kernels_per_block + kp if b > 0 else -(kp + 1)
                        gen = torch.Generator().manual_seed(fill_seed + idx * 10000 + seq_kp * 30 + gh)
                        k_t[b * kernels_per_block + kp, lh] = torch.randn(
                            (kernel_block_size, head_dim), generator=gen
                        ).to(torch.bfloat16)
                        v_t[b * kernels_per_block + kp, lh] = torch.randn(
                            (kernel_block_size, head_dim), generator=gen
                        ).to(torch.bfloat16)
        caches[name] = (k_t, v_t)

    kv_cache_groups.append(
        SimpleNamespace(
            layer_names=list(attn_specs),
            kv_cache_spec=UniformTypeKVCacheSpecs(block_size=block_size, kv_cache_specs=attn_specs),
        )
    )

    # GDN / Mamba state groups (packed BF16 conv_state [Q|K|V] + FP32 ssm_state).
    k_per_rank = gdn_k_heads // local_tp
    v_per_rank = gdn_v_heads // local_tp
    qk_dim = k_per_rank * gdn_head_dim
    v_dim = v_per_rank * gdn_head_dim
    conv_channels = 2 * qk_dim + v_dim
    conv_rows = conv_kernel - 1
    conv_shape = (conv_rows, conv_channels)
    ssm_shape = (v_per_rank, gdn_head_dim, gdn_head_dim)
    conv_bytes = conv_rows * conv_channels * 2
    ssm_bytes = v_per_rank * gdn_head_dim * gdn_head_dim * 4
    page_stride = conv_bytes + ssm_bytes
    for g in range(num_gdn_groups):
        gdn_specs: dict[str, MambaSpec] = {}
        for l_idx in range(layers_per_gdn):
            name = f"model.layers.g{g}_l{l_idx}.linear_attn"
            spec = MambaSpec(
                shapes=(conv_shape, ssm_shape),
                dtypes=(torch.bfloat16, torch.float32),
                block_size=block_size,
                mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
                mamba_cache_mode="align",
            )
            if not vllm_version_is("0.34.0"):
                spec = create_conv_temporal_state_spec(spec, {"q": qk_dim, "k": qk_dim, "v": v_dim})
            gdn_specs[name] = spec
            raw = torch.zeros((num_blocks, page_stride), dtype=torch.uint8)
            conv_view = raw[:, :conv_bytes].view(torch.bfloat16).view(num_blocks, *conv_shape)
            ssm_view = raw[:, conv_bytes:].view(torch.float32).view(num_blocks, *ssm_shape)
            if source:
                # Fill global [Q | K | V] channels deterministically by global position so TP1/2/4 agree bit-for-bit.
                total_qk = gdn_k_heads * gdn_head_dim
                total_v = gdn_v_heads * gdn_head_dim
                for b in range(num_blocks):
                    gen = torch.Generator().manual_seed(fill_seed + 50000 + g * 1000 + l_idx * 100 + b)
                    full_q = torch.randn((conv_rows, total_qk), generator=gen).to(torch.bfloat16)
                    full_k = torch.randn((conv_rows, total_qk), generator=gen).to(torch.bfloat16)
                    full_v = torch.randn((conv_rows, total_v), generator=gen).to(torch.bfloat16)
                    full_ssm = torch.randn((gdn_v_heads, gdn_head_dim, gdn_head_dim), generator=gen)
                    q_slice = full_q[:, rank * qk_dim : (rank + 1) * qk_dim]
                    k_slice = full_k[:, rank * qk_dim : (rank + 1) * qk_dim]
                    v_slice = full_v[:, rank * v_dim : (rank + 1) * v_dim]
                    conv_view[b].copy_(torch.cat([q_slice, k_slice, v_slice], dim=1))
                    ssm_view[b].copy_(full_ssm[rank * v_per_rank : (rank + 1) * v_per_rank])
            caches[name] = (conv_view, ssm_view)
        kv_cache_groups.append(
            SimpleNamespace(
                layer_names=list(gdn_specs),
                kv_cache_spec=UniformTypeKVCacheSpecs(block_size=block_size, kv_cache_specs=gdn_specs),
            )
        )

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True, use_mla=False),
        speculative_config=SimpleNamespace(use_eagle=lambda: lookahead > 0, draft_model_config=None)
        if lookahead > 0
        else None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=local_tp,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        cache_config=SimpleNamespace(use_kda_recoverssm=False),
        kv_events_config=None,
        num_hash_lookahead_tokens=lookahead,
        compilation_config=SimpleNamespace(static_forward_context=static_forward_context),
        kv_transfer_config=SimpleNamespace(
            kv_connector="AscendStoreConnector",
            kv_role=kv_role,
            kv_connector_extra_config={
                "backend": "mooncake",
                "store_tp_size": store_tp,
                "load_async": True,
                "save_decode_cache": True,
                "cache_prefix": "qwen38-test-v1",
                "discard_partial_chunks": True,
                **({} if enable_lookup is None else {"enable_lookup": enable_lookup}),
            },
        ),
    )
    kv_cache_config = SimpleNamespace(
        num_blocks=num_blocks,
        hash_block_size=hash_block_size,
        cache_hit_alignment_tokens=hash_block_size,
        kv_cache_groups=kv_cache_groups,
    )
    worker = SimpleNamespace(
        vllm_config=vllm_config,
        m_store=backend,
        kv_role=kv_role,
        can_put=True,
        cache_transfer_granularity=block_size,
        kv_cache_config=kv_cache_config,
        tp_size=local_tp,
        tp_rank=rank,
        model_name="qwen38-27b",
        hash_block_size=hash_block_size,
        block_size=block_size,
        dcp_size=1,
        num_hash_lookahead_tokens=lookahead,
        _kv_stats=AscendStoreKVConnectorStats(),
        _as_cache_tuple=tuple,
    )
    transfer = SharedPoolTransfer(worker)
    transfer.register(caches)
    return transfer, caches, backend


def _hashes(count: int, prefix: str = "h") -> list[BlockHash]:
    return [BlockHash(f"{prefix}-{i:04d}".encode()) for i in range(count)]


def _run_step_put(pool: SharedPoolTransfer, req: ReqMeta) -> dict[int, int]:
    meta = AscendConnectorMetadata(set(), set())
    meta.add_request(req)
    pool.prepare_step(meta)
    pool.finish_step()
    pool.drain_queued_saves(timeout=5.0)
    return pool.pop_completed_events()


def _run_step_get(pool: SharedPoolTransfer, req: ReqMeta) -> tuple[set[str], set[str]]:
    meta = AscendConnectorMetadata(set(), set())
    meta.add_request(req)
    pool.start_load(meta)
    pool.drain_queued_saves(timeout=5.0)
    return pool.get_and_clear_receive_results()


@pytest.mark.parametrize(
    ("src_tp", "dst_tp"),
    [(1, 2), (2, 1), (1, 4), (4, 1), (2, 4), (4, 2)],
)
def test_cross_tp_six_directions_hybrid_exact_roundtrip(src_tp: int, dst_tp: int):
    """6-direction TP1<->2<->4 bit-exact round-trip across FullAttn+MTP and 3 GDN groups."""
    native = FakeMooncakeNativeStore()
    hashes = _hashes(15)  # 15 * 128 = 1920 >= 1792

    # Source ranks publish [0, 1792) Attention (14 chunks) + 3 GDN checkpoints at 1792 (block 2).
    src_ranks = [_make_hybrid_rank(native, local_tp=src_tp, rank=r, source=True) for r in range(src_tp)]
    try:
        for pool, _, _ in src_ranks:
            req = ReqMeta(
                req_id="req-src",
                token_len_chunk=1792,
                can_save=True,
                block_ids_by_group=[[1, 2], [0, 2], [0, 2], [0, 2]],
                block_hashes=hashes,
                save_start_token=0,
                save_end_token=1792,
                event_id=101,
                boundary_puts=[
                    BoundaryPut(1, 2, 1792),
                    BoundaryPut(2, 2, 1792),
                    BoundaryPut(3, 2, 1792),
                ],
            )
            # Zero batch_is_exist inside prepare_step!
            before_exists = len(native.exist_calls)
            meta = AscendConnectorMetadata(set(), set())
            meta.add_request(req)
            pool.prepare_step(meta)
            assert len(native.exist_calls) == before_exists
            pool.finish_step()
            pool.drain_queued_saves(timeout=5.0)
            assert pool.pop_completed_events() == {101: 1}
    finally:
        for pool, _, _ in src_ranks:
            pool.close()

    # Exact global object count: 14*4 = 56 Attn + 3*4 = 12 GDN = 68 objects!
    assert len(native.objects) == 68

    # Destination ranks lookup & restore 1792 tokens into clean buffers (block 1, 2).
    dst_ranks = [_make_hybrid_rank(native, local_tp=dst_tp, rank=r, source=False) for r in range(dst_tp)]
    ref_ranks = [
        _make_hybrid_rank(FakeMooncakeNativeStore(), local_tp=dst_tp, rank=r, source=True) for r in range(dst_tp)
    ]
    try:
        # Lookup from rank 0 must execute in exactly 1 combined batch_is_exist RPC.
        before_lookup = len(native.exist_calls)
        hit = dst_ranks[0][0].lookup(1815, hashes[:14], hbm_hit_tokens=0)
        assert hit == 1792
        assert len(native.exist_calls) - before_lookup == 1
        assert len(native.exist_calls[-1]) == 56 + 14 * 12  # 224 keys

        for (pool, dst_caches, _), (_, ref_caches, _) in zip(dst_ranks, ref_ranks, strict=True):
            req = ReqMeta(
                req_id="req-dst",
                token_len_chunk=0,
                can_save=False,
                load_spec=LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=1792, can_load=True),
                block_ids_by_group=[[1, 2], [0, 2], [0, 2], [0, 2]],
                block_hashes=hashes[:14],
            )
            done, failed = _run_step_get(pool, req)
            assert done == {"req-dst"}
            assert failed == set()
            for name, dst_tuple in dst_caches.items():
                ref_tuple = ref_caches[name]
                if "linear_attn" in name:
                    # Only terminal block 2 restored (col (1792-1)//896 = 1 -> block_id=2).
                    for d_t, r_t in zip(dst_tuple, ref_tuple, strict=True):
                        assert torch.equal(d_t[2], r_t[2]), f"GDN mismatch on {name}"
                else:
                    # Attention blocks 1 and 2 (kernel pages 7..20) restored across all target + draft layers.
                    for d_t, r_t in zip(dst_tuple, ref_tuple, strict=True):
                        assert torch.equal(d_t[7:21], r_t[7:21]), f"Attn mismatch on {name}"
    finally:
        for pool, _, _ in dst_ranks + ref_ranks:
            pool.close()


def test_qwen38_27b_exact_object_and_byte_geometry():
    """Verify exact Qwen3.8-27B-W8A8 MTP3 payload: 68 objects, 281,673,728 B."""
    native = FakeMooncakeNativeStore()
    pool, _, _ = _make_hybrid_rank(
        native,
        local_tp=4,
        rank=0,
        store_tp=4,
        num_kv_heads=4,
        head_dim=256,
        num_attn_target=16,
        num_attn_draft=1,
        num_gdn_groups=3,
        layers_per_gdn=16,
        gdn_k_heads=16,
        gdn_v_heads=48,
        gdn_head_dim=128,
        conv_kernel=7,  # Qwen3.8-27B MTP3: conv_kernel-1 + num_spec_tokens = 3 + 3 = 6 rows
        block_size=896,
        hash_block_size=128,
        num_blocks=3,
        lookahead=1,
        source=False,
    )
    try:
        hashes = _hashes(14)
        req = ReqMeta(
            req_id="geom",
            token_len_chunk=1792,
            can_save=True,
            block_ids_by_group=[[1, 2], [0, 2], [0, 2], [0, 2]],
            block_hashes=hashes,
            save_start_token=0,
            save_end_token=1792,
            boundary_puts=[BoundaryPut(1, 2, 1792), BoundaryPut(2, 2, 1792), BoundaryPut(3, 2, 1792)],
        )
        plans = pool._plans(req, writing=True)
        # Per-rank at TP4: 14 Attn + 3 GDN = 17 objects -> * 4 ranks = 68 global objects.
        assert len(plans) == 17
        attn_bytes_rank = sum(p.size for p in plans[:14])
        gdn_bytes_rank = sum(p.size for p in plans[14:])
        assert attn_bytes_rank * 4 == 124_780_544
        assert gdn_bytes_rank * 4 == 156_893_184
        assert (attn_bytes_rank + gdn_bytes_rank) * 4 == 281_673_728
    finally:
        pool.close()


def test_gqa_replication_qwen36_35b_roundtrip():
    """num_kv_heads=2, store_tp=4: Attention clamps to store_tp=2 (writers 0,2; all 4 read)."""
    native = FakeMooncakeNativeStore()
    hashes = _hashes(14)
    src = [_make_hybrid_rank(native, local_tp=4, rank=r, store_tp=4, num_kv_heads=2, source=True) for r in range(4)]
    try:
        for rank, (pool, _, _) in enumerate(src):
            assert pool.layouts[0].store_tp == 2
            assert pool.layouts[0].replicated is True
            assert pool.layouts[0].writer_rank == (rank % 2)
            req = ReqMeta(
                req_id="gqa-src",
                token_len_chunk=896,
                can_save=True,
                block_ids_by_group=[[1], [1], [1], [1]],
                block_hashes=hashes,
                save_start_token=0,
                save_end_token=896,
                event_id=200 + rank,
                boundary_puts=[BoundaryPut(1, 1, 896), BoundaryPut(2, 1, 896), BoundaryPut(3, 1, 896)],
            )
            assert _run_step_put(pool, req) == {200 + rank: 1}
        # 7 Attn chunks * 2 shards + 3 GDN * 4 shards = 26 objects.
        assert len(native.objects) == 26
    finally:
        for pool, _, _ in src:
            pool.close()

    dst = [_make_hybrid_rank(native, local_tp=4, rank=r, store_tp=4, num_kv_heads=2, source=False) for r in range(4)]
    ref = [
        _make_hybrid_rank(FakeMooncakeNativeStore(), local_tp=4, rank=r, store_tp=4, num_kv_heads=2, source=True)
        for r in range(4)
    ]
    try:
        assert dst[0][0].lookup(1000, hashes, hbm_hit_tokens=0) == 896
        for (pool, dst_caches, _), (_, ref_caches, _) in zip(dst, ref, strict=True):
            req = ReqMeta(
                req_id="gqa-dst",
                token_len_chunk=0,
                can_save=False,
                load_spec=LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=896, can_load=True),
                block_ids_by_group=[[1], [1], [1], [1]],
                block_hashes=hashes,
            )
            done, failed = _run_step_get(pool, req)
            assert done == {"gqa-dst"} and not failed
            for name, d_tup in dst_caches.items():
                for d_t, r_t in zip(d_tup, ref_caches[name], strict=True):
                    if "linear_attn" in name:
                        assert torch.equal(d_t[1], r_t[1])
                    else:
                        assert torch.equal(d_t[7:14], r_t[7:14])
    finally:
        for pool, _, _ in dst + ref:
            pool.close()


def test_lookup_untested_state_fallback_and_compressed_mla_alignment():
    """Verify Pass-2 state fallback (upper=8192, attn_upper=2048) & compressed MLA alignment."""
    native = FakeMooncakeNativeStore()
    hashes = _hashes(65)  # 65 * 128 = 8320
    pool, _, _ = _make_hybrid_rank(native, local_tp=1, rank=0, store_tp=4, num_blocks=2, source=True)
    try:
        # Publish Attention chunks [0, 2048) (16 chunks * 4 shards) and GDN checkpoint at 2048 only.
        attn_layout = pool.layouts[0]
        for end in range(128, 2048 + 1, 128):
            digest = hashes[end // 128 - 1].hex()
            for shard in range(4):
                native.objects[attn_layout.key(shard, digest)] = b"x"
        digest_2048 = hashes[2048 // 128 - 1].hex()
        for gid in (1, 2, 3):
            for shard in range(4):
                native.objects[pool.layouts[gid].key(shard, digest_2048)] = b"s"

        native.exist_calls.clear()
        # Pass 1 probes top 32 state ends (8192..4224), misses 2048 -> Pass 2 probes untested and finds 2048!
        assert pool.lookup(8193, hashes[:64], hbm_hit_tokens=0) == 2048
        assert len(native.exist_calls) == 2

        # Short reader prompt=279 with checkpoint at 256 -> hits 256 (single lookahead subtraction).
        digest_256 = hashes[1].hex()
        for gid in (1, 2, 3):
            for shard in range(4):
                native.objects[pool.layouts[gid].key(shard, digest_256)] = b"s"
        assert pool.lookup(279, hashes[:2], hbm_hit_tokens=0) == 256
    finally:
        pool.close()

    # Compressed MLA whose tokens_per_state=224 does not divide hash_block_size=128
    # falls back to chunk_size=block_size=896 with zero lookahead:
    # prompt=896 reserves final token -> usable=895 -> hit=0 (never 895!).
    # prompt=897 reserves final token -> usable=896 -> hit=896 (exact chunk boundary!).
    mla_native = FakeMooncakeNativeStore()
    mla_backend = _make_backend(mla_native)
    mla_spec = MLAAttentionSpec(
        block_size=896,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.bfloat16,
        tokens_per_state=224,
    )
    mla_cache = torch.zeros((2, 4, 1, 16), dtype=torch.bfloat16)
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True, use_mla=True),
            speculative_config=None,
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            cache_config=SimpleNamespace(use_kda_recoverssm=False),
            kv_events_config=None,
            num_hash_lookahead_tokens=0,
            compilation_config=SimpleNamespace(static_forward_context={}),
            kv_transfer_config=SimpleNamespace(
                kv_connector="AscendStoreConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "backend": "mooncake",
                    "store_tp_size": 1,
                    "load_async": True,
                    "cache_prefix": "mla-v1",
                },
            ),
        ),
        m_store=mla_backend,
        can_put=True,
        cache_transfer_granularity=896,
        kv_cache_config=SimpleNamespace(
            num_blocks=2,
            hash_block_size=128,
            cache_hit_alignment_tokens=128,
            kv_cache_groups=[SimpleNamespace(layer_names=["mla.0"], kv_cache_spec=mla_spec)],
        ),
        tp_size=1,
        tp_rank=0,
        model_name="mla-model",
        hash_block_size=128,
        block_size=896,
        dcp_size=1,
        num_hash_lookahead_tokens=0,
        _as_cache_tuple=lambda t: (t,),
    )
    mla_pool = SharedPoolTransfer(worker)
    mla_pool.register({"mla.0": mla_cache})
    try:
        assert mla_pool.layouts[0].chunk_size == 896
        mla_native.objects[mla_pool.layouts[0].key(0, hashes[6].hex())] = b"m"
        assert mla_pool.lookup(256, hashes[:2], hbm_hit_tokens=0) == 0
        assert mla_pool.lookup(896, hashes[:7], hbm_hit_tokens=0) == 0
        assert mla_pool.lookup(897, hashes[:7], hbm_hit_tokens=0) == 896
    finally:
        mla_pool.close()


def test_atomic_receive_attempt_isolation_and_concurrent_shared_prefix():
    """Two shared-prefix requests issue unique-key GETs; stale attempt A cannot satisfy attempt B."""
    native = FakeMooncakeNativeStore()
    hashes = _hashes(8)
    pool, _, _ = _make_hybrid_rank(native, local_tp=1, rank=0, store_tp=4, num_blocks=4, source=True)
    try:
        # Publish 256 tokens (block 1).
        put_req = ReqMeta(
            req_id="seed",
            token_len_chunk=0,
            can_save=True,
            block_ids_by_group=[[1], [1], [1], [1]],
            block_hashes=hashes,
            boundary_puts=[
                BoundaryPut(0, 1, 256),
                BoundaryPut(1, 1, 256),
                BoundaryPut(2, 1, 256),
                BoundaryPut(3, 1, 256),
            ],
            event_id=1,
        )
        assert _run_step_put(pool, put_req) == {1: 1}

        # Concurrent shared-prefix GET: req-A succeeds, req-B misses a private suffix key -> isolated!
        put_req_b = ReqMeta(
            req_id="seed-b",
            token_len_chunk=0,
            can_save=True,
            block_ids_by_group=[[1], [1], [1], [1]],
            block_hashes=hashes[:1] + _hashes(4)[2:3],
            boundary_puts=[
                BoundaryPut(0, 1, 256),
                BoundaryPut(1, 1, 256),
                BoundaryPut(2, 1, 256),
                BoundaryPut(3, 1, 256),
            ],
            event_id=2,
        )
        assert _run_step_put(pool, put_req_b) == {2: 1}
        # Delete one private key owned only by req-B's second chunk so req-A succeeds while req-B fails!
        b_hashes = hashes[:1] + _hashes(4)[2:3]
        b_digest = block_hash_to_str(b_hashes[1])
        b_missing_key = pool.layouts[0].key(0, b_digest)
        del native.objects[b_missing_key]

        req_a = ReqMeta(
            req_id="req-A",
            token_len_chunk=0,
            can_save=False,
            load_spec=LoadSpec(0, 256, can_load=True),
            block_ids_by_group=[[2], [2], [2], [2]],
            block_hashes=hashes[:2],
        )
        req_b = ReqMeta(
            req_id="req-B",
            token_len_chunk=0,
            can_save=False,
            load_spec=LoadSpec(0, 256, can_load=True),
            block_ids_by_group=[[3], [3], [3], [3]],
            block_hashes=b_hashes,
        )
        native.get_calls.clear()
        meta = AscendConnectorMetadata(set(), set())
        meta.add_request(req_a)
        meta.add_request(req_b)
        pool.start_load(meta)
        pool.drain_queued_saves(timeout=5.0)
        # Two separate unique-key GET batches (one per request).
        assert len(native.get_calls) == 2
        assert all(len(set(batch)) == len(batch) for batch in native.get_calls)
        done, failed = pool.get_and_clear_receive_results()
        # Both requests settle (vLLM Core requires failed loads in finished_recving too); only req-B failed.
        assert done == {"req-A", "req-B"} and failed == {"req-B"}
        # Next poll must be empty once settled results are drained.
        assert pool.get_and_clear_receive_results() == (set(), set())

        # Attempt-ID race: attempt A completes and sits in _done_attempts, then attempt B starts
        # for the same req_id BEFORE poll -> poll must NOT report attempt A's success for attempt B!
        assert pool._recv_thread is not None
        meta_a = AscendConnectorMetadata(set(), set())
        meta_a.add_request(req_a)
        pool.start_load(meta_a)
        pool.drain_queued_saves(timeout=5.0)
        # Do NOT consume results yet; block attempt B in-flight while registering it!
        native.get_entered = threading.Event()
        native.get_blocker = threading.Event()
        meta_b = AscendConnectorMetadata(set(), set())
        meta_b.add_request(req_a)
        pool.start_load(meta_b)
        assert native.get_entered.wait(timeout=2.0)
        # Polling now must return empty (attempt A was purged when attempt B registered!).
        assert pool.get_and_clear_receive_results() == (set(), set())
        native.get_blocker.set()
        pool.drain_queued_saves(timeout=5.0)
        assert pool.get_and_clear_receive_results() == ({"req-A"}, set())
    finally:
        native.get_blocker = None
        native.get_entered = None
        pool.close()


def test_capacity_error_vs_completion_unknown_and_close_veto():
    """Single-replica -200 is releasable; unexpected status or multi-replica -200 vetoes unmap/close."""
    native = FakeMooncakeNativeStore()
    backend = _make_backend(native, replica_num=1)
    buf = torch.zeros(64, dtype=torch.uint8)
    ptr = buf.data_ptr()
    backend.register_buffer_checked([ptr], [64])

    # Single-replica -200 -> StoreCapacityError, NOT completion_unknown.
    native.put_status_override["k_cap"] = -200
    with pytest.raises(StoreCapacityError) as exc_info:
        backend.put_checked(["k_ok", "k_cap"], [[ptr], [ptr]], [[32], [32]])
    assert exc_info.value.results == (0, -200)
    assert backend._completion_unknown is False

    # Pre-SDK descriptor validation raises ValueError without latching _completion_unknown.
    with pytest.raises(ValueError):
        backend.get_checked(["dup", "dup"], [[ptr], [ptr]], [[16], [16]])
    with pytest.raises(ValueError):
        backend.put_checked(["bad"], [[ptr + 1000]], [[16]])
    assert backend._completion_unknown is False
    backend.close()
    assert not native.closed

    # Multi-replica -200 -> latches _completion_unknown and vetoes close/unregister/restore!
    backend_multi = _make_backend(native, replica_num=2)
    backend_multi.register_buffer_checked([ptr], [64])
    with pytest.raises(TransferCompletionUnknown):
        backend_multi.put_checked(["k_cap"], [[ptr]], [[32]])
    assert backend_multi._completion_unknown is True
    for op in (
        backend_multi.unregister_kv_caches,
        backend_multi.restore_kv_caches,
        lambda: backend_multi.unregister_buffer_checked([ptr]),
        backend_multi.close,
        backend_multi.release_for_recovery,
    ):
        with pytest.raises(TransferCompletionUnknown):
            op()
    assert not native.closed

    # Hung send thread -> drain_with_timeout latches _completion_unknown and close() vetoes unregister!
    hung_native = FakeMooncakeNativeStore()
    pool, _, hung_backend = _make_hybrid_rank(
        hung_native, local_tp=1, rank=0, store_tp=1, num_kv_heads=1, num_blocks=2, source=True
    )
    hung_native.put_entered = threading.Event()
    hung_native.put_blocker = threading.Event()
    req = ReqMeta(
        req_id="hung",
        token_len_chunk=0,
        can_save=True,
        block_ids_by_group=[[1], [1], [1], [1]],
        block_hashes=_hashes(2),
        boundary_puts=[BoundaryPut(0, 1, 256)],
        event_id=9,
    )
    meta = AscendConnectorMetadata(set(), set())
    meta.add_request(req)
    pool.prepare_step(meta)
    pool.finish_step()
    assert hung_native.put_entered.wait(timeout=2.0)
    with pytest.raises(TransferCompletionUnknown):
        pool.drain_queued_saves(timeout=0.05)
    assert hung_backend._completion_unknown is True
    assert pool.pop_completed_events() == {}  # Uncertain source pin NOT released!
    # Unblock native thread so daemon exits cleanly during close, while close() still vetoes unregister.
    hung_native.put_blocker.set()
    with pytest.raises(TransferCompletionUnknown):
        pool.close()
    assert bool(pool.regions)  # Regions preserved (unregistration vetoed)!


def test_alignment_helper_and_global_te_partial_rollback():
    """2MiB alignment never crosses storage base; GlobalTE rolls back partial registration failures."""
    # Storage base at 0x100001000, view at 0x100002000 -> clamped to storage_key (never below!).
    assert align_register_start(0x100002000, 0x100001000, 2 * 1024 * 1024) == 0x100001000
    # Storage base at 0x100000000 (2MiB aligned), view at 0x100002000 -> rounds down to 0x100000000.
    assert align_register_start(0x100002000, 0x100000000, 2 * 1024 * 1024) == 0x100000000

    base = torch.zeros(4096, dtype=torch.uint8)
    regions = collect_storage_merged_register_regions({"a": base[64:128], "b": base[256:512]}, alignment=128)
    assert len(regions.ptrs) == 1
    assert regions.ptrs[0] >= base.untyped_storage().data_ptr()

    # GlobalTE partial failure rolls back already-registered pointers.
    global_engine = GlobalTE()
    unreg: list[int] = []
    calls = {"n": 0}

    def fake_reg(ptr: int, size: int) -> int:
        calls["n"] += 1
        return 0 if calls["n"] == 1 else -1

    def fake_unreg(ptr: int) -> int:
        unreg.append(ptr)
        return 0

    global_engine.transfer_engine = SimpleNamespace(
        register_memory=fake_reg,
        unregister_memory=fake_unreg,
    )
    with pytest.raises(RuntimeError, match="registration failed"):
        global_engine.register_buffer([0x1000, 0x2000], [64, 64])
    assert unreg == [0x1000]
    assert global_engine.registered_buffers == []


def test_scheduler_finish_flush_snapshot_expiration_and_backpressure():
    """Verify per-group (gid, boundary), omitted-req snapshot expiration, async exclusion, and backpressure."""
    # Construct a minimal KVPoolScheduler via __new__ for surgical unit verification.
    sched = KVPoolScheduler.__new__(KVPoolScheduler)
    sched.shared_pool_enabled = True
    sched.backend_name = "mooncake"
    sched.load_async = True
    sched.can_put = True
    sched.save_decode_cache = True
    sched.enable_partial_hash_hits = True
    sched.num_hash_lookahead_tokens = 1
    sched.hash_block_size = 128
    sched.cache_transfer_granularity = 896
    sched.grouped_block_size = [896, 896, 896, 896]
    sched.cacheable_group_ids = [0, 1, 2, 3]
    sched.num_mamba_speculative_blocks_by_group = {1: 1, 2: 1, 3: 1}
    sched.swa_group_ids = set()
    sched.max_in_flight_save_jobs = 2
    sched.cache_coordinator = SimpleNamespace(mamba_group_ids={1, 2, 3})
    sched._async_loading_req_ids = set()
    sched._failed_external_load_req_ids = set()
    sched._request_trackers = {}
    sched._finished_partial_tail_metas = {}
    sched._unfinished_requests = {}
    sched._preempted_req_ids = set()
    sched._newly_allocated_req_ids = set()
    sched.load_specs = {}
    sched.kv_role = "kv_both"
    sched.use_layerwise = False
    sched.tp_mismatch = False
    sched.layerwise_offload = False

    # Fake BlockPool with blocks 0..15.
    hashes = _hashes(15)
    blocks = [
        SimpleNamespace(block_id=i, is_null=(i == 0), block_hash=None, block_hash_num_tokens=None, ref_cnt=0)
        for i in range(16)
    ]
    touched: list[int] = []
    freed: list[int] = []

    class FakeBlockPool:
        def __init__(self):
            self.blocks = blocks

        def touch(self, blks):
            for b in blks:
                b.ref_cnt += 1
                touched.append(b.block_id)

        def free_blocks(self, blks):
            for b in blks:
                b.ref_cnt -= 1
                freed.append(b.block_id)

    sched._block_pool = FakeBlockPool()
    sched._in_flight_save_blocks = InFlightSaveBlockTracker(
        expected_worker_count=1,
        swa_group_ids=set(),
        pin_all_save_groups=True,
        mamba_group_ids={1, 2, 3},
        cacheable_group_ids=[0, 1, 2, 3],
        grouped_block_size=[896, 896, 896, 896],
    )

    # Mark blocks 5, 6, 7 as Core-committed Mamba checkpoints for groups 1, 2, 3 at boundary 1792.
    for gid, bid in ((1, 5), (2, 6), (3, 7)):
        blocks[bid].block_hash = make_block_hash_with_group_id(hashes[13], gid)
        blocks[bid].block_hash_num_tokens = 1792

    # Case 1: Request 1 had group 1 already saved, groups 2 & 3 unsaved; remove_skipped_blocks retired
    # Mamba slots to NULL after latest scheduling pass refreshed active_mamba_block_ids!
    t1 = RequestTracker(
        "r1",
        1795,
        [[1, 2], [0, 5], [0, 6], [0, 7]],
        num_saved_tokens=896,
        num_prompt_tokens=279,
        prefill_end_tokens=279,
    )
    t1.saved_mamba_boundaries.add((1, 1792))
    t1.active_mamba_block_ids = {(1, 1): 5, (2, 1): 6, (3, 1): 7}
    sched._request_trackers["r1"] = t1

    req1 = SimpleNamespace(
        request_id="r1",
        num_computed_tokens=1795,
        num_in_flight_tokens=0,
        num_tokens=1795,
        num_prompt_tokens=279,
        block_hashes=hashes[:14],
    )
    sched.request_finished_all_groups(req1, ([1, 2], [0, 0], [0, 0], [0, 0]))
    assert ("r1", "lookahead") in sched._finished_partial_tail_metas
    meta1 = sched._finished_partial_tail_metas[("r1", "lookahead")]
    assert meta1.save_start_token == 896 and meta1.save_end_token == 1792
    # Group 1 was already saved; groups 2 and 3 MUST be recovered (per-group (gid, boundary))!
    assert {(p.group_id, p.block_id, p.num_tokens) for p in meta1.boundary_puts or ()} == {
        (2, 6, 1792),
        (3, 7, 1792),
    }
    assert sched.has_pending_push_work() is True

    # Case 2: Omitted request snapshot expiration — build_connector_meta expires
    # active_mamba_block_ids for requests absent from state.req_ids!
    t2 = RequestTracker(
        "r2",
        1795,
        [[3, 4], [0, 5], [0, 6], [0, 7]],
        num_saved_tokens=1792,
        num_prompt_tokens=279,
        prefill_end_tokens=279,
    )
    t2.active_mamba_block_ids = {(1, 1): 5, (2, 1): 6, (3, 1): 7}
    sched._request_trackers["r2"] = t2
    empty_out = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[]),
        kv_connector_block_state=SimpleNamespace(
            req_ids=set(), boundary_state_offloads={}, get_block_ids=lambda _: None
        ),
    )
    sched.build_connector_meta(empty_out)
    assert t2.active_mamba_block_ids == {}  # Expired!
    # Now finishing r2 with null Mamba slots must NOT recover stale blocks 5/6/7!
    req2 = SimpleNamespace(
        request_id="r2",
        num_computed_tokens=1795,
        num_in_flight_tokens=0,
        num_tokens=1795,
        num_prompt_tokens=279,
        block_hashes=hashes[:14],
    )
    sched.request_finished_all_groups(req2, ([3, 4], [0, 0], [0, 0], [0, 0]))
    assert ("r2", "lookahead") not in sched._finished_partial_tail_metas

    # Case 3: Failed-load exclusion checked BEFORE discard(), AND async in-flight exclusion!
    t3 = RequestTracker(
        "r3", 1795, [[1, 2], [0, 5], [0, 6], [0, 7]], num_saved_tokens=0, num_prompt_tokens=279, prefill_end_tokens=279
    )
    sched._request_trackers["r3"] = t3
    sched._failed_external_load_req_ids.add("r3")
    req3 = SimpleNamespace(
        request_id="r3",
        num_computed_tokens=1795,
        num_in_flight_tokens=0,
        num_tokens=1795,
        num_prompt_tokens=279,
        block_hashes=hashes[:14],
    )
    sched.request_finished_all_groups(req3, ([1, 2], [0, 5], [0, 6], [0, 7]))
    assert ("r3", "lookahead") not in sched._finished_partial_tail_metas
    assert "r3" not in sched._failed_external_load_req_ids

    # Case 4: Scheduler-side backpressure drops optional save BEFORE retain()!
    sched.max_in_flight_save_jobs = 1  # Already 1 event in-flight from r1!
    dropped = ReqMeta(
        req_id="r4",
        token_len_chunk=896,
        can_save=True,
        block_ids_by_group=[[1], [5], [6], [7]],
        block_hashes=hashes[:7],
        save_start_token=0,
        save_end_token=896,
        boundary_puts=[BoundaryPut(1, 5, 896)],
    )
    t4 = RequestTracker(
        "r4", 896, [[1], [5], [6], [7]], num_saved_tokens=0, num_prompt_tokens=279, prefill_end_tokens=279
    )
    sched._request_trackers["r4"] = t4
    sched.retain_blocks_for_save(dropped)
    assert dropped.can_save is False and dropped.event_id is None
    assert (1, 896) not in t4.saved_mamba_boundaries  # Not recorded -> eligible for retry!
    # Complete r1's event -> 0 residual pins!
    assert meta1.event_id is not None
    sched._in_flight_save_blocks.complete({meta1.event_id: 1}, sched._block_pool)
    assert not sched._in_flight_save_blocks.has_tracked_blocks()

    # Case 5: Read-only consumer (can_put=False) resolves 0 block tables; active save step resolves <= 1 per request.
    get_block_ids_calls: list[str] = []

    def _counting_get_block_ids(rid: str):
        get_block_ids_calls.append(rid)
        return [[1, 2], [0, 5], [0, 6], [0, 7]]

    t5 = RequestTracker(
        "r5",
        1795,
        [[1, 2], [0, 5], [0, 6], [0, 7]],
        num_saved_tokens=896,
        num_prompt_tokens=279,
        prefill_end_tokens=279,
    )
    t5.saved_mamba_boundaries.add((1, 896))
    sched._request_trackers["r5"] = t5
    sched._unfinished_requests["r5"] = (
        SimpleNamespace(
            request_id="r5",
            num_computed_tokens=1795,
            num_tokens=1795,
            num_prompt_tokens=279,
            prompt_token_ids=list(range(279)),
            all_token_ids=list(range(1795)),
            block_hashes=hashes[:14],
        ),
        [[1, 2], [0, 5], [0, 6], [0, 7]],
    )
    tick_out = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[]),
        kv_connector_block_state=SimpleNamespace(
            req_ids={"r5"},
            boundary_state_offloads={"r5": [(2, 6, 1792)]},
            get_block_ids=_counting_get_block_ids,
        ),
    )
    sched.can_put = False
    sched.build_connector_meta(tick_out)
    assert get_block_ids_calls == []
    sched.can_put = True
    sched.max_in_flight_save_jobs = 2
    tick_meta = sched.build_connector_meta(tick_out)
    assert get_block_ids_calls == ["r5"]
    assert t5.mamba_saved_prefix_idx[1] == 1
    assert (1, 0) not in t5.active_mamba_block_ids
    assert t5.active_mamba_block_ids[(1, 1)] == 5
    for rm in tick_meta.requests:
        if rm.event_id is not None:
            sched._in_flight_save_blocks.complete({rm.event_id: 1}, sched._block_pool)
    assert not sched._in_flight_save_blocks.has_tracked_blocks()
    assert all(b.ref_cnt == 0 for b in blocks)


def test_validation_connector_properties_and_mamba_wrapper(monkeypatch):
    """Fail-fast validation matrix, get_required_kvcache_layout, has_unordered_loads, MambaCopyKVConnector."""
    import vllm.envs as envs

    def make_cfg(
        *,
        backend="mooncake",
        load_async=True,
        use_layerwise=False,
        use_mla=False,
        lookahead=1,
        recover_ssm=False,
        use_replayssm=False,
        kv_role="kv_both",
        max_batches=1,
    ):
        return SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True, use_mla=use_mla),
            speculative_config=SimpleNamespace(use_eagle=lambda: True, draft_model_config=None)
            if lookahead is not None
            else None,
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            cache_config=SimpleNamespace(use_kda_recoverssm=recover_ssm, use_replayssm=use_replayssm),
            kv_events_config=None,
            num_hash_lookahead_tokens=lookahead or 0,
            max_concurrent_batches=max_batches,
            kv_transfer_config=SimpleNamespace(
                kv_connector="AscendStoreConnector",
                kv_role=kv_role,
                kv_connector_extra_config={
                    "backend": backend,
                    "store_tp_size": 4,
                    "load_async": load_async,
                    "use_layerwise": use_layerwise,
                    "cache_prefix": "v1",
                },
            ),
        )

    cache_cfg = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["l0"])])
    monkeypatch.setattr(envs, "VLLM_KV_CACHE_LAYOUT", "NHD")
    with pytest.raises(ValueError, match="VLLM_KV_CACHE_LAYOUT=HND"):
        validate_shared_pool(make_cfg(), cache_cfg, worker=False)

    monkeypatch.setattr(envs, "VLLM_KV_CACHE_LAYOUT", "HND")
    validate_shared_pool(make_cfg(), cache_cfg, worker=False)  # Passes!
    with pytest.raises(ValueError, match="load_async=True"):
        validate_shared_pool(make_cfg(load_async=False), cache_cfg, worker=False)
    with pytest.raises(ValueError, match="use_layerwise"):
        validate_shared_pool(make_cfg(use_layerwise=True), cache_cfg, worker=False)
    with pytest.raises(ValueError, match="ReplaySSM ring trackers"):
        validate_shared_pool(make_cfg(use_replayssm=True, recover_ssm=False), cache_cfg, worker=False)
    # KDA RecoverSSM (use_replayssm + use_kda_recoverssm) is allowed.
    validate_shared_pool(make_cfg(use_replayssm=True, recover_ssm=True), cache_cfg, worker=False)
    with pytest.raises(ValueError, match="num_hash_lookahead_tokens"):
        validate_shared_pool(make_cfg(lookahead=0), cache_cfg, worker=False)
    with pytest.raises(ValueError, match="Unsupported shared pool backend"):
        validate_shared_pool(make_cfg(backend="unknown"), cache_cfg, worker=False)

    # get_required_kvcache_layout guards None configs & returns HND for non-MLA shared pool.
    assert (
        AscendStoreConnector.get_required_kvcache_layout(SimpleNamespace(model_config=None, kv_transfer_config=None))
        is None
    )
    assert AscendStoreConnector.get_required_kvcache_layout(make_cfg(use_mla=False)) == "HND"
    assert AscendStoreConnector.get_required_kvcache_layout(make_cfg(use_mla=True)) is None

    # @property has_unordered_loads respects load_async and enable_lookup.
    conn = AscendStoreConnector.__new__(AscendStoreConnector)
    conn.shared_pool_enabled = True
    conn.backend_name = "mooncake"
    conn.use_layerwise = False
    conn.load_async = True
    conn.enable_lookup = True
    conn.kv_role = "kv_producer"
    assert conn.has_unordered_loads is True
    conn.enable_lookup = False
    assert conn.has_unordered_loads is False

    # kv_producer with enable_lookup=False is allowed on v0.34.0 even with max_concurrent_batches > 1.
    cfg_no_lookup = make_cfg(kv_role="kv_producer", max_batches=2)
    cfg_no_lookup.kv_transfer_config.kv_connector_extra_config["enable_lookup"] = False
    validate_shared_pool(cfg_no_lookup, cache_cfg, worker=False)

    # MambaCopyKVConnector forwards MRV2 lifecycle hooks AND preserves add_kv_checksums return value on vLLM main.
    inner = MagicMock()
    inner.requires_step_completion = True
    inner.next_poll_time.return_value = 12.5
    wrapped_out = object()
    inner.add_kv_checksums.return_value = wrapped_out
    wrapper = MambaCopyKVConnector(inner, lambda: None)
    assert wrapper.requires_step_completion is True
    wrapper.handle_preemptions("out")
    wrapper.record_mrope_position_delta("r", 3)
    orig_out = object()
    assert wrapper.add_kv_checksums(orig_out) is wrapped_out
    assert wrapper.next_poll_time() == 12.5
    wrapper.poll()
    wrapper.transfer_results_taker()
    inner.handle_preemptions.assert_called_once_with("out")
    inner.record_mrope_position_delta.assert_called_once_with("r", 3)
    inner.add_kv_checksums.assert_called_once_with(orig_out)
    inner.poll.assert_called_once()
    inner.transfer_results_taker.assert_called_once()
    # When delegate lacks add_kv_checksums, return the original output object unchanged.
    bare_wrapper = MambaCopyKVConnector(SimpleNamespace(), lambda: None)
    assert bare_wrapper.add_kv_checksums(orig_out) is orig_out


def test_pure_full_attention_and_non_mtp_hybrid_generality():
    """Verify non-MTP pure Full-Attention and non-MTP Hybrid cross-TP round-trips plus load_get metrics."""
    # Case 1: Pure Full-Attention (0 GDN groups, 0 MTP draft layers, lookahead=0), TP1 -> TP4.
    native = FakeMooncakeNativeStore()
    hashes = _hashes(8)
    src, _, _ = _make_hybrid_rank(
        native,
        local_tp=1,
        rank=0,
        store_tp=4,
        num_kv_heads=4,
        num_attn_target=2,
        num_attn_draft=0,
        num_gdn_groups=0,
        block_size=128,
        hash_block_size=128,
        num_blocks=5,
        lookahead=0,
        source=True,
    )
    try:
        req = ReqMeta(
            req_id="attn-only-src",
            token_len_chunk=512,
            can_save=True,
            block_ids_by_group=[[1, 2, 3, 4]],
            block_hashes=hashes[:4],
            save_start_token=0,
            save_end_token=512,
            event_id=11,
        )
        assert _run_step_put(src, req) == {11: 1}
        assert len(native.objects) == 16  # 4 chunks * 4 store_tp shards
    finally:
        src.close()

    dst_ranks = [
        _make_hybrid_rank(
            native,
            local_tp=4,
            rank=r,
            store_tp=4,
            num_kv_heads=4,
            num_attn_target=2,
            num_attn_draft=0,
            num_gdn_groups=0,
            block_size=128,
            hash_block_size=128,
            num_blocks=5,
            lookahead=0,
            source=False,
        )
        for r in range(4)
    ]
    ref_ranks = [
        _make_hybrid_rank(
            FakeMooncakeNativeStore(),
            local_tp=4,
            rank=r,
            store_tp=4,
            num_kv_heads=4,
            num_attn_target=2,
            num_attn_draft=0,
            num_gdn_groups=0,
            block_size=128,
            hash_block_size=128,
            num_blocks=5,
            lookahead=0,
            source=True,
        )
        for r in range(4)
    ]
    try:
        assert dst_ranks[0][0].lookup(513, hashes[:4], hbm_hit_tokens=0) == 512
        for (pool, dst_caches, _), (_, ref_caches, _) in zip(dst_ranks, ref_ranks, strict=True):
            req = ReqMeta(
                req_id="attn-only-dst",
                token_len_chunk=0,
                can_save=False,
                load_spec=LoadSpec(0, 512, can_load=True),
                block_ids_by_group=[[1, 2, 3, 4]],
                block_hashes=hashes[:4],
            )
            done, failed = _run_step_get(pool, req)
            assert done == {"attn-only-dst"} and not failed
            assert len(pool.worker._kv_stats.data["load_get_duration_seconds"]) == 1
            assert pool.worker._kv_stats.data["load_get_keys"] == 4
            for name, d_tup in dst_caches.items():
                for d_t, r_t in zip(d_tup, ref_caches[name], strict=True):
                    assert torch.equal(d_t[1:5], r_t[1:5])
    finally:
        for pool, _, _ in dst_ranks + ref_ranks:
            pool.close()

    # Case 2: Non-MTP Hybrid (Full-Attention + GDN, lookahead=0, 0 draft layers) + kv_consumer skips recv thread.
    hyb_native = FakeMooncakeNativeStore()
    consumer_pool, _, _ = _make_hybrid_rank(
        hyb_native,
        local_tp=2,
        rank=0,
        store_tp=4,
        num_attn_draft=0,
        lookahead=0,
        kv_role="kv_consumer",
        source=True,
    )
    try:
        assert consumer_pool._send_thread is not None
        assert consumer_pool._recv_thread is None
    finally:
        consumer_pool.close()

    # Case 3: Cross-TP + mismatched HMA block_size (GQA kv_heads=2 < store_tp=4:
    # TP1 has block_size=1152 while TP4 has block_size=640 due to KV head replication).
    # Recurrent state checkpoints must share the exact same key family across peers!
    gqa_native = FakeMooncakeNativeStore()
    gqa_hashes = _hashes(12)  # 12 * 128 = 1536
    src_tp1, _, _ = _make_hybrid_rank(
        gqa_native,
        local_tp=1,
        rank=0,
        store_tp=4,
        num_kv_heads=2,
        num_attn_draft=0,
        block_size=1152,
        hash_block_size=128,
        num_blocks=3,
        lookahead=0,
        source=True,
    )
    try:
        req = ReqMeta(
            req_id="gqa-hma-src",
            token_len_chunk=1152,
            can_save=True,
            block_ids_by_group=[[1], [1], [1], [1]],
            block_hashes=gqa_hashes[:9],
            save_start_token=0,
            save_end_token=1152,
            event_id=77,
            boundary_puts=[BoundaryPut(1, 1, 1152), BoundaryPut(2, 1, 1152), BoundaryPut(3, 1, 1152)],
        )
        assert _run_step_put(src_tp1, req) == {77: 1}
    finally:
        src_tp1.close()

    dst_tp4 = [
        _make_hybrid_rank(
            gqa_native,
            local_tp=4,
            rank=r,
            store_tp=4,
            num_kv_heads=2,
            num_attn_draft=0,
            block_size=640,
            hash_block_size=128,
            num_blocks=3,
            lookahead=0,
            source=False,
        )
        for r in range(4)
    ]
    ref_tp4 = [
        _make_hybrid_rank(
            FakeMooncakeNativeStore(),
            local_tp=4,
            rank=r,
            store_tp=4,
            num_kv_heads=2,
            num_attn_draft=0,
            block_size=640,
            hash_block_size=128,
            num_blocks=3,
            lookahead=0,
            source=True,
        )
        for r in range(4)
    ]
    try:
        # TP4 (block_size=640) discovers TP1's checkpoint at 1152 (index 1 in 640-token blocks)!
        assert dst_tp4[0][0].lookup(1280, gqa_hashes[:10], hbm_hit_tokens=0) == 1152
        for (pool, dst_caches, _), (_, ref_caches, _) in zip(dst_tp4, ref_tp4, strict=True):
            req = ReqMeta(
                req_id="gqa-hma-dst",
                token_len_chunk=0,
                can_save=False,
                load_spec=LoadSpec(0, 1152, can_load=True),
                block_ids_by_group=[[1, 2], [0, 2], [0, 2], [0, 2]],
                block_hashes=gqa_hashes[:9],
            )
            done, failed = _run_step_get(pool, req)
            assert done == {"gqa-hma-dst"} and not failed
            for name, d_tup in dst_caches.items():
                for d_t, r_t in zip(d_tup, ref_caches[name], strict=True):
                    if "linear_attn" in name:
                        # GDN checkpoint at 1152 matches TP1 block 1 -> loaded into TP4 block 2 (index 1)!
                        assert torch.equal(d_t[2], r_t[1])
                    else:
                        # Attention chunks 0..1152 span TP4 block 1 (kernel 5..9) + block 2 (kernel 10..13).
                        assert torch.equal(d_t[5:14], r_t[5:14])
    finally:
        for pool, _, _ in dst_tp4 + ref_tp4:
            pool.close()


def test_losing_multiconnector_lookup_does_not_fabricate_save():
    """Losing Store lookup (num_external_tokens=0, can_load=False) is cleared cleanly without saving."""
    sched = KVPoolScheduler.__new__(KVPoolScheduler)
    sched.use_layerwise = False
    sched.load_async = True
    sched.shared_pool_enabled = True
    sched.backend_name = "mooncake"
    sched.kv_cache_group_ids = [0]
    sched.grouped_block_size = [128]
    sched._block_size = 128
    sched.cache_transfer_granularity = 128
    sched.hash_block_size = 128
    sched.original_block_size = [128]
    sched.num_mamba_speculative_blocks_by_group = {}
    sched._discard_partial_chunks = True
    sched._unfinished_requests = {}
    sched._newly_allocated_req_ids = set()
    sched._async_loading_req_ids = set()
    sched._request_trackers = {}
    sched.load_specs = {"req-lose": LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=256, can_load=False)}
    req = SimpleNamespace(request_id="req-lose", prompt_token_ids=list(range(300)), block_hashes=_hashes(3))
    blocks = SimpleNamespace(get_block_ids=lambda: ([],))

    # MultiConnector chose another connector -> calls update_state_after_alloc(..., 0).
    sched.update_state_after_alloc(req, blocks, 0)
    assert sched.load_specs["req-lose"].can_load is False
    # Unscheduled request enters _process_async_load_request -> must NOT fabricate a save job!
    assert sched._process_async_load_request("req-lose", req, [[]]) is None
    assert "req-lose" not in sched.load_specs


def test_backpressure_preserves_cursor_mid_step_and_recovers():
    """Backpressure is checked before apply_save_decision so deferred chunks save cleanly after ACK."""
    sched = KVPoolScheduler.__new__(KVPoolScheduler)
    sched.shared_pool_enabled = True
    sched.backend_name = "mooncake"
    sched.use_layerwise = False
    sched.load_async = True
    sched.can_put = True
    sched.kv_role = "kv_both"
    sched.save_decode_cache = True
    sched.enable_kv_events = False
    sched.enable_partial_hash_hits = False
    sched.num_hash_lookahead_tokens = 0
    sched.hash_block_size = 128
    sched.cache_transfer_granularity = 128
    sched.grouped_block_size = [128]
    sched.original_block_size = [128]
    sched.cacheable_group_ids = [0]
    sched.num_mamba_speculative_blocks_by_group = {}
    sched.swa_group_ids = set()
    sched.tp_mismatch = False
    sched.layerwise_offload = False
    sched._discard_partial_chunks = True
    sched.max_in_flight_save_jobs = 1
    sched.cache_coordinator = None
    sched._async_loading_req_ids = set()
    sched._failed_external_load_req_ids = set()
    sched._request_trackers = {}
    sched._finished_partial_tail_metas = {}
    sched._preempted_req_ids = set()
    sched._newly_allocated_req_ids = set()
    sched.load_specs = {}

    hashes = _hashes(4)
    blocks = [SimpleNamespace(block_id=i, is_null=(i == 0), ref_cnt=0) for i in range(10)]

    class FakePool:
        def __init__(self):
            self.blocks = blocks

        def touch(self, blks):
            for b in blks:
                b.ref_cnt += 1

        def free_blocks(self, blks):
            for b in blks:
                b.ref_cnt -= 1

    sched._block_pool = FakePool()
    sched._in_flight_save_blocks = InFlightSaveBlockTracker(
        expected_worker_count=1,
        swa_group_ids=set(),
        pin_all_save_groups=True,
        mamba_group_ids=set(),
        cacheable_group_ids=[0],
        grouped_block_size=[128],
    )

    req_a = SimpleNamespace(
        request_id="rA",
        prompt_token_ids=list(range(256)),
        all_token_ids=list(range(256)),
        num_computed_tokens=0,
        block_hashes=hashes[:2],
    )
    req_b = SimpleNamespace(
        request_id="rB",
        prompt_token_ids=list(range(256)),
        all_token_ids=list(range(256)),
        num_computed_tokens=0,
        block_hashes=hashes[:2],
    )
    sched._unfinished_requests = {"rA": (req_a, [[1, 2]]), "rB": (req_b, [[3, 4]])}

    new_a = SimpleNamespace(
        req_id="rA",
        num_computed_tokens=0,
        block_ids=([1, 2],),
        prompt_token_ids=req_a.prompt_token_ids,
        prefill_token_ids=None,
    )
    new_b = SimpleNamespace(
        req_id="rB",
        num_computed_tokens=0,
        block_ids=([3, 4],),
        prompt_token_ids=req_b.prompt_token_ids,
        prefill_token_ids=None,
    )
    tables = {"rA": ([1, 2],), "rB": ([3, 4],)}
    step1 = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[new_a, new_b],
        num_scheduled_tokens={"rA": 256, "rB": 256},
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[], num_computed_tokens=[]),
        kv_connector_block_state=SimpleNamespace(
            req_ids={"rA", "rB"}, boundary_state_offloads={}, get_block_ids=tables.__getitem__
        ),
    )
    meta1 = sched.build_connector_meta(step1)
    # Limit=1: rA saves [0, 256), rB is backpressured BEFORE apply_save_decision -> cursor stays at 0!
    assert [r.req_id for r in meta1.requests if r.can_save] == ["rA"]
    assert sched._request_trackers["rA"].num_saved_tokens == 256
    assert sched._request_trackers["rB"].num_saved_tokens == 0

    # Complete rA's save ACK -> rB saves [0, 256) on the very next decode step!
    ev_a = meta1.requests[0].event_id
    assert ev_a is not None
    sched._in_flight_save_blocks.complete({ev_a: 1}, sched._block_pool)
    req_b.num_computed_tokens = 256
    req_b.all_token_ids = list(range(257))
    step2 = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        num_scheduled_tokens={"rB": 1},
        scheduled_cached_reqs=SimpleNamespace(req_ids=["rB"], new_block_ids=[None], num_computed_tokens=[256]),
        kv_connector_block_state=SimpleNamespace(
            req_ids={"rB"}, boundary_state_offloads={}, get_block_ids=tables.__getitem__
        ),
    )
    meta2 = sched.build_connector_meta(step2)
    assert len(meta2.requests) == 1
    assert meta2.requests[0].req_id == "rB"
    assert meta2.requests[0].can_save is True
    assert meta2.requests[0].save_start_token == 0 and meta2.requests[0].save_end_token == 256
    assert sched._request_trackers["rB"].num_saved_tokens == 256


def test_lookup_rpc_error_fallback_and_completion_unknown_propagation():
    """Ordinary shared_pool.lookup errors degrade to StoreLookupResult(0); TransferCompletionUnknown propagates."""
    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.shared_pool = SimpleNamespace(
        lookup=lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("transient rpc error"))
    )
    assert worker.lookup_scheduler(256, _hashes(2)) == StoreLookupResult(0)

    worker.shared_pool = SimpleNamespace(
        lookup=lambda *args, **kwargs: (_ for _ in ()).throw(TransferCompletionUnknown("poisoned"))
    )
    with pytest.raises(TransferCompletionUnknown, match="poisoned"):
        worker.lookup_scheduler(256, _hashes(2))


def test_registration_exception_and_failed_rollback_retention():
    """GlobalTE and MooncakeBackend roll back on exceptions and retain any address whose unregister fails."""
    # GlobalTE: exception on 2nd ptr, rollback of 1st ptr fails -> 1st ptr stays tracked!
    global_engine = GlobalTE()
    calls = {"n": 0}

    def reg_raises(ptr: int, size: int) -> int:
        calls["n"] += 1
        if calls["n"] == 1:
            return 0
        raise RuntimeError("boom during register")

    global_engine.transfer_engine = SimpleNamespace(
        register_memory=reg_raises,
        unregister_memory=lambda ptr: -1,
    )
    with pytest.raises(RuntimeError, match="boom during register"):
        global_engine.register_buffer([0x1000, 0x2000], [64, 64])
    assert global_engine.registered_buffers == [(0x1000, 64)]

    # MooncakeBackend: exception on 2nd ptr, rollback of 1st ptr fails -> latches _completion_unknown & retains 1st!
    native = FakeMooncakeNativeStore()
    reg_n = {"n": 0}

    def bad_store_reg(ptr: int, size: int) -> int:
        reg_n["n"] += 1
        if reg_n["n"] == 1:
            native.registered[ptr] = size
            return 0
        raise RuntimeError("sdk register crash")

    native.register_buffer = bad_store_reg  # type: ignore[method-assign]
    native.unregister_buffer = lambda ptr: -1  # type: ignore[method-assign]
    backend = _make_backend(native)
    with pytest.raises(TransferCompletionUnknown, match="rollback left 1 region"):
        backend.register_buffer_checked([0x3000, 0x4000], [64, 64])
    assert backend._completion_unknown is True
    assert backend._device_regions == {0x3000: 64}


def test_multiconnector_v034_producer_overlap_and_consumer_prefill_flush(monkeypatch):
    """MultiConnector matches Core's is_kv_consumer fence on v0.34.0; kv_consumer skips prefill flush."""
    from vllm.config.kv_transfer import KVTransferConfig

    import vllm_ascend.distributed.kv_transfer.ascend_multi_connector as amc_mod

    monkeypatch.setattr(amc_mod, "vllm_version_is", lambda ver: ver == "0.34.0")

    def _run_mc(child_obj, child_role: str):
        monkeypatch.setattr(
            amc_mod.MultiConnector,
            "__init__",
            lambda self, vllm_config, role, kv_cache_config=None: setattr(self, "_connectors", [child_obj]),
        )
        mc_cfg = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": child_role,
                        "kv_connector_extra_config": {"backend": "mooncake"},
                    }
                ]
            },
        )
        vllm_cfg = SimpleNamespace(
            max_concurrent_batches=2,
            kv_transfer_config=mc_cfg,
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
            speculative_config=None,
            parallel_config=SimpleNamespace(world_size=1),
            cache_config=SimpleNamespace(block_size=128),
            model_config=SimpleNamespace(use_mla=False),
        )
        return AscendMultiConnector(vllm_cfg, role=MagicMock(), kv_cache_config=None)

    async_shared_child = SimpleNamespace(
        shared_pool_enabled=True,
        backend_name="mooncake",
        use_layerwise=False,
        load_async=True,
        enable_lookup=True,
        has_unordered_loads=True,
        requires_mamba_state_copy_after_layer_load=False,
        requires_mamba_state_copy_after_load=False,
    )
    sync_ordinary_child = SimpleNamespace(
        shared_pool_enabled=False,
        backend_name="mooncake",
        use_layerwise=False,
        load_async=False,
        enable_lookup=True,
        has_unordered_loads=True,
        requires_mamba_state_copy_after_layer_load=False,
        requires_mamba_state_copy_after_load=False,
    )
    # 1. Unfenced producer parent + producer async shared child (is_kv_consumer=False) -> REJECT!
    with pytest.raises(ValueError, match="max_concurrent_batches == 1"):
        _run_mc(async_shared_child, "kv_producer")
    # 2. Producer parent + kv_both async shared child (is_kv_consumer=True, Core fences reuse) -> ACCEPT!
    _run_mc(async_shared_child, "kv_both")
    # 3. Producer parent + kv_both ordinary synchronous Store child (is_kv_consumer=True) -> ACCEPT!
    _run_mc(sync_ordinary_child, "kv_both")

    # kv_consumer with save_decode_cache=True must NOT flush prefill-only tokens on finish.
    sched = KVPoolScheduler.__new__(KVPoolScheduler)
    sched.shared_pool_enabled = True
    sched.backend_name = "mooncake"
    sched.use_layerwise = False
    sched.load_async = True
    sched.can_put = True
    sched.kv_role = "kv_consumer"
    sched.save_decode_cache = True
    sched.num_hash_lookahead_tokens = 1
    sched.hash_block_size = 128
    sched.cache_transfer_granularity = 896
    sched.grouped_block_size = [896]
    sched.cacheable_group_ids = [0]
    sched.num_mamba_speculative_blocks_by_group = {}
    sched.cache_coordinator = None
    sched._async_loading_req_ids = set()
    sched._failed_external_load_req_ids = set()
    sched._finished_partial_tail_metas = {}
    sched._in_flight_save_blocks = InFlightSaveBlockTracker(1, set())
    sched._block_pool = SimpleNamespace(blocks=[SimpleNamespace(block_id=0, is_null=True)], touch=MagicMock())
    sched._request_trackers = {
        "c1": RequestTracker("c1", 256, [[1]], num_saved_tokens=0, num_prompt_tokens=256, prefill_end_tokens=256)
    }
    req = SimpleNamespace(
        request_id="c1",
        num_computed_tokens=256,
        num_in_flight_tokens=0,
        num_tokens=256,
        num_prompt_tokens=256,
        block_hashes=_hashes(2),
    )
    sched._enqueue_mooncake_finish_flush(req, ([1],))
    assert ("c1", "lookahead") not in sched._finished_partial_tail_metas


def _build_glm53_fixture(
    *,
    tp_size: int,
    block_size: int,
    num_blocks: int = 12,
    pool: int = 4,
    kernel_block_size: int = 128,
    main_dtype: torch.dtype = torch.bfloat16,
    indexer_dtype: torch.dtype = torch.bfloat16,
    include_mtp_draft: bool = False,
    draft_tag_on_indexer: bool = False,
    num_spec: int = 0,
    extra_recoverssm_records: bool = False,
    num_speculative_blocks: int = 0,
):
    """Build rank-local MLA, compressed indexer and KDA views from the GLM-5.3 cache plan."""
    from dataclasses import replace

    import numpy as np

    from tests.ut.models.test_glm5next_cache_config import make_config
    from vllm_ascend.core.kv_cache_compat import register_all_kvcache_specs
    from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolTailSpec, AscendMLAAttentionSpec
    from vllm_ascend.models.glm5next.cache_config import (
        get_glm5_next_kv_cache_config,
        get_glm5_next_kv_cache_groups,
    )
    from vllm_ascend.models.glm5next.cache_views import (
        view_compressed_indexer_cache,
        view_kpool_tail_cache,
    )
    from vllm_ascend.utils import get_kv_cache_tensor_layers

    register_all_kvcache_specs(None)
    scale_dim = 1 if indexer_dtype in (torch.float8_e4m3fn, torch.int8) else 0
    scale_dtype = {torch.float8_e4m3fn: torch.float32, torch.int8: torch.float16}.get(indexer_dtype, torch.int8)
    main_attn_spec = AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64 if main_dtype == torch.bfloat16 else 72,
        dtype=main_dtype,
        model_version="glm5_next",
        indexes_kv_by_block_stride=True,
        cache_dtype_str="int8" if main_dtype == torch.int8 else None,
        cache_sparse_sfa_c8=(main_dtype == torch.int8),
    )
    indexer_k_spec = AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=16,
        dtype=indexer_dtype,
        scale_dim=scale_dim,
        scale_dtype=scale_dtype,
        model_version="glm5_next",
        indexes_kv_by_block_stride=True,
        tokens_per_state=pool,
    )
    indexer_tail_spec = AscendIndexerKPoolTailSpec(
        block_size=pool,
        ring_capacity=pool + num_spec,
        sliding_window=pool,
        compress_ratio=pool,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.float32,
        model_version="glm5_next",
        indexes_kv_by_block_stride=True,
    )
    specs: dict[str, Any] = {
        "model.layers.3.self_attn.attn": main_attn_spec,
        "model.layers.3.self_attn.indexer.k_cache": indexer_k_spec,
        "model.layers.3.self_attn.indexer.tail_cache": indexer_tail_spec,
    }
    if include_mtp_draft:
        specs["model.layers.45.mtp_block.self_attn.attn"] = replace(main_attn_spec, is_draft=True)
        specs["model.layers.45.mtp_block.self_attn.indexer.k_cache"] = replace(
            indexer_k_spec, is_draft=draft_tag_on_indexer
        )
        specs["model.layers.45.mtp_block.self_attn.indexer.tail_cache"] = replace(
            indexer_tail_spec, is_draft=draft_tag_on_indexer
        )
    local_heads = 16 // tp_size
    head_dim = 8
    conv_dim = 3 * local_heads * head_dim
    conv_rows = 3 + num_spec
    for layer_idx in range(3):
        shapes: tuple[tuple[int, ...], ...] = ((conv_rows, conv_dim), (local_heads, head_dim, head_dim))
        dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.bfloat16)
        if extra_recoverssm_records:
            shapes = (*shapes, (local_heads, num_spec + 1, head_dim), (local_heads, num_spec + 1, 2 * head_dim))
            dtypes = (*dtypes, torch.float32, torch.float32)
        mamba_spec = MambaSpec(
            block_size=block_size,
            shapes=shapes,
            dtypes=dtypes,
            mamba_cache_mode="align",
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
            num_speculative_blocks=num_speculative_blocks,
        )
        if not vllm_version_is("0.34.0") and len(shapes) == 2:
            mamba_spec = create_conv_temporal_state_spec(
                mamba_spec,
                {"q": local_heads * head_dim, "k": local_heads * head_dim, "v": local_heads * head_dim},
            )
        specs[f"model.layers.{layer_idx}.linear_attn"] = mamba_spec

    cfg = make_config(retention_interval=None)
    cfg.cache_config.enable_prefix_caching = True
    cfg.cache_config.mamba_cache_mode = "align"
    groups = get_glm5_next_kv_cache_groups(cfg, specs)
    plan = get_glm5_next_kv_cache_config(cfg, groups, num_blocks=num_blocks)
    plan = replace(plan, hash_block_size=kernel_block_size, cache_hit_alignment_tokens=kernel_block_size)

    storage = {}
    alignment = 2 * 1024 * 1024
    for tensor in plan.kv_cache_tensors:
        buf = np.zeros(tensor.size + alignment, dtype=np.uint8)
        off = -buf.ctypes.data % alignment
        raw = torch.from_numpy(buf[off : off + tensor.size])
        for name in get_kv_cache_tensor_layers(tensor):
            storage[name] = raw

    backend = SimpleNamespace(get_kv_cache_shape=lambda n, b, h, d: (n, b, h, d))
    caches: dict[str, Any] = {}
    for group in plan.kv_cache_groups:
        g_spec = group.kv_cache_spec
        g_specs = (
            g_spec.kv_cache_specs
            if isinstance(g_spec, UniformTypeKVCacheSpecs)
            else dict.fromkeys(group.layer_names, g_spec)
        )
        for name, spec in g_specs.items():
            raw = storage[name]
            if isinstance(spec, MambaSpec):
                views = []
                offset = 0
                for shape, dtype in zip(spec.shapes, spec.dtypes):
                    view = raw[offset:].view(dtype)
                    strides = torch.empty(shape).stride()
                    views.append(
                        view.as_strided(
                            (plan.num_blocks, *shape), (spec.page_size_bytes // view.element_size(), *strides)
                        )
                    )
                    offset += views[-1][0].numel() * view.element_size()
                caches[name] = tuple(views)
            elif isinstance(spec, AscendIndexerKPoolTailSpec):
                caches[name] = view_kpool_tail_cache(name, spec, raw, plan.num_blocks)
            elif isinstance(spec, AscendMLAAttentionSpec) and getattr(spec, "tokens_per_state", 1) > 1:
                caches[name] = view_compressed_indexer_cache(name, spec, raw, backend, kernel_block_size)
            else:
                num_kb = spec.block_size // kernel_block_size
                slot_bytes = spec.page_size_bytes // num_kb
                typed = raw.view(spec.dtype)
                shape = (plan.num_blocks * num_kb, kernel_block_size, 1, spec.head_size)
                s0 = slot_bytes // typed.element_size()
                k_cache = torch.as_strided(typed, size=shape, stride=(s0, spec.head_size, spec.head_size, 1))
                if main_dtype == torch.int8:
                    caches[name] = (k_cache,)
                else:
                    rope_cache = torch.as_strided(
                        typed, size=(*shape[:-1], 0), stride=(s0, spec.head_size, spec.head_size, 1)
                    )
                    caches[name] = [k_cache, rope_cache]
    return plan, caches


def _make_glm53_rank(
    native: FakeMooncakeNativeStore,
    plan,
    caches,
    *,
    tp_size: int,
    tp_rank: int,
    store_tp: int = 4,
    use_replayssm: bool = False,
    use_kda_recoverssm: bool = False,
    include_mtp_draft: bool = False,
    num_hash_lookahead_tokens: int = 0,
):
    extra = {
        "backend": "mooncake",
        "use_layerwise": False,
        "load_async": True,
        "store_tp_size": store_tp,
        "cache_prefix": "glm53-test-v1",
        "save_decode_cache": True,
    }
    speculative_cfg = (
        SimpleNamespace(
            use_eagle=lambda: True, num_speculative_tokens=3, method="deepseek_mtp", draft_model_config=None
        )
        if include_mtp_draft
        else None
    )
    vcfg = SimpleNamespace(
        model_config=SimpleNamespace(
            model="GLM-5.3-Flash",
            use_mla=True,
            enforce_eager=False,
            max_model_len=131072,
            hf_text_config=SimpleNamespace(model_type="glm5_next_text", index_topk=2048, num_hidden_layers=45),
            hf_config=SimpleNamespace(model_type="glm5_next", architectures=["Glm5NextForConditionalGeneration"]),
            get_total_num_kv_heads=lambda: 1,
            get_num_layers=lambda pc: 45,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            rank=tp_rank,
            world_size=tp_size,
            data_parallel_rank=0,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        cache_config=SimpleNamespace(
            block_size=128,
            cache_dtype="auto",
            prefix_cache_retention_interval=None,
            use_kda_recoverssm=use_kda_recoverssm,
            use_replayssm=use_replayssm,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        kv_transfer_config=SimpleNamespace(
            kv_connector="AscendStoreConnector",
            kv_role="kv_both",
            kv_connector_extra_config=extra,
            get_from_extra_config=lambda k, d=None: extra.get(k, d),
        ),
        kv_events_config=None,
        speculative_config=speculative_cfg,
        compilation_config=SimpleNamespace(static_forward_context={}),
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        num_prefill_lookahead_tokens=0,
    )
    worker = SimpleNamespace(
        vllm_config=vcfg,
        kv_cache_config=plan,
        m_store=_make_backend(native),
        model_name="GLM-5.3-Flash",
        tp_size=tp_size,
        tp_rank=tp_rank,
        kv_role="kv_both",
        can_put=True,
        use_recoverssm=use_kda_recoverssm,
        hash_block_size=plan.hash_block_size,
        cache_transfer_granularity=plan.kv_cache_groups[0].kv_cache_spec.block_size,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        _as_cache_tuple=lambda v: (v,) if isinstance(v, torch.Tensor) else tuple(v),
    )
    validate_shared_pool(vcfg, plan, worker=True)
    transfer = SharedPoolTransfer(worker)
    transfer.register(caches)
    return vcfg, worker, transfer


@pytest.mark.parametrize(
    "main_dtype,indexer_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float8_e4m3fn),
        (torch.int8, torch.int8),
    ],
    ids=["bf16", "fp8_indexer_scale", "int8_c8_and_indexer_scale"],
)
@pytest.mark.parametrize(
    "writer_tp,writer_bs,reader_tp,reader_bs",
    [
        (2, 1152, 4, 640),
        (1, 2304, 4, 640),
        (4, 640, 2, 1152),
    ],
    ids=["tp2_to_tp4", "tp1_to_tp4", "tp4_to_tp2"],
)
def test_glm53_flash_cross_tp_divergent_hma_and_quantized_indexer(
    monkeypatch, main_dtype, indexer_dtype, writer_tp, writer_bs, reader_tp, reader_bs
):
    """GLM-5.3-Flash cross-TP PUT/lookup/scheduler/GET with divergent HMA block sizes and quantized indexer scales."""
    from unittest.mock import patch

    monkeypatch.setattr(SharedPoolTransfer, "_record_compute_event", staticmethod(lambda: None))
    native = FakeMooncakeNativeStore()
    hashes = _hashes(32)
    writer_blocks = [[1], [2], [3], [4], [5]]

    # Build deterministic global reference tensors for Group 0 (replicated) and Groups 2-4 (TP-sharded KDA).
    num_chunks = writer_bs // 128
    ref_main_dim = 64 if main_dtype == torch.bfloat16 else 72
    ref_main_u8 = (
        torch.arange(num_chunks * 128 * 1 * ref_main_dim * (2 if main_dtype == torch.bfloat16 else 1)) % 199 + 7
    ).to(torch.uint8)
    idx_elem_bytes = 2 if indexer_dtype == torch.bfloat16 else 1
    ref_idx_u8 = (torch.arange(num_chunks * 32 * 1 * 16 * idx_elem_bytes) % 173 + 13).to(torch.uint8)
    scale_elem_bytes = 4 if indexer_dtype == torch.float8_e4m3fn else (2 if indexer_dtype == torch.int8 else 0)
    ref_scale_u8 = (
        (torch.arange(num_chunks * 32 * 1 * 1 * scale_elem_bytes) % 131 + 29).to(torch.uint8)
        if scale_elem_bytes
        else None
    )

    global_heads, head_dim, conv_rows = 16, 8, 3
    ref_q = (
        torch.arange(conv_rows * global_heads * head_dim, dtype=torch.bfloat16).reshape(
            conv_rows, global_heads * head_dim
        )
        + 1.0
    )
    ref_k = (
        torch.arange(conv_rows * global_heads * head_dim, dtype=torch.bfloat16).reshape(
            conv_rows, global_heads * head_dim
        )
        + 100.0
    )
    ref_v = (
        torch.arange(conv_rows * global_heads * head_dim, dtype=torch.bfloat16).reshape(
            conv_rows, global_heads * head_dim
        )
        + 200.0
    )
    ref_ssm = (
        torch.arange(global_heads * head_dim * head_dim, dtype=torch.bfloat16).reshape(global_heads, head_dim, head_dim)
        + 300.0
    )

    writers = []
    try:
        for r in range(writer_tp):
            plan, caches = _build_glm53_fixture(
                tp_size=writer_tp, block_size=writer_bs, main_dtype=main_dtype, indexer_dtype=indexer_dtype
            )
            # Fill Group 0 block 1
            main_t = caches["model.layers.3.self_attn.attn"][0]
            nkb = writer_bs // 128
            main_t[nkb : 2 * nkb].view(torch.uint8).copy_(ref_main_u8.reshape(nkb, 128, 1, -1))
            idx_tuple = caches["model.layers.3.self_attn.indexer.k_cache"]
            idx_tuple[0][nkb : 2 * nkb].view(torch.uint8).copy_(ref_idx_u8.reshape(nkb, 32, 1, -1))
            if ref_scale_u8 is not None:
                idx_tuple[1][nkb : 2 * nkb].view(torch.uint8).copy_(ref_scale_u8.reshape(nkb, 32, 1, -1))
            # Fill Groups 2-4 KDA shard for rank r
            lh = global_heads // writer_tp
            c_lo, c_hi = r * lh * head_dim, (r + 1) * lh * head_dim
            for gid, layer_idx in ((2, 0), (3, 1), (4, 2)):
                bid = writer_blocks[gid][0]
                conv_t, ssm_t = caches[f"model.layers.{layer_idx}.linear_attn"]
                conv_t[bid].copy_(
                    torch.cat([ref_q[:, c_lo:c_hi], ref_k[:, c_lo:c_hi], ref_v[:, c_lo:c_hi]], dim=-1) + gid
                )
                ssm_t[bid].copy_(ref_ssm[r * lh : (r + 1) * lh] + gid)

            _, _, transfer = _make_glm53_rank(native, plan, caches, tp_size=writer_tp, tp_rank=r, store_tp=4)
            assert transfer.layouts[0].chunk_size == 128
            meta = AscendConnectorMetadata(set())
            meta.add_request(
                ReqMeta(
                    req_id="w1",
                    token_len_chunk=writer_bs,
                    can_save=True,
                    block_ids_by_group=writer_blocks,
                    block_hashes=hashes,
                    num_prompt_tokens=writer_bs,
                    completed_token_len=writer_bs,
                    save_start_token=0,
                    save_end_token=writer_bs,
                    boundary_puts=[BoundaryPut(gid, writer_blocks[gid][0], writer_bs) for gid in (2, 3, 4)],
                )
            )
            transfer.prepare_step(meta)
            transfer.finish_step()
            transfer.drain_queued_saves()
            writers.append(transfer)

        # Now read on reader_tp ranks with divergent block_size!
        n_reader_blocks = (writer_bs + reader_bs - 1) // reader_bs
        reader_blocks = [
            list(range(1, 1 + n_reader_blocks)),
            [10],  # disjoint private tail block
            list(range(1 + n_reader_blocks, 1 + 2 * n_reader_blocks)),
            list(range(1 + 2 * n_reader_blocks, 1 + 3 * n_reader_blocks)),
            list(range(1 + 3 * n_reader_blocks, 1 + 4 * n_reader_blocks)),
        ]
        for r in range(reader_tp):
            r_plan, r_caches = _build_glm53_fixture(
                tp_size=reader_tp,
                block_size=reader_bs,
                num_blocks=24,
                main_dtype=main_dtype,
                indexer_dtype=indexer_dtype,
            )
            tail_t = r_caches["model.layers.3.self_attn.indexer.tail_cache"][0]
            tail_t[10].fill_(42.0)

            r_vcfg, _, r_transfer = _make_glm53_rank(native, r_plan, r_caches, tp_size=reader_tp, tp_rank=r, store_tp=4)
            try:
                assert r_transfer.layouts[0].chunk_size == 128
                assert r_transfer.layouts[0].family == writers[0].layouts[0].family
                assert r_transfer.layouts[2].family == writers[0].layouts[2].family

                hit = r_transfer.lookup(writer_bs + 128, hashes)
                assert hit == writer_bs

                if r == 0:
                    with (
                        patch(
                            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend."
                            "MooncakeBackend.create_scheduler_client"
                        ),
                        patch(
                            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.get_shared_groups",
                            return_value=r_transfer.describe_groups(),
                        ),
                    ):
                        sched = KVPoolScheduler(r_vcfg, False, r_plan)
                        sched.client = MagicMock()
                        sched.client.closed = False
                        sched.client.lookup.return_value = StoreLookupResult(hit_length=hit, tail_key_boundaries=())
                        req = SimpleNamespace(
                            request_id="glm53_req",
                            prompt_token_ids=[1] * (writer_bs + 128),
                            num_tokens=writer_bs + 128,
                            block_hashes=hashes,
                        )
                        matched, is_async = sched.get_num_new_matched_tokens(req, 0)
                        assert matched == writer_bs and is_async is True

                load_meta = AscendConnectorMetadata(set())
                load_meta.add_request(
                    ReqMeta(
                        req_id="r1",
                        token_len_chunk=writer_bs,
                        can_save=False,
                        block_ids_by_group=reader_blocks,
                        block_hashes=hashes,
                        load_spec=LoadSpec(0, writer_bs, True),
                    )
                )
                r_transfer.start_load(load_meta)
                r_transfer.drain_queued_saves()
                done, failed = r_transfer.get_and_clear_receive_results()
                assert done == {"r1"} and not failed

                # Verify Group 0 main MLA + indexer + scales chunk-by-chunk across reader_bs boundaries!
                r_nkb = reader_bs // 128
                r_main = r_caches["model.layers.3.self_attn.attn"][0]
                r_idx = r_caches["model.layers.3.self_attn.indexer.k_cache"]
                exp_main = ref_main_u8.reshape(num_chunks, 128, 1, -1)
                exp_idx = ref_idx_u8.reshape(num_chunks, 32, 1, -1)
                exp_scale = ref_scale_u8.reshape(num_chunks, 32, 1, -1) if ref_scale_u8 is not None else None
                for chunk_i in range(num_chunks):
                    blk_idx, kb_in_blk = divmod(chunk_i, r_nkb)
                    phys_kb = reader_blocks[0][blk_idx] * r_nkb + kb_in_blk
                    assert torch.equal(r_main[phys_kb].view(torch.uint8), exp_main[chunk_i])
                    assert torch.equal(r_idx[0][phys_kb].view(torch.uint8), exp_idx[chunk_i])
                    if exp_scale is not None:
                        assert torch.equal(r_idx[1][phys_kb].view(torch.uint8), exp_scale[chunk_i])

                # Verify Groups 2-4 KDA shard at exact checkpoint block!
                lh = global_heads // reader_tp
                c_lo, c_hi = r * lh * head_dim, (r + 1) * lh * head_dim
                kda_blk_idx = (writer_bs - 1) // reader_bs
                for gid, layer_idx in ((2, 0), (3, 1), (4, 2)):
                    bid = reader_blocks[gid][kda_blk_idx]
                    conv_t, ssm_t = r_caches[f"model.layers.{layer_idx}.linear_attn"]
                    exp_conv = torch.cat([ref_q[:, c_lo:c_hi], ref_k[:, c_lo:c_hi], ref_v[:, c_lo:c_hi]], dim=-1) + gid
                    exp_ssm = ref_ssm[r * lh : (r + 1) * lh] + gid
                    torch.testing.assert_close(conv_t[bid], exp_conv, rtol=0, atol=0)
                    torch.testing.assert_close(ssm_t[bid], exp_ssm, rtol=0, atol=0)

                assert torch.all(tail_t[10] == 42.0)
            finally:
                r_transfer.close()
    finally:
        for t in writers:
            t.close()


def test_glm53_flash_mtp_draft_indexer_ownership_and_registration():
    """shared_draft_names identifies GLM-5.3 MTP compressed indexer even if is_draft is only on .attn."""
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import shared_draft_names

    native = FakeMooncakeNativeStore()
    plan, caches = _build_glm53_fixture(
        tp_size=4, block_size=640, include_mtp_draft=True, draft_tag_on_indexer=False, num_spec=3
    )
    draft_names = shared_draft_names(plan)
    assert draft_names == {
        "model.layers.45.mtp_block.self_attn.attn",
        "model.layers.45.mtp_block.self_attn.indexer.k_cache",
        "model.layers.45.mtp_block.self_attn.indexer.tail_cache",
    }
    vcfg_v035, _, transfer = _make_glm53_rank(
        native, plan, caches, tp_size=4, tp_rank=0, store_tp=4, include_mtp_draft=True, num_hash_lookahead_tokens=1
    )
    try:
        assert transfer.layouts[0].chunk_size == 128
        assert "model.layers.45.mtp_block.self_attn.indexer.k_cache" in transfer.layouts[0].specs
    finally:
        transfer.close()

    # vLLM main (0.35+) replaced SpeculativeConfig.use_eagle() with uses_target_hidden_states.
    vcfg_v035.speculative_config = SimpleNamespace(
        uses_target_hidden_states=True, num_speculative_tokens=3, method="deepseek_mtp", draft_model_config=None
    )
    validate_shared_pool(vcfg_v035, plan, worker=True)
    vcfg_v035.num_hash_lookahead_tokens = 0
    with pytest.raises(ValueError, match="num_hash_lookahead_tokens > 0"):
        validate_shared_pool(vcfg_v035, plan, worker=True)


def test_glm53_flash_recoverssm_trims_verification_records_and_shares_cross_tp_keys(monkeypatch):
    """KDA RecoverSSM persists committed (conv, recurrent) prefix, keeps local records untouched, and shares keys."""
    monkeypatch.setattr(SharedPoolTransfer, "_record_compute_event", staticmethod(lambda: None))
    native = FakeMooncakeNativeStore()
    hashes = _hashes(16)
    writer_blocks = [[1], [2], [3], [4], [5]]

    # Reject RecoverSSM with embedded records if num_speculative_blocks != 0.
    bad_plan, bad_caches = _build_glm53_fixture(
        tp_size=2, block_size=1152, num_spec=3, extra_recoverssm_records=True, num_speculative_blocks=1
    )
    with pytest.raises(ValueError, match="aligned committed conv/recurrent"):
        _make_glm53_rank(
            native, bad_plan, bad_caches, tp_size=2, tp_rank=0, store_tp=4, use_replayssm=True, use_kda_recoverssm=True
        )

    writers = []
    try:
        for r in range(2):
            w_plan, w_caches = _build_glm53_fixture(
                tp_size=2, block_size=1152, num_spec=3, extra_recoverssm_records=True, num_speculative_blocks=0
            )
            for gid, layer_idx in ((2, 0), (3, 1), (4, 2)):
                conv_t, ssm_t, rec0, rec1 = w_caches[f"model.layers.{layer_idx}.linear_attn"]
                bid = writer_blocks[gid][0]
                conv_t[bid].fill_(float(10 + gid + r))
                ssm_t[bid].fill_(float(20 + gid + r))
                rec0[bid].fill_(999.0)
                rec1[bid].fill_(888.0)
            _, _, wt = _make_glm53_rank(
                native, w_plan, w_caches, tp_size=2, tp_rank=r, store_tp=4, use_replayssm=True, use_kda_recoverssm=True
            )
            meta = AscendConnectorMetadata(set())
            meta.add_request(
                ReqMeta(
                    req_id="rec_w",
                    token_len_chunk=1152,
                    can_save=True,
                    block_ids_by_group=writer_blocks,
                    block_hashes=hashes,
                    num_prompt_tokens=1152,
                    completed_token_len=1152,
                    save_start_token=0,
                    save_end_token=1152,
                    boundary_puts=[BoundaryPut(gid, writer_blocks[gid][0], 1152) for gid in (2, 3, 4)],
                )
            )
            wt.prepare_step(meta)
            wt.finish_step()
            wt.drain_queued_saves()
            writers.append(wt)

        # Reader 1: TP=4 with 4-tensor KDA RecoverSSM -> committed state restored, verification records untouched!
        r_plan, r_caches = _build_glm53_fixture(
            tp_size=4,
            block_size=640,
            num_blocks=20,
            num_spec=3,
            extra_recoverssm_records=True,
            num_speculative_blocks=0,
        )
        reader_blocks = [[1, 2], [3], [4, 5], [6, 7], [8, 9]]
        for gid, layer_idx in ((2, 0), (3, 1), (4, 2)):
            _, _, rec0, rec1 = r_caches[f"model.layers.{layer_idx}.linear_attn"]
            rec0[reader_blocks[gid][1]].fill_(-5.0)
            rec1[reader_blocks[gid][1]].fill_(-6.0)
        _, _, rt = _make_glm53_rank(
            native, r_plan, r_caches, tp_size=4, tp_rank=0, store_tp=4, use_replayssm=True, use_kda_recoverssm=True
        )
        try:
            assert rt.lookup(1280, hashes) == 1152
            load_meta = AscendConnectorMetadata(set())
            load_meta.add_request(
                ReqMeta(
                    req_id="rec_r",
                    token_len_chunk=1152,
                    can_save=False,
                    block_ids_by_group=reader_blocks,
                    block_hashes=hashes,
                    load_spec=LoadSpec(0, 1152, True),
                )
            )
            rt.start_load(load_meta)
            rt.drain_queued_saves()
            done, failed = rt.get_and_clear_receive_results()
            assert done == {"rec_r"} and not failed
            for gid, layer_idx in ((2, 0), (3, 1), (4, 2)):
                conv_t, ssm_t, rec0, rec1 = r_caches[f"model.layers.{layer_idx}.linear_attn"]
                bid = reader_blocks[gid][1]
                assert torch.all(conv_t[bid] == float(10 + gid))
                assert torch.all(ssm_t[bid] == float(20 + gid))
                assert torch.all(rec0[bid] == -5.0)
                assert torch.all(rec1[bid] == -6.0)
        finally:
            rt.close()

        # Reader 2: TP=4 NON-RecoverSSM (2-tensor) shares exact schema & keys with RecoverSSM writer AND restores!
        plain_plan, plain_caches = _build_glm53_fixture(
            tp_size=4, block_size=640, num_blocks=20, num_spec=3, extra_recoverssm_records=False
        )
        _, _, pt = _make_glm53_rank(
            native,
            plain_plan,
            plain_caches,
            tp_size=4,
            tp_rank=2,
            store_tp=4,
            use_replayssm=False,
            use_kda_recoverssm=False,
        )
        try:
            assert pt.layouts[2].family == writers[0].layouts[2].family
            assert pt.lookup(1280, hashes) == 1152
            load_meta_p = AscendConnectorMetadata(set())
            load_meta_p.add_request(
                ReqMeta(
                    req_id="rec_plain",
                    token_len_chunk=1152,
                    can_save=False,
                    block_ids_by_group=reader_blocks,
                    block_hashes=hashes,
                    load_spec=LoadSpec(0, 1152, True),
                )
            )
            pt.start_load(load_meta_p)
            pt.drain_queued_saves()
            done_p, failed_p = pt.get_and_clear_receive_results()
            assert done_p == {"rec_plain"} and not failed_p
            # TP4 rank 2 reads the lower half of TP2 rank 1's state (filled with 10+gid+1 / 20+gid+1).
            for gid, layer_idx in ((2, 0), (3, 1), (4, 2)):
                conv_t, ssm_t = plain_caches[f"model.layers.{layer_idx}.linear_attn"]
                bid = reader_blocks[gid][1]
                assert torch.all(conv_t[bid] == float(11 + gid))
                assert torch.all(ssm_t[bid] == float(21 + gid))
        finally:
            pt.close()
    finally:
        for t in writers:
            t.close()

    # Case B: Real GLM-5.3-Flash external-workspace 2-tensor KDA RecoverSSM writer (TP=2, MTP3, lookahead=1)
    # -> plain 2-tensor MTP3 reader (TP=4, num_speculative_blocks=1 scratch slot sentinel) byte-exact Q/K/V + SSM!
    native2 = FakeMooncakeNativeStore()
    ref_q = torch.arange(1, 6 * 128 + 1, dtype=torch.bfloat16).view(6, 128)
    ref_k = torch.arange(1001, 1001 + 6 * 128, dtype=torch.bfloat16).view(6, 128)
    ref_v = torch.arange(2001, 2001 + 6 * 128, dtype=torch.bfloat16).view(6, 128)
    ref_ssm = torch.arange(1, 16 * 8 * 8 + 1, dtype=torch.bfloat16).view(16, 8, 8)
    ext_writers = []
    try:
        for r in range(2):
            w_plan, w_caches = _build_glm53_fixture(
                tp_size=2,
                block_size=1152,
                num_blocks=20,
                num_spec=3,
                include_mtp_draft=True,
                extra_recoverssm_records=False,
                num_speculative_blocks=1,
            )
            c_lo, c_hi = r * 64, (r + 1) * 64
            for gid, layer_idx in ((2, 0), (3, 1), (4, 2)):
                conv_t, ssm_t = w_caches[f"model.layers.{layer_idx}.linear_attn"]
                bid = writer_blocks[gid][0]
                conv_t[bid].copy_(
                    torch.cat([ref_q[:, c_lo:c_hi], ref_k[:, c_lo:c_hi], ref_v[:, c_lo:c_hi]], dim=-1) + gid
                )
                ssm_t[bid].copy_(ref_ssm[r * 8 : (r + 1) * 8] + gid)
            _, _, wt = _make_glm53_rank(
                native2,
                w_plan,
                w_caches,
                tp_size=2,
                tp_rank=r,
                store_tp=4,
                use_replayssm=True,
                use_kda_recoverssm=True,
                include_mtp_draft=True,
                num_hash_lookahead_tokens=1,
            )
            put_meta = AscendConnectorMetadata(set())
            put_meta.add_request(
                ReqMeta(
                    req_id="ext_rec_w",
                    token_len_chunk=1152,
                    can_save=True,
                    block_ids_by_group=writer_blocks,
                    block_hashes=hashes,
                    save_start_token=0,
                    save_end_token=1152,
                    boundary_puts=[BoundaryPut(gid, writer_blocks[gid][0], 1152) for gid in (2, 3, 4)],
                    event_id=10 + r,
                )
            )
            wt.prepare_step(put_meta)
            wt.finish_step()
            wt.drain_queued_saves()
            ext_writers.append(wt)

        for r in range(4):
            r_plan, r_caches = _build_glm53_fixture(
                tp_size=4,
                block_size=640,
                num_blocks=20,
                num_spec=3,
                include_mtp_draft=True,
                extra_recoverssm_records=False,
                num_speculative_blocks=1,
            )
            tail_t = r_caches["model.layers.3.self_attn.indexer.tail_cache"][0]
            tail_t[reader_blocks[1][0]].fill_(77.0)
            scratch_bid = 15
            for gid, layer_idx in ((2, 0), (3, 1), (4, 2)):
                conv_t, ssm_t = r_caches[f"model.layers.{layer_idx}.linear_attn"]
                conv_t[scratch_bid].fill_(-99.0)
                ssm_t[scratch_bid].fill_(-88.0)
            _, _, rt = _make_glm53_rank(
                native2,
                r_plan,
                r_caches,
                tp_size=4,
                tp_rank=r,
                store_tp=4,
                use_replayssm=False,
                use_kda_recoverssm=False,
                include_mtp_draft=True,
                num_hash_lookahead_tokens=1,
            )
            try:
                assert rt.lookup(1280, hashes) == 1152
                load_meta = AscendConnectorMetadata(set())
                load_meta.add_request(
                    ReqMeta(
                        req_id="ext_rec_r",
                        token_len_chunk=1152,
                        can_save=False,
                        block_ids_by_group=[
                            reader_blocks[0],
                            reader_blocks[1],
                            [reader_blocks[2][0], reader_blocks[2][1], scratch_bid],
                            [reader_blocks[3][0], reader_blocks[3][1], scratch_bid],
                            [reader_blocks[4][0], reader_blocks[4][1], scratch_bid],
                        ],
                        block_hashes=hashes,
                        load_spec=LoadSpec(0, 1152, True),
                    )
                )
                rt.start_load(load_meta)
                rt.drain_queued_saves()
                done, failed = rt.get_and_clear_receive_results()
                assert done == {"ext_rec_r"} and not failed
                assert torch.all(tail_t[reader_blocks[1][0]] == 77.0)
                c_lo, c_hi = r * 32, (r + 1) * 32
                for gid, layer_idx in ((2, 0), (3, 1), (4, 2)):
                    conv_t, ssm_t = r_caches[f"model.layers.{layer_idx}.linear_attn"]
                    bid = reader_blocks[gid][1]
                    exp_conv = torch.cat([ref_q[:, c_lo:c_hi], ref_k[:, c_lo:c_hi], ref_v[:, c_lo:c_hi]], dim=-1) + gid
                    assert torch.equal(conv_t[bid], exp_conv)
                    assert torch.equal(ssm_t[bid], ref_ssm[r * 4 : (r + 1) * 4] + gid)
                    assert torch.all(conv_t[scratch_bid] == -99.0)
                    assert torch.all(ssm_t[scratch_bid] == -88.0)
            finally:
                rt.close()
    finally:
        for t in ext_writers:
            t.close()
