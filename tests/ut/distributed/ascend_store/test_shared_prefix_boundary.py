# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for AscendStore shared_prefix_boundary injection."""

from contextlib import contextmanager
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import msgspec
import pytest
import torch
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, LegacyMambaSpec, SlidingWindowSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import coordinator, lookup_key, metadata
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import create_kv_pool_scheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import layerwise_cache_layout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import KeyMetadata
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.token_database import ChunkedTokenDatabase

from .cache_config_helpers import make_resolved_cache_config
from .test_coordinator import _full_group, _mamba_group, _swa_group
from .test_hash_recovery import bare_worker
from .test_pool_scheduler import get_backend_class, make_config


def _hashes(num_blocks: int) -> list[BlockHash]:
    return [BlockHash(bytes([(idx % 251) + 1]) * 32) for idx in range(num_blocks)]


def _coord(groups: list[KVCacheGroup], gbs: list[int], *, hash_bs: int = 128, partial: bool = False):
    return coordinator.AscendStoreCoordinator(
        groups, max(gbs), hash_bs, gbs, ["default"] * len(gbs), enable_partial_hash_hits=partial
    )


def _make_hybrid_scheduler(
    mp, mode: str, *, hash_bs=None, kind="mamba", async_load=False, lookahead=0, offload=False, backend=None
):
    backend = backend or ("mooncake" if mode == "layerwise_block_key" else "memcache")
    extra = {"backend": backend} | ({"load_async": True} if async_load else {})
    config = make_config(block_size=128, extra_config=extra)
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.speculative_config, config.num_hash_lookahead_tokens = None, lookahead
    config.cache_config.prefix_cache_retention_interval = 0
    att = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=1, dtype=torch.float32)
    mamba = LegacyMambaSpec(block_size=128, shapes=((2,),), dtypes=(torch.float32,), mamba_cache_mode="align")
    sw = lambda w: SlidingWindowSpec(block_size=128, sliding_window=w, num_kv_heads=1, head_size=1, dtype=torch.float32)
    gs = lambda *pairs: [KVCacheGroupSpec([name], spec) for name, spec in pairs]
    groups = {
        "mamba": gs(("attention", att), ("mamba", mamba)),
        "swa_mamba": gs(("attention", att), ("swa", sw(256)), ("mamba", mamba)),
        "swa": gs(("attention", att), ("swa", sw(128))),
        "dense": gs(("attention", att)),
    }[kind]
    cache = KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)
    if offload:
        extra_off = {layerwise_cache_layout.LAYERWISE_REUSE_BACKING_BYTES: 4096}
        cache.kv_transfer_config = SimpleNamespace(kv_connector_extra_config=extra_off)
    if hash_bs is not None:
        cache.hash_block_size = cache.cache_hit_alignment_tokens = hash_bs
    mp.setattr(get_backend_class(backend), "create_scheduler_client", MagicMock())
    return create_kv_pool_scheduler(config, mode != "whole_block", make_resolved_cache_config(config, cache))


def _make_request(n: int, hashes: list[BlockHash], *, req_id: str = "req-fork", init_b: int = 0, skip: bool = False):
    req = SimpleNamespace(request_id=req_id, num_tokens=n, num_prompt_tokens=n, block_hashes=hashes)
    req.prompt_token_ids = req.all_token_ids = list(range(n))
    req.shared_prefix_boundary, req.skip_reading_external_kv = init_b, skip
    return req


@contextmanager
def _serve_whole_block_lookup(monkeypatch, scheduler: KVPoolScheduler, hash_size: int, by_group):
    db = ChunkedTokenDatabase([KeyMetadata("model", 0, 0, 0, g) for g in range(2)], [128, 128], None, hash_size)
    stored = {db._get_key_prefix(g) + metadata.block_hash_to_str(h) for g, hs in by_group.items() for h in hs}
    store = MagicMock(exists=MagicMock(side_effect=lambda keys: [int(k in stored) for k in keys]))
    worker = bare_worker(scheduler.cache_coordinator, db, store)
    worker.hash_block_size, worker.max_model_len = hash_size, 8192
    worker.shared_pool = worker.kv_send_thread = None
    with TemporaryDirectory(dir="/tmp") as rpc_dir:
        monkeypatch.setattr(lookup_key.envs, "VLLM_RPC_BASE_PATH", rpc_dir)
        server = lookup_key.LookupKeyServer(worker, scheduler.vllm_config)
        try:
            yield db, store
        finally:
            if scheduler.client is not None:
                scheduler.client.close()
            server.close()


def _bind_lw_keys(sched: LayerwiseKVPoolScheduler, by_group: dict[int, list[BlockHash]]) -> None:
    readable = {k for g, hs in by_group.items() for h in hs for k in sched._make_layerwise_hit_check_keys(g, h.hex())}
    sched.store_scheduler.exists.side_effect = lambda keys: [int(k in readable) for k in keys]


def test_coordinator_boundary_extraction_and_wire_codec():
    hashes = _hashes(32)
    pool_cls = coordinator.ExternalCachedBlockPool
    coord = _coord([_full_group("attn", 128), _mamba_group("mamba", 128)], [128, 128])
    for mamba_blocks, exp_hit, exp_b in ((set(), 0, 2048), ({3}, 512, 2048), ({15}, 2048, 0)):
        q = lambda gid, gh, mask, _m=mamba_blocks: (
            list(gh[:16]) if gid == 0 else [h for i, h in enumerate(gh) if i in _m and (mask is None or mask[i])]
        )
        assert coord.find_reachable_hit_with_boundary(hashes, 4096, q) == (exp_hit, exp_b)
        assert coord.find_reachable_hit_tokens(hashes, 4096, q) == exp_hit

    multi = _coord([_full_group("a1", 128), _full_group("a2", 256), _mamba_group("m", 256)], [128, 256, 256])
    ex_multi = {(0, bytes(h)) for h in hashes[:16]} | {(1, bytes(hashes[i * 2 + 1])) for i in range(7)}
    assert multi._find_hit_blocks_with_boundary(hashes, 4096, pool_cls(128, ex_multi))[1:] == (0, 1792)

    three = _coord([_full_group("a", 128), _swa_group("s", 128, 256), _mamba_group("m", 128)], [128, 128, 128])
    assert not three.supports_shared_prefix_boundary
    ex_three = {(0, bytes(h)) for h in hashes[:16]} | {(1, bytes(h)) for h in hashes[:4]}
    assert three._find_hit_blocks_with_boundary(hashes, 4096, pool_cls(128, ex_three))[1:] == (0, 0)
    swa_c = _coord([_full_group("a", 128), _swa_group("s", 128, 256)], [128, 128])
    q_swa = lambda g, gh, _: list(gh[:16]) if g == 0 else []
    assert swa_c.find_reachable_hit_with_boundary(hashes, 4096, q_swa) == (0, 0)
    dense_c = _coord([_full_group("a", 128)], [128])
    assert dense_c.find_reachable_hit_with_boundary(hashes, 4096, lambda _, gh, __: list(gh[:16])) == (2048, 0)

    partial_c = _coord([_full_group("a", 128), _mamba_group("m", 128)], [128, 128], hash_bs=16, partial=True)
    ph = _hashes(16)
    fa_all = {(0, bytes(h)) for h in ph}
    assert partial_c.find_partial_hit_with_boundary(ph, 256, pool_cls(16, fa_all), hbm_hit_tokens=0) == (0, 240)
    assert partial_c.find_partial_hit_tokens(ph, 256, pool_cls(16, fa_all), hbm_hit_tokens=0) == 0
    both_all = fa_all | {(1, bytes(h)) for h in ph}
    assert partial_c.find_partial_hit_with_boundary(ph, 256, pool_cls(16, both_all), hbm_hit_tokens=0) == (240, 0)

    enc, dec = lookup_key.MsgpackEncoder(), lookup_key.MsgpackDecoder(lookup_key._LookupResponse)
    assert dec.decode(enc.encode((32, ()))).shared_prefix_boundary == 0
    assert dec.decode(enc.encode((32, (), 48))).shared_prefix_boundary == 48
    with pytest.raises(msgspec.ValidationError):
        dec.decode(enc.encode((32,)))


@pytest.mark.parametrize("fa128_first", [True, False], ids=["fa128_first", "fa256_first"])
def test_partial_hash_multi_full_attn_order_independent(fa128_first: bool):
    hashes = _hashes(6)
    g128, g256, gm = _full_group("attn_128", 128), _full_group("attn_256", 256), _mamba_group("mamba_256", 256)
    groups, gbs = ([g128, g256, gm], [128, 256, 256]) if fa128_first else ([g256, g128, gm], [256, 128, 256])
    fa128, fa256 = (0, 1) if fa128_first else (1, 0)
    coord = _coord(groups, gbs, hash_bs=128, partial=True)
    exists = {(fa128, bytes(hashes[i])) for i in (0, 1, 2)} | {(fa256, bytes(hashes[i])) for i in (1, 3)}
    exists |= {(2, bytes(hashes[1]))}
    pool = coordinator.ExternalCachedBlockPool(128, exists)
    assert coord.find_partial_hit_with_boundary(hashes, 768, pool, hbm_hit_tokens=0) == (256, 384)
    assert coord.find_partial_hit_tokens(hashes, 768, pool, hbm_hit_tokens=0) == 256
    recovered = coordinator.ExternalCachedBlockPool(128, exists | {(2, bytes(hashes[2]))})
    assert coord.find_partial_hit_with_boundary(hashes, 768, recovered, hbm_hit_tokens=0) == (384, 0)


@pytest.mark.parametrize(
    "case",
    [
        (None, 4096, 0, 0, 0, 2048, True),
        (None, 4096, 1024, 0, 0, 2048, True),
        (32, 4096, 0, 0, 0, 2048, True),
        (32, 4096, 512, 0, 0, 2048, True),
        (32, 4096, 512, 1024, 512, 2048, True),
        (32, 4065, 4064, 0, 0, 0, False),
    ],
)
def test_whole_block_lookup_and_hbm_skip_preserve_boundary(monkeypatch, case):
    hash_bs, num_tokens, local_tokens, mamba_hit, exp_new_hit, exp_boundary, exp_query = case
    scheduler = _make_hybrid_scheduler(monkeypatch, "whole_block", hash_bs=hash_bs, backend="yuanrong")
    assert isinstance(scheduler, KVPoolScheduler) and scheduler._lookup_prefixes is None
    eff_hash = hash_bs or 128
    hashes, hbm_n = _hashes(num_tokens // eff_hash), local_tokens // eff_hash
    req = _make_request(num_tokens, hashes)
    by_group = {0: hashes[hbm_n : 2048 // eff_hash], 1: hashes[hbm_n : mamba_hit // eff_hash]}
    with _serve_whole_block_lookup(monkeypatch, scheduler, eff_hash, by_group) as (db, store):
        assert scheduler.get_num_new_matched_tokens(req, local_tokens) == (exp_new_hit, False)
    assert req.shared_prefix_boundary == exp_boundary and (req.request_id in scheduler.load_specs) is (exp_new_hit > 0)
    if hash_bs is not None:
        exp_keys = [db._get_key_prefix(g) + metadata.block_hash_to_str(h) for g in range(2) for h in hashes[hbm_n:]]
        store.exists.assert_called_once_with(exp_keys) if exp_query else store.exists.assert_not_called()


@pytest.mark.parametrize(("hash_bs", "local_tokens"), [(None, 0), (32, 512)], ids=["reachable", "partial-hash"])
def test_scheduler_local_non_layerwise_lookup_preserves_boundary(monkeypatch, hash_bs, local_tokens):
    scheduler = _make_hybrid_scheduler(monkeypatch, "whole_block", hash_bs=hash_bs, backend="memcache")
    assert isinstance(scheduler, KVPoolScheduler) and scheduler._lookup_prefixes is not None
    eff_hash = hash_bs or 128
    hashes, hbm_n = _hashes(4096 // eff_hash), local_tokens // eff_hash
    stored = {
        prefix + metadata.block_hash_to_str(h)
        for prefix in scheduler._lookup_prefixes[0]
        for h in hashes[hbm_n : 2048 // eff_hash]
    }
    scheduler.store_scheduler.exists.side_effect = lambda keys: [int(k in stored) for k in keys]
    req = _make_request(4096, hashes)
    assert scheduler.get_num_new_matched_tokens(req, local_tokens) == (0, False)
    assert req.shared_prefix_boundary == 2048 and scheduler.client is None


def test_layerwise_gva_recovery_and_exclusions(monkeypatch):
    hashes = _hashes(32)
    bk_sched = _make_hybrid_scheduler(monkeypatch, "layerwise_block_key")
    assert isinstance(bk_sched, LayerwiseKVPoolScheduler)
    _bind_lw_keys(bk_sched, {0: hashes[:16]})
    bk_req = _make_request(4096, hashes)
    assert bk_sched.get_num_new_matched_tokens(bk_req, 0) == (0, False) and bk_req.shared_prefix_boundary == 0

    gva_sched = _make_hybrid_scheduler(monkeypatch, "layerwise_gva")
    assert isinstance(gva_sched, LayerwiseKVPoolScheduler)
    _bind_lw_keys(gva_sched, {0: hashes[:16], 1: [hashes[30], hashes[31]]})
    req_fork = _make_request(4096, hashes)
    assert gva_sched.get_num_new_matched_tokens(req_fork, 0) == (0, False) and req_fork.shared_prefix_boundary == 2048
    assert req_fork.request_id not in gva_sched.load_specs

    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    db = ChunkedTokenDatabase([KeyMetadata("model", 0, 0, 0, g) for g in range(2)], [128, 128], None, 128)
    db.cache_coordinator = worker.cache_coordinator = gva_sched.cache_coordinator
    worker.block_key_hybrid = worker.layerwise_offload = False
    worker.can_put, worker.dcp_size, worker.num_kv_cache_groups = True, 1, 2
    worker._reused_layers_by_group, worker.token_database, worker.group_uses_align_state = {}, db, [False, True]
    worker.cache_transfer_granularity, worker.grouped_block_size = 128, [128, 128]
    chunk = metadata.ReqMeta(req_fork.request_id, token_len_chunk=2048, save_end_token=2048, target_token_len=2048)
    chunk.num_prompt_tokens, chunk.can_save = 4096, True
    chunk.block_ids_by_group, chunk.block_hashes = [list(range(16)), list(range(16))], hashes
    masks = worker._compute_reachable_store_masks(chunk)
    assert masks is not None and masks[1] is not None and len(masks[1]) == 16 and masks[1][15]
    _bind_lw_keys(gva_sched, {0: hashes[:16], 1: [hashes[i] for i, keep in enumerate(masks[1]) if keep]})
    req_cold = _make_request(4096, hashes, req_id="req-cold-sibling")
    assert gva_sched.get_num_new_matched_tokens(req_cold, 0) == (2048, False) and req_cold.shared_prefix_boundary == 0

    for mamba_blocks, exp_hit in ((set(), 0), ({3}, 512)):
        off = _make_hybrid_scheduler(monkeypatch, "layerwise_gva", offload=True)
        assert isinstance(off, LayerwiseKVPoolScheduler) and not off._supports_shared_prefix_boundary()
        _bind_lw_keys(off, {0: hashes[:16], 1: [hashes[i] for i in mamba_blocks]})
        req = _make_request(4096, hashes)
        assert off._lookup_layerwise(req, 4096, 0) == metadata.StoreLookupResult(exp_hit, shared_prefix_boundary=0)
        assert off.get_num_new_matched_tokens(req, 0) == (exp_hit, False) and req.shared_prefix_boundary == 0
        req_g = _make_request(4096, hashes, req_id="req-guarded")
        fake = metadata.StoreLookupResult(exp_hit, shared_prefix_boundary=2048)
        monkeypatch.setattr(off, "_lookup_external_hit_tokens", MagicMock(return_value=fake))
        assert off.get_num_new_matched_tokens(req_g, 0) == (exp_hit, False) and req_g.shared_prefix_boundary == 0


def test_boundary_injection_invariants(monkeypatch):
    def _check(sched, *, n=4096, local=0, init_b=0, hit=0, raw_b=2048, skip=False, rid="r"):
        res = metadata.StoreLookupResult(hit, shared_prefix_boundary=raw_b)
        monkeypatch.setattr(sched, "_lookup_external_hit_tokens", MagicMock(return_value=res))
        req = _make_request(n, _hashes(max(1, n // 128)), req_id=rid, init_b=init_b, skip=skip)
        out = sched.get_num_new_matched_tokens(req, local)
        if out[0]:
            assert sched.load_specs[rid].kvpool_cached_tokens == hit
        return out, req.shared_prefix_boundary

    sched = _make_hybrid_scheduler(monkeypatch, "whole_block")
    cases: list[tuple[dict[str, Any], tuple[tuple[int, bool], int]]] = [
        ({}, ((0, False), 2048)),
        ({"hit": 512, "rid": "r-hit"}, ((512, False), 2048)),
        ({"n": 6144, "init_b": 4096}, ((0, False), 4096)),
        ({"init_b": 1024}, ((0, False), 2048)),
        ({"n": 2048}, ((0, False), 1920)),
        ({"n": 1, "raw_b": 128}, ((0, False), 0)),
        ({"hit": 2048, "rid": "r-eq"}, ((2048, False), 0)),
        ({"local": 2048}, ((0, False), 0)),
        ({"skip": True}, ((0, False), 0)),
    ]
    for kw, exp in cases:
        assert _check(sched, **kw) == exp

    async_sched = _make_hybrid_scheduler(monkeypatch, "whole_block", async_load=True, lookahead=16)
    assert _check(async_sched, hit=512, rid="r-async") == ((512, True), 2048)
    assert _check(async_sched, hit=512, raw_b=4096, rid="r-cap") == ((512, True), 3968)

    for excluded_kind in ("dense", "swa", "swa_mamba"):
        assert _check(_make_hybrid_scheduler(monkeypatch, "whole_block", kind=excluded_kind)) == ((0, False), 0)
