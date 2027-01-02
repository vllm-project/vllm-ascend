# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check admission, save candidates and physical restore using CPU-backed storage."""

from contextlib import contextmanager
from dataclasses import replace
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, MambaSpec

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import lookup_key
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVCacheStoreSendingThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    ReqMeta,
    block_hash_to_str,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import KeyMetadata
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_layout import SharedPoolLayout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.token_database import ChunkedTokenDatabase

from .cache_config_helpers import make_resolved_cache_config
from .test_pool_scheduler import get_backend_class, make_config
from .test_shared_io import MemoryBackend
from .test_shared_layout import copy_modes, get_conv_state_layout, state
from .test_shared_transfer import step, transfer


def _scheduler(monkeypatch, state_layer, *, shared=False, pp_size=1):
    backend = "memcache" if shared else "mooncake"
    extra = {"backend": backend, "store_tp_size": 2} if shared else {"backend": backend}
    config = make_config(extra_config=extra)
    config.parallel_config.pipeline_parallel_size = pp_size
    config.parallel_config.world_size = pp_size
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.speculative_config = None
    config.num_hash_lookahead_tokens = 0
    config.cache_config.prefix_cache_retention_interval = 0
    att = FullAttentionManager.layer_config(
        AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
    )
    groups = [KVCacheGroup.from_layers({"attention": att}), KVCacheGroup.from_layers({"state": state_layer})]
    cache = KVCacheConfig(num_blocks=16, kv_cache_tensors=[], kv_cache_groups=groups)
    monkeypatch.setattr(get_backend_class(backend), "create_scheduler_client", MagicMock())
    if shared:
        monkeypatch.setattr(
            lookup_key,
            "get_shared_groups",
            lambda *_: {
                "prefix_groups": [0, 1],
                "target_groups": [0, 1],
                "stateful": True,
            },
        )
    return KVPoolScheduler(config, False, make_resolved_cache_config(config, cache))


@contextmanager
def _serve_lookup(monkeypatch, scheduler, worker):
    # Keep the Unix socket path short even if pytest's tmp_path is deeply nested.
    with TemporaryDirectory() as rpc_dir:
        monkeypatch.setattr(lookup_key.envs, "VLLM_RPC_BASE_PATH", rpc_dir)
        server = lookup_key.LookupKeyServer(worker, scheduler.vllm_config)
        try:
            yield
        finally:
            if scheduler.client is not None:
                scheduler.client.close()
            server.close()


def _request(hashes):
    tokens = list(range(len(hashes) * 16))
    return SimpleNamespace(
        request_id="consumer",
        num_tokens=len(tokens),
        num_prompt_tokens=len(tokens),
        prompt_token_ids=tokens,
        all_token_ids=tokens,
        block_hashes=hashes,
    )


def _first_prefill(scheduler, request, hit, chunk, ids):
    blocks = MagicMock()
    blocks.get_block_ids.return_value = ids
    scheduler.update_state_after_alloc(request, blocks, hit)
    new = SimpleNamespace(
        req_id=request.request_id,
        num_computed_tokens=hit,
        block_ids=ids,
        prefill_token_ids=request.prompt_token_ids,
        prompt_token_ids=request.prompt_token_ids,
    )
    return scheduler._process_new_request(new, SimpleNamespace(num_scheduled_tokens={new.req_id: chunk}), False)


@pytest.mark.parametrize("pp_size", [1, 2], ids=["local", "rpc-missing-pp-owners"])
def test_recomputed_swa_tail_is_published_without_rewriting_attention(monkeypatch, pp_size):
    swa = SlidingWindowManager.layer_config(
        AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32),
        sliding_window=16,
    )
    scheduler = _scheduler(monkeypatch, swa, pp_size=pp_size)
    db = ChunkedTokenDatabase([KeyMetadata(scheduler.model_name, 0, 0, 0, g) for g in range(2)], [16, 16], None, 16)
    buffers = torch.zeros((2, 128), dtype=torch.uint8)
    db.set_group_buffers({i: [row.data_ptr()] for i, row in enumerate(buffers)}, {0: [16], 1: [16]})
    db.cache_coordinator = scheduler.cache_coordinator
    stored = set()
    store = MagicMock(requires_exists_before_put=True)
    store.exists.side_effect = lambda keys: [int(k in stored) for k in keys]

    def put(keys, *_):
        stored.update(keys)
        return [True] * len(keys)

    store.put.side_effect = put
    sender = KVCacheStoreSendingThread(store, db, [16, 16], 0)
    hashes = [bytes([i]) * 32 for i in range(5)]
    ids = [list(range(1, 6)), list(range(1, 6))]
    producer = ReqMeta("producer", 80, ids, hashes, True, None, True, num_prompt_tokens=80, kv_cache_group_ids=[0, 1])
    assert sender._handle_stored_request(producer)
    tail_key = next(
        key for _, end, key, _ in db.process_token_key_strings(80, hashes, kv_cache_group_id=1) if end == 48
    )
    assert tail_key not in stored

    scheduler.store_scheduler = store
    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.cache_coordinator = scheduler.cache_coordinator
    worker.num_kv_cache_groups, worker.max_model_len, worker.hash_block_size = 2, 128, 16
    worker.kv_send_thread, worker.m_store, worker.token_database = None, store, db
    monkeypatch.setattr(worker, "_expand_lookup_key_variants", lambda key, *_: [key])
    with _serve_lookup(monkeypatch, scheduler, worker):
        request = _request(hashes[:4])
        assert worker.lookup_scheduler(64, request.block_hashes, [0, 1]).hit_length == 64
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        assert (scheduler.client is not None) == (pp_size > 1)
        meta = _first_prefill(scheduler, request, 0, 48, [group[:3] for group in ids])
        assert meta is not None and meta.can_save
        store.put.reset_mock()
        assert sender._handle_stored_request(meta)
        assert [key for call in store.put.call_args_list for key in call.args[0]] == [tail_key]
        assert scheduler.get_num_new_matched_tokens(request, 0) == (48, False)


def test_shared_stateful_restore_uses_the_scheduled_checkpoint(monkeypatch):
    original, buffers, _ = state(1, 0, False, get_conv_state_layout(), store_tp=2)
    name, spec = next(iter(original.specs.items()))
    spec = replace(spec, block_size=16)
    scheduler_layer = MambaManager.layer_config(
        MambaSpec(block_size=16, shapes=spec.shapes, dtypes=spec.dtypes, mamba_type=spec.mamba_type),
        enable_prefix_caching=True,
    )
    scheduler = _scheduler(monkeypatch, scheduler_layer, shared=True)
    backend = MemoryBackend()
    pool, _ = transfer(backend, 1, 0, False, False, kv_role="kv_consumer")
    try:
        pool.worker.cache_transfer_granularity = pool.worker.hash_block_size = 16
        layout = SharedPoolLayout(
            KeyMetadata("model", 0, 0, 0),
            {name: spec},
            local_tp=1,
            store_tp=2,
            rank=0,
            chunk_size=16,
            hash_block_size=16,
            cache_prefix="checkpoints",
        )
        layout.register({name: buffers}, 3)
        # Dense attention is readable at all four boundaries. Store distinct
        # checkpoint bytes at 32 and 64 so loading the wrong one is observable.
        att_name = "model.layers.0.attn"
        att_spec = AttentionSpec(block_size=16, num_kv_heads=8, head_size=3, head_size_v=5, dtype=torch.float32)
        attention = SharedPoolLayout(
            KeyMetadata("model", 0, 0, 0),
            {att_name: att_spec},
            local_tp=1,
            store_tp=2,
            rank=0,
            chunk_size=16,
            hash_block_size=16,
            cache_prefix="attention",
        )
        kv = (torch.zeros((5, 8, 16, 3)), torch.zeros((5, 8, 16, 5)))
        attention.register({att_name: kv}, 5)
        pool.layouts = {0: attention, 1: layout}
        request = _request([bytes([i]) * 32 for i in range(4)])
        for page, h in enumerate(request.block_hashes, 1):
            digest = block_hash_to_str(h)
            copy_modes(pool.io, attention.objects((page - 1) * 16, page, digest), True, False)
            if page in (2, 4):
                for buf in buffers:
                    buf[1].fill_(page * 16)
                copy_modes(pool.io, layout.objects((page - 1) * 16, 1, digest), True, False)
        worker = KVPoolWorker.__new__(KVPoolWorker)
        worker.shared_pool = pool
        with _serve_lookup(monkeypatch, scheduler, worker):
            hit, _ = scheduler.get_num_new_matched_tokens(request, 0)
            meta = _first_prefill(scheduler, request, hit, 64 - hit, [[1, 2, 3, 4], [0, 2, 0, 2]])
            assert meta is not None and meta.load_spec is not None
            worker.start_load_kv(step(meta))
            pool.finish_step()
            restored = [torch.unique(buf[2]).tolist() for buf in buffers]
            assert (hit, meta.load_spec.kvpool_cached_tokens, restored) == (32, 32, [[32.0], [32.0]])
            backend.readable.remove(layout.key(1, block_hash_to_str(request.block_hashes[1])))
            assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    finally:
        pool.close()
