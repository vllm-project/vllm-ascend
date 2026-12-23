# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.request import Request

from tests.ut.distributed.ascend_store.test_pool_worker import make_worker
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import ReqMeta, RequestTracker, StoreLookupResult


@pytest.fixture
def producer_pool(monkeypatch):
    plan = NS(
        num_blocks=64,
        hash_block_size=128,
        cache_hit_alignment_tokens=128,
        prefix_cache_retention_interval=0,
        kv_cache_groups=[
            KVCacheGroup.from_layers(
                {
                    "model.layers.0.attn": FullAttentionManager.layer_config(
                        AscendMLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=2, dtype=torch.bfloat16)
                    )
                }
            ),
            KVCacheGroup.from_layers(
                {
                    "model.layers.1.window": SlidingWindowManager.layer_config(
                        AscendMLAAttentionSpec(
                            kv_lora_rank=1,
                            qk_rope_head_dim=1,
                            block_size=128,
                            num_kv_heads=1,
                            head_size=2,
                            dtype=torch.bfloat16,
                            dcp_sharded=False,
                        ),
                        sliding_window=128,
                    )
                }
            ),
        ],
    )
    owner = TestCase()
    try:
        worker = make_worker(
            owner,
            use_layerwise=True,
            use_mla=True,
            cache_block_size=128,
            kv_cache_config=plan,
            extra_config={"backend": "memcache"},
        )
        monkeypatch.setattr(MemcacheBackend, "create_scheduler_client", Mock())
        yield worker, LayerwiseKVPoolScheduler(worker.vllm_config, True, plan)
    finally:
        owner.doCleanups()


def test_push_checkpoint_reaches_pool_worker_metadata(producer_pool, monkeypatch):
    _, scheduler = producer_pool
    init_none_hash(sha256)
    request = Request(
        request_id="p",
        prompt_token_ids=list(range(2817)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(128, sha256),
    )
    request.kv_transfer_params = {
        "do_remote_decode": True,
        "retained_window_start": 1280,
        "prefix_cache_checkpoint_tokens": 1536,
    }
    # The lookup stops at the retained window, but the worker must save the later checkpoint.
    lookup = Mock(return_value=StoreLookupResult(1280))
    monkeypatch.setattr(scheduler, "_lookup_layerwise", lookup)
    assert scheduler._lookup_external_hit_tokens(request, 0).hit_length == 1280
    assert scheduler._lookup_external_hit_tokens(request, 1280) is None
    lookup.assert_called_once_with(request, 1280, 0)

    scheduler._unfinished_requests[request.request_id] = (request, None)
    tracker = RequestTracker(
        req_id="p",
        token_len=2817,
        num_prompt_tokens=2817,
        allocated_block_ids_by_group=[list(range(1, 24)), list(range(24, 47))],
    )
    metadata = scheduler._build_req_meta(tracker, request, None, request.prompt_token_ids, False)
    assert metadata is not None
    assert metadata.prefix_cache_checkpoint_tokens == 1536


@pytest.mark.parametrize(
    "checkpoint,missing,block_key",
    [(0, False, False), (1536, False, False), (1536, True, False), (1536, False, True)],
)
def test_pool_save_keeps_both_push_checkpoint_and_current_window(producer_pool, checkpoint, missing, block_key):
    worker, _ = producer_pool
    worker.layerwise_offload = True
    worker.can_put = True
    worker.block_key_hybrid = block_key
    worker._reused_layers_by_group = {1: (1,)}
    # The existing sparse-retention policy selects the ordinary prompt tail.
    # Exercise the real continuation-window range and mask merge on that input.
    worker.token_database = NS(store_mask=lambda end, prompt: (None, [False] * 21 + [True]))
    ids = [0] * 11 + [0 if missing else 12] + [0] * 9 + [22, 23]
    metadata = ReqMeta(
        req_id="p",
        save_end_token=2816,
        target_token_len=2817,
        block_ids_by_group=[list(range(1, 24)), ids],
        block_hashes=[b"h"] * 22,
        can_save=True,
        num_prompt_tokens=2817,
        prefix_cache_checkpoint_tokens=checkpoint,
    )
    mask = worker._compute_reachable_store_masks(metadata)[1]
    selected = {i for i, value in enumerate(mask) if value}
    # Block-key handles its private continuation separately from the public mask.
    expected = {21} if block_key else {21, 22}
    if checkpoint and not missing:
        expected.add(11)
    assert selected == expected
