# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.request import Request

from tests.ut.distributed.ascend_store.test_pool_worker import make_worker
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler


@pytest.mark.parametrize(
    "window_start,checkpoint,expected_limit",
    [(None, 0, None), (None, 130816, None), (129024, 130816, 129024), (0, 130816, 0), (130944, 130816, 130944)],
)
@pytest.mark.parametrize("computed", [0, 130816])
def test_pool_lookup_bounds_hit_by_retained_window_start(
    monkeypatch, window_start, checkpoint, expected_limit, computed
):
    plan = NS(
        num_blocks=32,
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
        scheduler = LayerwiseKVPoolScheduler(worker.vllm_config, True, plan)
        # Model an external store containing every whole page up to the probe.
        lookup = Mock(side_effect=lambda request, end, start: end // 128 * 128)
        monkeypatch.setattr(scheduler, "_get_layerwise_hit_tokens", lookup)
        request = Request(
            request_id="p",
            prompt_token_ids=list(range(131074)),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
        )
        request.kv_transfer_params = {"do_remote_decode": True, "prefix_cache_checkpoint_tokens": checkpoint}
        if window_start is not None:
            request.kv_transfer_params["retained_window_start"] = window_start
        result = scheduler._lookup_external_hit_tokens(request, computed)
        if expected_limit is not None and computed >= expected_limit:
            assert result is None
            lookup.assert_not_called()
        elif expected_limit is not None:
            assert result.hit_length == expected_limit
            lookup.assert_called_once_with(request, expected_limit, computed)
        else:
            assert result.hit_length > 130816
    finally:
        owner.doCleanups()
