# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401

# isort: split
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager

from tests.ut.distributed.ascend_store.test_pool_worker import make_worker
from tests.ut.models.test_glm54_cache_config import make_builder, make_config, make_layer_configs, make_specs
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import get_dcp_sharded_group_ids
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_layerwise import (
    validate_dcp_groups,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import supports_resident_window_prefix
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler


def _glm54_indexer_plan(dcp_size):
    config = make_config()
    config.parallel_config.decode_context_parallel_size = dcp_size
    config.kv_transfer_config = None
    builder = make_builder(config)
    layers = make_layer_configs(make_specs(layers=2, loop_layers=(1,)))
    groups = builder.get_kv_cache_groups(config, layers)
    return builder.get_kv_cache_config_from_groups(config, groups, num_blocks=8)


def test_dcp_sharded_groups_exclude_replicas_and_pcp_shards():
    groups = [NS(dcp_sharded=flag) for flag in (True, False, True)]
    assert get_dcp_sharded_group_ids(groups, set()) == {0, 2}
    assert get_dcp_sharded_group_ids(groups, {0}) == {2}
    assert get_dcp_sharded_group_ids(groups, {0, 2}) == set()


@pytest.mark.parametrize(
    "managers",
    [
        (FullAttentionManager,),
        (SlidingWindowManager,),
        (FullAttentionManager, SlidingWindowManager, object),
    ],
)
def test_resident_prefix_requires_both_attention_types_and_no_other_public_groups(managers):
    groups = [NS(manager_cls=manager, prefix_cacheable=True) for manager in managers]
    assert not supports_resident_window_prefix(NS(kv_cache_groups=groups), NS(kv_role="kv_producer"))


def test_mixed_dcp_uses_group_properties_without_layer_bindings():
    def public_group(manager, size, sharded):
        return NS(
            manager_cls=manager,
            manager_config=NS(params=None),
            block_size=size,
            dcp_sharded=sharded,
            prefix_cacheable=True,
        )

    main = public_group(FullAttentionManager, 64, True)
    window = public_group(SlidingWindowManager, 128, False)
    private = NS(manager_cls=object, block_size=72, dcp_sharded=False, prefix_cacheable=False)
    plan = NS(kv_cache_groups=[main, private, window])
    validate_dcp_groups(plan, [512, 72, 128])
    window.dcp_sharded = True
    with pytest.raises(ValueError, match="replicated windows"):
        validate_dcp_groups(plan, [512, 72, 1024])
    window.dcp_sharded = False
    main.dcp_sharded = False
    with pytest.raises(ValueError, match="DCP-sharded"):
        validate_dcp_groups(plan, [64, 72, 128])
    main.dcp_sharded = True
    main.block_size = 72
    with pytest.raises(ValueError, match="multiple"):
        validate_dcp_groups(plan, [576, 72, 128])


def test_resident_lookup_skips_local_blocks_per_public_group():
    def lookup(hashes, token_len, query_group_hits, *, log_context, hbm_hit_tokens):
        assert hbm_hit_tokens == 512
        assert query_group_hits(0, hashes[3::4], None) == [hashes[7]]
        assert query_group_hits(2, hashes, [True] * 6 + [False, True]) == [hashes[4], hashes[5], hashes[7]]
        return token_len

    scheduler = NS(
        grouped_block_size=[512, 72, 128],
        cache_coordinator=NS(find_reachable_hit_tokens=lookup),
        _make_layerwise_hit_check_keys=Mock(return_value=["key"]),
        _query_layerwise_block_hits=lambda keys: [True] * len(keys),
    )
    request = NS(request_id="mixed", block_hashes=[bytes([i]) for i in range(8)])
    assert LayerwiseKVPoolScheduler._lookup_layerwise_with_coordinator(scheduler, request, 1024, 512) == 1024
    assert scheduler._make_layerwise_hit_check_keys.call_count == 4


@pytest.mark.parametrize("extra", [{}, {"layerwise_num_shared_buffers": 2}])
def test_resident_window_layout_ignores_shared_buffer_config(extra):
    groups = [
        NS(manager_cls=manager, prefix_cacheable=True) for manager in (FullAttentionManager, SlidingWindowManager)
    ]
    transfer = NS(kv_role="kv_producer", kv_connector_extra_config=extra)
    assert supports_resident_window_prefix(NS(kv_cache_groups=groups), transfer)


def test_glm54_decode_accepts_replicated_windows_without_resident_prefix_reuse():
    plan = _glm54_indexer_plan(8)
    assert not supports_resident_window_prefix(plan, NS(kv_role="kv_consumer"))
    validate_dcp_groups(plan, [1024, 128])


def test_dcp_only_window_uses_a_shared_key():
    config = NS(
        parallel_config=NS(tensor_parallel_size=8, pipeline_parallel_size=1, decode_context_parallel_size=8),
        model_config=NS(use_mla=True),
        kv_transfer_config=NS(kv_role="kv_consumer"),
    )
    window = NS(
        manager_cls=SlidingWindowManager,
        manager_config=NS(params=None),
        prefix_cacheable=True,
        dcp_sharded=False,
        kv_cache_specs={},
    )
    keys = MooncakeBackend.bind_layerwise_keys(
        vllm_config=config,
        kv_cache_config=NS(kv_cache_groups=[window]),
        model_name="window",
        use_hybrid=False,
        grouped_block_size=[128],
    )
    assert not keys.uses_dcp_keys(0)


@pytest.mark.parametrize("pcp_size,dcp_size", [(1, 1), (8, 1), (8, 8)])
def test_mooncake_glm54_prefix_requires_only_remote_main_shards_and_live_window(monkeypatch, pcp_size, dcp_size):
    plan = _glm54_indexer_plan(dcp_size)
    owner = TestCase()
    try:
        worker = make_worker(
            owner,
            use_layerwise=True,
            use_mla=True,
            pcp_size=pcp_size,
            dcp_size=dcp_size,
            cache_block_size=128,
            kv_cache_config=plan,
            extra_config={"backend": "mooncake", "use_layerwise": True, "load_async": False},
        )
        monkeypatch.setattr(MooncakeBackend, "create_scheduler_client", Mock())
        scheduler = LayerwiseKVPoolScheduler(worker.vllm_config, True, plan)
        assert worker.group_tp_replication_factors == (pcp_size // dcp_size, pcp_size)
        assert scheduler.grouped_block_size == worker.grouped_block_size == [128 * dcp_size, 128]
        span = 128 * dcp_size
        hashes = [f"h{i}".encode() for i in range(2 * dcp_size)]
        request = NS(request_id="prefix", block_hashes=hashes)
        main, window = [scheduler._make_layerwise_hit_check_keys(group, hashes[-1].hex()) for group in range(2)]
        assert len(set(main)) == dcp_size
        assert window == [worker._make_layerwise_full_key(1, hashes[-1].hex())]
        assert main[0] == worker._make_layerwise_full_key(0, hashes[-1].hex())
        readable = set(main + window)
        scheduler.store_scheduler.exists.side_effect = lambda keys: [key in readable for key in keys]

        # The first main block is resident in HBM only. The pool holds the
        # second block and the last window page, with no historical SWA pages.
        lookup = scheduler._get_block_key_layerwise_hit_tokens
        assert lookup(request, 2 * span, 0) == 0
        assert lookup(request, 2 * span, span) == 2 * span
        for missing in (main[-1], window[0]):
            readable.remove(missing)
            assert lookup(request, 2 * span, span) <= span
            readable.add(missing)
    finally:
        owner.doCleanups()
