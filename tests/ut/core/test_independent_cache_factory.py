# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Factory routing must preserve allocator ownership and prefix-cache policy."""

from types import SimpleNamespace
from unittest.mock import MagicMock, sentinel

import pytest

from vllm_ascend.utils import vllm_version_is

if not vllm_version_is("0.34.0"):
    pytest.skip("Released vLLM 0.34 cache bridge", allow_module_level=True)

from vllm_ascend.patch.platform import patch_kv_cache_coordinator as coordinator_module


@pytest.mark.parametrize("enable_caching", [False, True])
@pytest.mark.parametrize("dcp_world_size", [1, 8])
@pytest.mark.parametrize("pool_ranges", [None, {}, {1: (64, 84)}])
def test_factory_preserves_pool_routing_and_prefix_setting(monkeypatch, enable_caching, dcp_world_size, pool_ranges):
    group = SimpleNamespace(kv_cache_spec=SimpleNamespace(), role=None)
    config = SimpleNamespace(kv_cache_groups=[group, group])
    if pool_ranges is not None:
        config.independent_pool_ranges = pool_ranges
    ascend = MagicMock(return_value=sentinel.ascend_coordinator)
    upstream = MagicMock(return_value=sentinel.upstream_coordinator)
    monkeypatch.setattr(coordinator_module, "AscendHybridKVCacheCoordinator", ascend)
    monkeypatch.setattr(coordinator_module, "_orig_get_kv_cache_coordinator", upstream)

    result = coordinator_module.get_kv_cache_coordinator(
        config,
        max_model_len=2048,
        max_in_flight_tokens=128,
        enable_caching=enable_caching,
        dcp_world_size=dcp_world_size,
        hash_block_size=128,
        scheduler_block_size=128,
    )

    if pool_ranges or enable_caching:
        assert result is sentinel.ascend_coordinator
        selected, unused = ascend, upstream
    else:
        assert result is sentinel.upstream_coordinator
        selected, unused = upstream, ascend
    selected.assert_called_once()
    unused.assert_not_called()
    arguments = selected.call_args.kwargs
    assert arguments["kv_cache_config"] is config
    assert arguments["enable_caching"] is enable_caching
    assert arguments["dcp_world_size"] == dcp_world_size
    assert arguments["max_in_flight_tokens"] == arguments["scheduler_block_size"] == 128


@pytest.mark.parametrize("enable_caching", [False, True])
def test_hisparse_retains_upstream_factory_ownership(monkeypatch, enable_caching):
    config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(role=coordinator_module.KVCacheGroupRole.HISPARSE_SOURCE)],
        independent_pool_ranges={1: (64, 84)},
    )
    ascend = MagicMock(return_value=sentinel.ascend_coordinator)
    upstream = MagicMock(return_value=sentinel.upstream_coordinator)
    monkeypatch.setattr(coordinator_module, "AscendHybridKVCacheCoordinator", ascend)
    monkeypatch.setattr(coordinator_module, "_orig_get_kv_cache_coordinator", upstream)

    result = coordinator_module.get_kv_cache_coordinator(config, max_model_len=2048, enable_caching=enable_caching)

    assert result is sentinel.upstream_coordinator
    ascend.assert_not_called()
    upstream.assert_called_once()
    assert upstream.call_args.kwargs["enable_caching"] is enable_caching
    assert "eagle_attn_layer_names" not in upstream.call_args.kwargs
