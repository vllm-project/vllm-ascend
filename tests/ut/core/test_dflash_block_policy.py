# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

from vllm_ascend.core.kv_cache_config_builder import _compact_dflash_consumer, _prefer_dflash_full_blocks


def test_full_prefix_blocks_require_opt_in(monkeypatch):
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dflash", prefill_context_kv_only=True),
        kv_transfer_config=SimpleNamespace(
            kv_connector="MooncakeConnectorV2", is_kv_producer=True, is_kv_consumer=False
        ),
        cache_config=SimpleNamespace(cache_dtype="mxfp8", prefix_match_unit=None, enable_prefix_caching=True),
        model_config=SimpleNamespace(is_hybrid=True),
    )
    monkeypatch.delenv("VLLM_ASCEND_DFLASH_FULL_BLOCK_HITS", raising=False)
    assert not _prefer_dflash_full_blocks(config)
    monkeypatch.setenv("VLLM_ASCEND_DFLASH_FULL_BLOCK_HITS", "1")
    assert _prefer_dflash_full_blocks(config)
    config.cache_config.prefix_match_unit = 128
    assert not _prefer_dflash_full_blocks(config)


def test_default_consumer_keeps_native_groups(monkeypatch):
    config = SimpleNamespace(kv_transfer_config=None, parallel_config=None)
    groups = [object()]
    monkeypatch.delenv("VLLM_ASCEND_DFLASH_GROUP_WIDTH", raising=False)
    assert _compact_dflash_consumer(config, {}, groups) is groups
