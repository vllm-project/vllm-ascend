from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.kv_cache_interface import KVCacheSpec

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.core import kv_cache_config_builder
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.utils import vllm_version_is


def _ordinary_specs() -> dict[str, KVCacheSpec]:
    ordinary = FullAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=64,
        head_size_v=64,
        dtype=torch.bfloat16,
    )
    return {"model.layers.0.self_attn": ordinary}


def _ordinary_config() -> SimpleNamespace:
    return SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3")),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        speculative_config=None,
        kv_transfer_config=None,
    )


def test_non_qsa_grouping_delegates_to_upstream_vllm(monkeypatch) -> None:
    specs = _ordinary_specs()
    if not vllm_version_is("0.34.0"):
        specs = make_layer_cache_configs(specs)
    vllm_config = _ordinary_config()
    expected = [Mock(spec=KVCacheGroupSpec)]
    upstream_grouping = Mock(return_value=expected)
    monkeypatch.setattr(
        DefaultKVCacheConfigBuilder,
        "get_kv_cache_groups",
        upstream_grouping,
    )

    actual = kv_cache_config_builder.AscendKVCacheConfigBuilder().get_kv_cache_groups(
        vllm_config,
        specs,
    )

    assert actual is expected
    upstream_grouping.assert_called_once_with(vllm_config, specs)


@pytest.mark.skipif(vllm_version_is("0.34.0"), reason="requires the native HiSparse cache planner")
def test_qsa_hisparse_pd_preserves_original_indexer_pages(monkeypatch) -> None:
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheGroupRole, MLAAttentionSpec

    name = "indexer"
    original = MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, tokens_per_state=4)
    configs = make_layer_cache_configs({name: original})
    group = KVCacheGroup.from_layers(configs, role=KVCacheGroupRole.HISPARSE_INDEXER)
    packed = replace(group, block_size=1152, kv_cache_specs={name: replace(original, block_size=1152)})
    monkeypatch.setattr(DefaultKVCacheConfigBuilder, "get_kv_cache_groups", Mock(return_value=[packed]))
    config = _ordinary_config()
    config.model_config.hf_config.model_type = "qwen4_exp"
    config.attention_config.hisparse_config = object()
    builder = kv_cache_config_builder.AscendKVCacheConfigBuilder()
    assert builder.get_kv_cache_groups(config, configs, resolve_dcp_interleave=False) == [packed]

    consumer = {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {"transfer_backend": "memfabric"},
    }
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector", kv_role="kv_consumer", kv_connector_extra_config={"connectors": [consumer]}
    )
    assert builder.get_kv_cache_groups(config, configs, resolve_dcp_interleave=False) == [group]

    configs["other"] = replace(configs[name], spec=replace(original, block_size=256))
    mixed = replace(packed, kv_cache_specs={**packed.kv_cache_specs, "other": packed.kv_cache_specs[name]})
    with pytest.raises(ValueError, match="Indexer.*128.*256"):
        kv_cache_config_builder.preserve_qsa_pd_indexer_pages(config, [mixed], configs)


def test_non_qsa_config_uses_upstream_vllm_planner(monkeypatch) -> None:
    ordinary = next(iter(_ordinary_specs().values()))
    groups = [
        KVCacheGroupSpec(
            layer_names=["model.layers.0.self_attn"],
            kv_cache_spec=ordinary,
        )
    ]
    expected = SimpleNamespace()
    upstream_planner = Mock(return_value=expected)
    monkeypatch.setattr(
        kv_cache_config_builder.DefaultKVCacheConfigBuilder,
        "get_kv_cache_config_from_groups",
        upstream_planner,
    )
    monkeypatch.setattr(
        kv_cache_config_builder,
        "_is_deepseek_v4_groups",
        lambda _: False,
    )
    monkeypatch.setattr(
        kv_cache_config_builder,
        "_get_glm5_next_cache_layout",
        lambda _: None,
    )

    vllm_config = _ordinary_config()
    if not vllm_version_is("0.34.0"):
        from vllm.v1.kv_cache_interface import KVCacheGroup

        native = KVCacheGroup.from_layers(make_layer_cache_configs({"model.layers.0.self_attn": ordinary}))
        fallback = Mock(return_value=expected)
        monkeypatch.setattr(DefaultKVCacheConfigBuilder, "get_kv_cache_config_from_groups", fallback)
        actual = kv_cache_config_builder.AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(
            vllm_config, [native], 7
        )
        assert actual is expected
        fallback.assert_called_once_with(vllm_config, [native], 7)
        assert actual.kv_transfer_config is None
        return
    actual = kv_cache_config_builder.get_ascend_kv_cache_config_from_groups(vllm_config, groups, num_blocks=123456)

    assert actual is expected
    upstream_planner.assert_called_once_with(vllm_config, groups, 123456)
    assert actual.kv_transfer_config is None
