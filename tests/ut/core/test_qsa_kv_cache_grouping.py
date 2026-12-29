from types import SimpleNamespace

import torch
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.models.qwen4_exp.cache_config import Qwen4ExpKVCacheConfigBuilder


def test_non_qsa_grouping_delegates_to_upstream_vllm() -> None:
    ordinary = FullAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=64,
        head_size_v=64,
        dtype=torch.bfloat16,
    )
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=SimpleNamespace(supports_kv_cache_grouping=False),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        speculative_config=None,
        kv_transfer_config=None,
    )
    layers = make_layer_cache_configs({"model.layers.0.self_attn": ordinary})
    expected = DefaultKVCacheConfigBuilder().get_kv_cache_groups(config, layers)
    assert Qwen4ExpKVCacheConfigBuilder().get_kv_cache_groups(config, layers) == expected
