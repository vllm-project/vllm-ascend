# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig

from tests import kv_cache_utils as cache_storage
from tests.kv_cache_utils import get_kv_cache_layer_configs
from tests.ut.cache_fixtures import MambaLayout as MambaSpec
from tests.ut.cache_fixtures import fixture_policy
from vllm_ascend.attention.kv_cache_interface import AscendIndexerKPoolTailSpec


@pytest.mark.parametrize("kind", ["attention", "state", "ring"])
@pytest.mark.parametrize("draft", [False, True])
def test_actual_ascend_spec_builder_preserves_module_ownership(monkeypatch, kind, draft):
    if kind == "state":
        source = MambaSpec(
            block_size=640,
            shapes=((4, 8), (2, 4, 4)),
            dtypes=(torch.bfloat16, torch.float32),
            params=MambaManager.Params(enable_prefix_caching=True),
        )
    elif kind == "ring":
        source = AscendIndexerKPoolTailSpec(
            block_size=4,
            num_kv_heads=1,
            head_size=256,
            dtype=torch.float32,
            sliding_window=4,
            compress_ratio=4,
            ring_capacity=5,
        )
    else:
        source = AttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        is_draft_layer=draft,
        get_kv_cache_config=lambda _: KVCacheLayerConfig(fixture_policy(source), source),
        get_attn_backend=lambda: SimpleNamespace(
            customize_spec=lambda spec: spec,
            get_supported_kernel_block_sizes=lambda spec: [],
            get_supported_kernel_block_sizes_for_layers=lambda spec, names: [],
        ),
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(use_mla=False, dtype=torch.bfloat16, get_total_num_kv_heads=lambda: 1),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
        attention_config=SimpleNamespace(indexer_kv_dtype="auto", hisparse_config=None),
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=128),
    )
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_args, **_kwargs: {"owner": layer})
    actual_config = get_kv_cache_layer_configs(config)["owner"]
    assert actual_config.is_draft is draft
    actual = actual_config.spec
    assert not getattr(source, "is_draft", False)  # Do not mutate the model's reusable source spec.
    assert actual.page_size_bytes == source.page_size_bytes
