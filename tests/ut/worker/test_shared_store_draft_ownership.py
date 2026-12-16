# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec

from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolTailSpec
from vllm_ascend.core.single_type_kv_cache_manager import AscendCircularBufferManager
from vllm_ascend.worker.v2 import attn_utils


@pytest.mark.parametrize("kind", ["attention", "state", "ring"])
@pytest.mark.parametrize("draft", [False, True])
def test_actual_ascend_spec_builder_preserves_module_ownership(monkeypatch, kind, draft):
    if kind == "state":
        source = MambaSpec(block_size=640, shapes=((4, 8), (2, 4, 4)), dtypes=(torch.bfloat16, torch.float32))
        layer_config = MambaManager.layer_config(source)
    elif kind == "ring":
        source = AscendIndexerKPoolTailSpec(
            block_size=4,
            num_kv_heads=1,
            head_size=256,
            dtype=torch.float32,
            compress_ratio=4,
            ring_capacity=5,
        )
        layer_config = AscendCircularBufferManager.layer_config(source)
    else:
        source = AttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
        layer_config = FullAttentionManager.layer_config(source)
    layer = SimpleNamespace(
        is_draft_layer=draft,
        get_kv_cache_config=lambda _: layer_config,
        get_attn_backend=lambda: SimpleNamespace(
            customize_spec=lambda spec: spec,
            get_supported_kernel_block_sizes=lambda spec: [],
            get_supported_kernel_block_sizes_for_layers=lambda spec, names: [],
        ),
        align_kv_cache_with_mamba=True,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(use_mla=False, dtype=torch.bfloat16, get_total_num_kv_heads=lambda: 1),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
        attention_config=SimpleNamespace(indexer_kv_dtype="auto", hisparse_config=None),
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=128),
    )
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_args, **_kwargs: {"owner": layer})
    actual_config = attn_utils.get_kv_cache_layer_configs(config)["owner"]
    assert actual_config.is_draft is draft
    actual = actual_config.spec
    assert not getattr(source, "is_draft", False)  # Do not mutate the model's reusable source spec.
    assert actual.page_size_bytes == source.page_size_bytes
