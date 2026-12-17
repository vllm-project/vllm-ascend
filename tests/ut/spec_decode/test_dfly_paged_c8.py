# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check HY4 DFly mirror allocation, eligibility and physical block costs."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.models.hy_v4_flash import config as hy4_config
from vllm_ascend.models.hy_v4_flash import dfly_cache


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setattr(dfly_cache, "is_950", lambda: True)
    monkeypatch.setattr(dfly_cache, "HAS_TRITON", True)
    layout = SimpleNamespace(is_layer_compact=True, is_block_compact=True)
    return SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="dfly",
            num_speculative_tokens=5,
            draft_model_config=SimpleNamespace(hf_text_config=SimpleNamespace(target_kv_layers=[3, 3])),
        ),
        cache_config=SimpleNamespace(cache_dtype="fp8", block_size=64, get_resolved_kv_cache_layout=lambda: layout),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=None,
        additional_config={},
    )


def test_mirror_budget_and_rebinding(runtime, monkeypatch):
    spec = SimpleNamespace(block_size=64, page_size_bytes=64 * 688, cache_dtype_str="hy4_packed")
    layouts = {f"model.layers.{i}.self_attn.attn": spec for i in (3, 13)}
    group = SimpleNamespace(block_size=64)
    monkeypatch.setattr(hy4_config, "get_group_layer_layouts", lambda _: layouts)
    monkeypatch.setattr(hy4_config, "is_hy4_packed_cache", lambda _: True)
    base = 2 * spec.page_size_bytes
    # Repeated draft references to one target layer share a single physical mirror.
    assert hy4_config.get_hy4_kv_cache_bytes_per_block(runtime, [group]) == base + 64 * C8_ROW_BYTES
    mirror = dfly_cache.DFlyC8Mirror(128, torch.device("cpu"))
    scratch = dfly_cache.ATTENTION_BATCH_CHUNK * 64 * C8_ROW_BYTES
    assert mirror.cache.numel() == 2 * scratch
    for pages in (5, 2):
        mirror.bind(torch.empty(pages, 1, 64, 688, dtype=torch.uint8))
        assert mirror.block_size == 64
        assert mirror.first_page == pages
        assert mirror.cache.numel() == pages * 64 * C8_ROW_BYTES + scratch
    runtime.kv_transfer_config = object()
    assert hy4_config.get_hy4_kv_cache_bytes_per_block(runtime, [group]) == base


def test_mirror_fallback(runtime):
    assert dfly_cache.mirror_layer_suffixes(runtime) == (".layers.3.self_attn.attn",)
    runtime.attention_config.hisparse_config = object()
    assert not dfly_cache.mirror_layer_suffixes(runtime)
    runtime.attention_config.hisparse_config = None
    runtime.cache_config.get_resolved_kv_cache_layout().is_block_compact = False
    assert not dfly_cache.supports_mirror_layout(runtime.cache_config)
    runtime.cache_config.get_resolved_kv_cache_layout().is_block_compact = True
    runtime.cache_config.cache_dtype = "bfloat16"
    assert not dfly_cache.mirror_layer_suffixes(runtime)
