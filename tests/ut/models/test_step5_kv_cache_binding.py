# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""End-to-end CPU tests for the Step5 KV cache materialization path:

plan (step5 cache_config) -> allocate_kv_cache_main -> unified_allocate_kv_cache -> bind_kv_cache.
"""

import sys
from types import SimpleNamespace

import pytest
import torch

import vllm_ascend.worker.v2.attn_utils as attn_utils_v2
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.models.step5.cache_config import (
    get_step5_kv_cache_config_from_groups,
    get_step5_kv_cache_groups,
    get_step5_pool_bytes_per_block,
)
from vllm.models.step5.common.csa_tail_ring import Step5CSATailRingBackend  # type: ignore[import-not-found]
from vllm_ascend.models.step5.sparse_attention import (
    AscendStep5CSATailRing,
    AscendStep5DSABackend,
    AscendStep5SparseSummaryBackend,
    AscendStep5SparseSummaryCacheLayer,
)

BLOCK = 128
MAIN_PAGE = 98304
SUMMARY_PAGE = 4096
# The CSA tail ring mirrors the main page class (96 KiB, capacity 96 rows).
RING_PAGE = MAIN_PAGE

L0 = "model.layers.0.self_attn"
L1 = "model.layers.1.self_attn"
L2 = "model.layers.2.self_attn"
RING = f"{L0}.csa_tail_ring"
SUMMARY0 = f"{L0}.sparse_summary_cache"
SUMMARY2 = f"{L2}.sparse_summary_cache"


def _specs():
    main = FullAttentionSpec(block_size=BLOCK, num_kv_heads=4, head_size=48, head_size_v=48, dtype=torch.bfloat16)
    sliding = SlidingWindowSpec(
        block_size=BLOCK,
        num_kv_heads=4,
        head_size=48,
        head_size_v=48,
        dtype=torch.bfloat16,
        sliding_window=4096,
    )
    summary = FullAttentionSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=256,
        head_size_v=0,
        dtype=torch.uint8,
        tokens_per_state=8,
    )
    ring = CircularBufferSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=384,
        head_size_v=0,
        dtype=torch.bfloat16,
        block_stride_alignment=1024,
    )
    return {
        L0: main,
        L2: main,
        L1: sliding,
        SUMMARY0: summary,
        SUMMARY2: summary,
        RING: ring,
    }


def _orig_groups(vllm_config, kv_cache_spec):
    full = [name for name, spec in kv_cache_spec.items() if type(spec) is FullAttentionSpec]
    sliding = [name for name, spec in kv_cache_spec.items() if isinstance(spec, SlidingWindowSpec)]
    groups = [KVCacheGroupSpec(full, UniformTypeKVCacheSpecs.from_specs({n: kv_cache_spec[n] for n in full}))]
    groups.append(KVCacheGroupSpec(sliding, UniformTypeKVCacheSpecs.from_specs({n: kv_cache_spec[n] for n in sliding})))
    return groups


def _plan(num_blocks: int = 3):
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=8192,
            hf_config=SimpleNamespace(model_type="step5"),
            hf_text_config=SimpleNamespace(model_type="step5"),
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        max_in_flight_tokens=8192,
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=num_blocks,
            prefix_cache_retention_interval=None,
            cache_dtype="auto",
        ),
        additional_config={},
        kv_transfer_config=None,
    )
    groups = get_step5_kv_cache_groups(vllm_config, _specs(), _orig_groups)
    config = get_step5_kv_cache_config_from_groups(
        SimpleNamespace(
            cache_config=SimpleNamespace(
                num_gpu_blocks_override=num_blocks,
                prefix_cache_retention_interval=None,
            )
        ),
        groups,
        num_blocks=num_blocks,
    )
    return vllm_config, groups, config


@pytest.mark.parametrize("sliding_backend_kind", ["attention_v1", "fa3"])
def test_step5_unified_allocation_and_binding(monkeypatch, sliding_backend_kind) -> None:
    if sliding_backend_kind == "attention_v1":
        sliding_backend = AscendAttentionBackend
    else:
        monkeypatch.setitem(
            sys.modules,
            "flash_attn_npu_3",
            SimpleNamespace(flash_attn_with_kvcache=None, get_scheduler_metadata=None),
        )
        from vllm_ascend.attention.flash_attention_v3 import AscendFlashAttentionBackend

        sliding_backend = AscendFlashAttentionBackend

    vllm_config, groups, config = _plan(num_blocks=3)
    backend_by_layer = {
        L0: AscendStep5DSABackend,
        L2: AscendStep5DSABackend,
        L1: sliding_backend,
        SUMMARY0: AscendStep5SparseSummaryBackend,
        SUMMARY2: AscendStep5SparseSummaryBackend,
        RING: Step5CSATailRingBackend,
    }
    layers = {
        name: SimpleNamespace(get_attn_backend=lambda b=b: b, num_heads=1)
        for name, b in backend_by_layer.items()
    }
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils_v2, "get_shared_kv_cache_layers", lambda *_: {})

    caches = attn_utils_v2.allocate_kv_cache_main(
        config,
        torch.device("cpu"),
        None,
        [BLOCK] * len(config.kv_cache_groups),
    )

    expected_backing_bytes = config.num_blocks * get_step5_pool_bytes_per_block(groups)
    storages = {
        tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes()
        for entry in caches.values()
        for tensor in (entry if isinstance(entry, tuple) else (entry,))
    }
    assert set(storages.values()) == {expected_backing_bytes}

    ring_view = caches[RING]
    assert isinstance(ring_view, torch.Tensor)
    assert tuple(ring_view.shape) == (config.num_blocks, 1, 128, 384)
    assert ring_view.dtype is torch.bfloat16
    assert ring_view.stride(0) * ring_view.element_size() == RING_PAGE

    ring_layer = AscendStep5CSATailRing(
        prefix=RING,
        main_layer_name=L0,
        num_speculative_tokens=0,
        static_forward_context={L0: SimpleNamespace()},
    )
    ring_layer.bind_kv_cache(ring_view)
    assert ring_layer.rows_per_block == 96
    assert ring_layer.capacity == 96

    for summary in (SUMMARY0, SUMMARY2):
        view = caches[summary]
        assert isinstance(view, torch.Tensor)
        assert tuple(view.shape) == (config.num_blocks, 1, 16, 256)
        assert view.dtype is torch.uint8
        assert view.stride(0) == SUMMARY_PAGE
        target_impl = SimpleNamespace()
        summary_layer = AscendStep5SparseSummaryCacheLayer(
            prefix=summary,
            target_impl=target_impl,
            static_forward_context={},
        )
        summary_layer.bind_kv_cache(view)
        assert tuple(target_impl.summary_cache.mean.shape) == (config.num_blocks, 16, 256)

    for main in (L0, L2, L1):
        k_cache, v_cache = caches[main]
        assert tuple(k_cache.shape) == (config.num_blocks, 128, 4, 48)
        assert tuple(v_cache.shape) == (config.num_blocks, 128, 4, 48)
        assert k_cache.dtype is torch.bfloat16 and v_cache.dtype is torch.bfloat16
        assert k_cache[0].is_contiguous() and v_cache[0].is_contiguous()
        assert v_cache.data_ptr() == k_cache.data_ptr() + k_cache[0].nbytes
        assert k_cache.stride(0) * k_cache.element_size() == MAIN_PAGE

    # Distinct live block IDs across overlaid groups at offset 0 must not collide.
    backing_view = torch.empty(0, dtype=torch.uint8)
    backing_view.set_(caches[RING].untyped_storage(), 0, (expected_backing_bytes,), (1,))
    backing_view.fill_(17)
    caches[L0][0][0].view(torch.uint8).fill_(1)
    caches[L0][1][0].view(torch.uint8).fill_(2)
    caches[L1][0][1].view(torch.uint8).fill_(3)
    caches[L1][1][1].view(torch.uint8).fill_(4)
    caches[RING][2].view(torch.uint8).fill_(5)

    assert bool((caches[L0][0][0].view(torch.uint8) == 1).all())
    assert bool((caches[L0][1][0].view(torch.uint8) == 2).all())
    assert bool((caches[L1][0][1].view(torch.uint8) == 3).all())
    assert bool((caches[L1][1][1].view(torch.uint8) == 4).all())
    assert bool((caches[RING][2].view(torch.uint8) == 5).all())
