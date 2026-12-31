# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU coverage for Step5 BLNHC planning, Core KV allocation, and layer binding."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig
from vllm.v1.kv_cache_layout import KVCacheLayout

import tests.kv_cache_utils as cache_storage
from tests.kv_cache_utils import allocate_cache, cache_backing
from vllm_ascend.attention.kv_cache_interface import CircularBufferSpec
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import KV_CACHE_BUFFER_ALIGNMENT
from vllm_ascend.models.step5.sparse_attention import (
    AscendStep5CSATailRing,
    AscendStep5DSABackend,
    AscendStep5SparseSummaryCacheLayer,
    AscendStep5SWABackend,
)
from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers

with patch.dict(sys.modules, {"flash_attn_npu_3": Mock()}):
    from vllm_ascend.attention.flash_attention_v3 import AscendFlashAttentionBackend

BLOCK = 128
NUM_KV_HEADS = 1
HEAD_DIM = 192
MAIN_PAGE = 2 * BLOCK * NUM_KV_HEADS * HEAD_DIM * torch.bfloat16.itemsize  # 98304
SUMMARY_PAGE = (BLOCK // 8) * 256  # 4096
RING_PAGE = MAIN_PAGE
GBSA_ALIGNMENT = NUM_KV_HEADS * HEAD_DIM * torch.bfloat16.itemsize  # 384
RING_ALIGNMENT = 1024

L0 = "model.layers.0.self_attn.attn"
L2 = "model.layers.4.self_attn.attn"
L1 = "model.layers.1.self_attn.attn"
L3 = "model.layers.2.self_attn.attn"
# Deliberately vary the auxiliary names to test without a naming convention.
RING0 = f"{L0}.ring"
RING2 = f"{L2}.csa_tail_ring"
SUMMARY0 = f"{L0}.summary"
SUMMARY2 = f"{L2}.sparse_summary_cache"


def _layer_configs() -> dict[str, KVCacheLayerConfig]:
    dsa = FullAttentionManager.layer_config(
        AscendStep5DSABackend.customize_spec(
            AttentionSpec(
                block_size=BLOCK,
                num_kv_heads=NUM_KV_HEADS,
                head_size=HEAD_DIM,
                head_size_v=HEAD_DIM,
                dtype=torch.bfloat16,
            )
        )
    )
    swa = SlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=BLOCK,
            num_kv_heads=NUM_KV_HEADS,
            head_size=HEAD_DIM,
            head_size_v=HEAD_DIM,
            dtype=torch.bfloat16,
        ),
        sliding_window=512,
    )
    summary = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=BLOCK,
            num_kv_heads=1,
            head_size=256,
            head_size_v=0,
            dtype=torch.uint8,
            tokens_per_state=8,
        )
    )
    ring = CircularBufferManager.layer_config(
        CircularBufferSpec(
            block_size=BLOCK,
            num_kv_heads=1,
            head_size=RING_PAGE // (BLOCK * torch.bfloat16.itemsize),
            head_size_v=0,
            dtype=torch.bfloat16,
            block_stride_alignment=RING_ALIGNMENT,
        )
    )
    return {
        L0: dsa,
        SUMMARY0: summary,
        RING0: ring,
        L2: dsa,
        SUMMARY2: summary,
        RING2: ring,
        L1: swa,
        L3: swa,
    }


def _attn_layers(*, swa_backend=AscendFlashAttentionBackend):
    layers: dict = {
        L0: SimpleNamespace(get_attn_backend=lambda: AscendStep5DSABackend, kv_sharing_target_layer_name=None),
        L2: SimpleNamespace(get_attn_backend=lambda: AscendStep5DSABackend, kv_sharing_target_layer_name=None),
        L1: SimpleNamespace(get_attn_backend=lambda: swa_backend, kv_sharing_target_layer_name=None),
        L3: SimpleNamespace(get_attn_backend=lambda: swa_backend, kv_sharing_target_layer_name=None),
    }
    for name in (L0, L2, L1, L3):
        layers[name].bind_kv_cache = cache_storage.AttentionLayerBase.bind_kv_cache.__get__(layers[name])
    for main, summary, ring in ((L0, SUMMARY0, RING0), (L2, SUMMARY2, RING2)):
        layers[main].impl = SimpleNamespace(summary_cache=None)
        AscendStep5SparseSummaryCacheLayer(prefix=summary, target_impl=layers[main].impl, static_forward_context=layers)
        AscendStep5CSATailRing(
            prefix=ring, main_layer_name=main, num_speculative_tokens=3, static_forward_context=layers
        )
    return layers


def _vllm_config(*, layout: KVCacheLayout = KVCacheLayout.BLNHC, kv_transfer_config=None):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=8192,
            supports_kv_cache_grouping=False,
            use_mla=False,
            hf_config=SimpleNamespace(model_type="step5"),
            hf_text_config=SimpleNamespace(model_type="step5"),
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            max_dcp_size=1,
            prefill_context_parallel_size=1,
            tensor_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: layout,
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            cache_dtype="auto",
        ),
        quant_config=None,
        additional_config={},
        kv_transfer_config=kv_transfer_config,
        speculative_config=None,
    )


def _plan_and_allocate(
    monkeypatch,
    *,
    num_blocks: int = 3,
    layout: KVCacheLayout = KVCacheLayout.BLNHC,
    kv_transfer=None,
    swa_backend=AscendFlashAttentionBackend,
    layer_configs=None,
):
    vllm_config = _vllm_config(layout=layout, kv_transfer_config=kv_transfer)
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(vllm_config, _layer_configs() if layer_configs is None else layer_configs)
    config = builder.get_kv_cache_config_from_groups(vllm_config, groups, num_blocks=num_blocks)
    layers = _attn_layers(swa_backend=swa_backend)
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: layers)
    caches = allocate_cache(
        config,
        torch.device("cpu"),
        layout,
        [BLOCK] * len(groups),
        shared_layers={},
    )
    return config, caches


@pytest.mark.parametrize(
    "kv_transfer",
    [
        None,
        SimpleNamespace(
            kv_connector="TestConnector",
            is_kv_transfer_instance=True,
            kv_connector_extra_config={},
            has_connector=lambda _: False,
        ),
    ],
)
@pytest.mark.parametrize("swa_backend", [AscendFlashAttentionBackend, AscendStep5SWABackend])
def test_step5_blnhc_allocation_shares_one_backing_and_preserves_strides(monkeypatch, kv_transfer, swa_backend) -> None:
    backends = {layer.get_attn_backend() for layer in _attn_layers(swa_backend=swa_backend).values()}
    assert swa_backend.supported_kv_cache_layouts() is None
    assert get_supported_kv_cache_layouts(backends) == [KVCacheLayout.BLNHC]
    config, caches = _plan_and_allocate(monkeypatch, kv_transfer=kv_transfer, swa_backend=swa_backend)
    block_stride = config.kv_cache_tensors[0].block_stride
    assert block_stride % GBSA_ALIGNMENT == 0
    assert block_stride % RING_ALIGNMENT == 0

    # Every layer (DSA, SWA, summary, ring) aliases the single backing storage.
    storage_ptrs = set()
    for value in caches.values():
        tensors = value if isinstance(value, tuple) else (value,)
        for tensor in tensors:
            storage_ptrs.add(tensor.untyped_storage().data_ptr())
    assert len(storage_ptrs) == 1
    assert set(caches) == set(_layer_configs())
    pool = cache_backing(caches, caches[L0][0])
    assert pool.nbytes >= config.num_blocks * block_stride
    if kv_transfer is not None:
        assert caches[L0][0].data_ptr() % KV_CACHE_BUFFER_ALIGNMENT == 0
    if hasattr(caches, "memory"):
        assert len(caches.memory.segments) == 1
        assert set(caches.memory.layer_spans) == set(caches)

    # Main attention layers get page-internal [K_block | V_block] views in NHD order.
    half_page_elems = BLOCK * NUM_KV_HEADS * HEAD_DIM
    for name in (L0, L2, L1, L3):
        k_cache, v_cache = caches[name]
        assert k_cache.shape == (3, BLOCK, NUM_KV_HEADS, HEAD_DIM)
        assert v_cache.shape == (3, BLOCK, NUM_KV_HEADS, HEAD_DIM)
        assert k_cache.dtype is torch.bfloat16
        assert v_cache.dtype is torch.bfloat16
        expected_strides = (block_stride // 2, NUM_KV_HEADS * HEAD_DIM, HEAD_DIM, 1)
        assert k_cache.stride() == expected_strides
        assert v_cache.stride() == expected_strides
        assert v_cache.storage_offset() - k_cache.storage_offset() == half_page_elems

    # Within the DSA group, L0, L2, SUMMARY0, SUMMARY2 are disjoint inside each block.
    k0, _ = caches[L0]
    k2, _ = caches[L2]
    assert (k2.storage_offset() - k0.storage_offset()) * 2 == MAIN_PAGE
    summary0 = caches[SUMMARY0]
    summary2 = caches[SUMMARY2]
    assert summary0.storage_offset() - k0.storage_offset() * 2 == 2 * MAIN_PAGE
    assert summary2.storage_offset() - summary0.storage_offset() == SUMMARY_PAGE

    # Summary views follow upstream [B, 1, block_size // 8, 256] uint8 with BLNHC block stride.
    for summary_name in (SUMMARY0, SUMMARY2):
        view = caches[summary_name]
        assert isinstance(view, torch.Tensor)
        assert view.dtype is torch.uint8
        assert view.shape == (3, 1, BLOCK // 8, 256)
        assert view.stride(0) == block_stride
        assert view.stride(2) == 256 and view.stride(3) == 1

    # Ring views follow upstream [B, 1, block_size, 384] bf16 with BLNHC block stride.
    for ring_name in (RING0, RING2):
        view = caches[ring_name]
        assert isinstance(view, torch.Tensor)
        assert view.dtype is torch.bfloat16
        assert view.shape == (3, 1, BLOCK, RING_PAGE // (BLOCK * 2))
        assert view.stride(0) == block_stride // 2
        assert view.stride(0) % 512 == 0


def test_step5_blnhc_views_bind_to_upstream_ring_and_summary_layers(monkeypatch) -> None:
    config, caches = _plan_and_allocate(monkeypatch, num_blocks=3, layout=KVCacheLayout.BLNHC)
    block_stride = config.kv_cache_tensors[0].block_stride

    forward_context = _attn_layers()
    ring_layer, ring_layer_2 = forward_context[RING0], forward_context[RING2]
    summary_layer, summary_layer_2 = forward_context[SUMMARY0], forward_context[SUMMARY2]
    target_impl = forward_context[L0].impl
    bind_kv_cache_to_layers(caches, forward_context)

    assert forward_context[L0].kv_cache == caches[L0]
    assert forward_context[L1].kv_cache == caches[L1]
    assert target_impl.summary_cache is not None
    assert target_impl.summary_cache.mean.shape == (3, BLOCK // 8, 256)
    assert target_impl.summary_cache.mean.stride(0) == block_stride
    assert summary_layer.kv_cache is caches[SUMMARY0]
    assert summary_layer_2.kv_cache is caches[SUMMARY2]
    assert ring_layer.rows_per_block == (block_stride // 2) // 512
    assert ring_layer.capacity == RING_PAGE // 1024
    assert ring_layer_2.rows.storage_offset() - ring_layer.rows.storage_offset() == RING_PAGE // 2


def test_blnhc_writes_preserve_sibling_layers_and_other_block_ids(monkeypatch):
    _, caches = _plan_and_allocate(monkeypatch)
    # A physical ID belongs to just one group at a time. Exercise DSA with
    # summaries on block 0, SWA on block 1, and the circular buffers on 2.
    pages = [
        caches[L0][0][0],
        caches[L0][1][0],
        caches[L2][0][0],
        caches[L2][1][0],
        caches[SUMMARY0][0],
        caches[SUMMARY2][0],
        caches[L1][0][1],
        caches[L3][1][1],
        caches[RING0][2],
        caches[RING2][2],
    ]
    for value, page in enumerate(pages, 1):
        page.fill_(value)
    for value, page in enumerate(pages, 1):
        assert torch.all(page == value)


def test_blnhc_dense_only_stage_shares_core_backing(monkeypatch):
    # Every dense-only PP stage shares Core's single BLNHC backing pool.
    config = _vllm_config()
    spec = FullAttentionManager.layer_config(
        AttentionSpec(block_size=BLOCK, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
    )
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, {L0: spec, L1: spec})
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=3)
    layers = {name: SimpleNamespace(get_attn_backend=lambda: AscendFlashAttentionBackend) for name in (L0, L1)}
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: layers)
    assert get_supported_kv_cache_layouts([AscendFlashAttentionBackend])[0] is KVCacheLayout.LBNHC
    caches = allocate_cache(plan, torch.device("cpu"), KVCacheLayout.BLNHC, [BLOCK], shared_layers={})
    assert caches[L0][0].untyped_storage().data_ptr() == caches[L1][0].untyped_storage().data_ptr()
