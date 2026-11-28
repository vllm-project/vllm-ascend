# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""End-to-end CPU tests for the Step5 BLNHC KV cache materialization path:

upstream BLNHC planning (AscendKVCacheConfigBuilder) ->
can_use_block_outermost_allocator (shared worker budget + allocator gate) ->
allocate_kv_cache_main (_allocate_block_outermost_kv_cache) ->
bind_kv_cache_to_layers (patch_bind_kv_cache).
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.models.step5.common.csa_tail_ring import Step5CSATailRing  # type: ignore[import-not-found]
from vllm.models.step5.common.sparse_summary_cache import (  # type: ignore[import-not-found]
    Step5SparseSummaryCacheLayer,
)
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    SlidingWindowSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

import vllm_ascend.worker.v2.attn_utils as attn_utils_v2
import vllm_ascend.worker.worker as worker_mod
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.models.step5.sparse_attention import AscendStep5DSABackend
from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers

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
RING0 = f"{L0}.csa_tail_ring"
RING2 = f"{L2}.csa_tail_ring"
SUMMARY0 = f"{L0}.sparse_summary_cache"
SUMMARY2 = f"{L2}.sparse_summary_cache"


class _VerifiedSWABackend:
    supports_blnhc_kv_cache = True

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [128]


class _UnverifiedBackend:
    supports_blnhc_kv_cache = False

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [128]


def _specs(*, block_size: int = BLOCK):
    dsa = AscendStep5DSABackend.customize_spec(
        FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=NUM_KV_HEADS,
            head_size=HEAD_DIM,
            head_size_v=HEAD_DIM,
            dtype=torch.bfloat16,
        )
    )
    swa = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_DIM,
        head_size_v=HEAD_DIM,
        dtype=torch.bfloat16,
        sliding_window=512,
    )
    summary = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=256,
        head_size_v=0,
        dtype=torch.uint8,
        tokens_per_state=8,
    )
    ring_page = 2 * block_size * NUM_KV_HEADS * HEAD_DIM * torch.bfloat16.itemsize
    ring = CircularBufferSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=ring_page // (block_size * torch.bfloat16.itemsize),
        head_size_v=0,
        dtype=torch.bfloat16,
        block_stride_alignment=RING_ALIGNMENT,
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


def _attn_layers(*, swa_backend=_VerifiedSWABackend):
    return {
        L0: SimpleNamespace(get_attn_backend=lambda: AscendStep5DSABackend),
        L2: SimpleNamespace(get_attn_backend=lambda: AscendStep5DSABackend),
        L1: SimpleNamespace(get_attn_backend=lambda: swa_backend),
        L3: SimpleNamespace(get_attn_backend=lambda: swa_backend),
    }


def _vllm_config(*, layout: KVCacheLayout = KVCacheLayout.BLNHC, kv_transfer_config=None, additional_config=None):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=8192,
            hf_config=SimpleNamespace(model_type="step5"),
            hf_text_config=SimpleNamespace(model_type="step5"),
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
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
        additional_config={} if additional_config is None else additional_config,
        kv_transfer_config=kv_transfer_config,
        speculative_config=None,
    )


def _plan_and_allocate(
    monkeypatch,
    *,
    num_blocks: int = 3,
    layout: KVCacheLayout = KVCacheLayout.BLNHC,
    kv_transfer=None,
):
    vllm_config = _vllm_config(layout=layout, kv_transfer_config=kv_transfer)
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(vllm_config, _specs())
    config = builder.get_kv_cache_config_from_groups(vllm_config, groups, num_blocks=num_blocks)

    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attn_utils_v2, "get_shared_kv_cache_layers", lambda _: {})
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: _attn_layers())
    caches = attn_utils_v2.allocate_kv_cache_main(
        config,
        torch.device("cpu"),
        layout,
        [BLOCK] * len(groups),
    )
    return config, caches


@pytest.mark.parametrize("kv_transfer", [None, SimpleNamespace(kv_connector="TestConnector")])
def test_step5_blnhc_allocation_shares_one_backing_and_preserves_strides(monkeypatch, kv_transfer) -> None:
    config, caches = _plan_and_allocate(monkeypatch, num_blocks=3, layout=KVCacheLayout.BLNHC, kv_transfer=kv_transfer)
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
    k0, v0 = caches[L0]
    k2, _ = caches[L2]
    assert (k2.storage_offset() - k0.storage_offset()) * 2 == MAIN_PAGE
    assert (caches[SUMMARY0].storage_offset() - k0.storage_offset() * 2) == 2 * MAIN_PAGE
    assert caches[SUMMARY2].storage_offset() - caches[SUMMARY0].storage_offset() == SUMMARY_PAGE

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

    target_impl = SimpleNamespace(summary_cache=None)
    forward_context: dict = {
        L0: SimpleNamespace(kv_cache=None),
        L2: SimpleNamespace(kv_cache=None),
        L1: SimpleNamespace(kv_cache=None),
        L3: SimpleNamespace(kv_cache=None),
    }
    ring_layer = Step5CSATailRing(prefix=RING0, main_layer_name=L0, static_forward_context=forward_context)
    ring_layer_2 = Step5CSATailRing(prefix=RING2, main_layer_name=L2, static_forward_context=forward_context)
    summary_layer = Step5SparseSummaryCacheLayer(
        prefix=SUMMARY0, target_impl=target_impl, static_forward_context=forward_context
    )
    summary_layer_2 = Step5SparseSummaryCacheLayer(
        prefix=SUMMARY2, target_impl=SimpleNamespace(summary_cache=None), static_forward_context=forward_context
    )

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


def test_block_outermost_eligibility_rejects_unverified_layouts_backends_and_splits(monkeypatch) -> None:
    vllm_config = _vllm_config(layout=KVCacheLayout.BLNHC)
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(vllm_config, _specs())

    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: _attn_layers())
    assert attn_utils_v2.can_use_block_outermost_allocator(vllm_config, groups, KVCacheLayout.BLNHC)
    # Only BLNHC is enabled; BLHNC and LBNHC are rejected.
    assert not attn_utils_v2.can_use_block_outermost_allocator(vllm_config, groups, KVCacheLayout.BLHNC)
    assert not attn_utils_v2.can_use_block_outermost_allocator(vllm_config, groups, KVCacheLayout.LBNHC)

    # Unverified backend (missing supports_blnhc_kv_cache) is rejected.
    monkeypatch.setattr(
        attn_utils_v2,
        "get_layers_from_vllm_config",
        lambda *_: _attn_layers(swa_backend=_UnverifiedBackend),
    )
    assert not attn_utils_v2.can_use_block_outermost_allocator(vllm_config, groups, KVCacheLayout.BLNHC)

    # Mismatched manager block_size requiring kernel-block splitting is rejected.
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: _attn_layers())
    split_groups = builder.get_kv_cache_groups(vllm_config, _specs(block_size=256))
    assert not attn_utils_v2.can_use_block_outermost_allocator(vllm_config, split_groups, KVCacheLayout.BLNHC)

    # KVPP and layerwise offload are rejected identically by the shared gate.
    kvpp_config = _vllm_config(layout=KVCacheLayout.BLNHC, additional_config={"enable_kvpp": True})
    kvpp_config.parallel_config.tensor_parallel_size = 2
    assert not attn_utils_v2.can_use_block_outermost_allocator(kvpp_config, groups, KVCacheLayout.BLNHC)

    layerwise_transfer = SimpleNamespace(
        kv_connector="AscendStoreConnector",
        kv_connector_extra_config={"use_layerwise": True},
        has_connector=lambda name: name == "AscendStoreConnector",
    )
    layerwise_config = _vllm_config(layout=KVCacheLayout.BLNHC, kv_transfer_config=layerwise_transfer)
    assert not attn_utils_v2.can_use_block_outermost_allocator(layerwise_config, groups, KVCacheLayout.BLNHC)


def test_worker_budget_and_blnhc_allocator_share_eligibility_gate(monkeypatch) -> None:
    vllm_config = _vllm_config(layout=KVCacheLayout.BLNHC)
    builder = AscendKVCacheConfigBuilder()
    specs = _specs()
    groups = builder.get_kv_cache_groups(vllm_config, specs)

    worker = worker_mod.NPUWorker.__new__(worker_mod.NPUWorker)
    worker.vllm_config = vllm_config
    worker.model_config = vllm_config.model_config
    worker.model_runner = SimpleNamespace(
        supports_standardized_shared_kv_backing=True,
        use_sparse=False,
        use_compress=False,
    )
    monkeypatch.setattr(worker, "get_kv_cache_spec", lambda: specs)
    monkeypatch.setattr(worker_mod, "get_kv_cache_groups", lambda *_: groups)

    # Verified BLNHC backends preserve the full shared-backing budget.
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: _attn_layers())
    assert worker._scale_kv_cache_memory_for_multi_group(100_000) == 100_000

    # Unverified backend fails the shared gate, so worker scales the budget down
    # instead of over-committing memory for a fallback per-layer allocation.
    monkeypatch.setattr(
        attn_utils_v2,
        "get_layers_from_vllm_config",
        lambda *_: _attn_layers(swa_backend=_UnverifiedBackend),
    )
    assert worker._scale_kv_cache_memory_for_multi_group(100_000) < 100_000
