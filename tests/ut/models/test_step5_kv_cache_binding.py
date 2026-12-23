# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU coverage for Step5 planning, shared KV allocation, and layer binding."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.models.step5.common.csa_tail_ring import Step5CSATailRing  # type: ignore[import-not-found]
from vllm.models.step5.common.sparse_summary_cache import Step5SparseSummaryCacheLayer  # type: ignore[import-not-found]
from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts
from vllm.v1.kv_cache_interface import KVQuantMode
from vllm.v1.kv_cache_layout import KVCacheLayout

import vllm_ascend.worker.v2.attn_utils as attn_utils_v2
import vllm_ascend.worker.worker as worker_mod
from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend as FA1Backend
from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    FullAttentionSpec,
    SlidingWindowSpec,
)
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend, QSAIndexerBackend
from vllm_ascend.models.step5.sparse_attention import AscendStep5DSABackend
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
RING0 = f"{L0}.csa_tail_ring"
RING2 = f"{L2}.csa_tail_ring"
SUMMARY0 = f"{L0}.sparse_summary_cache"
SUMMARY2 = f"{L2}.sparse_summary_cache"


class _UnverifiedBackend(AscendAttentionBackend):
    pass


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


def _attn_layers(*, swa_backend=AscendFlashAttentionBackend):
    layers: dict = {
        L0: SimpleNamespace(get_attn_backend=lambda: AscendStep5DSABackend),
        L2: SimpleNamespace(get_attn_backend=lambda: AscendStep5DSABackend),
        L1: SimpleNamespace(get_attn_backend=lambda: swa_backend),
        L3: SimpleNamespace(get_attn_backend=lambda: swa_backend),
    }
    for main, summary, ring in ((L0, SUMMARY0, RING0), (L2, SUMMARY2, RING2)):
        layers[main].impl = SimpleNamespace(summary_cache=None)
        Step5SparseSummaryCacheLayer(prefix=summary, target_impl=layers[main].impl, static_forward_context=layers)
        Step5CSATailRing(prefix=ring, main_layer_name=main, num_speculative_tokens=3, static_forward_context=layers)
    return layers


def _vllm_config(*, layout: KVCacheLayout = KVCacheLayout.BLNHC, kv_transfer_config=None, additional_config=None):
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
    swa_backend=AscendFlashAttentionBackend,
    specs=None,
):
    vllm_config = _vllm_config(layout=layout, kv_transfer_config=kv_transfer)
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(vllm_config, make_layer_cache_configs(_specs() if specs is None else specs))
    config = builder.get_kv_cache_config_from_groups(vllm_config, groups, num_blocks=num_blocks)

    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attn_utils_v2, "get_shared_kv_cache_layers", lambda _: {})
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: _attn_layers(swa_backend=swa_backend))
    caches = attn_utils_v2.allocate_kv_cache_main(
        config,
        torch.device("cpu"),
        layout,
        [BLOCK] * len(groups),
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
@pytest.mark.parametrize("swa_backend", [AscendAttentionBackend, AscendFlashAttentionBackend], ids=["gqa", "fa3"])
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
    assert set(caches) == set(_specs())
    if not attn_utils_v2.vllm_version_is("0.35.0"):
        (pool,) = caches.memory.base_tensors
        assert pool.nbytes == config.num_blocks * block_stride
        if kv_transfer is not None:
            assert pool.data_ptr() % attn_utils_v2.KV_CACHE_BUFFER_ALIGNMENT == 0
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


def test_block_outermost_eligibility_rejects_unverified_layouts_backends_and_splits(monkeypatch) -> None:
    vllm_config = _vllm_config(layout=KVCacheLayout.BLNHC)
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(vllm_config, make_layer_cache_configs(_specs()))

    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: _attn_layers())
    assert attn_utils_v2.can_use_unified_kv_cache(vllm_config, groups, layout=KVCacheLayout.BLNHC)
    # Only BLNHC is enabled; BLHNC and LBNHC are rejected.
    assert not attn_utils_v2.can_use_unified_kv_cache(vllm_config, groups, layout=KVCacheLayout.BLHNC)
    assert not attn_utils_v2.can_use_unified_kv_cache(vllm_config, groups, layout=KVCacheLayout.LBNHC)

    # Unverified backend (does not support block-outermost views) is rejected.
    monkeypatch.setattr(
        attn_utils_v2,
        "get_layers_from_vllm_config",
        lambda *_: _attn_layers(swa_backend=_UnverifiedBackend),
    )
    assert not attn_utils_v2.can_use_unified_kv_cache(vllm_config, groups, layout=KVCacheLayout.BLNHC)

    # Mismatched manager block_size requiring kernel-block splitting is rejected.
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: _attn_layers())
    split_groups = builder.get_kv_cache_groups(vllm_config, make_layer_cache_configs(_specs(block_size=256)))
    assert not attn_utils_v2.can_use_unified_kv_cache(vllm_config, split_groups, layout=KVCacheLayout.BLNHC)

    # KVPP and layerwise offload are rejected identically by the shared gate.
    kvpp_config = _vllm_config(layout=KVCacheLayout.BLNHC, additional_config={"enable_kvpp": True})
    kvpp_config.parallel_config.tensor_parallel_size = 2
    assert not attn_utils_v2.can_use_unified_kv_cache(kvpp_config, groups, layout=KVCacheLayout.BLNHC)

    layerwise_transfer = SimpleNamespace(
        kv_connector="AscendStoreConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={"use_layerwise": True, "layerwise_num_shared_buffers": 2},
        has_connector=lambda name: name == "AscendStoreConnector",
    )
    layerwise_config = _vllm_config(layout=KVCacheLayout.BLNHC, kv_transfer_config=layerwise_transfer)
    assert not attn_utils_v2.can_use_unified_kv_cache(layerwise_config, groups, layout=KVCacheLayout.BLNHC)


@pytest.mark.parametrize("swa_backend", [AscendAttentionBackend, AscendFlashAttentionBackend], ids=["gqa", "fa3"])
def test_worker_budget_and_blnhc_allocator_share_eligibility_gate(monkeypatch, swa_backend) -> None:
    vllm_config = _vllm_config(layout=KVCacheLayout.BLNHC)
    builder = AscendKVCacheConfigBuilder()
    specs = _specs()
    groups = builder.get_kv_cache_groups(vllm_config, make_layer_cache_configs(specs))

    worker = worker_mod.NPUWorker.__new__(worker_mod.NPUWorker)
    worker.vllm_config = vllm_config
    worker.model_config = vllm_config.model_config
    worker.model_runner = SimpleNamespace(
        supports_standardized_shared_kv_backing=True,
        use_sparse=False,
        use_compress=False,
    )
    monkeypatch.setattr(worker, "get_kv_cache_layer_configs", lambda: make_layer_cache_configs(specs))
    monkeypatch.setattr(worker_mod, "get_kv_cache_groups", lambda *_: groups)

    monkeypatch.setattr(attn_utils_v2, "build_qwen4_kv_cache_layout", Mock(side_effect=AssertionError("QSA probe")))
    # Verified BLNHC backends preserve the full shared-backing budget.
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: _attn_layers(swa_backend=swa_backend))
    assert worker._scale_kv_cache_memory_for_multi_group(100_000) == 100_000

    # Unverified backend fails the shared gate, so worker scales the budget down
    # instead of over-committing memory for a fallback per-layer allocation.
    monkeypatch.setattr(
        attn_utils_v2,
        "get_layers_from_vllm_config",
        lambda *_: _attn_layers(swa_backend=_UnverifiedBackend),
    )
    assert worker._scale_kv_cache_memory_for_multi_group(100_000) < 100_000


def test_blnhc_writes_preserve_sibling_layers_and_other_block_ids(monkeypatch):
    def reject_legacy(*args, **kwargs):
        pytest.fail("BLNHC must use the unified allocator without probing QSA")

    monkeypatch.setattr(attn_utils_v2, "build_qwen4_kv_cache_layout", reject_legacy)
    monkeypatch.setattr(attn_utils_v2, "_allocate_kv_cache", reject_legacy)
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


@pytest.mark.parametrize("condition", ["host", "quantized", "padded", "packed", "hisparse", "unregistered"])
def test_blnhc_rejects_unsupported_owners(condition):
    config = _vllm_config()
    specs = _specs()
    layers = _attn_layers()
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(config, make_layer_cache_configs(specs))
    group = next(g for g in groups if L0 in g.layer_names)
    if condition == "host":
        group.host_resident = True
    elif condition == "hisparse":
        config.attention_config.hisparse_config = object()
    elif condition == "unregistered":
        del layers[L0]
    else:
        change = {
            "packed": {"num_head_slots": 2},
            "quantized": {"kv_quant_mode": KVQuantMode.FP8_PER_TENSOR},
            "padded": {"page_size_padded": MAIN_PAGE * 2},
        }[condition]
        group.kv_cache_specs[L0] = replace(specs[L0], **change)
    assert not attn_utils_v2.can_use_unified_kv_cache(config, groups, attn_layers=layers)


def test_step5_unverified_backend_falls_back_to_separate_pages(monkeypatch):
    _, caches = _plan_and_allocate(monkeypatch, swa_backend=_UnverifiedBackend)
    if not attn_utils_v2.vllm_version_is("0.35.0"):
        assert isinstance(caches, attn_utils_v2._SplitKVCacheViews)
    assert caches[L0][0].shape == caches[L1][0].shape == (3, BLOCK, NUM_KV_HEADS, HEAD_DIM)
    assert caches[SUMMARY0].shape == (3, 1, BLOCK // 8, 256)
    assert caches[RING0].shape == (3, 1, BLOCK, RING_PAGE // (BLOCK * 2))
    assert caches[L0][0].untyped_storage().data_ptr() != caches[L1][0].untyped_storage().data_ptr()


@pytest.mark.parametrize(
    ("owner", "backend"),
    [(L0, AscendQSABackend), (RING0, QSAIndexerBackend), (SUMMARY0, QSAIndexerBackend)],
)
def test_blnhc_rejects_incompatible_owners_without_probing_qsa(monkeypatch, owner, backend):
    config = _vllm_config()
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, make_layer_cache_configs(_specs()))
    layers = _attn_layers()
    layers[owner] = SimpleNamespace(get_attn_backend=lambda: backend)
    monkeypatch.setattr(attn_utils_v2, "build_qwen4_kv_cache_layout", Mock(side_effect=AssertionError("QSA probe")))
    assert not attn_utils_v2.can_use_unified_kv_cache(config, groups, attn_layers=layers)
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=3)
    attn_groups = attn_utils_v2._get_cache_attention_groups(plan, layers, {}, [BLOCK] * len(groups))
    assert not attn_utils_v2._can_use_unified_kv_cache(config, plan, KVCacheLayout.BLNHC, attn_groups, layers)


def test_blnhc_uses_padded_flash_attention_views(monkeypatch):
    specs = _specs()
    for name in (L1, L3):
        specs[name] = FA1Backend.customize_spec(specs[name])
    config, caches = _plan_and_allocate(monkeypatch, swa_backend=FA1Backend, specs=specs)
    key, value = caches[L1]
    assert key.shape == value.shape == (config.num_blocks, BLOCK, NUM_KV_HEADS, 256)
    assert key.stride(0) * key.element_size() == config.kv_cache_tensors[0].block_stride
    assert key.untyped_storage().data_ptr() == caches[L0][0].untyped_storage().data_ptr()


@pytest.mark.parametrize("backend", [AscendAttentionBackend, FA1Backend], ids=["gqa", "fa1"])
def test_dense_attention_keeps_default_layout_and_accepts_explicit_blnhc(monkeypatch, backend):
    # No DSA or auxiliary layers on this worker.
    config = _vllm_config()
    config.model_config.hf_config = config.model_config.hf_text_config = SimpleNamespace(model_type="other")
    spec = FullAttentionSpec(block_size=BLOCK, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(config, make_layer_cache_configs({L0: spec, L1: spec}))
    layers = {name: SimpleNamespace(get_attn_backend=lambda: backend) for name in (L0, L1)}
    default = get_supported_kv_cache_layouts([backend])[0]
    assert default is KVCacheLayout.LBNHC
    assert not attn_utils_v2.can_use_unified_kv_cache(config, groups, layout=default, attn_layers=layers)
    assert attn_utils_v2.can_use_unified_kv_cache(config, groups, layout=KVCacheLayout.BLNHC, attn_layers=layers)

    monkeypatch.setattr(attn_utils_v2, "requires_contiguous_pa_kv_cache", lambda *_: True)
    assert not attn_utils_v2.can_use_unified_kv_cache(config, groups, layout=KVCacheLayout.BLNHC, attn_layers=layers)


def test_blnhc_requires_nonempty_groups_without_kernel_block_splits():
    config = _vllm_config()
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, make_layer_cache_configs(_specs()))
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=3)
    layers = _attn_layers()
    assert not attn_utils_v2._can_use_unified_kv_cache(config, plan, KVCacheLayout.BLNHC, [], layers)
    attn_groups = attn_utils_v2._get_cache_attention_groups(plan, layers, {}, [BLOCK // 2] * len(groups))
    assert not attn_utils_v2._can_use_unified_kv_cache(config, plan, KVCacheLayout.BLNHC, attn_groups, layers)
