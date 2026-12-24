# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exercise the Step5 envelope through Core allocation and Ascend binding."""

from types import SimpleNamespace

import torch
from vllm.models.step5.common.csa_tail_ring import Step5CSATailRingBackend
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import AttentionGroup

import vllm_ascend.worker.v2.kv_cache as cache_storage
from tests.kv_cache_utils import allocate_cache
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.kv_cache_compat import (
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
from vllm_ascend.models.step5.sparse_attention import AscendStep5DSABackend, AscendStep5SparseSummaryBackend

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
        block_size=BLOCK, num_kv_heads=1, head_size=256, head_size_v=0, tokens_per_state=8, dtype=torch.uint8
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


def _allocate(config, vllm_config, monkeypatch):
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: vllm_config)

    def reject_split(*args, **kwargs):
        raise AssertionError("Step5 must use the planned envelope")

    monkeypatch.setattr(cache_storage, "allocate_split_kv_cache", reject_split)
    backends = {
        L1: AscendAttentionBackend,
        RING: Step5CSATailRingBackend,
        SUMMARY0: AscendStep5SparseSummaryBackend,
        SUMMARY2: AscendStep5SparseSummaryBackend,
    }
    groups = [
        AttentionGroup(backends.get(name, AscendStep5DSABackend), [name], spec, index)
        for index, group in enumerate(config.kv_cache_groups)
        for name, spec in group.kv_cache_specs.items()
    ]
    return allocate_cache(
        config, torch.device("cpu"), KVCacheLayout.LBNHC, [BLOCK] * len(config.kv_cache_groups), attn_groups=groups
    )


def test_step5_allocation_uses_one_envelope_sized_backing(monkeypatch) -> None:
    vllm_config, groups, config = _plan(num_blocks=3)
    caches = _allocate(config, vllm_config, monkeypatch)

    # Every planned layer draws its view from the single envelope backing:
    # one distinct storage of num_blocks x envelope bytes.
    tensors = [tensor for entry in caches.values() for tensor in (entry if isinstance(entry, tuple) else (entry,))]
    storages = {tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes() for tensor in tensors}
    assert len(storages) == 1
    assert set(storages.values()) == {config.num_blocks * get_step5_pool_bytes_per_block(groups)}
    for descriptor in config.kv_cache_tensors:
        entry = caches[descriptor.layers[0]]
        first = entry[0] if isinstance(entry, tuple) else entry
        assert first.data_ptr() - first.untyped_storage().data_ptr() == descriptor.offset


def test_step5_reshape_builds_typed_aux_views(monkeypatch) -> None:
    vllm_config, groups, config = _plan(num_blocks=3)
    caches = _allocate(config, vllm_config, monkeypatch)

    # Auxiliary layers get the typed page view: one page per block id.
    for aux, page_bytes, dtype in (
        (RING, RING_PAGE, torch.bfloat16),
        (SUMMARY0, SUMMARY_PAGE, torch.uint8),
        (SUMMARY2, SUMMARY_PAGE, torch.uint8),
    ):
        view = caches[aux]
        assert isinstance(view, torch.Tensor), aux
        assert view.dtype is dtype, aux
        assert view.element_size() * view.numel() == config.num_blocks * page_bytes, aux
        assert view.stride(0) * view.element_size() == page_bytes, aux
        assert view.shape[0] == config.num_blocks, aux
        if aux != RING:
            assert view.shape == (config.num_blocks, 1, BLOCK // 8, 256)

    # Main attention layers keep the Ascend per-layer (k, v) tuple layout
    # over one 96 KiB page per block id.
    for main in (L0, L2, L1):
        entry = caches[main]
        tensors = entry if isinstance(entry, tuple) else (entry,)
        assert all(isinstance(tensor, torch.Tensor) for tensor in tensors), main
        assert all(tensor.dtype is torch.bfloat16 for tensor in tensors), main
        assert sum(tensor.element_size() * tensor.numel() for tensor in tensors) == (config.num_blocks * MAIN_PAGE), (
            main
        )
