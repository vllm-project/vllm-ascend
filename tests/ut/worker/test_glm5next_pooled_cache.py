# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for GLM-Next unified pooled cache views."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.indexer_kpool import AscendIndexerKPoolBackend, AscendIndexerKPoolTailBackend
from vllm_ascend.attention.sfa_v1 import AscendSFABackend
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, UniformTypeKVCacheSpecs, register_all_kvcache_specs
from vllm_ascend.core.kv_cache_interface import (
    AscendIndexerKPoolTailSpec,
    AscendMLAAttentionSpec,
    requires_padded_page_layout,
)
from vllm_ascend.models.glm5next.cache_config import (
    get_glm5_next_kv_cache_config,
    get_glm5_next_kv_cache_groups,
    get_glm5_next_pool_bytes_per_block,
)
from vllm_ascend.utils import get_kv_cache_tensor_layers
from vllm_ascend.worker.v2 import attn_utils

MAIN = "model.layers.1.attn"
INDEXER = "model.layers.1.indexer.k_cache"
STATE = "model.layers.1.indexer.tail_cache"
MAMBA = "model.layers.0.linear_attn"


def _make_config(model_type: str | None = "glm5_next_text"):
    hf_text_config = SimpleNamespace(model_type=model_type) if model_type is not None else SimpleNamespace()
    return SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=64,
            hf_config=hf_text_config,
            hf_text_config=hf_text_config,
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        speculative_config=None,
        max_in_flight_tokens=8,
        cache_config=SimpleNamespace(
            cache_dtype="auto",
            num_gpu_blocks_override=None,
            mamba_cache_mode="none",
            enable_prefix_caching=False,
            prefix_cache_retention_interval=0,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
        ),
        kv_transfer_config=None,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )


def _make_specs(main_head_size=4):
    return {
        MAIN: AscendMLAAttentionSpec(
            block_size=8,
            num_kv_heads=1,
            head_size=main_head_size,
            kv_lora_rank=main_head_size,
            qk_rope_head_dim=0,
            dtype=torch.bfloat16,
            model_version="glm5_next",
            indexes_kv_by_block_stride=True,
        ),
        INDEXER: AscendMLAAttentionSpec(
            block_size=8,
            num_kv_heads=1,
            head_size=4,
            dtype=torch.bfloat16,
            model_version="glm5_next",
            indexes_kv_by_block_stride=True,
            tokens_per_state=2,
        ),
        STATE: AscendIndexerKPoolTailSpec(
            block_size=2,
            ring_capacity=2,
            sliding_window=2,
            compress_ratio=2,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
            model_version="glm5_next",
            indexes_kv_by_block_stride=True,
        ),
        MAMBA: MambaSpec(
            block_size=8,
            shapes=((2, 2), (1, 2, 2)),
            dtypes=(torch.bfloat16, torch.float32),
        ),
    }


def _make_layers():
    return {
        MAIN: SimpleNamespace(get_attn_backend=lambda: AscendSFABackend, num_heads=1),
        INDEXER: SimpleNamespace(get_attn_backend=lambda: AscendIndexerKPoolBackend, num_heads=1),
        STATE: SimpleNamespace(get_attn_backend=lambda: AscendIndexerKPoolTailBackend, num_heads=1),
        MAMBA: SimpleNamespace(get_attn_backend=lambda: GDNAttentionBackend, num_heads=1),
    }


def _make_plan(num_blocks=3, main_head_size=4, model_type: str | None = "glm5_next_text"):
    # Match production: vLLM registers built-in specs before the Ascend hook.
    register_all_kvcache_specs(None)
    config = _make_config(model_type=model_type)
    specs = _make_specs(main_head_size)
    groups = get_glm5_next_kv_cache_groups(config, specs)
    plan = get_glm5_next_kv_cache_config(config, groups, num_blocks=num_blocks)
    return config, groups, plan


@pytest.fixture(params=[True, False], ids=["glm-marker", "layout-capability"])
def v2_glm_cache_plan(request, monkeypatch):
    config, _, plan = _make_plan(model_type="glm5_next_text" if request.param else None)
    if not request.param:
        for group in plan.kv_cache_groups:
            spec = group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                group.kv_cache_spec = replace(
                    spec,
                    kv_cache_specs={
                        name: replace(layer_spec, model_version=None)
                        for name, layer_spec in spec.kv_cache_specs.items()
                    },
                )
    layers = _make_layers()
    config.compilation_config.static_forward_context = layers
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils.KVPPConfig, "from_vllm_config", lambda _: SimpleNamespace(size=1))
    return config, plan


@pytest.mark.parametrize(
    ("use_layerwise", "independent_layers"),
    [(None, None), (False, None), (True, None), (True, "all")],
    ids=["no-transfer", "non-layerwise", "layerwise", "independent"],
)
def test_v2_glm_unified_shared_slots_share_one_aligned_backing(
    monkeypatch, v2_glm_cache_plan, use_layerwise, independent_layers
):
    config, plan = v2_glm_cache_plan
    if use_layerwise is not None:
        extra_config = {"backend": "memcache", "use_layerwise": use_layerwise}
        if independent_layers is not None:
            extra_config["layerwise_independent_layers"] = independent_layers
        config.kv_transfer_config = SimpleNamespace(
            kv_connector="AscendStoreConnector", kv_connector_extra_config=extra_config
        )
    allocated_sizes = []
    allocate = attn_utils._allocate_int8_cache_tensor

    def record_allocate(size, alignment, device):
        allocated_sizes.append((size, alignment))
        return allocate(size, alignment, device)

    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", record_allocate)
    monkeypatch.setattr(
        attn_utils,
        "_allocate_kv_cache",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("GLM-Next must use unified_allocate_kv_cache")),
    )

    caches = attn_utils.allocate_kv_cache_main(plan, torch.device("cpu"), KVCacheLayout.LBNHC, [8, 2, 8])

    expected_backing_size = plan.num_blocks * get_glm5_next_pool_bytes_per_block(plan.kv_cache_groups)
    assert allocated_sizes == [(expected_backing_size, 2 * 1024 * 1024)]
    assert set(caches) == {MAIN, INDEXER, STATE, MAMBA}

    (main_k,) = caches[MAIN]
    conv, ssm = caches[MAMBA]
    (idx_k,) = caches[INDEXER]
    (tail,) = caches[STATE]

    storages = {t.untyped_storage().data_ptr() for t in (main_k, conv, ssm, idx_k, tail)}
    assert len(storages) == 1
    assert main_k.data_ptr() % (2 * 1024 * 1024) == 0
    assert main_k.data_ptr() == conv.data_ptr()
    assert idx_k.data_ptr() == tail.data_ptr()
    assert idx_k.data_ptr() - main_k.data_ptr() == plan.kv_cache_tensors[1].offset
    assert main_k.shape == (3, 8, 1, 4)
    assert idx_k.shape == (3, 4, 1, 4)
    assert tail.shape == (3, 2, 2)

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import (
        _certified_shared_slots,
        _disjoint_buffer_owners,
    )

    certified = _certified_shared_slots(plan, caches)
    assert set(certified) == {MAIN, MAMBA, INDEXER, STATE}
    assert certified[MAIN].base == main_k.data_ptr()
    assert certified[INDEXER].base == idx_k.data_ptr()
    assert _disjoint_buffer_owners(caches, certified) == {MAIN, MAMBA, INDEXER, STATE}


@pytest.mark.parametrize(
    ("descriptor_changes", "match"),
    [
        ({"offset": -1}, "exceeds its backing allocation"),
        ({"block_stride": 1}, "exceeds its backing allocation"),
        ({"size": 1}, "share one backing allocation"),
        ({"layers": []}, "model.layers.1.attn"),
    ],
)
def test_v2_glm_unified_shared_slots_reject_invalid_geometry(v2_glm_cache_plan, descriptor_changes, match):
    _, plan = v2_glm_cache_plan
    plan.kv_cache_tensors[0] = replace(plan.kv_cache_tensors[0], **descriptor_changes)

    with pytest.raises((ValueError, KeyError), match=match):
        attn_utils.allocate_kv_cache_main(plan, torch.device("cpu"), KVCacheLayout.LBNHC, [8, 2, 8])


@pytest.mark.parametrize("kernel_size", [4, 8])
def test_glm_fp8_indexer_keys_and_scales_share_padded_pages_without_overlapping(monkeypatch, kernel_size, tmp_path):
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader, request_manager_blocks

    config = _make_config()
    specs = _make_specs()
    specs[INDEXER] = replace(
        specs[INDEXER],
        head_size=128,
        dtype=torch.float8_e4m3fn,
        scale_dim=1,
        scale_dtype=torch.float32,
        page_size_padded=640,
    )
    register_all_kvcache_specs(None)
    groups = get_glm5_next_kv_cache_groups(config, specs)
    plan = get_glm5_next_kv_cache_config(config, groups, num_blocks=3)
    layers = _make_layers()
    config.compilation_config.static_forward_context = layers
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils.KVPPConfig, "from_vllm_config", lambda _: SimpleNamespace(size=1))

    caches = attn_utils.allocate_kv_cache_main(plan, torch.device("cpu"), KVCacheLayout.LBNHC, [kernel_size, 2, 8])
    key, scale = caches[INDEXER]
    descriptor = next(d for d in plan.kv_cache_tensors if INDEXER in get_kv_cache_tensor_layers(d))
    page_bytes = descriptor.block_stride
    rows = kernel_size // 2
    assert key.shape == (3 * 8 // kernel_size, rows, 1, 128)
    assert scale.shape == (3 * 8 // kernel_size, rows, 1, 1)
    assert key.dtype == torch.float8_e4m3fn and scale.dtype == torch.float32
    assert key.stride(0) == scale.stride(0) * scale.element_size() == page_bytes // (8 // kernel_size)
    assert scale.data_ptr() - key.data_ptr() == rows * 128
    key[1].view(torch.uint8).fill_(23)
    scale[2].fill_(7)
    assert torch.count_nonzero(key[2].view(torch.uint8)) == 0
    assert torch.count_nonzero(scale[:2]) == 0
    assert torch.all(key[1].view(torch.uint8) == 23)

    # The group table holds manager IDs. Verify the dump against the bound scale view.
    planned_indexer_spec = groups[0].kv_cache_spec.kv_cache_specs[INDEXER]
    group = AttentionGroup(AscendIndexerKPoolBackend, [INDEXER], planned_indexer_spec, 0)
    runner = SimpleNamespace(
        kv_cache_config=plan,
        kv_caches={INDEXER: scale},
        kernel_block_sizes=[kernel_size],
        attn_groups=[[group]],
        requests={"r": SimpleNamespace(block_ids=([1],))},
    )
    for page, row in enumerate(scale):
        row.fill_(page)
    reader = KvCacheReader(runner)
    manager_rows = request_manager_blocks(runner, "r")
    (snap,) = reader.iter_request_snapshots(req_id="r", manager_block_ids_by_group=manager_rows, out_dir=tmp_path)
    expected = [2, 3] if kernel_size == 4 else [1]
    assert snap.payload["block_ids"] == expected
    assert snap.payload["tensor"][:, 0, 0, 0].tolist() == expected
    assert reader.estimate_dump_bytes(manager_block_ids_by_group=manager_rows) == snap.payload["tensor"].nbytes


def test_cann_tail_views_keep_interleaved_rows_and_shared_page_stride():
    _, groups, plan = _make_plan()
    backing = torch.zeros(plan.kv_cache_tensors[0].size, dtype=torch.int8)
    tail_spec = groups[1].kv_cache_spec.kv_cache_specs[STATE]
    idx_spec = groups[0].kv_cache_spec.kv_cache_specs[INDEXER]
    caches = attn_utils.create_kv_cache_runtime_views(
        plan,
        backing,
        [
            AttentionGroup(AscendIndexerKPoolBackend, [INDEXER], idx_spec, 0),
            AttentionGroup(AscendIndexerKPoolTailBackend, [STATE], tail_spec, 1),
        ],
        [8, 2],
        {},
    )
    (actual,) = caches[STATE]
    (idx_view,) = caches[INDEXER]
    descriptor = next(d for d in plan.kv_cache_tensors if STATE in get_kv_cache_tensor_layers(d))
    assert actual.shape == (plan.num_blocks, 2, 2)
    assert actual.data_ptr() == idx_view.data_ptr() == backing.data_ptr() + descriptor.offset
    assert actual.stride(0) * actual.element_size() == descriptor.block_stride
    actual[1, :, :1] = 5
    actual[1, :, 1:] = 7
    torch.testing.assert_close(actual[1], torch.tensor([[5, 7], [5, 7]], dtype=torch.float32))
    torch.testing.assert_close(actual[0], torch.zeros_like(actual[0]))
    torch.testing.assert_close(actual[2], torch.zeros_like(actual[2]))


def test_speculative_tail_view_preserves_all_nine_physical_rows():
    spec = AscendIndexerKPoolTailSpec(
        block_size=4,
        ring_capacity=9,
        sliding_window=4,
        compress_ratio=4,
        num_kv_heads=1,
        head_size=2,
        dtype=torch.float32,
        page_size_padded=256,
    )
    raw = torch.zeros(3 * spec.page_size_bytes, dtype=torch.int8)
    cfg = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[
            KVCacheTensor(
                size=3 * spec.page_size_bytes,
                layers=[STATE],
                offset=0,
                layer_stride=0,
                block_stride=spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[STATE], kv_cache_spec=spec)],
    )
    (view,) = attn_utils.create_kv_cache_runtime_views(
        cfg,
        raw,
        [AttentionGroup(AscendIndexerKPoolTailBackend, [STATE], spec, 0)],
        [4],
        {},
    )[STATE]
    assert view.shape == (3, 9, 4)
    assert view.stride() == (64, 4, 1)
    view[1, 8].fill_(7)
    torch.testing.assert_close(raw.view(torch.float32)[96:100], torch.full((4,), 7.0))
    assert not torch.count_nonzero(view[0])
    assert not torch.count_nonzero(view[2])


def test_padded_page_layout_rejected_without_tail_caches():
    # A standalone MTP runner has the same attention specs but no recurrent
    # state caches, so no state view needs the padded page stride.
    specs = {name: spec for name, spec in _make_specs().items() if not isinstance(spec, MambaSpec)}
    assert not requires_padded_page_layout(specs.values())


def test_padded_page_layout_rejected_for_packed_hybrid_pool():
    # Other hybrid models pad Mamba pages to the attention page size
    # (``cache_config.mamba_page_size_padded``) but keep the packed contiguous
    # state layout, so they must not take the shared padded page path.
    specs = [
        AscendMLAAttentionSpec(
            block_size=8,
            num_kv_heads=1,
            head_size=4,
            dtype=torch.bfloat16,
        ),
        MambaSpec(
            block_size=8,
            shapes=((2, 2), (1, 2, 2)),
            dtypes=(torch.bfloat16, torch.float32),
            page_size_padded=64,
        ),
    ]
    assert not requires_padded_page_layout(specs)
