# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for GLM-Next unified pooled cache views."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.indexer_kpool import AscendIndexerKPoolBackend, AscendIndexerKPoolTailBackend
from vllm_ascend.attention.sfa_v1 import AscendSFABackend
from vllm_ascend.core.kv_cache_compat import SlidingWindowSpec
from vllm_ascend.core.kv_cache_interface import (
    AscendIndexerKPoolTailSpec,
    AscendMLAAttentionSpec,
    requires_padded_page_layout,
)
from vllm_ascend.core.single_type_kv_cache_manager import AscendCircularBufferManager
from vllm_ascend.models.glm5next.cache_config import (
    get_glm5_next_kv_cache_config,
    get_glm5_next_kv_cache_groups,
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
            max_dcp_size=1,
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


def _layer_configs(specs):
    return {
        name: MambaManager.layer_config(spec)
        if isinstance(spec, MambaSpec)
        else AscendCircularBufferManager.layer_config(spec)
        if isinstance(spec, AscendIndexerKPoolTailSpec)
        else FullAttentionManager.layer_config(spec)
        for name, spec in specs.items()
    }


def _make_plan(num_blocks=3, main_head_size=4, model_type: str | None = "glm5_next_text"):
    config = _make_config(model_type=model_type)
    specs = _make_specs(main_head_size)
    groups = get_glm5_next_kv_cache_groups(config, _layer_configs(specs))
    plan = get_glm5_next_kv_cache_config(config, groups, num_blocks=num_blocks)
    return config, groups, plan


def test_v2_glm_unified_shared_slots_share_one_aligned_backing(monkeypatch):
    _, _, plan = _make_plan()
    config = _make_config()
    config.kv_transfer_config = SimpleNamespace(
        kv_connector="AscendStoreConnector",
        kv_connector_extra_config={"backend": "memcache", "use_layerwise": False},
    )
    layers = _make_layers()
    config.compilation_config.static_forward_context = layers
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)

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

    expected_backing_size = plan.kv_cache_tensors[0].size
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
    idx_descriptor = next(d for d in plan.kv_cache_tensors if INDEXER in get_kv_cache_tensor_layers(d))
    assert all(d.layer_stride == plan.num_blocks * d.block_stride > 0 for d in plan.kv_cache_tensors)
    assert idx_k.data_ptr() - main_k.data_ptr() == idx_descriptor.offset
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
    groups = get_glm5_next_kv_cache_groups(config, _layer_configs(specs))
    plan = get_glm5_next_kv_cache_config(config, groups, num_blocks=3)
    layers = _make_layers()
    config.compilation_config.static_forward_context = layers
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)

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
    planned_indexer_spec = groups[0].kv_cache_specs[INDEXER]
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


def test_native_hisparse_binds_split_bf16_dspark_views_without_kpool():
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheTensor, SparseCacheRole
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
    from vllm_ascend.core.kv_cache_config_builder import _DSparkKVCacheGroup
    from vllm_ascend.hisparse.binding import prepare_hisparse_cache_views

    draft = SlidingWindowSpec(block_size=128, num_kv_heads=8, head_size=64, dtype=torch.bfloat16, sliding_window=2048)
    indexer = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        cache_role=SparseCacheRole.INDEXER,
    )
    draft_names = ("draft.0", "draft.1")
    groups = [
        KVCacheGroup.from_layers({INDEXER: FullAttentionManager.layer_config(indexer)}),
        _DSparkKVCacheGroup.from_layers(
            {name: DFlashSlidingWindowManager.layer_config(draft, sliding_window=2048) for name in draft_names},
            draft_prefix_only=True,
        ),
    ]
    draft_offset = indexer.page_size_bytes + 256
    page_bytes = draft.page_size_bytes
    stride_bytes = draft_offset + len(draft_names) * page_bytes + 256
    slab = torch.zeros(2 * stride_bytes, dtype=torch.int8)
    config = KVCacheConfig(
        num_blocks=2,
        kv_cache_groups=groups,
        kv_cache_tensors=[
            KVCacheTensor(slab.numel(), [INDEXER], indexer.page_size_bytes, stride_bytes),
            KVCacheTensor(slab.numel(), list(draft_names), page_bytes, stride_bytes, offset=draft_offset),
        ],
    )
    caches = allocate_kv_cache(config, slab.device, KVCacheLayout.BLHNC, allocate=lambda _: slab)
    indexer_view = caches[INDEXER]
    layer = SimpleNamespace(get_attn_backend=lambda: AscendFlashAttentionBackend)
    prepare_hisparse_cache_views(config, caches, dict.fromkeys(draft_names, layer))

    assert caches[INDEXER] is indexer_view
    expected = torch.zeros_like(slab.view(torch.bfloat16))
    for layer_index, name in enumerate(draft_names):
        key, value = caches[name]
        assert key.shape == value.shape == (2, 128, 8, 64)
        assert key.dtype == value.dtype == torch.bfloat16
        assert key.stride() == value.stride() == (stride_bytes // 2, 512, 64, 1)
        component_size = page_bytes // 4
        offset = (draft_offset + layer_index * page_bytes) // 2
        block = 1 - layer_index
        key_offset = offset + block * (stride_bytes // 2)
        value_offset = key_offset + component_size
        key[block].fill_(1 + 2 * layer_index)
        value[block].fill_(2 + 2 * layer_index)
        expected[key_offset:value_offset] = 1 + 2 * layer_index
        expected[value_offset : value_offset + component_size] = 2 + 2 * layer_index
    torch.testing.assert_close(slab.view(torch.bfloat16), expected, rtol=0, atol=0)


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


def test_native_hisparse_preserves_core_expansion_with_dspark():
    from vllm.config.attention import HiSparseConfig
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager
    from vllm.v1.hisparse.layout import get_hisparse_kv_cache_groups, get_hisparse_page_layer_configs
    from vllm.v1.kv_cache_interface import KVCacheGroupRole, SparseCacheRole

    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
    from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
    from vllm_ascend.hisparse.binding import _validate_indexer_spec

    config = _make_config()
    config.model_config.supports_kv_cache_grouping = False
    config.model_config.hf_text_config = SimpleNamespace(index_topk=2048)
    config.attention_config = SimpleNamespace(hisparse_config=HiSparseConfig())
    config.cache_config.kv_cache_layout = None
    config.speculative_config = SimpleNamespace(
        method="dspark", num_speculative_tokens=5, max_num_new_slots_for_drafting=0
    )
    indexer = AscendSFAIndexerCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        cache_role=SparseCacheRole.INDEXER,
        scale_dim=1,
        scale_dtype=torch.float32,
        cache_sparse_li_c8=True,
    )
    main = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=656,
        dtype=torch.float8_e4m3fn,
        cache_role=SparseCacheRole.SPARSE,
    )
    draft = SlidingWindowSpec(block_size=128, num_kv_heads=8, head_size=64, dtype=torch.bfloat16, sliding_window=2048)
    layers = {
        MAIN: FullAttentionManager.layer_config(main),
        INDEXER: FullAttentionManager.layer_config(indexer),
    }
    layers.update(get_hisparse_page_layer_configs(config, layers))
    layers["draft"] = replace(DFlashSlidingWindowManager.layer_config(draft, sliding_window=2048), is_draft=True)

    core_groups = get_hisparse_kv_cache_groups(config, layers)
    core_indexer = next(group for group in core_groups if group.role is KVCacheGroupRole.HISPARSE_INDEXER)
    assert core_indexer.block_size > indexer.block_size

    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(config, layers, resolve_dcp_interleave=False)
    native_indexer = next(group for group in groups if group.role is KVCacheGroupRole.HISPARSE_INDEXER)
    assert native_indexer.block_size == core_indexer.block_size
    assert native_indexer.kv_cache_specs == core_indexer.kv_cache_specs
    assert native_indexer.kv_cache_specs[INDEXER].get_block_stride_alignment() % indexer.page_size_bytes == 0
    _validate_indexer_spec(native_indexer.kv_cache_specs[INDEXER])

    draft_group = next(group for group in groups if "draft" in group.layer_names)
    assert draft_group.draft_prefix_only
    assert draft_group.kv_cache_specs["draft"] == draft


@pytest.mark.parametrize(
    "indexer_dtype,scale_dtype,mla_head_size,draft_group_sizes,expected_stride",
    [
        pytest.param(torch.float8_e4m3fn, torch.float32, 656, (2, 1), 671_744, id="fp8-c8"),
        pytest.param(torch.int8, torch.float16, 656, (2, 1), 671_744, id="int8-c8"),
        pytest.param(torch.bfloat16, torch.int8, 512, (3,), 786_432, id="bf16"),
    ],
)
def test_glm53_hisparse_dspark_chooses_draft_groups(
    monkeypatch, indexer_dtype, scale_dtype, mla_head_size, draft_group_sizes, expected_stride
):
    from vllm.config import KVTransferConfig
    from vllm.config.attention import HiSparseConfig
    from vllm.platforms import current_platform
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
    from vllm.v1.core.kv_cache_utils import BlockHash
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager
    from vllm.v1.hisparse.layout import get_hisparse_page_layer_configs
    from vllm.v1.kv_cache_interface import KVCacheGroupRole, SparseCacheRole, prefix_lookup_groups
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
    from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
    from vllm_ascend.hisparse.binding import align_hisparse_indexer_specs

    config = _make_config()
    config.model_config.supports_kv_cache_grouping = False
    config.model_config.architecture = "GlmMoeDsaForCausalLM"
    config.model_config.hf_config = config.model_config.hf_text_config = SimpleNamespace(
        model_type="glm_moe_dsa", index_topk=2048
    )
    config.model_config.max_model_len = 8192
    config.scheduler_config.max_num_seqs = 8
    config.cache_config.kv_cache_layout = "BLHNC"
    config.cache_config.get_resolved_kv_cache_layout = lambda: KVCacheLayout.BLHNC
    config.attention_config = SimpleNamespace(hisparse_config=HiSparseConfig())
    config.speculative_config = SimpleNamespace(
        method="dspark", num_speculative_tokens=5, max_num_new_slots_for_drafting=0
    )
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="HiSparseConnector", kv_role="kv_both", kv_connector_extra_config={"host_pool_gib": 8}
    )
    config.parallel_config.tensor_parallel_size = 8
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.world_size = 8
    config.parallel_config.distributed_executor_backend = "mp"
    config.parallel_config.nnodes_within_dp = 1
    monkeypatch.setattr(
        current_platform, "get_hisparse_backend_cls", lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend"
    )
    indexer = AscendSFAIndexerCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=indexer_dtype,
        cache_role=SparseCacheRole.INDEXER,
        scale_dim=int(indexer_dtype != torch.bfloat16),
        scale_dtype=scale_dtype,
        cache_sparse_li_c8=indexer_dtype != torch.bfloat16,
    )
    indexer = align_hisparse_indexer_specs({"indexer": indexer})["indexer"]
    mla = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=mla_head_size,
        dtype=indexer_dtype,
        cache_role=SparseCacheRole.SPARSE,
        block_stride_alignment=MultipleOf(16),
    )
    leaders = {0, 1, 2, *range(6, 78, 4)}
    layers = {
        f"mla.{i}": FullAttentionManager.layer_config(replace(mla, is_index_group_leader=i in leaders))
        for i in range(78)
    }
    layers.update({f"indexer.{i}": FullAttentionManager.layer_config(indexer) for i in sorted(leaders)})
    spec = SlidingWindowSpec(block_size=128, num_kv_heads=8, head_size=64, dtype=torch.bfloat16, sliding_window=2048)
    draft = replace(DFlashSlidingWindowManager.layer_config(spec, sliding_window=2048), is_draft=True)
    draft_names = [f"draft.{i}" for i in range(3)]
    layers.update(dict.fromkeys(draft_names, draft))

    builder = AscendKVCacheConfigBuilder()
    from vllm.v1.hisparse.layout import get_hisparse_layers

    on_layers = {**layers, **get_hisparse_page_layer_configs(config, get_hisparse_layers(layers))}
    baseline = DefaultKVCacheConfigBuilder().get_kv_cache_groups(config, on_layers)
    groups = builder.get_kv_cache_groups(config, on_layers, resolve_dcp_interleave=False)
    baseline_target = [group for group in baseline if set(group.layer_names).isdisjoint(draft_names)]
    actual_target = [group for group in groups if not group.draft_prefix_only]
    assert [group.kv_cache_specs for group in actual_target] == [group.kv_cache_specs for group in baseline_target]
    assert [group.block_size for group in actual_target] == [group.block_size for group in baseline_target]
    draft_groups = [group for group in groups if group.draft_prefix_only]
    assert [name for group in draft_groups for name in group.layer_names] == draft_names
    assert [len(group.layer_names) for group in draft_groups] == list(draft_group_sizes)
    assert [group.page_size_bytes for group in draft_groups] == [262_144 * size for size in draft_group_sizes]
    assert all(group.manager_cls is DFlashSlidingWindowManager for group in draft_groups)
    indexer_group = next(group for group in groups if group.role is KVCacheGroupRole.HISPARSE_INDEXER)
    assert indexer_group.block_size == 128
    if indexer.cache_sparse_li_c8:
        assert indexer_group.kv_cache_specs["indexer.0"].page_size_bytes == indexer.page_size_bytes

    placement = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=10_000)
    device_tensors = [tensor for tensor in placement.kv_cache_tensors if not tensor.host_resident]
    assert {tensor.block_stride for tensor in device_tensors} == {expected_stride}
    assert {tensor.size for tensor in device_tensors} == {placement.num_blocks * expected_stride}
    draft_tensors = [tensor for tensor in device_tensors if tensor.layers[0] in draft_names]
    assert [name for tensor in draft_tensors for name in tensor.layers] == draft_names
    assert [tensor.offset for tensor in draft_tensors] == [0] * len(draft_group_sizes)

    draft_lookups = [
        lookup for lookup in prefix_lookup_groups(groups) if lookup.manager_cls is DFlashSlidingWindowManager
    ]
    assert len(draft_lookups) == 1
    draft_lookup = draft_lookups[0]
    draft_group_ids = [idx for idx, group in enumerate(groups) if group.draft_prefix_only]
    assert draft_lookup.group_ids == draft_group_ids

    if indexer_dtype == torch.float8_e4m3fn:
        pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=128)
        prefix = SimpleNamespace(block_hashes=[BlockHash(b"first"), BlockHash(b"second")])
        draft_blocks = [pool.get_new_blocks(2) for _ in draft_lookup.group_ids]
        assert len({block.block_id for blocks in draft_blocks for block in blocks}) == 2 * len(draft_group_sizes)
        for group_id, blocks in zip(draft_lookup.group_ids, draft_blocks, strict=True):
            pool.cache_full_blocks(prefix, blocks, 0, 2, 128, group_id)

        def hit_length():
            _, tokens = DFlashSlidingWindowManager.find_longest_cache_hit(
                block_hashes=prefix.block_hashes,
                max_length=256,
                kv_cache_group_ids=draft_lookup.group_ids,
                block_pool=pool,
                block_size=128,
                manager_config=draft_lookup.manager_config,
                alignment_tokens=128,
                num_request_tokens=257,
            )
            return tokens

        assert hit_length() == 256
        pool.evict_blocks({draft_blocks[0][-1].block_id})
        assert hit_length() == 128

        # Preserve the existing GLM-5.3 FP8 fixture's HiSparse-off allocation check.
        config.attention_config.hisparse_config = None
        config.kv_transfer_config = None
        config.cache_config.kv_cache_layout = "LBNHC"
        config.cache_config.get_resolved_kv_cache_layout = lambda: KVCacheLayout.LBNHC
        off_groups = builder.get_kv_cache_groups(config, layers, resolve_dcp_interleave=False)
        assert len(off_groups) == 1
        assert off_groups[0].manager_cls is FullAttentionManager


@pytest.mark.parametrize(
    "target_head_sizes,baseline_is_split,split_stride_kib",
    [
        pytest.param((80, 80), False, 576, id="narrower-stride-costs-more"),
        pytest.param((64, 64, 64), True, 768, id="same-stride-saves-slots"),
        pytest.param((80, 80), True, 576, id="wider-stride-saves-device-bytes"),
    ],
)
def test_hisparse_dspark_evaluates_total_request_cost(target_head_sizes, baseline_is_split, split_stride_kib):
    from vllm.config.attention import HiSparseConfig
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheGroupRole, SparseCacheRole
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
    from vllm_ascend.hisparse import dspark

    config = _make_config()
    config.model_config.max_model_len = 128
    config.model_config.architecture = "GlmMoeDsaForCausalLM"
    config.attention_config = SimpleNamespace(hisparse_config=HiSparseConfig())
    config.kv_transfer_config = SimpleNamespace(kv_connector="HiSparseConnector")
    config.cache_config.kv_cache_layout = "BLHNC"
    config.cache_config.get_resolved_kv_cache_layout = lambda: KVCacheLayout.BLHNC
    spec = SlidingWindowSpec(block_size=128, num_kv_heads=8, head_size=64, dtype=torch.bfloat16, sliding_window=2048)
    draft = replace(DFlashSlidingWindowManager.layer_config(spec, sliding_window=2048), is_draft=True)
    draft_layers = {f"draft.{i}": draft for i in range(3)}
    indexer_spec = AscendSFAIndexerCacheSpec(
        block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, cache_role=SparseCacheRole.INDEXER
    )
    indexer_configs = {"indexer": FullAttentionManager.layer_config(indexer_spec)}
    indexer = KVCacheGroup.from_layers(indexer_configs, role=KVCacheGroupRole.HISPARSE_INDEXER)
    target_layers = {
        f"target.{i}": replace(draft, is_draft=False, spec=replace(spec, head_size=head_size))
        for i, head_size in enumerate(target_head_sizes)
    }
    target = KVCacheGroup.from_layers(target_layers)
    merged = [indexer, target, KVCacheGroup.from_layers(draft_layers)]
    split = [indexer, target, *(KVCacheGroup.from_layers({name: draft}) for name in draft_layers)]
    baseline = split if baseline_is_split else merged
    merged_bytes, merged_stride = dspark._hisparse_device_cost(config, merged)
    split_bytes, split_stride = dspark._hisparse_device_cost(config, split)
    assert merged_stride == 768 * 1024
    assert split_stride == split_stride_kib * 1024
    assert merged_bytes < split_bytes

    selected = dspark.select_hisparse_groups_for_dspark(
        config, {**indexer_configs, **target_layers, **draft_layers}, baseline
    )
    if baseline_is_split:
        assert selected == merged
        assert selected[0] is indexer
        assert selected[1] is target
    else:
        assert selected is baseline
