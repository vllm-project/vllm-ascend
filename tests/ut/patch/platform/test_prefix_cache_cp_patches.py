# SPDX-License-Identifier: Apache-2.0

import math
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import vllm.v1.core.kv_cache_planning as planning
from vllm.config import CacheConfig
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block_from_builder
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.request import RequestStatus

from vllm_ascend.core import kv_cache_config_builder
from vllm_ascend.core.kv_cache_config_builder import (
    AscendKVCacheConfigBuilder,
    _get_kimi_k3_dspark_mixed_kv_cache_groups,
)
from vllm_ascend.core.kv_cache_interface import (
    AscendIndexerKPoolTailSpec,
    AscendMLAAttentionSpec,
)
from vllm_ascend.core.single_type_kv_cache_manager import AscendCircularBufferManager
from vllm_ascend.models.deepseek_v4.cache_config import (
    _get_kv_cache_groups_uniform_groups,
    get_deepseek_v4_cache_layout,
    group_and_unify_kv_cache_specs,
    place_deepseek_v4_cache,
)
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import (
    AscendHybridKVCacheCoordinator,
)
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import (
    get_kv_cache_coordinator as _get_kv_cache_coordinator,
)


def get_kv_cache_coordinator(config, **kwargs):
    args = {
        "max_in_flight_tokens": kwargs["max_model_len"],
        "enable_kv_cache_events": False,
        "dcp_world_size": 1,
        "scheduler_block_size": math.lcm(*(group.block_size for group in config.kv_cache_groups)),
    }
    kwargs.pop("use_eagle", None)
    kwargs = args | kwargs
    return _get_kv_cache_coordinator(config, **kwargs)


def _native_manager(group, dcp, scheduler_block_size, enable_caching=True):
    from vllm.v1.core.single_type_kv_cache_manager import create_single_type_manager

    return create_single_type_manager(
        group,
        max_in_flight_tokens=4096,
        max_model_len=4096,
        block_pool=BlockPool(8, enable_caching, group.block_size),
        enable_caching=enable_caching,
        kv_cache_group_id=0,
        scheduler_block_size=scheduler_block_size,
        dcp_world_size=dcp,
    )


def test_packed_cache_reuses_global_capacity_and_records_recycled_state_pages():
    layer_configs = [
        FullAttentionManager.layer_config(
            AttentionSpec(block_size=32, num_kv_heads=1, head_size=16, dtype=torch.bfloat16)
        ),
        SlidingWindowManager.layer_config(
            AscendMLAAttentionSpec(
                block_size=32,
                num_kv_heads=1,
                head_size=544,
                dtype=torch.uint8,
                cache_dtype_str="a5_mxfp8_bf16_scale",
                model_version="deepseek_v41",
                alignment=None,
            ),
            sliding_window=128,
        ),
        AscendCircularBufferManager.layer_config(
            AttentionSpec(block_size=32, num_kv_heads=1, head_size=16, head_size_v=0, dtype=torch.float32)
        ),
    ]
    cfg = KVCacheConfig(
        num_blocks=9,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroup.from_layers({f"group{i}": lc}) for i, lc in enumerate(layer_configs)],
    )
    cfg.needs_kv_cache_zeroing = cfg.has_mamba_layers or cfg.has_mixed_precision_kv_cache
    assert cfg.needs_kv_cache_zeroing
    coordinator = get_kv_cache_coordinator(
        cfg,
        max_model_len=1024,
        enable_caching=False,
        scheduler_block_size=32,
        hash_block_size=32,
    )
    pool = coordinator.block_pool
    capacity = pool.get_num_free_blocks()
    # Switching from a long-context batch to window/state work must not strand
    # free pages. The shared upstream pool owns page liveness across groups.
    expected_ids = None
    for manager in coordinator.single_type_managers:
        blocks = manager.block_pool.get_new_blocks(capacity)
        ids = {block.block_id for block in blocks}
        if expected_ids is not None:
            assert ids == expected_ids
        expected_ids = ids
        manager.block_pool.free_blocks(blocks)
        assert pool.get_num_free_blocks() == capacity
    assert coordinator.single_type_managers[-1]._record_new_block_ids


@pytest.mark.parametrize("group_count", [1, 2])
def test_swa_only_replay_keeps_private_blocks_without_prefix_hits(group_count):
    spec = AscendMLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.bfloat16,
        model_version="deepseek_v41",
    )
    lc = SlidingWindowManager.layer_config(spec, sliding_window=32, bounded_replay=True)
    groups = [KVCacheGroup.from_layers({f"swa_{index}": lc}) for index in range(group_count)]
    cfg = KVCacheConfig(num_blocks=32, kv_cache_tensors=[], kv_cache_groups=groups)
    coordinator = get_kv_cache_coordinator(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        scheduler_block_size=16,
        hash_block_size=16,
    )
    free_blocks = coordinator.block_pool.get_num_free_blocks()
    for manager in coordinator.single_type_managers:
        assert not manager.enable_caching
        manager.allocate_new_blocks("request", 16, 16)
    assert coordinator.block_pool.get_num_free_blocks() == free_blocks - group_count
    request = SimpleNamespace(request_id="request")
    coordinator.free(request)
    assert coordinator.block_pool.get_num_free_blocks() == free_blocks
    assert coordinator.find_longest_cache_hit([b"a" * 32], 16) == (tuple([] for _ in groups), 0, 0)


@pytest.mark.parametrize("with_private_tail", [False, True])
def test_disabled_prefix_cache_preserves_private_tail_allocation(with_private_tail):
    full = AttentionSpec(block_size=4480, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    groups = [KVCacheGroup.from_layers({"full": FullAttentionManager.layer_config(full)})]
    if with_private_tail:
        tail = AscendIndexerKPoolTailSpec(
            block_size=4,
            ring_capacity=9,
            compress_ratio=4,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.float32,
        )
        groups.append(KVCacheGroup.from_layers({"tail": AscendCircularBufferManager.layer_config(tail)}))
    cfg = KVCacheConfig(num_blocks=32, kv_cache_tensors=[], kv_cache_groups=groups)
    scheduler_size, hash_size = resolve_kv_cache_block_sizes(
        cfg,
        SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="glm_moe_dsa")),
            cache_config=SimpleNamespace(
                enable_prefix_caching=False, block_size=full.block_size, prefix_match_unit=None
            ),
            kv_transfer_config=None,
            parallel_config=SimpleNamespace(decode_context_parallel_size=1, max_dcp_size=1),
        ),
    )
    # The physical nine-row ring must not enlarge logical scheduling units.
    assert scheduler_size == hash_size == full.block_size
    coordinator = get_kv_cache_coordinator(
        cfg,
        max_model_len=16384,
        use_eagle=True,
        enable_caching=False,
        scheduler_block_size=scheduler_size,
        hash_block_size=hash_size,
    )
    pool = coordinator.block_pool
    free_blocks = pool.get_num_free_blocks()
    hashes = [b"a" * 32]
    for request_id in ("first", "repeat"):
        for manager in coordinator.single_type_managers:
            assert not manager.enable_caching
            manager.allocate_new_blocks(request_id, full.block_size, full.block_size)
            assert len(manager.req_to_blocks[request_id]) == 1
        assert pool.get_num_free_blocks() == free_blocks - len(groups)
        request = SimpleNamespace(
            request_id=request_id,
            block_hashes=hashes,
            num_prompt_tokens=full.block_size + 1,
            shared_prefix_boundary=None,
        )
        coordinator.cache_blocks(request, full.block_size)
        for manager in coordinator.single_type_managers:
            assert manager.req_to_blocks[request_id][0].block_hash is None
        coordinator.free(request)
        assert pool.get_num_free_blocks() == free_blocks
        hit_blocks, hit_tokens, uncached_tokens = coordinator.find_longest_cache_hit(hashes, full.block_size)
        assert hit_blocks == tuple([] for _ in groups)
        assert hit_tokens == uncached_tokens == 0


@pytest.mark.parametrize("scheduler_size", [16, 32])
@pytest.mark.parametrize("ring_capacity", [4, 9])
def test_real_tail_coordinator_preserves_prefix_hit_and_private_lifecycle(scheduler_size, ring_capacity):
    full = AttentionSpec(block_size=scheduler_size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    tail = AscendIndexerKPoolTailSpec(
        block_size=4,
        ring_capacity=ring_capacity,
        compress_ratio=4,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )
    cfg = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"full": FullAttentionManager.layer_config(full)}),
            KVCacheGroup.from_layers({"tail": AscendCircularBufferManager.layer_config(tail)}),
        ],
    )
    config = _make_vllm_config(enable_prefix_caching=True, dcp=1, prefix_match_unit=16)
    if scheduler_size == 32:
        # vLLM #68934 rejects a finer explicit unit for whole-block hits.
        with pytest.raises(ValueError, match="prefix-cache hits.*scheduler block size"):
            resolve_kv_cache_block_sizes(cfg, config)
        config.cache_config.prefix_match_unit = None
    resolved_scheduler_size, hash_size = resolve_kv_cache_block_sizes(cfg, config)
    assert resolved_scheduler_size == scheduler_size
    coordinator = AscendHybridKVCacheCoordinator(
        cfg,
        max_model_len=4096,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        hash_block_size=hash_size,
        scheduler_block_size=resolved_scheduler_size,
        max_in_flight_tokens=64,
    )
    full_mgr, tail_mgr = coordinator.single_type_managers
    assert isinstance(tail_mgr, AscendCircularBufferManager)
    assert len(coordinator.attention_groups) == 1
    full_mgr.allocate_new_blocks("old", 64, 64)
    tail_mgr.allocate_new_blocks("old", 64, 64)
    hashes = [bytes([i + 1]) * 32 for i in range(64 // hash_size)]
    request = SimpleNamespace(request_id="old", block_hashes=hashes, num_prompt_tokens=65, shared_prefix_boundary=None)
    # Exercise the real coordinator, including main's replay_boundary keyword.
    coordinator.cache_blocks(request, 64)
    assert full_mgr.cache_hit_alignment_tokens == scheduler_size
    assert tail_mgr.cache_hit_alignment_tokens == scheduler_size
    assert tail_mgr.req_to_blocks["old"][0].block_hash is None
    coordinator.free(request)
    result = coordinator.find_longest_cache_hit(hashes, 64)
    assert result[1] == 64
    assert len(result[0]) == 2
    assert len(result[0][0]) == 64 // scheduler_size
    assert result[0][1] == []
    tail_mgr.allocate_external_computed_blocks("new", 64, 0)
    assert len(tail_mgr.req_to_blocks["new"]) == 1
    coordinator.free(SimpleNamespace(request_id="new"))


def _make_kv_cache_tensor(size: int, layer_names: list[str]) -> KVCacheTensor:
    """Build a KVCacheTensor; vLLM #51718 renamed shared_by -> layers on main."""
    return KVCacheTensor(size=size, layers=layer_names, layer_stride=0, block_stride=0, offset=0)


@pytest.mark.parametrize("dcp", [1, 2])
def test_glm_speculative_tail_preserves_main_and_mamba_scheduler_boundaries(dcp):
    full = AttentionSpec(block_size=4480, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    tail = AscendIndexerKPoolTailSpec(
        block_size=4,
        ring_capacity=9,
        compress_ratio=4,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )
    mamba = MambaSpec(block_size=4480, shapes=((1,),), dtypes=(torch.float32,))
    cfg = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"full": FullAttentionManager.layer_config(full)}),
            KVCacheGroup.from_layers({"tail": AscendCircularBufferManager.layer_config(tail)}),
            KVCacheGroup.from_layers({"mamba": MambaManager.layer_config(mamba, enable_prefix_caching=True)}),
        ],
    )
    scheduler_size, hash_size = resolve_kv_cache_block_sizes(
        cfg, _make_vllm_config(enable_prefix_caching=True, dcp=dcp)
    )
    assert (scheduler_size, hash_size) == (4480 * dcp, 4480)
    coordinator = AscendHybridKVCacheCoordinator(
        cfg,
        max_model_len=131072,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=dcp,
        hash_block_size=hash_size,
        scheduler_block_size=scheduler_size,
        max_in_flight_tokens=4480,
    )
    assert coordinator._cache_hit_alignment_tokens == 4480


def test_partial_hash_alignment_reaches_real_managers_and_cached_blocks():
    layer_configs = [
        FullAttentionManager.layer_config(
            AttentionSpec(block_size=32, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
        ),
        MambaManager.layer_config(
            MambaSpec(block_size=64, shapes=((1,),), dtypes=(torch.float32,)),
            enable_prefix_caching=True,
        ),
        SlidingWindowManager.layer_config(
            MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.bfloat16),
            sliding_window=16,
        ),
        AscendCircularBufferManager.layer_config(
            AscendIndexerKPoolTailSpec(
                block_size=4,
                ring_capacity=4,
                compress_ratio=4,
                num_kv_heads=1,
                head_size=8,
                dtype=torch.float32,
            )
        ),
    ]
    cfg = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroup.from_layers({str(index): lc}) for index, lc in enumerate(layer_configs)],
    )
    coordinator = AscendHybridKVCacheCoordinator(
        cfg,
        max_model_len=4096,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        hash_block_size=16,
        scheduler_block_size=64,
        max_in_flight_tokens=64,
    )
    assert coordinator.enable_partial_hash_hits
    assert coordinator._cache_hit_alignment_tokens == 16
    assert all(manager.cache_hit_alignment_tokens == 16 for manager in coordinator.single_type_managers)
    hashes = [bytes([index + 1]) * 32 for index in range(8)]
    request = SimpleNamespace(
        request_id="partial",
        block_hashes=hashes,
        num_prompt_tokens=129,
        shared_prefix_boundary=None,
        status=RequestStatus.RUNNING,
    )
    for manager in coordinator.single_type_managers:
        manager.allocate_new_blocks(request.request_id, 128, 128)
    coordinator.cache_blocks(request, 128)
    assert coordinator.single_type_managers[-1].req_to_blocks[request.request_id][0].block_hash is None
    coordinator.free(request)
    hit = coordinator.find_longest_cache_hit(hashes, 128)
    assert hit[1] == 128
    assert len(hit[0][0]) == 4
    assert hit[0][-1] == []
    # The 16-token SWA boundary lies inside the 64-token scheduler segment.
    # With the stale scheduler write-mask this first block is not cached.
    swa_hit = SlidingWindowManager.find_longest_cache_hit(
        block_hashes=hashes,
        max_length=16,
        kv_cache_group_ids=[2],
        block_pool=coordinator.block_pool,
        block_size=layer_configs[2].spec.block_size,
        manager_config=layer_configs[2].manager_config,
        alignment_tokens=16,
        dcp_world_size=1,
    )
    assert swa_hit[1] == 16
    assert len(swa_hit[0][0]) == 1


def _ratio_kwargs(ratio: int) -> dict[str, int]:
    """vLLM #51718 renamed compress_ratio to tokens_per_state on main."""
    return {"tokens_per_state": ratio}


def _make_kimi_k3_dspark_kv_cache_specs(
    *,
    block_size: int = 384,
    mamba_block_size: int | None = None,
    page_size: int = 488448,
    target_layer_count: int = 24,
    draft_layer_count: int = 5,
    mamba_layer_count: int = 69,
    draft_uses_mla: bool = False,
    draft_replication_size: int = 1,
) -> dict:
    target_mla = FullAttentionManager.layer_config(
        AscendMLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
            page_size_padded=page_size,
            cache_dtype_str="auto",
        )
    )
    if draft_uses_mla:
        draft_attention = KVCacheLayerConfig(
            FullAttentionManager.config(),
            AscendMLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
                page_size_padded=page_size,
                cache_dtype_str="auto",
            ),
            is_draft=True,
        )
    else:
        draft_spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.bfloat16,
            page_size_padded=page_size,
            dcp_sharded=draft_replication_size <= 1,
        )
        draft_attention = KVCacheLayerConfig(FullAttentionManager.config(), draft_spec, is_draft=True)
    mamba = MambaManager.layer_config(
        MambaSpec(
            block_size=mamba_block_size or block_size,
            shapes=((10, 2304), (6, 128, 128)),
            dtypes=(torch.bfloat16, torch.float32),
            page_size_padded=page_size,
        ),
        enable_prefix_caching=True,
        num_speculative_blocks=7,
    )
    configs = {
        f"language_model.model.layers.{layer_idx}.self_attn.attn": target_mla for layer_idx in range(target_layer_count)
    }
    configs.update(
        {f"model.layers.{layer_idx}.self_attn.attn": draft_attention for layer_idx in range(93, 93 + draft_layer_count)}
    )
    configs.update(
        {f"language_model.model.layers.{layer_idx}.self_attn": mamba for layer_idx in range(mamba_layer_count)}
    )
    return configs


def _make_deepseek_v4_kv_cache_config() -> KVCacheConfig:
    c4_spec = MLAAttentionSpec(
        block_size=128 * 4,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float16,
        **_ratio_kwargs(4),
        model_version="deepseek_v4",
    )
    c128_spec = MLAAttentionSpec(
        block_size=128 * 128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float16,
        **_ratio_kwargs(128),
        model_version="deepseek_v4",
    )
    return KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[
            _make_kv_cache_tensor(c4_spec.page_size_bytes * 10, ["c4_attn"]),
            _make_kv_cache_tensor(c128_spec.page_size_bytes * 10, ["c128_attn"]),
        ],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"c4_attn": FullAttentionManager.layer_config(c4_spec)}),
            KVCacheGroup.from_layers({"c128_attn": FullAttentionManager.layer_config(c128_spec)}),
        ],
    )


def _make_vllm_config(
    *,
    enable_prefix_caching: bool,
    dcp: int,
    block_size: int = 16,
    prefix_match_unit: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k3")),
        cache_config=SimpleNamespace(
            block_size=block_size,
            enable_prefix_caching=enable_prefix_caching,
            mamba_cache_mode="align",
            prefix_match_unit=prefix_match_unit,
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp,
            max_dcp_size=dcp,
        ),
        kv_transfer_config=None,
    )


def test_ascend_mla_page_size_includes_scale_storage() -> None:
    spec = AscendMLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        scale_dim=1,
        scale_dtype=torch.float16,
    )

    expected_page_size = 16 * (128 * 2 + 2)
    assert spec.unpadded_page_size_bytes == expected_page_size
    assert spec.real_page_size_bytes == expected_page_size
    assert spec.page_size_bytes == expected_page_size

    padded_spec = AscendMLAAttentionSpec(
        block_size=512,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        cache_dtype_str="fp8_ds_mla",
        page_size_padded=(512 // 4) * (128 * 2 + 2) + 128,
        model_version="deepseek_v4",
        scale_dim=1,
        scale_dtype=torch.float16,
        **_ratio_kwargs(4),
    )
    assert padded_spec.real_page_size_bytes == (512 // 4) * (128 * 2 + 2)
    assert padded_spec.page_size_bytes == padded_spec.page_size_padded


def test_deepseek_v4_groups_use_logical_sizes_and_full_attention_manager() -> None:
    c128_spec = MLAAttentionSpec(
        block_size=128 * 128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float16,
        **_ratio_kwargs(128),
        model_version="deepseek_v4",
    )
    c4_spec = MLAAttentionSpec(
        block_size=128 * 4,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float16,
        **_ratio_kwargs(4),
        model_version="deepseek_v4",
    )
    swa_spec = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float16,
    )

    grouped_configs = group_and_unify_kv_cache_specs(
        {
            "c128": FullAttentionManager.layer_config(c128_spec),
            "swa": SlidingWindowManager.layer_config(swa_spec, sliding_window=512),
            "c4": FullAttentionManager.layer_config(c4_spec),
        }
    )

    assert grouped_configs is not None
    groups = _get_kv_cache_groups_uniform_groups(grouped_configs)
    assert [group.block_size for group in groups[:2]] == [512, 16384]
    assert all(group.manager_cls is FullAttentionManager for group in groups[:2])


@pytest.mark.parametrize(
    ("block_size", "page_size", "draft_uses_mla"),
    [
        pytest.param(384, 488448, False, id="gqa-tp16"),
        pytest.param(768, 976896, False, id="gqa-tp8"),
        pytest.param(384, 488448, True, id="mla-tp16"),
    ],
)
def test_kimi_k3_dspark_uses_four_mixed_kv_groups(block_size, page_size, draft_uses_mla) -> None:
    groups = _get_kimi_k3_dspark_mixed_kv_cache_groups(
        _make_kimi_k3_dspark_kv_cache_specs(
            block_size=block_size,
            page_size=page_size,
            draft_uses_mla=draft_uses_mla,
        )
    )

    assert groups is not None
    assert [len(group.layer_names) for group in groups] == [29, 23, 23, 23]
    mixed_specs = groups[0].kv_cache_specs
    expected_mla_count = 29 if draft_uses_mla else 24
    assert sum(isinstance(spec, MLAAttentionSpec) for spec in mixed_specs.values()) == expected_mla_count
    assert groups[0].manager_cls is FullAttentionManager


def test_kimi_k3_gqa_mixed_groups_preserve_scheduler_and_mamba_contracts() -> None:
    groups = _get_kimi_k3_dspark_mixed_kv_cache_groups(_make_kimi_k3_dspark_kv_cache_specs())
    assert groups is not None
    max_model_len = 133120
    vllm_config = _make_vllm_config(enable_prefix_caching=True, dcp=1, block_size=384)
    worker_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )

    worker_config.needs_kv_cache_zeroing = worker_config.has_mamba_layers or worker_config.has_mixed_precision_kv_cache
    assert worker_config.has_mamba_layers
    assert worker_config.needs_kv_cache_zeroing
    worker_mamba_widths = {group.max_num_blocks_per_req(vllm_config, max_model_len) for group in groups[1:]}
    assert worker_mamba_widths == {354}

    scheduler_config = replace(worker_config, kv_cache_tensors=[])
    full_group, *mamba_groups = scheduler_config.kv_cache_groups
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    assert full_group.manager_cls is FullAttentionManager
    assert full_group.kv_cache_specs == groups[0].kv_cache_specs
    assert all(issubclass(group.manager_cls, MambaManager) for group in mamba_groups)
    assert all(isinstance(spec, MambaSpec) for group in mamba_groups for spec in group.kv_cache_specs.values())
    scheduler_mamba_widths = {group.max_num_blocks_per_req(vllm_config, max_model_len) for group in mamba_groups}
    assert scheduler_mamba_widths == worker_mamba_widths
    assert scheduler_config.needs_kv_cache_zeroing


def test_kimi_k3_gqa_mixed_groups_use_expected_physical_layout() -> None:
    groups = _get_kimi_k3_dspark_mixed_kv_cache_groups(_make_kimi_k3_dspark_kv_cache_specs())
    assert groups is not None
    page_size = 488448
    expected_num_blocks = 100
    available_memory = page_size * 29 * expected_num_blocks

    cache_config = CacheConfig(block_size=384)
    cache_config.kv_cache_layout = "LBHNC"
    vllm_config = SimpleNamespace(
        kv_transfer_config=None,
        cache_config=cache_config,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k3")),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    planned = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(
        vllm_config, groups, num_blocks=expected_num_blocks
    )
    tensors = planned.kv_cache_tensors

    assert planned.num_blocks == expected_num_blocks
    assert [len(tensor.layers) for tensor in tensors] == [24, 5, 23, 23, 23]
    assert tensors[0].layers + tensors[1].layers == groups[0].layer_names
    assert [tensor.layers for tensor in tensors[2:]] == [group.layer_names for group in groups[1:]]
    assert all(tensor.size == available_memory for tensor in tensors)
    assert all(tensor.block_stride == page_size for tensor in tensors)
    tuple_stride = page_size * expected_num_blocks
    assert all(tensor.layer_stride == tuple_stride for tensor in tensors)
    assert [tensor.offset for tensor in tensors] == [0, 24 * tuple_stride, 0, 0, 0]
    assert max(tensor.offset + len(tensor.layers) * tensor.layer_stride for tensor in tensors) == available_memory


def test_kimi_k3_none_mamba_uses_separate_scheduler_block_size() -> None:
    page_size = 940032
    configs = _make_kimi_k3_dspark_kv_cache_specs(block_size=768, page_size=page_size)
    for name, lc in list(configs.items()):
        if isinstance(lc.spec, MambaSpec):
            configs[name] = MambaManager.layer_config(
                replace(lc.spec, block_size=200000, shapes=((6, 4608), (12, 128, 128))),
                enable_prefix_caching=False,
                num_speculative_blocks=3,
            )
        elif name.startswith("model.layers."):
            configs[name] = replace(lc, spec=replace(lc.spec, num_kv_heads=2))
    groups = _get_kimi_k3_dspark_mixed_kv_cache_groups(configs)
    assert groups is not None
    assert [len(g.layer_names) for g in groups] == [29, 23, 23, 23]
    assert [g.block_size for g in groups] == [768, 200000, 200000, 200000]
    config = _make_vllm_config(enable_prefix_caching=False, dcp=1, block_size=768)
    config.cache_config.mamba_cache_mode = "none"
    assert {g.max_num_blocks_per_req(config, 200000) for g in groups[1:]} == {4}


def test_kimi_k3_mixed_attention_still_requires_same_block_size() -> None:
    configs = _make_kimi_k3_dspark_kv_cache_specs()
    assert _get_kimi_k3_dspark_mixed_kv_cache_groups(configs) is not None
    name = "model.layers.93.self_attn.attn"
    configs[name] = replace(configs[name], spec=replace(configs[name].spec, block_size=192))
    assert _get_kimi_k3_dspark_mixed_kv_cache_groups(configs) is None


def test_kimi_k3_gqa_mixed_grouping_falls_back_on_unrecognized_layer() -> None:
    configs = _make_kimi_k3_dspark_kv_cache_specs()
    configs["unrecognized.layer"] = next(iter(configs.values()))

    assert _get_kimi_k3_dspark_mixed_kv_cache_groups(configs) is None


def test_kimi_k3_dspark_group_count_is_derived_from_layer_ratio() -> None:
    groups = _get_kimi_k3_dspark_mixed_kv_cache_groups(
        _make_kimi_k3_dspark_kv_cache_specs(
            target_layer_count=20,
            draft_layer_count=4,
            mamba_layer_count=70,
        )
    )

    assert groups is not None
    assert [len(group.layer_names) for group in groups] == [24, 24, 23, 23]


def test_kimi_k3_dspark_mixed_grouping_falls_back_on_unaligned_pages() -> None:
    configs = _make_kimi_k3_dspark_kv_cache_specs()
    draft_layer = "model.layers.93.self_attn.attn"
    configs[draft_layer] = replace(
        configs[draft_layer], spec=replace(configs[draft_layer].spec, page_size_padded=976896)
    )

    assert _get_kimi_k3_dspark_mixed_kv_cache_groups(configs) is None


def test_deepseek_v4_main_restores_ascend_shared_tuple_planner(monkeypatch) -> None:
    kv_cache_config = _make_deepseek_v4_kv_cache_config()
    planned_tensor = _make_kv_cache_tensor(4096, ["c4_attn", "c128_attn"])
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(prefix_cache_retention_interval=None),
        model_config=SimpleNamespace(max_model_len=4096, hf_config=SimpleNamespace(model_type="deepseek_v4")),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, max_dcp_size=1),
        max_in_flight_tokens=1,
        attention_config=SimpleNamespace(hisparse_config=None),
        speculative_config=None,
        kv_transfer_config=None,
    )

    planned_config = KVCacheConfig(
        num_blocks=7, kv_cache_tensors=[planned_tensor], kv_cache_groups=kv_cache_config.kv_cache_groups
    )
    planner = MagicMock(return_value=planned_config)
    monkeypatch.setattr(kv_cache_config_builder, "place_deepseek_v4_cache", planner)

    builder = AscendKVCacheConfigBuilder()
    result = builder.get_kv_cache_config_from_groups(vllm_config, kv_cache_config.kv_cache_groups, num_blocks=7)

    planner.assert_called_once_with(vllm_config, kv_cache_config.kv_cache_groups, 7)
    assert result is planned_config
    assert result.num_blocks == 7
    assert result.kv_cache_tensors == [planned_tensor]

    needed_memory = planning._max_memory_usage_bytes_from_groups(
        builder,
        vllm_config,
        kv_cache_config.kv_cache_groups,
    )
    layout = get_deepseek_v4_cache_layout(kv_cache_config.kv_cache_groups)
    expected_memory = layout.pool_bytes_per_block * sum(
        group.max_allocated_blocks_per_request(vllm_config) for group in kv_cache_config.kv_cache_groups
    )
    assert needed_memory == expected_memory


def test_deepseek_v4_main_planner_uses_shared_backing_geometry() -> None:
    kv_cache_config = _make_deepseek_v4_kv_cache_config()
    groups = kv_cache_config.kv_cache_groups
    page_size = next(iter(groups[0].kv_cache_specs.values())).page_size_bytes
    assert all({spec.page_size_bytes for spec in group.kv_cache_specs.values()} == {page_size} for group in groups)
    expected_num_blocks = 7
    available_memory = page_size * expected_num_blocks

    vllm_config = SimpleNamespace(cache_config=SimpleNamespace(prefix_cache_retention_interval=4096))
    planned = place_deepseek_v4_cache(vllm_config, groups, num_blocks=expected_num_blocks)
    tensors = planned.kv_cache_tensors

    assert planned.num_blocks == expected_num_blocks
    assert planned.prefix_cache_retention_interval == 4096
    assert planned.kv_cache_groups == groups
    assert [tensor.layers for tensor in tensors] == [["c4_attn"], ["c128_attn"]]
    assert {tensor.size for tensor in tensors} == {available_memory}
    for tensor in tensors:
        assert tensor.offset == 0
        assert tensor.layer_stride == available_memory
        assert tensor.block_stride == page_size


def test_deepseek_v4_main_rank_replan_preserves_num_blocks() -> None:
    small_page_spec = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float16,
        **_ratio_kwargs(4),
        model_version="deepseek_v4",
    )
    large_page_spec = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float16,
        **_ratio_kwargs(4),
        model_version="deepseek_v4",
    )
    native_groups = [
        KVCacheGroup.from_layers(
            {
                "small_attn": FullAttentionManager.layer_config(small_page_spec),
                "large_attn": FullAttentionManager.layer_config(large_page_spec),
                "mtp_attn": FullAttentionManager.layer_config(large_page_spec),
            }
        )
    ]
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v4")),
        attention_config=SimpleNamespace(hisparse_config=None),
        speculative_config=None,
        kv_transfer_config=None,
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            # Both supported lanes (#57169) resolve the KV cache layout when
            # computing the pool bytes per block.
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
        ),
    )
    live_module = planning
    expected_num_blocks = 7
    builder = AscendKVCacheConfigBuilder()
    ascend_bytes_per_block = _pool_bytes_per_block_from_builder(builder, vllm_config, native_groups)
    upstream_bytes_per_block = live_module._pool_bytes_per_block(vllm_config, native_groups)
    assert ascend_bytes_per_block == 2 * (small_page_spec.page_size_bytes + large_page_spec.page_size_bytes)
    replanned_config = builder.get_kv_cache_config_from_groups(vllm_config, native_groups, expected_num_blocks)
    assert ascend_bytes_per_block != upstream_bytes_per_block

    assert replanned_config.num_blocks == expected_num_blocks
    tuple_stride = (small_page_spec.page_size_bytes + large_page_spec.page_size_bytes) * expected_num_blocks
    backing_size = tuple_stride * 2
    tensors_by_layers = {tuple(tensor.layers): tensor for tensor in replanned_config.kv_cache_tensors}
    assert set(tensors_by_layers) == {("small_attn",), ("large_attn",), ("mtp_attn",)}
    assert {tensor.size for tensor in tensors_by_layers.values()} == {backing_size}

    small_tensor = tensors_by_layers[("small_attn",)]
    assert small_tensor.offset == 0
    assert small_tensor.layer_stride == tuple_stride
    assert small_tensor.block_stride == small_page_spec.page_size_bytes

    large_page_offset = small_page_spec.page_size_bytes * expected_num_blocks
    large_tensor = tensors_by_layers[("large_attn",)]
    assert large_tensor.offset == large_page_offset
    assert large_tensor.layer_stride == tuple_stride
    assert large_tensor.block_stride == large_page_spec.page_size_bytes

    mtp_tensor = tensors_by_layers[("mtp_attn",)]
    assert mtp_tensor.offset == tuple_stride + large_page_offset
    assert mtp_tensor.layer_stride == 0
    assert mtp_tensor.block_stride == large_page_spec.page_size_bytes


def test_deepseek_v4_admission_matches_generic_divisor_accounting() -> None:
    """DSV4 admission must use the divisor the planner materializes with.

    The generic planner scales the builder's shared-tuple divisor by the same
    page counts the tensors are laid out with. They have to agree, otherwise
    Core derives `num_blocks` from one divisor while the tensors are laid out
    with another.
    """
    c4_spec = MLAAttentionSpec(
        block_size=128 * 4,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float16,
        **_ratio_kwargs(4),
        model_version="deepseek_v4",
    )
    c128_spec = MLAAttentionSpec(
        block_size=128 * 128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float16,
        **_ratio_kwargs(128),
        model_version="deepseek_v4",
    )
    mtp_name = "mtp.layers.0.self_attn"
    kv_cache_groups = [
        KVCacheGroup.from_layers({"c4_attn": FullAttentionManager.layer_config(c4_spec)}),
        KVCacheGroup.from_layers(
            {
                "c128_attn": FullAttentionManager.layer_config(c128_spec),
                mtp_name: FullAttentionManager.layer_config(c128_spec),
            }
        ),
    ]
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
        ),
        model_config=SimpleNamespace(
            max_model_len=4096,
            hf_config=SimpleNamespace(model_type="deepseek_v4"),
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, max_dcp_size=1),
        max_in_flight_tokens=1,
        attention_config=SimpleNamespace(hisparse_config=None),
    )

    builder = AscendKVCacheConfigBuilder()
    generic_bytes = planning._max_memory_usage_bytes_from_groups(
        builder,
        vllm_config,
        kv_cache_groups,
    )
    layout = get_deepseek_v4_cache_layout(kv_cache_groups)
    expected_bytes = layout.pool_bytes_per_block * sum(
        group.max_allocated_blocks_per_request(vllm_config) for group in kv_cache_groups
    )

    assert generic_bytes == expected_bytes


def test_get_kv_cache_coordinator_uses_ascend_for_deepseek_v4(monkeypatch) -> None:
    sentinel = object()
    kv_cache_config = _make_deepseek_v4_kv_cache_config()

    def _fake_orig(*args, **kwargs):
        raise AssertionError("DeepSeek V4 should use AscendHybridKVCacheCoordinator")

    def _fake_ascend_coordinator(*args, **kwargs):
        return sentinel

    from vllm.v1.core import kv_cache_coordinator

    assert kv_cache_coordinator.HybridKVCacheCoordinator is AscendHybridKVCacheCoordinator
    monkeypatch.setattr(kv_cache_coordinator, "HybridKVCacheCoordinator", _fake_ascend_coordinator)

    coordinator = get_kv_cache_coordinator(
        kv_cache_config,
        max_model_len=1024,
        max_in_flight_tokens=1024,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        hash_block_size=128,
    )

    assert coordinator is sentinel


@pytest.mark.parametrize("dcp", [1, 2, 8])
def test_native_replicated_draft_owns_separate_group_and_block_span(dcp):
    layers = _make_kimi_k3_dspark_kv_cache_specs(draft_replication_size=2)
    assert _get_kimi_k3_dspark_mixed_kv_cache_groups(layers) is None
    groups = planning._get_kv_cache_groups_uniform_page_size(layers)
    assert any(
        not g.dcp_sharded
        and g.manager_cls is FullAttentionManager
        and all(type(spec) is AttentionSpec for spec in g.kv_cache_specs.values())
        for g in groups
    )
    config = _make_vllm_config(enable_prefix_caching=True, dcp=dcp, block_size=384)
    cache = KVCacheConfig(num_blocks=100, kv_cache_tensors=[], kv_cache_groups=groups)
    scheduler, hashed = resolve_kv_cache_block_sizes(cache, config)
    assert scheduler == 384 * dcp
    assert hashed == 384
    for group in groups:
        expected = group.block_size * (dcp if group.dcp_sharded else 1)
        assert _native_manager(group, dcp, scheduler).block_size == expected


@pytest.mark.parametrize("dcp", [1, 2, 8])
@pytest.mark.parametrize("layout", ["LBHNC", "BLHNC"])
@pytest.mark.parametrize("num_blocks_override", [None, 5])
def test_native_draft_physical_pool_cannot_overwrite_target_or_state(dcp, layout, num_blocks_override):
    from vllm.config import CacheConfig

    target = AscendMLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    draft = AttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.bfloat16,
        page_size_padded=target.page_size_bytes,
        dcp_sharded=False,
    )
    state = MambaSpec(
        block_size=4,
        shapes=((1,),),
        dtypes=(torch.float32,),
        page_size_padded=target.page_size_bytes,
    )
    groups = [
        KVCacheGroup.from_layers({"target": FullAttentionManager.layer_config(target)}),
        KVCacheGroup.from_layers({"draft": FullAttentionManager.layer_config(draft)}),
        KVCacheGroup.from_layers({"state": MambaManager.layer_config(state, enable_prefix_caching=True)}),
    ]
    config = SimpleNamespace(
        kv_transfer_config=None,
        cache_config=CacheConfig(block_size=4, num_gpu_blocks_override=num_blocks_override),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k3")),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )
    config.cache_config.kv_cache_layout = layout
    builder = AscendKVCacheConfigBuilder()
    bytes_per_block = builder._get_pool_bytes_per_block(config, groups)
    assert bytes_per_block == target.page_size_bytes + draft.page_size_bytes
    assert _pool_bytes_per_block_from_builder(builder, config, groups) == bytes_per_block
    budget = 11 * bytes_per_block + bytes_per_block // 2
    expected_blocks = 11 if num_blocks_override is None else num_blocks_override
    planned = builder.get_kv_cache_config_from_groups(config, groups, expected_blocks)
    assert planned.num_blocks == expected_blocks
    assert planned.kv_cache_groups is groups
    assert {tensor.size for tensor in planned.kv_cache_tensors} == {expected_blocks * bytes_per_block}
    assert all(tensor.size <= budget for tensor in planned.kv_cache_tensors)
    regions = {tensor.layers[0]: tensor for tensor in planned.kv_cache_tensors}
    assert regions["target"].offset == regions["state"].offset == 0
    assert regions["draft"].offset == expected_blocks * target.page_size_bytes
    backing = torch.zeros(expected_blocks * bytes_per_block, dtype=torch.uint8)
    # Reproduce the contiguous K/V tail view, including padding in the spec.
    draft_end = regions["draft"].offset + expected_blocks * draft.page_size_bytes
    draft_start = draft_end - expected_blocks * draft.real_page_size_bytes
    backing[draft_start:draft_end].fill_(91)
    assert not backing[: expected_blocks * target.page_size_bytes].any()
    assert backing[draft_start:draft_end].eq(91).all()
    # Rank re-planning must retain exactly the agreed block count.
    replanned = builder.get_kv_cache_config_from_groups(config, groups, num_blocks_override or 7)
    assert replanned.num_blocks == (7 if num_blocks_override is None else num_blocks_override)
