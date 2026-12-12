# SPDX-License-Identifier: Apache-2.0

import math
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import vllm.v1.core.kv_cache_planning as planning
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block_from_builder
from vllm.v1.core.kv_cache_utils import (
    BlockHashListWithBlockSize,
    generate_scheduler_kv_cache_config,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor, MambaSpec, MLAAttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.request import RequestStatus

from tests.ut.kvpp_utils import make_layer_cache_configs, release_pcp_kwargs
from vllm_ascend.core import kv_cache_config_builder
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    KVCacheSpecRegistry,
    LegacyMambaSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
    register_all_kvcache_specs,
)
from vllm_ascend.core.kv_cache_config_builder import (
    AscendKVCacheConfigBuilder,
    _get_kimi_k3_dspark_mixed_kv_cache_groups,
    _get_kv_cache_config_deepseek_v4_main,
    get_ascend_kv_cache_config_from_groups,
    group_and_unify_kv_cache_specs,
)
from vllm_ascend.core.kv_cache_interface import (
    AscendCircularBufferSpec,
    AscendIndexerKPoolTailSpec,
    AscendMLAAttentionSpec,
    AscendSlidingWindowMLASpec,
    register_ascend_kv_cache_specs,
)
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import (
    AscendHybridKVCacheCoordinator,
    _is_deepseek_v4_kv_cache_spec,
)
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import (
    get_kv_cache_coordinator as _get_kv_cache_coordinator,
)
from vllm_ascend.patch.platform.patch_mamba_manager import AscendMambaManager
from vllm_ascend.utils import vllm_version_is

# vLLM #60043 removed the leftover `mamba_cache_mode="all"` path and now asserts
# that prefix caching requires `mamba_cache_mode="align"` in both supported lanes.
_MAMBA_CACHING_MODE = "align"


def get_kv_cache_coordinator(config, **kwargs):
    if not vllm_version_is("0.34.0"):
        args = {
            "max_in_flight_tokens": kwargs["max_model_len"],
            "enable_kv_cache_events": False,
            "dcp_world_size": 1,
            "scheduler_block_size": math.lcm(*(group.block_size for group in config.kv_cache_groups)),
        }
        kwargs.pop("use_eagle", None)
        kwargs = args | kwargs
    return _get_kv_cache_coordinator(config, **kwargs)


def cache_lookup_params(spec):
    if vllm_version_is("0.34.0"):
        return {"kv_cache_spec": spec}
    from vllm_ascend.core.kv_cache_compat import legacy_manager_config

    return {"block_size": spec.block_size, "manager_config": legacy_manager_config(spec)}


def _native_groups_from_layouts(groups):
    from vllm.v1.kv_cache_interface import KVCacheGroup

    from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts

    return [KVCacheGroup.from_layers(make_layer_cache_configs(get_group_layer_layouts(group))) for group in groups]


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
    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()
    specs = [
        FullAttentionSpec(block_size=32, num_kv_heads=1, head_size=16, dtype=torch.bfloat16),
        AscendSlidingWindowMLASpec(
            block_size=32,
            num_kv_heads=1,
            head_size=544,
            dtype=torch.uint8,
            sliding_window=128,
            cache_dtype_str="a5_mxfp8_bf16_scale",
            model_version="deepseek_v41",
            alignment=None,
        ),
        AscendCircularBufferSpec(block_size=32, num_kv_heads=1, head_size=16, head_size_v=0, dtype=torch.float32),
    ]
    cfg = KVCacheConfig(
        num_blocks=9,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec([f"group{i}"], spec) for i, spec in enumerate(specs)],
    )
    assert cfg.needs_kv_cache_zeroing
    coordinator = get_kv_cache_coordinator(
        cfg,
        max_model_len=1024,
        **({"use_eagle": False} if vllm_version_is("0.34.0") else {}),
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
@pytest.mark.parametrize("wrapped", [False, True])
def test_swa_only_replay_keeps_private_blocks_without_prefix_hits(group_count, wrapped):
    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()
    spec = AscendSlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.bfloat16,
        sliding_window=32,
        bounded_replay=True,
        model_version="deepseek_v41",
    )
    groups = []
    for index in range(group_count):
        name = f"swa_{index}"
        group_spec = UniformTypeKVCacheSpecs.from_specs({name: spec}) if wrapped else spec
        groups.append(KVCacheGroupSpec([name], group_spec))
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
    coordinator.free(request.request_id if vllm_version_is("0.34.0") else request)
    assert coordinator.block_pool.get_num_free_blocks() == free_blocks
    assert coordinator.find_longest_cache_hit([b"a" * 32], 16) == (tuple([] for _ in groups), 0, 0)
    assert all(isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs) == wrapped for group in cfg.kv_cache_groups)


@pytest.mark.parametrize("with_private_tail", [False, True])
def test_disabled_prefix_cache_preserves_private_tail_allocation(with_private_tail):
    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()
    full = FullAttentionSpec(block_size=4480, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    groups = [KVCacheGroupSpec(["full"], full)]
    if with_private_tail:
        tail = AscendIndexerKPoolTailSpec(
            block_size=4,
            ring_capacity=9,
            sliding_window=4,
            compress_ratio=4,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.float32,
        )
        groups.append(KVCacheGroupSpec(["tail"], UniformTypeKVCacheSpecs.from_specs({"tail": tail})))
    cfg = KVCacheConfig(num_blocks=32, kv_cache_tensors=[], kv_cache_groups=groups)
    scheduler_size, hash_size = resolve_kv_cache_block_sizes(
        cfg,
        SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="glm_moe_dsa")),
            cache_config=SimpleNamespace(
                enable_prefix_caching=False, block_size=full.block_size, prefix_match_unit=None
            ),
            kv_transfer_config=None,
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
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
        coordinator.free(request_id if vllm_version_is("0.34.0") else request)
        assert pool.get_num_free_blocks() == free_blocks
        hit_blocks, hit_tokens, uncached_tokens = coordinator.find_longest_cache_hit(hashes, full.block_size)
        assert hit_blocks == tuple([] for _ in groups)
        assert hit_tokens == uncached_tokens == 0


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("scheduler_size", [16, 32])
@pytest.mark.parametrize("ring_capacity", [4, 9])
def test_real_tail_coordinator_preserves_prefix_hit_and_private_lifecycle(wrapped, scheduler_size, ring_capacity):
    from vllm_ascend.models.glm5next.kv_cache import KpoolTailManager

    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()
    full = FullAttentionSpec(block_size=scheduler_size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    tail = AscendIndexerKPoolTailSpec(
        block_size=4,
        ring_capacity=ring_capacity,
        sliding_window=4,
        compress_ratio=4,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )
    group_tail = UniformTypeKVCacheSpecs.from_specs({"tail": tail}) if wrapped else tail
    cfg = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["full"], full), KVCacheGroupSpec(["tail"], group_tail)],
    )
    config = _make_vllm_config(enable_prefix_caching=True, dcp=1, prefix_match_unit=16)
    if not vllm_version_is("0.34.0") and scheduler_size == 32:
        # vLLM #68934 rejects a finer explicit unit for whole-block hits.
        with pytest.raises(ValueError, match="prefix-cache hits.*scheduler block size"):
            resolve_kv_cache_block_sizes(cfg, config)
        config.cache_config.prefix_match_unit = None
    resolved_scheduler_size, hash_size = resolve_kv_cache_block_sizes(cfg, config)
    assert resolved_scheduler_size == scheduler_size
    coordinator = AscendHybridKVCacheCoordinator(
        cfg,
        max_model_len=4096,
        **release_pcp_kwargs(use_eagle=False),
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        hash_block_size=hash_size,
        scheduler_block_size=resolved_scheduler_size,
        max_in_flight_tokens=64,
    )
    full_mgr, tail_mgr = coordinator.single_type_managers
    assert isinstance(tail_mgr, KpoolTailManager)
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
    full_mgr.free("old")
    tail_mgr.free("old")
    result = coordinator.find_longest_cache_hit(hashes, 64)
    assert result[1] == 64
    assert len(result[0]) == 2
    assert len(result[0][0]) == 64 // scheduler_size
    assert result[0][1] == []
    tail_mgr.allocate_external_computed_blocks("new", 64, 0)
    assert len(tail_mgr.req_to_blocks["new"]) == 1
    tail_mgr.free("new")


def _make_kv_cache_tensor(size: int, layer_names: list[str]) -> KVCacheTensor:
    """Build a KVCacheTensor; vLLM #51718 renamed shared_by -> layers on main."""
    return KVCacheTensor(size=size, layers=layer_names, layer_stride=0, block_stride=0, offset=0)


@pytest.mark.parametrize("dcp", [1, 2])
def test_glm_speculative_tail_preserves_main_and_mamba_scheduler_boundaries(dcp):
    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()
    full = FullAttentionSpec(block_size=4480, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    tail = AscendIndexerKPoolTailSpec(
        block_size=4,
        ring_capacity=9,
        sliding_window=4,
        compress_ratio=4,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )
    mamba = LegacyMambaSpec(block_size=4480, shapes=((1,),), dtypes=(torch.float32,), mamba_cache_mode="align")
    cfg = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec([name], spec) for name, spec in (("full", full), ("tail", tail), ("mamba", mamba))
        ],
    )
    scheduler_size, hash_size = resolve_kv_cache_block_sizes(
        cfg, _make_vllm_config(enable_prefix_caching=True, dcp=dcp)
    )
    assert (scheduler_size, hash_size) == (4480 * dcp, 4480)
    coordinator = AscendHybridKVCacheCoordinator(
        cfg,
        max_model_len=131072,
        **release_pcp_kwargs(use_eagle=False),
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=dcp,
        hash_block_size=hash_size,
        scheduler_block_size=scheduler_size,
        max_in_flight_tokens=4480,
    )
    assert coordinator._cache_hit_alignment_tokens == 4480


def test_partial_hash_alignment_reaches_real_managers_and_cached_blocks():
    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()
    specs = [
        FullAttentionSpec(block_size=32, num_kv_heads=1, head_size=8, dtype=torch.bfloat16),
        LegacyMambaSpec(block_size=64, shapes=((1,),), dtypes=(torch.float32,), mamba_cache_mode="align"),
        SlidingWindowMLASpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.bfloat16, sliding_window=16),
        AscendIndexerKPoolTailSpec(
            block_size=4,
            ring_capacity=4,
            sliding_window=4,
            compress_ratio=4,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.float32,
        ),
    ]
    cfg = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec([str(index)], spec) for index, spec in enumerate(specs)],
    )
    coordinator = AscendHybridKVCacheCoordinator(
        cfg,
        max_model_len=4096,
        **release_pcp_kwargs(use_eagle=False),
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
    coordinator.free(request.request_id if vllm_version_is("0.34.0") else request)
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
        **cache_lookup_params(specs[2]),
        **release_pcp_kwargs(drop_eagle_block=False),
        alignment_tokens=16,
        dcp_world_size=1,
    )
    assert swa_hit[1] == 16
    assert len(swa_hit[0][0]) == 1


def _ratio_kwargs(ratio: int) -> dict[str, int]:
    """vLLM #51718 renamed compress_ratio to tokens_per_state on main."""
    return {"tokens_per_state": ratio}


def _make_hybrid_kv_cache_config(
    full_block_size: int = 16,
    mamba_block_size: int = 16,
) -> KVCacheConfig:
    full_spec = FullAttentionSpec(
        block_size=full_block_size,
        num_kv_heads=8,
        head_size=64,
        dtype=torch.float16,
    )
    mamba_spec = LegacyMambaSpec(
        block_size=mamba_block_size,
        shapes=((1,),),
        dtypes=(torch.float32,),
        mamba_cache_mode="none",
    )
    return KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[
            _make_kv_cache_tensor(full_spec.page_size_bytes * 10, ["attn"]),
            _make_kv_cache_tensor(mamba_spec.page_size_bytes * 10, ["mamba"]),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=["attn"], kv_cache_spec=full_spec),
            KVCacheGroupSpec(layer_names=["mamba"], kv_cache_spec=mamba_spec),
        ],
    )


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
    target_mla_spec = AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        page_size_padded=page_size,
        cache_dtype_str="auto",
    )
    if draft_uses_mla:
        draft_attention_spec = AscendMLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
            page_size_padded=page_size,
            cache_dtype_str="auto",
            non_causal_multi_token_decode=True,
        )
    else:
        draft_attention_spec = FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.bfloat16,
            page_size_padded=page_size,
        )
        if draft_replication_size > 1:
            draft_attention_spec = replace(draft_attention_spec, dcp_sharded=False)
    mamba_spec = LegacyMambaSpec(
        block_size=mamba_block_size or block_size,
        shapes=((10, 2304), (6, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        page_size_padded=page_size,
        mamba_cache_mode="align",
        num_speculative_blocks=7,
    )
    specs = {
        f"language_model.model.layers.{layer_idx}.self_attn.attn": target_mla_spec
        for layer_idx in range(target_layer_count)
    }
    specs.update(
        {
            f"model.layers.{layer_idx}.self_attn.attn": draft_attention_spec
            for layer_idx in range(93, 93 + draft_layer_count)
        }
    )
    specs.update(
        {f"language_model.model.layers.{layer_idx}.self_attn": mamba_spec for layer_idx in range(mamba_layer_count)}
    )
    return specs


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
    c4_group_spec = UniformTypeKVCacheSpecs.from_specs({"c4_attn": c4_spec})
    c128_group_spec = UniformTypeKVCacheSpecs.from_specs({"c128_attn": c128_spec})
    assert c4_group_spec is not None
    assert c128_group_spec is not None
    return KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[
            _make_kv_cache_tensor(c4_spec.page_size_bytes * 10, ["c4_attn"]),
            _make_kv_cache_tensor(c128_spec.page_size_bytes * 10, ["c128_attn"]),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=["c4_attn"], kv_cache_spec=c4_group_spec),
            KVCacheGroupSpec(layer_names=["c128_attn"], kv_cache_spec=c128_group_spec),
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
        ),
        kv_transfer_config=None,
    )


def _make_coordinator_for_effective_block_size(
    *,
    dcp_world_size: int,
    enable_caching: bool,
) -> AscendHybridKVCacheCoordinator:
    coordinator = AscendHybridKVCacheCoordinator.__new__(AscendHybridKVCacheCoordinator)
    coordinator.dcp_world_size = dcp_world_size
    coordinator.enable_caching = enable_caching
    return coordinator


@pytest.mark.parametrize("prefix_match_unit,expected_hash", [(None, 128), (64, 64)])
def test_dcp1_hybrid_hash_unit_divides_every_group(prefix_match_unit, expected_hash):
    config = _make_vllm_config(enable_prefix_caching=True, dcp=1, block_size=128)
    config.cache_config.prefix_match_unit = prefix_match_unit
    cache = SimpleNamespace(
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["attention"],
                FullAttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.bfloat16,
                ),
            ),
            KVCacheGroupSpec(
                ["state"],
                LegacyMambaSpec(
                    block_size=3072,
                    shapes=((1,),),
                    dtypes=(torch.float32,),
                    mamba_cache_mode="align",
                ),
            ),
        ],
    )
    assert resolve_kv_cache_block_sizes(cache, config) == (3072, expected_hash)
    config.cache_config.prefix_match_unit = 96
    with pytest.raises(ValueError, match="Invalid prefix_match_unit"):
        resolve_kv_cache_block_sizes(cache, config)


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


def test_ascend_mla_merge_preserves_upstream_layout_fields() -> None:
    spec = AscendMLAAttentionSpec(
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

    merged = AscendMLAAttentionSpec.merge([spec, replace(spec)])

    assert merged.block_size == spec.block_size
    assert merged.real_page_size_bytes == (512 // 4) * (128 * 2 + 2)
    assert merged.page_size_bytes == spec.page_size_padded
    ratio_field = "tokens_per_state"
    assert getattr(merged, ratio_field) == getattr(spec, ratio_field)
    assert merged.model_version == spec.model_version
    assert merged.scale_dim == spec.scale_dim
    assert merged.scale_dtype == spec.scale_dtype


@pytest.mark.parametrize(
    ("enable_prefix_caching", "mamba_cache_mode", "expected_hash_block_size"),
    [
        pytest.param(False, "none", 64, id="dcp-without-prefix-caching"),
        pytest.param(True, "none", 64, id="dcp-without-aligned-checkpoints"),
        pytest.param(True, "align", 32, id="dcp-with-aligned-checkpoints"),
    ],
)
def test_resolve_kv_cache_block_sizes_with_cp_hybrid_groups(
    enable_prefix_caching: bool,
    mamba_cache_mode: str,
    expected_hash_block_size: int,
) -> None:
    kv_cache_config = _make_hybrid_kv_cache_config(full_block_size=16, mamba_block_size=64)
    mamba_group = kv_cache_config.kv_cache_groups[1]
    kv_cache_config.kv_cache_groups[1] = replace(
        mamba_group, kv_cache_spec=replace(mamba_group.kv_cache_spec, mamba_cache_mode=mamba_cache_mode)
    )
    vllm_config = _make_vllm_config(
        enable_prefix_caching=enable_prefix_caching,
        dcp=2,
    )

    scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
        kv_cache_config,
        vllm_config,
    )

    # Only token-history attention is sharded; recurrent state keeps its span.
    expected_scheduler_block_size = math.lcm(16 * 2, 64)
    assert scheduler_block_size == expected_scheduler_block_size
    assert hash_block_size == expected_hash_block_size


@pytest.mark.parametrize(
    ("full_block_size", "prefix_match_unit", "expected_hash_block_size"),
    [
        pytest.param(128, None, 128, id="default-prefix-match-unit"),
        pytest.param(384, None, 384, id="non-power-of-two-full-block"),
        pytest.param(384, 8, 8, id="configured-prefix-match-unit"),
        pytest.param(384, 32, 32, id="prefix-match-unit-larger-than-tail"),
    ],
)
def test_glm5_next_hashes_exclude_private_tail_after_engine_min_block_update(
    full_block_size: int,
    prefix_match_unit: int | None,
    expected_hash_block_size: int,
) -> None:
    main_spec = MLAAttentionSpec(
        block_size=full_block_size,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.bfloat16,
        model_version="glm5_next",
    )
    indexer_spec = MLAAttentionSpec(
        block_size=full_block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        model_version="glm5_next",
        **_ratio_kwargs(16),
    )
    state_spec = AscendIndexerKPoolTailSpec(
        block_size=16,
        ring_capacity=16,
        sliding_window=16,
        compress_ratio=16,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.float32,
        model_version="glm5_next",
        cache_role="indexer_tail",
    )
    full_group_spec = UniformTypeKVCacheSpecs.from_specs({"layer.main": main_spec, "layer.indexer": indexer_spec})
    state_group_spec = UniformTypeKVCacheSpecs.from_specs({"layer.state": state_spec})
    mamba_spec = LegacyMambaSpec(
        block_size=full_block_size,
        shapes=((1,),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
    )
    mamba_group_spec = UniformTypeKVCacheSpecs.from_specs({"layer.mamba": mamba_spec})
    assert full_group_spec is not None
    assert state_group_spec is not None
    assert mamba_group_spec is not None

    worker_config = KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["layer.main", "layer.indexer"],
                kv_cache_spec=full_group_spec,
            ),
            KVCacheGroupSpec(
                layer_names=["layer.state"],
                kv_cache_spec=state_group_spec,
            ),
            KVCacheGroupSpec(
                layer_names=["layer.mamba"],
                kv_cache_spec=mamba_group_spec,
            ),
        ],
    )
    if not vllm_version_is("0.34.0"):
        worker_config.kv_cache_groups = _native_groups_from_layouts(worker_config.kv_cache_groups)
    scheduler_config = generate_scheduler_kv_cache_config([worker_config])
    full_group = scheduler_config.kv_cache_groups[0]
    if vllm_version_is("0.34.0"):
        scheduler_full_spec = full_group.kv_cache_spec
    else:
        assert full_group.kv_cache_specs == {"layer.main": main_spec, "layer.indexer": indexer_spec}
        scheduler_full_spec = full_group.kv_cache_specs["layer.main"]
    assert isinstance(scheduler_full_spec, MLAAttentionSpec)
    assert scheduler_full_spec.head_size == main_spec.head_size
    ratio_field = "tokens_per_state"
    assert getattr(scheduler_full_spec, ratio_field) == 1

    vllm_config = _make_vllm_config(
        enable_prefix_caching=True,
        dcp=1,
        block_size=full_block_size,
        prefix_match_unit=prefix_match_unit,
    )
    # Match EngineCore: the global block size becomes the smallest unwrapped
    # scheduler group size. The private tail must not limit prefix hashing.
    vllm_config.cache_config.block_size = min(
        group.kv_cache_spec.block_size if vllm_version_is("0.34.0") else group.block_size
        for group in scheduler_config.kv_cache_groups
    )
    assert vllm_config.cache_config.block_size == 16
    assert state_spec.block_size == state_spec.compress_ratio == 16
    assert not state_spec.prefix_cacheable
    if (
        not vllm_version_is("0.34.0")
        and prefix_match_unit is not None
        and prefix_match_unit % indexer_spec.tokens_per_state
    ):
        # Main validates every cacheable layer's stored-token alignment.
        with pytest.raises(ValueError, match="per-state compression"):
            resolve_kv_cache_block_sizes(scheduler_config, vllm_config)
        expected_hash_block_size = indexer_spec.tokens_per_state
        vllm_config.cache_config.prefix_match_unit = expected_hash_block_size
    scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
        scheduler_config,
        vllm_config,
    )
    assert (scheduler_block_size, hash_block_size) == (
        full_block_size,
        expected_hash_block_size,
    )

    hashes_per_full_block = full_block_size // hash_block_size
    base_hashes = [index.to_bytes(2, "little") for index in range(2 * hashes_per_full_block)]
    full_group_hashes = BlockHashListWithBlockSize(
        base_hashes,
        hash_block_size,
        scheduler_full_spec.block_size,
    )
    assert len(full_group_hashes) == 2
    # vLLM hashes are chained across prefix blocks, so the last state-sized
    # hash in a full block is already that full block's hash.
    assert full_group_hashes[0] == base_hashes[hashes_per_full_block - 1]


def test_glm5_next_single_cacheable_group_ignores_private_tail_block_size() -> None:
    """A standalone MTP runner has a full group and a private tail only."""
    full_spec = MLAAttentionSpec(
        block_size=384,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.bfloat16,
        model_version="glm5_next",
    )
    tail_spec = AscendIndexerKPoolTailSpec(
        block_size=16,
        ring_capacity=16,
        sliding_window=16,
        compress_ratio=16,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.float32,
        model_version="glm5_next",
        cache_role="indexer_tail",
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=["layer.full"], kv_cache_spec=full_spec),
            KVCacheGroupSpec(layer_names=["layer.tail"], kv_cache_spec=tail_spec),
        ],
    )
    vllm_config = _make_vllm_config(
        enable_prefix_caching=True,
        dcp=1,
        block_size=16,
    )

    # Match EngineCore: the tail participates in the global minimum before
    # resolve excludes request-private groups from prefix hashing.
    assert vllm_config.cache_config.block_size == tail_spec.block_size
    assert not tail_spec.prefix_cacheable

    assert resolve_kv_cache_block_sizes(kv_cache_config, vllm_config) == (384, 384)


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
    swa_spec = SlidingWindowMLASpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float16,
        sliding_window=512,
    )

    grouped_specs = group_and_unify_kv_cache_specs(
        {
            "c128": c128_spec,
            "swa": swa_spec,
            "c4": c4_spec,
        }
    )

    assert grouped_specs is not None
    assert [group.block_size for group in grouped_specs[:2]] == [512, 16384]
    for group in grouped_specs[:2]:
        spec = next(iter(group.kv_cache_specs.values()))
        assert KVCacheSpecRegistry.get_manager_class(spec) is FullAttentionManager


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
    assert all(isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs) for group in groups)
    mixed_specs = groups[0].kv_cache_spec.kv_cache_specs
    expected_mla_count = 29 if draft_uses_mla else 24
    assert sum(isinstance(spec, MLAAttentionSpec) for spec in mixed_specs.values()) == expected_mla_count
    if vllm_version_is("0.34.0"):
        assert all(isinstance(spec, FullAttentionSpec) for spec in mixed_specs.values())
    else:
        from vllm_ascend.core.kv_cache_compat import legacy_manager_config

        assert all(legacy_manager_config(spec).manager_cls is FullAttentionManager for spec in mixed_specs.values())


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("group_kind", ["empty", "attention", "mamba", "mixed"])
def test_native_mamba_detection_and_zeroing(wrapped, group_kind) -> None:
    attention = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float32)
    mamba = LegacyMambaSpec(block_size=16, shapes=((2, 3),), dtypes=(torch.float32,))
    groups = []
    for kind, spec in (("attention", attention), ("mamba", mamba)):
        if group_kind not in (kind, "mixed"):
            continue
        specs = {f"{kind}.0": spec}
        if kind == "mamba":
            # Homogeneous Mamba groups may contain different per-layer layouts.
            specs[f"{kind}.1"] = replace(mamba, shapes=((3, 2),))
        group_spec = UniformTypeKVCacheSpecs.from_specs(specs) if wrapped else spec
        assert group_spec is not None
        groups.append(KVCacheGroupSpec(layer_names=list(specs), kv_cache_spec=group_spec))
    config = KVCacheConfig(num_blocks=3, kv_cache_tensors=[], kv_cache_groups=groups)

    assert KVCacheConfig.has_mamba_layers.fget.__module__ == "vllm.v1.kv_cache_interface"
    assert config.has_mamba_layers is (group_kind in ("mamba", "mixed"))
    assert config.needs_kv_cache_zeroing is config.has_mamba_layers


@pytest.mark.parametrize("dcp", [1, 4])
@pytest.mark.parametrize("num_speculative_blocks", [0, 3])
@pytest.mark.parametrize("cache_mode", ["align", "none"])
def test_native_uniform_width_preserves_mamba_speculative_slots(dcp, num_speculative_blocks, cache_mode) -> None:
    config = _make_vllm_config(enable_prefix_caching=True, dcp=dcp)
    config.cache_config.mamba_cache_mode = cache_mode
    spec = LegacyMambaSpec(
        block_size=16,
        shapes=((2, 3),),
        dtypes=(torch.float32,),
        num_speculative_blocks=num_speculative_blocks,
        mamba_cache_mode=cache_mode,
    )
    wrapped = UniformTypeKVCacheSpecs.from_specs({"mamba.0": spec, "mamba.1": replace(spec, shapes=((3, 2),))})
    assert wrapped is not None
    if vllm_version_is("0.34.0"):
        assert UniformTypeKVCacheSpecs.max_num_blocks_per_req.__module__ == "vllm.v1.kv_cache_interface"
    else:
        from vllm.v1.kv_cache_interface import KVCacheGroup

        from tests.ut.kvpp_utils import make_layer_cache_configs

        group = KVCacheGroup.from_layers(make_layer_cache_configs(wrapped.kv_cache_specs))
        assert KVCacheGroup.max_num_blocks_per_req.__module__ == "vllm.v1.kv_cache_interface"
        assert group.max_num_blocks_per_req(config, 65) == wrapped.max_num_blocks_per_req(config, 65)
    expected = (5 if cache_mode == "align" else 1) + num_speculative_blocks
    assert wrapped.max_num_blocks_per_req(config, 65) == spec.max_num_blocks_per_req(config, 65) == expected


@pytest.mark.parametrize("dcp", [1, 4])
def test_native_uniform_attention_width_uses_dcp(dcp) -> None:
    config = _make_vllm_config(enable_prefix_caching=True, dcp=dcp)
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float32)
    wrapped = UniformTypeKVCacheSpecs.from_specs({"attention.0": spec, "attention.1": spec})
    assert wrapped is not None
    assert wrapped.max_num_blocks_per_req(config, 65) == math.ceil(65 / (16 * dcp))


def test_native_uniform_width_rejects_inconsistent_inner_widths() -> None:
    config = _make_vllm_config(enable_prefix_caching=True, dcp=2)
    spec = LegacyMambaSpec(block_size=16, shapes=((1,),), dtypes=(torch.float32,))
    # Bypass from_specs to exercise the native assertion on malformed groups.
    wrapped = UniformTypeKVCacheSpecs(
        block_size=16,
        kv_cache_specs={"mamba.0": spec, "mamba.1": replace(spec, num_speculative_blocks=3)},
    )
    with pytest.raises(AssertionError, match="same number of block table entries"):
        wrapped.max_num_blocks_per_req(config, 65)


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

    assert worker_config.has_mamba_layers
    assert worker_config.needs_kv_cache_zeroing
    worker_mamba_widths = {
        group.kv_cache_spec.max_num_blocks_per_req(vllm_config, max_model_len) for group in groups[1:]
    }
    assert worker_mamba_widths == {354}

    if not vllm_version_is("0.34.0"):
        worker_config.kv_cache_groups = _native_groups_from_layouts(groups)
    scheduler_config = generate_scheduler_kv_cache_config([worker_config])
    full_group, *mamba_groups = scheduler_config.kv_cache_groups
    if vllm_version_is("0.34.0"):
        assert isinstance(full_group.kv_cache_spec, MLAAttentionSpec)
        assert all(isinstance(group.kv_cache_spec, MambaSpec) for group in mamba_groups)
        scheduler_mamba_widths = {
            group.kv_cache_spec.max_num_blocks_per_req(vllm_config, max_model_len) for group in mamba_groups
        }
    else:
        from vllm.v1.core.single_type_kv_cache_manager import MambaManager

        assert full_group.manager_cls is FullAttentionManager
        assert full_group.kv_cache_specs == groups[0].kv_cache_specs
        assert all(issubclass(group.manager_cls, MambaManager) for group in mamba_groups)
        assert all(isinstance(spec, MambaSpec) for group in mamba_groups for spec in group.distinct_specs)
        scheduler_mamba_widths = {group.max_num_blocks_per_req(vllm_config, max_model_len) for group in mamba_groups}
    assert scheduler_mamba_widths == worker_mamba_widths
    assert scheduler_config.needs_kv_cache_zeroing


def test_kimi_k3_gqa_mixed_groups_use_expected_physical_layout(monkeypatch) -> None:
    groups = _get_kimi_k3_dspark_mixed_kv_cache_groups(_make_kimi_k3_dspark_kv_cache_specs())
    assert groups is not None
    page_size = 488448
    expected_num_blocks = 100
    available_memory = page_size * 29 * expected_num_blocks

    vllm_config = SimpleNamespace(cache_config=SimpleNamespace(prefix_cache_retention_interval=None))
    planned = _get_kv_cache_config_deepseek_v4_main(vllm_config, groups, num_blocks=expected_num_blocks)
    tensors = planned.kv_cache_tensors

    assert planned.num_blocks == expected_num_blocks
    assert len(tensors) == 4
    assert [len(tensor.layers) for tensor in tensors] == [29, 23, 23, 23]
    assert [tensor.layers for tensor in tensors] == [group.layer_names for group in groups]
    assert all(tensor.size == available_memory for tensor in tensors)
    assert all(tensor.block_stride == page_size for tensor in tensors)
    tuple_stride = page_size * expected_num_blocks
    assert all(tensor.offset == 0 and tensor.layer_stride == tuple_stride for tensor in tensors)
    assert max(tensor.offset + len(tensor.layers) * tensor.layer_stride for tensor in tensors) == available_memory


def test_kimi_k3_none_mamba_uses_separate_scheduler_block_size() -> None:
    page_size = 940032
    specs = _make_kimi_k3_dspark_kv_cache_specs(block_size=768, page_size=page_size)
    for name, spec in list(specs.items()):
        if isinstance(spec, MambaSpec):
            specs[name] = replace(
                spec,
                block_size=200000,
                shapes=((6, 4608), (12, 128, 128)),
                mamba_cache_mode="none",
                num_speculative_blocks=3,
            )
        elif name.startswith("model.layers."):
            specs[name] = replace(spec, num_kv_heads=2)
    groups = _get_kimi_k3_dspark_mixed_kv_cache_groups(specs)
    assert groups is not None
    assert [len(g.layer_names) for g in groups] == [29, 23, 23, 23]
    assert [g.kv_cache_spec.block_size for g in groups] == [768, 200000, 200000, 200000]
    config = _make_vllm_config(enable_prefix_caching=False, dcp=1, block_size=768)
    config.cache_config.mamba_cache_mode = "none"
    assert {g.kv_cache_spec.max_num_blocks_per_req(config, 200000) for g in groups[1:]} == {4}


def test_kimi_k3_mixed_attention_still_requires_same_block_size() -> None:
    specs = _make_kimi_k3_dspark_kv_cache_specs()
    assert _get_kimi_k3_dspark_mixed_kv_cache_groups(specs) is not None
    name = "model.layers.93.self_attn.attn"
    specs[name] = replace(specs[name], block_size=192)
    assert _get_kimi_k3_dspark_mixed_kv_cache_groups(specs) is None


def test_kimi_k3_gqa_mixed_grouping_falls_back_on_unrecognized_layer() -> None:
    specs = _make_kimi_k3_dspark_kv_cache_specs()
    specs["unrecognized.layer"] = next(iter(specs.values()))

    assert _get_kimi_k3_dspark_mixed_kv_cache_groups(specs) is None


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
    specs = _make_kimi_k3_dspark_kv_cache_specs()
    draft_layer = "model.layers.93.self_attn.attn"
    specs[draft_layer] = replace(specs[draft_layer], page_size_padded=976896)

    assert _get_kimi_k3_dspark_mixed_kv_cache_groups(specs) is None


def test_deepseek_v4_scheduler_lcm_uses_logical_group_sizes() -> None:
    kv_cache_config = _make_deepseek_v4_kv_cache_config()
    vllm_config = _make_vllm_config(
        enable_prefix_caching=True,
        dcp=1,
        block_size=128,
    )

    scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
        kv_cache_config,
        vllm_config,
    )

    assert scheduler_block_size == 16384
    assert hash_block_size == 512


def test_deepseek_v4_main_restores_ascend_shared_tuple_planner(monkeypatch) -> None:
    kv_cache_config = _make_deepseek_v4_kv_cache_config()
    planned_tensor = _make_kv_cache_tensor(4096, ["c4_attn", "c128_attn"])
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(prefix_cache_retention_interval=None),
        model_config=SimpleNamespace(max_model_len=4096, hf_config=SimpleNamespace(model_type="deepseek_v4")),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        max_in_flight_tokens=1,
        attention_config=SimpleNamespace(hisparse_config=None),
    )

    planned_config = KVCacheConfig(
        num_blocks=7, kv_cache_tensors=[planned_tensor], kv_cache_groups=kv_cache_config.kv_cache_groups
    )
    planner = MagicMock(return_value=planned_config)
    monkeypatch.setattr(kv_cache_config_builder, "_get_kv_cache_config_deepseek_v4_main", planner)

    result = get_ascend_kv_cache_config_from_groups(vllm_config, kv_cache_config.kv_cache_groups, num_blocks=7)

    planner.assert_called_once_with(vllm_config, kv_cache_config.kv_cache_groups, 7)
    assert result is planned_config
    assert result.num_blocks == 7
    assert result.kv_cache_tensors == [planned_tensor]

    needed_memory = planning._max_memory_usage_bytes_from_groups(
        AscendKVCacheConfigBuilder(),
        vllm_config,
        kv_cache_config.kv_cache_groups,
    )
    full_spec = kv_cache_config.kv_cache_groups[0].kv_cache_spec
    assert isinstance(full_spec, UniformTypeKVCacheSpecs)
    layer_tuple_bytes = sum(spec.page_size_bytes for spec in full_spec.kv_cache_specs.values())
    num_layer_tuples = max(
        group.kv_cache_spec.get_max_layers_per_page_size()
        for group in kv_cache_config.kv_cache_groups
        if isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs)
    )
    expected_memory = sum(
        num_layer_tuples * group.kv_cache_spec.max_memory_usage_pages(vllm_config) * layer_tuple_bytes
        for group in kv_cache_config.kv_cache_groups
        if isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs)
    )
    assert needed_memory == expected_memory


def test_deepseek_v4_main_planner_uses_shared_backing_geometry(monkeypatch) -> None:
    kv_cache_config = _make_deepseek_v4_kv_cache_config()
    groups = kv_cache_config.kv_cache_groups
    first_group_spec = groups[0].kv_cache_spec
    assert isinstance(first_group_spec, UniformTypeKVCacheSpecs)
    page_size = next(iter(first_group_spec.kv_cache_specs.values())).page_size_bytes
    assert all(
        isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs)
        and {spec.page_size_bytes for spec in group.kv_cache_spec.kv_cache_specs.values()} == {page_size}
        for group in groups
    )
    expected_num_blocks = 7
    available_memory = page_size * expected_num_blocks

    vllm_config = SimpleNamespace(cache_config=SimpleNamespace(prefix_cache_retention_interval=4096))
    planned = _get_kv_cache_config_deepseek_v4_main(vllm_config, groups, num_blocks=expected_num_blocks)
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
    group_spec = UniformTypeKVCacheSpecs.from_specs(
        {
            "small_attn": small_page_spec,
            "large_attn": large_page_spec,
            "mtp_attn": large_page_spec,
        }
    )
    assert group_spec is not None
    kv_cache_groups = [
        KVCacheGroupSpec(
            layer_names=["small_attn", "large_attn", "mtp_attn"],
            kv_cache_spec=group_spec,
        )
    ]
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v4")),
        attention_config=SimpleNamespace(hisparse_config=None),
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
    if vllm_version_is("0.34.0"):
        ascend_bytes_per_block = AscendKVCacheConfigBuilder()._get_pool_bytes_per_block(vllm_config, kv_cache_groups)
        upstream_bytes_per_block = planning._pool_bytes_per_block(vllm_config, kv_cache_groups)
        replanned_config = get_ascend_kv_cache_config_from_groups(vllm_config, kv_cache_groups, expected_num_blocks)
    else:
        builder = AscendKVCacheConfigBuilder()
        native_groups = _native_groups_from_layouts(kv_cache_groups)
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
    c4_group = UniformTypeKVCacheSpecs.from_specs({"c4_attn": c4_spec})
    c128_group = UniformTypeKVCacheSpecs.from_specs({"c128_attn": c128_spec, mtp_name: c128_spec})
    assert c4_group is not None
    assert c128_group is not None
    kv_cache_groups = [
        KVCacheGroupSpec(layer_names=["c4_attn"], kv_cache_spec=c4_group),
        KVCacheGroupSpec(layer_names=["c128_attn", mtp_name], kv_cache_spec=c128_group),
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
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        max_in_flight_tokens=1,
        attention_config=SimpleNamespace(hisparse_config=None),
    )

    builder = AscendKVCacheConfigBuilder()
    generic_bytes = planning._max_memory_usage_bytes_from_groups(
        builder,
        vllm_config,
        kv_cache_groups,
    )
    layer_tuple_bytes = sum(spec.page_size_bytes for spec in c4_group.kv_cache_specs.values())
    num_layer_tuples = max(group.kv_cache_spec.get_max_layers_per_page_size() for group in kv_cache_groups)
    expected_bytes = sum(
        num_layer_tuples * group.kv_cache_spec.max_memory_usage_pages(vllm_config) * layer_tuple_bytes
        for group in kv_cache_groups
    )

    assert generic_bytes == expected_bytes


@pytest.mark.parametrize(
    ("spec_factory", "dcp", "enable_caching", "expected"),
    [
        pytest.param(
            lambda: FullAttentionSpec(
                block_size=16,
                num_kv_heads=8,
                head_size=64,
                dtype=torch.float16,
            ),
            2,
            True,
            32,
            id="full-attention-scales-with-dcp",
        ),
        pytest.param(
            lambda: LegacyMambaSpec(
                block_size=16,
                shapes=((1,),),
                dtypes=(torch.float32,),
                mamba_cache_mode="none",
            ),
            2,
            True,
            16,
            id="mamba-keeps-physical-block-size-with-prefix-caching",
        ),
        pytest.param(
            lambda: FullAttentionSpec(
                block_size=16,
                num_kv_heads=8,
                head_size=64,
                dtype=torch.float16,
            ),
            1,
            True,
            16,
            id="full-attention-no-cp",
        ),
    ],
)
def test_get_effective_block_size(
    spec_factory,
    dcp: int,
    enable_caching: bool,
    expected: int,
) -> None:
    spec = spec_factory()
    if vllm_version_is("0.34.0"):
        coordinator = _make_coordinator_for_effective_block_size(
            dcp_world_size=dcp,
            enable_caching=enable_caching,
        )
        assert coordinator._get_effective_block_size(spec) == expected
    else:
        if isinstance(spec, LegacyMambaSpec):
            spec = replace(spec, mamba_cache_mode="align")
        (group,) = _native_groups_from_layouts([KVCacheGroupSpec(["layer"], spec)])
        assert _native_manager(group, dcp, spec.block_size * dcp, enable_caching).block_size == expected


def test_get_kv_cache_coordinator_delegates_single_group(monkeypatch) -> None:
    sentinel = object()
    kv_cache_config = _make_hybrid_kv_cache_config(full_block_size=16, mamba_block_size=16)
    single_group_config = KVCacheConfig(
        num_blocks=kv_cache_config.num_blocks,
        kv_cache_tensors=kv_cache_config.kv_cache_tensors[:1],
        kv_cache_groups=kv_cache_config.kv_cache_groups[:1],
    )

    def _fake_orig(*args, **kwargs):
        return sentinel

    monkeypatch.setattr(
        "vllm_ascend.patch.platform.patch_kv_cache_coordinator._orig_get_kv_cache_coordinator"
        if vllm_version_is("0.34.0")
        else "vllm.v1.core.kv_cache_coordinator.UnitaryKVCacheCoordinator",
        _fake_orig,
    )

    coordinator = get_kv_cache_coordinator(
        single_group_config,
        max_model_len=1024,
        max_in_flight_tokens=1024,
        **release_pcp_kwargs(use_eagle=False),
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        hash_block_size=16,
    )

    assert coordinator is sentinel


def test_get_kv_cache_coordinator_delegates_hybrid_without_caching(monkeypatch) -> None:
    sentinel = object()
    kv_cache_config = _make_hybrid_kv_cache_config(full_block_size=16, mamba_block_size=16)

    def _fake_orig(*args, **kwargs):
        return sentinel

    monkeypatch.setattr(
        "vllm_ascend.patch.platform.patch_kv_cache_coordinator._orig_get_kv_cache_coordinator"
        if vllm_version_is("0.34.0")
        else "vllm.v1.core.kv_cache_coordinator.KVCacheCoordinatorNoPrefixCache",
        _fake_orig,
    )

    coordinator = get_kv_cache_coordinator(
        kv_cache_config,
        max_model_len=1024,
        max_in_flight_tokens=1024,
        **release_pcp_kwargs(use_eagle=False),
        enable_caching=False,
        enable_kv_cache_events=False,
        dcp_world_size=2,
        hash_block_size=16,
    )

    assert coordinator is sentinel


def test_get_kv_cache_coordinator_uses_ascend_for_deepseek_v4(monkeypatch) -> None:
    sentinel = object()
    kv_cache_config = _make_deepseek_v4_kv_cache_config()

    def _fake_orig(*args, **kwargs):
        raise AssertionError("DeepSeek V4 should use AscendHybridKVCacheCoordinator")

    def _fake_ascend_coordinator(*args, **kwargs):
        return sentinel

    if vllm_version_is("0.34.0"):
        monkeypatch.setattr(
            "vllm_ascend.patch.platform.patch_kv_cache_coordinator._orig_get_kv_cache_coordinator",
            _fake_orig,
        )
        monkeypatch.setattr(
            "vllm_ascend.patch.platform.patch_kv_cache_coordinator.AscendHybridKVCacheCoordinator",
            _fake_ascend_coordinator,
        )
    else:
        from vllm.v1.core import kv_cache_coordinator

        assert kv_cache_coordinator.HybridKVCacheCoordinator is AscendHybridKVCacheCoordinator
        monkeypatch.setattr(kv_cache_coordinator, "HybridKVCacheCoordinator", _fake_ascend_coordinator)

    coordinator = get_kv_cache_coordinator(
        kv_cache_config,
        max_model_len=1024,
        max_in_flight_tokens=1024,
        **release_pcp_kwargs(use_eagle=False),
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        hash_block_size=128,
    )

    assert coordinator is sentinel


class _FakeEagleManager:
    def __init__(self) -> None:
        self.use_eagle = False


def test_verify_and_split_accepts_one_unique_spec_across_groups() -> None:
    kv_cache_config = _make_deepseek_v4_kv_cache_config()
    repeated_group = kv_cache_config.kv_cache_groups[0]
    coordinator = AscendHybridKVCacheCoordinator.__new__(AscendHybridKVCacheCoordinator)
    coordinator.kv_cache_config = replace(
        kv_cache_config,
        kv_cache_groups=[repeated_group, repeated_group],
    )
    coordinator.single_type_managers = (_FakeEagleManager(), _FakeEagleManager())
    coordinator.eagle_group_ids = set()
    coordinator.drop_eagle_group_ids = set()
    coordinator.skips_eagle_block_drop = False
    coordinator.enable_partial_hash_hits = False
    coordinator.dcp_world_size = 1
    coordinator.enable_caching = False

    coordinator.verify_and_split_kv_cache_groups()

    assert len(coordinator.attention_groups) == 1
    assert coordinator.attention_groups[0].group_ids == [0, 1]


def test_verify_and_split_propagates_eagle_to_managers() -> None:
    """Regression for DeepSeek-V4 prefix-cache hit rate 0% with MTP/EAGLE.

    The eagle bit must reach each single-type manager: the SWA write path
    (``cache_blocks`` -> ``reachable_block_mask``) keys the retained checkpoint
    tail on ``manager.use_eagle``, while the read path
    (``find_longest_cache_hit``) applies ``drop_eagle_block`` to the same
    groups. If the manager keeps the default ``use_eagle=False`` the retained
    tail is one block short of the eagle peek boundary, the SWA group never
    hits, and the min-over-groups hybrid hit collapses to 0%.
    """
    kv_cache_config = _make_deepseek_v4_kv_cache_config()

    coordinator = AscendHybridKVCacheCoordinator.__new__(AscendHybridKVCacheCoordinator)
    coordinator.kv_cache_config = kv_cache_config
    coordinator.dcp_world_size = 1
    coordinator.enable_caching = True
    # The c128 group (index 1) carries the EAGLE/MTP layers.
    coordinator.eagle_group_ids = {1}
    coordinator.drop_eagle_group_ids = {1}
    coordinator.skips_eagle_block_drop = False

    coordinator.single_type_managers = (_FakeEagleManager(), _FakeEagleManager())

    coordinator.verify_and_split_kv_cache_groups()

    if vllm_version_is("0.34.0"):
        assert coordinator.single_type_managers[1].use_eagle is True
        assert coordinator.single_type_managers[0].use_eagle is False
    else:
        assert {tuple(group.group_ids) for group in coordinator.attention_groups} == {(0,), (1,)}
        assert all(not manager.use_eagle for manager in coordinator.single_type_managers)


def test_verify_and_split_propagates_eagle_to_merged_spec_siblings() -> None:
    """Upstream ``_annotate_eagle_groups_deepseek_v4`` flags only the single
    group holding the MTP layer, but the read path merges same-spec groups and
    applies ``drop_eagle_block`` to the whole merged group. So every sibling
    sharing that spec must also get ``use_eagle=True`` on the write path, else
    ``get_cached_block`` (which needs the block cached for *all* group ids)
    misses and the hit collapses to 0%.
    """
    base_config = _make_deepseek_v4_kv_cache_config()
    # Reuse the c128 spec object so the two c128 groups compare equal and merge
    # into one attention group in verify_and_split.
    c128_group_spec = base_config.kv_cache_groups[1].kv_cache_spec.first_spec
    kv_cache_config = KVCacheConfig(
        num_blocks=base_config.num_blocks,
        kv_cache_tensors=base_config.kv_cache_tensors,
        kv_cache_groups=[
            base_config.kv_cache_groups[0],  # c4   -> gid 0 (distinct spec)
            base_config.kv_cache_groups[1],  # c128 -> gid 1
            KVCacheGroupSpec(layer_names=["c128_attn_mtp"], kv_cache_spec=c128_group_spec),  # gid 2
        ],
    )

    coordinator = AscendHybridKVCacheCoordinator.__new__(AscendHybridKVCacheCoordinator)
    coordinator.kv_cache_config = kv_cache_config
    coordinator.dcp_world_size = 1
    coordinator.enable_caching = True
    # Only the MTP sibling (gid 2) is flagged, exactly as upstream does.
    coordinator.eagle_group_ids = {2}
    coordinator.drop_eagle_group_ids = {2}
    coordinator.skips_eagle_block_drop = False

    coordinator.single_type_managers = (
        _FakeEagleManager(),
        _FakeEagleManager(),
        _FakeEagleManager(),
    )

    coordinator.verify_and_split_kv_cache_groups()

    # Both gid 1 and gid 2 share the c128 spec and merge, so both must be eagle.
    if vllm_version_is("0.34.0"):
        assert coordinator.single_type_managers[1].use_eagle is True
        assert coordinator.single_type_managers[2].use_eagle is True
        assert coordinator.single_type_managers[0].use_eagle is False
    else:
        assert {tuple(group.group_ids) for group in coordinator.attention_groups} == {(0,), (1, 2)}
        assert all(not manager.use_eagle for manager in coordinator.single_type_managers)


def test_deepseek_v4_detection_handles_non_mapping_nested_specs() -> None:
    kv_cache_spec = SimpleNamespace(
        kv_cache_specs=[
            SimpleNamespace(model_version="deepseek_v4"),
        ]
    )
    unknown_spec = SimpleNamespace(kv_cache_specs=object())

    assert _is_deepseek_v4_kv_cache_spec(kv_cache_spec)
    assert not _is_deepseek_v4_kv_cache_spec(unknown_spec)


@pytest.mark.parametrize("dcp,pcp", [(1, 1), (2, 1), (2, 4)])
def test_ascend_mamba_manager_uses_logical_block_size_with_prefix_caching(dcp, pcp) -> None:
    mamba_spec = LegacyMambaSpec(
        block_size=16,
        shapes=((1,),),
        dtypes=(torch.float32,),
        mamba_cache_mode=_MAMBA_CACHING_MODE,
    )
    block_pool = BlockPool(
        10,
        True,
        16,
        False,
        MagicMock(),
    )

    manager_kwargs = dict(
        block_pool=block_pool,
        enable_caching=True,
        kv_cache_group_id=1,
        dcp_world_size=dcp,
    )
    if vllm_version_is("0.34.0"):
        manager_kwargs["pcp_world_size"] = pcp
    manager_kwargs["scheduler_block_size"] = mamba_spec.block_size
    cache = mamba_spec if vllm_version_is("0.34.0") else KVCacheGroupSpec(["state"], mamba_spec)
    manager = AscendMambaManager(cache, **manager_kwargs)

    assert AscendMambaManager.__init__ is AscendMambaManager.__base__.__init__
    assert manager.dcp_world_size == 1
    if vllm_version_is("0.34.0"):
        assert manager.pcp_world_size == 1
    else:
        assert not hasattr(manager, "pcp_world_size")
    assert manager.block_size == mamba_spec.block_size
    assert manager.get_num_blocks_to_allocate("prefill", 16, [], 0, 0, 16, prefill_end=16) == 1


@pytest.mark.skipif(not vllm_version_is("0.34.0"), reason="Only vLLM v0.34.0 uses the lookup override")
def test_release_mamba_cache_lookup_ignores_dcp_sharding() -> None:
    """Mamba states are replicated, unlike DCP-sharded attention KV cache."""
    mamba_spec = LegacyMambaSpec(
        block_size=16,
        shapes=((1,),),
        dtypes=(torch.float32,),
        mamba_cache_mode="none",
    )

    base_mamba_manager = AscendMambaManager.__base__
    assert base_mamba_manager is not None
    with patch.object(base_mamba_manager, "find_longest_cache_hit", return_value=((), 0)) as find_cache_hit:
        AscendMambaManager.find_longest_cache_hit(
            block_hashes=[],
            max_length=0,
            kv_cache_group_ids=[1],
            block_pool=MagicMock(),
            kv_cache_spec=mamba_spec,
            alignment_tokens=16,
            dcp_world_size=8,
            pcp_world_size=1,
            drop_eagle_block=False,
        )

    assert find_cache_hit.call_args.kwargs["dcp_world_size"] == 1


@pytest.mark.skipif(vllm_version_is("0.34.0"), reason="Requires the native vLLM main coordinator")
def test_native_hybrid_cache_lookup_uses_mamba_group_dcp_size() -> None:
    register_all_kvcache_specs(None)
    dcp_world_size = 8
    mamba_block_size = 128
    full = FullAttentionSpec(
        block_size=mamba_block_size // dcp_world_size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
    )
    mamba = LegacyMambaSpec(
        block_size=mamba_block_size,
        shapes=((1,),),
        dtypes=(torch.float32,),
        mamba_cache_mode=_MAMBA_CACHING_MODE,
    )
    config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["full"], full), KVCacheGroupSpec(["mamba"], mamba)],
    )
    coordinator = get_kv_cache_coordinator(
        config,
        max_model_len=4096,
        enable_caching=True,
        dcp_world_size=dcp_world_size,
        hash_block_size=mamba_block_size,
        scheduler_block_size=mamba_block_size,
    )
    full_manager, mamba_manager = coordinator.single_type_managers
    assert full_manager.dcp_world_size == dcp_world_size
    assert mamba_manager.dcp_world_size == 1
    assert mamba_manager.find_longest_cache_hit.__module__ == "vllm.v1.core.single_type_kv_cache_manager"

    hashes = [b"a" * 32]
    request = SimpleNamespace(
        request_id="cached",
        block_hashes=hashes,
        num_prompt_tokens=mamba_block_size + 1,
        shared_prefix_boundary=None,
        status=RequestStatus.RUNNING,
    )
    for manager in coordinator.single_type_managers:
        manager.allocate_new_blocks(request.request_id, mamba_block_size, mamba_block_size)
    coordinator.cache_blocks(request, mamba_block_size)
    coordinator.free(request)

    hit_blocks, hit_tokens, uncached_tokens = coordinator.find_longest_cache_hit(hashes, mamba_block_size)
    assert hit_tokens == mamba_block_size
    assert uncached_tokens == 0
    assert tuple(map(len, hit_blocks)) == (1, 1)


@pytest.mark.parametrize(
    ("mamba_cache_mode", "enable_caching"),
    [("none", False), ("align", True)],
)
def test_ascend_mamba_manager_does_not_count_external_block_for_running_decode(
    mamba_cache_mode: str,
    enable_caching: bool,
) -> None:
    mamba_spec = MambaSpec(
        block_size=16,
        shapes=((1,),),
        dtypes=(torch.float32,),
        mamba_cache_mode=mamba_cache_mode,
    )
    block_pool = BlockPool(20, enable_caching, 16)
    manager = AscendMambaManager(
        kv_cache_spec=mamba_spec,
        block_pool=block_pool,
        enable_caching=enable_caching,
        kv_cache_group_id=0,
        scheduler_block_size=16,
    )

    manager.allocate_new_blocks("running", 8, 8)
    prediction_args = ("running", 9, [], 8, 9, False)
    upstream_prediction = super(
        AscendMambaManager, manager
    ).get_num_blocks_to_allocate(*prediction_args)
    ascend_prediction = manager.get_num_blocks_to_allocate(*prediction_args)
    free_before = block_pool.get_num_free_blocks()
    allocated = manager.allocate_new_blocks("running", 9, 9)

    assert upstream_prediction == 0
    assert ascend_prediction == upstream_prediction
    assert allocated == []
    assert block_pool.get_num_free_blocks() == free_before


def test_ascend_mamba_manager_preserves_external_cache_headroom_for_new_request(
) -> None:
    mamba_spec = MambaSpec(
        block_size=16,
        shapes=((1,),),
        dtypes=(torch.float32,),
        mamba_cache_mode="none",
    )
    manager = AscendMambaManager(
        kv_cache_spec=mamba_spec,
        block_pool=BlockPool(20, False, 16),
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=16,
    )

    prediction_args = ("new", 9, [], 8, 9, False)
    upstream_prediction = super(
        AscendMambaManager, manager
    ).get_num_blocks_to_allocate(*prediction_args)

    assert manager.req_to_blocks.get("new") is None
    assert manager.get_num_blocks_to_allocate(*prediction_args) == (
        upstream_prediction + 1
    )



def test_swa_reachable_block_mask_sparse_with_lcm_alignment() -> None:
    """Regression: when ``scheduler_block_size`` is aligned to ``lcm_block_size``
    (instead of the raw-block-size LCM), ``SlidingWindowManager.reachable_block_mask``
    must produce a sparse mask rather than returning ``None``.

    Before the fix, ``alignment_tokens`` was the LCM of raw block_sizes (e.g. 32),
    making ``need >= per_segment`` always true for Ascend's SWA configuration and
    the mask returned ``None`` (cache everything). After the fix the alignment is
    ``lcm_block_size`` (e.g. 4096), which is large enough that only the tail
    blocks within each segment need caching.
    """
    spec = SlidingWindowMLASpec(
        block_size=32,  # Ascend SWA block_size (--block-size 32)
        num_kv_heads=1,
        head_size=512,
        dtype=torch.float32,
        sliding_window=128,  # DeepSeek V4 window
        **_ratio_kwargs(1),
    )
    alignment_tokens = 4096  # lcm_block_size

    mask = SlidingWindowManager.reachable_block_mask(
        start_block=0,
        end_block=256,  # 256 × 32 = 8192 tokens (2 × alignment_tokens)
        alignment_tokens=alignment_tokens,
        **cache_lookup_params(spec),
        **({"use_eagle": False} if vllm_version_is("0.34.0") else {}),
        retention_interval=None,
    )

    # Must produce a sparse mask, not None.
    assert mask is not None, "should produce sparse mask with lcm alignment"

    true_blocks = sum(mask)

    # need = cdiv(window−1, block_size) = cdiv(127, 32) = 4
    # per_segment = alignment_tokens // block_size = 4096 // 32 = 128
    # Each 128-block segment caches the last 4 blocks (= 0 % sparse padding).
    total_blocks = len(mask)
    expected = 4 * (total_blocks // 128)
    assert true_blocks == expected, (
        f"expected {expected} cached blocks ({4}/{128} per segment), got {true_blocks}/{total_blocks}"
    )
    assert true_blocks > 0 and true_blocks < total_blocks, f"mask should be sparse, got {true_blocks}/{total_blocks}"


@pytest.mark.parametrize("dcp", [1, 2, 8])
def test_native_replicated_draft_owns_separate_group_and_block_span(dcp):
    specs = _make_kimi_k3_dspark_kv_cache_specs(draft_replication_size=2)
    assert _get_kimi_k3_dspark_mixed_kv_cache_groups(specs) is None
    layers = specs if vllm_version_is("0.34.0") else make_layer_cache_configs(specs)
    groups = planning._get_kv_cache_groups_uniform_page_size(layers)
    if vllm_version_is("0.34.0"):
        assert any(not g.kv_cache_spec.dcp_sharded and isinstance(g.kv_cache_spec, FullAttentionSpec) for g in groups)
    else:
        assert any(
            not g.dcp_sharded
            and g.manager_cls is FullAttentionManager
            and all(isinstance(spec, FullAttentionSpec) for spec in g.distinct_specs)
            for g in groups
        )
    config = _make_vllm_config(enable_prefix_caching=True, dcp=dcp, block_size=384)
    cache = KVCacheConfig(num_blocks=100, kv_cache_tensors=[], kv_cache_groups=groups)
    scheduler, hashed = resolve_kv_cache_block_sizes(cache, config)
    assert scheduler == 384 * dcp
    assert hashed == 384
    if vllm_version_is("0.34.0"):
        coordinator = _make_coordinator_for_effective_block_size(dcp_world_size=dcp, enable_caching=True)
        for group in groups:
            spec = group.kv_cache_spec
            assert coordinator._get_effective_block_size(spec) == spec.block_size * (dcp if spec.dcp_sharded else 1)
    else:
        for group in groups:
            expected = group.block_size * (dcp if group.dcp_sharded else 1)
            assert _native_manager(group, dcp, scheduler).block_size == expected


@pytest.mark.parametrize("dcp", [1, 2, 8])
@pytest.mark.parametrize("layout", ["LBHNC", "BLHNC"])
@pytest.mark.parametrize("num_blocks_override", [None, 5])
def test_native_draft_physical_pool_cannot_overwrite_target_or_state(dcp, layout, num_blocks_override):
    from vllm.config import CacheConfig

    target = AscendMLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    draft = FullAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.bfloat16,
        page_size_padded=target.page_size_bytes,
        dcp_sharded=False,
    )
    state = LegacyMambaSpec(
        block_size=4,
        shapes=((1,),),
        dtypes=(torch.float32,),
        page_size_padded=target.page_size_bytes,
        mamba_cache_mode="align",
    )
    groups = [
        KVCacheGroupSpec(["target"], target),
        KVCacheGroupSpec(["draft"], draft),
        KVCacheGroupSpec(["state"], state),
    ]
    config = SimpleNamespace(
        kv_transfer_config=None,
        cache_config=CacheConfig(block_size=4, num_gpu_blocks_override=num_blocks_override),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k3")),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )
    config.cache_config.kv_cache_layout = layout
    bytes_per_block = AscendKVCacheConfigBuilder()._get_pool_bytes_per_block(config, groups)
    assert bytes_per_block == target.page_size_bytes + draft.page_size_bytes
    builder = AscendKVCacheConfigBuilder()
    if not vllm_version_is("0.34.0"):
        from vllm.v1.kv_cache_interface import KVCacheGroup

        layer_configs = make_layer_cache_configs({"target": target, "draft": draft, "state": state})
        groups = [KVCacheGroup.from_layers({name: layout}) for name, layout in layer_configs.items()]
    assert _pool_bytes_per_block_from_builder(builder, config, groups) == bytes_per_block
    budget = 11 * bytes_per_block + bytes_per_block // 2
    expected_blocks = 11 if num_blocks_override is None else num_blocks_override
    if vllm_version_is("0.34.0"):
        planned = get_ascend_kv_cache_config_from_groups(config, groups, expected_blocks)
    else:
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
    if vllm_version_is("0.34.0"):
        replanned = get_ascend_kv_cache_config_from_groups(config, groups, num_blocks_override or 7)
    else:
        replanned = builder.get_kv_cache_config_from_groups(config, groups, num_blocks_override or 7)
    assert replanned.num_blocks == (7 if num_blocks_override is None else num_blocks_override)
