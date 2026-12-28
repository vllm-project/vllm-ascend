# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""The role-tiered layout re-lays Core's HiSparse page groups by residency class."""

from types import SimpleNamespace

import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig
from vllm.config.attention import HiSparseConfig
from vllm.platforms import current_platform
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    HiSparseDeviceManager,
    HiSparseHotManager,
)
from vllm.v1.hisparse.layout import get_hisparse_kv_cache_groups
from vllm.v1.kv_cache_interface import (
    HiSparseHotPageSpec,
    HiSparsePageSpec,
    KVCacheGroup,
    KVCacheGroupRole,
    KVCacheLayerConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

import vllm_ascend.hisparse.layout as layout_module
from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.ascend_config import AscendConfig, HisparseResidencyConfig, SparseKVOffloadConfig
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.hisparse.layout import get_hisparse_layout
from vllm_ascend.hisparse.tiered.layout import repack_role_tiered_groups
from vllm_ascend.hisparse.tiered.spec import (
    HISPARSE_FOLLOWER_CLASS,
    HISPARSE_LEADER_CLASS,
    AscendHiSparseHotPageSpec,
    AscendHiSparsePageSpec,
    hisparse_residency_class,
    with_residency_class,
)

_PAGE_MANAGERS = (HiSparseDeviceManager, HiSparseHotManager)


@pytest.fixture(autouse=True)
def _hisparse_backend(monkeypatch):
    """Core's planning resolves a HiSparse backend class; the layout does not depend on which."""
    monkeypatch.setattr(
        current_platform, "get_hisparse_backend_cls", lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend"
    )


def _hisparse_layers(
    num_layers: int,
    leaders: set[int],
    *,
    indexer_head_size: int = 128,
    kv: tuple[str, int | None] = ("bfloat16", None),
    indexer_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, KVCacheLayerConfig]:
    """GLM-shaped sparse-MLA layers: ``leaders`` produce their index group's
    top-k, the other layers reuse it; every layer has an indexer page.

    ``kv`` is the KV cache's ``(dtype, state_content_bytes)``; a C8 cache
    stores 656 bytes per row whatever the 576-element latent says."""
    layers: dict[str, KVCacheLayerConfig] = {}
    for i in range(num_layers):
        dtype, state_content_bytes = kv
        layers[f"model.layers.{i}.self_attn"] = FullAttentionManager.layer_config(
            MLAAttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=576,
                dtype=getattr(torch, dtype),
                state_content_bytes=state_content_bytes,
                cache_role=SparseCacheRole.SPARSE,
                is_index_group_leader=i in leaders,
            )
        )
        layers[f"model.layers.{i}.self_attn.indexer"] = FullAttentionManager.layer_config(
            MLAAttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=indexer_head_size,
                dtype=indexer_dtype,
                cache_role=SparseCacheRole.INDEXER,
            )
        )
    return layers


def _hisparse_config(tiered: bool) -> SimpleNamespace:
    """What the layout reads from the vLLM config: Core's HiSparse on, and the
    Ascend residency key under ``additional_config``."""
    return SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=HiSparseConfig()),
        additional_config={"hisparse_residency_config": {"role_tiered_offload": tiered}},
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=128), max_model_len=4096, supports_kv_cache_grouping=False
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            world_size=1,
            distributed_executor_backend="mp",
        ),
        cache_config=SimpleNamespace(
            prefix_cache_retention_interval=None,
            kv_cache_layout=KVCacheLayout.BLHNC.name,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=16, max_num_batched_tokens=8192, disable_hybrid_kv_cache_manager=False
        ),
        speculative_config=None,
        max_in_flight_tokens=4096,
    )


def _hisparse_groups(tiered: bool, layers: dict[str, KVCacheLayerConfig]) -> list[KVCacheGroup]:
    """What the builder plans: Core's groups, re-laid by residency class."""
    config = _hisparse_config(tiered)
    return repack_role_tiered_groups(config, get_hisparse_kv_cache_groups(config, layers), layers)


def _page_groups(groups: list[KVCacheGroup], manager) -> list[KVCacheGroup]:
    return [g for g in groups if g.manager_cls is manager]


def _layer_indices(group: KVCacheGroup) -> list[int]:
    return sorted(int(name.split(".layers.")[1].split(".")[0]) for name in group.layer_names)


def _block_bytes(groups: list[KVCacheGroup]) -> int:
    """Pool block size: the largest device group's page."""
    return max(g.page_size_bytes for g in groups if not g.host_resident)


GLM_LEADERS = {0, 1, 2} | set(range(6, 78, 4))


def test_hisparse_role_tiered_layout_splits_leaders_from_followers():
    """Leaders and followers draw separate blocks; the split moves block
    boundaries only, so a page costs the same block bytes and the host source
    and indexer groups are untouched."""
    layers = _hisparse_layers(8, {0, 1, 2, 6})
    legacy = _hisparse_groups(False, layers)
    tiered = _hisparse_groups(True, layers)
    for groups in (legacy, tiered):
        resident = _page_groups(groups, HiSparseDeviceManager)
        hot = _page_groups(groups, HiSparseHotManager)
        # Hot mirrors resident: same classes, same layers.
        assert [_layer_indices(g) for g in hot] == [_layer_indices(g) for g in resident]
        assert sorted(i for g in resident for i in _layer_indices(g)) == list(range(8))
        assert all(hisparse_residency_class(h) == hisparse_residency_class(r) for h, r in zip(hot, resident))

    def by_class(groups):
        classes = {}
        for g in _page_groups(groups, HiSparseDeviceManager):
            classes.setdefault(hisparse_residency_class(g), []).append(_layer_indices(g))
        return classes

    legacy_by_class = by_class(legacy)
    assert set(legacy_by_class) == {"leader"}
    assert any(set(b) & {0, 1, 2, 6} and set(b) - {0, 1, 2, 6} for b in legacy_by_class["leader"]), (
        "the legacy layout mixes both roles in one block"
    )
    tiered_by_class = by_class(tiered)
    assert set(tiered_by_class) == {"leader", "follower"}
    for bucket in tiered_by_class["leader"]:
        assert set(bucket) <= {0, 1, 2, 6}
    for bucket in tiered_by_class["follower"]:
        assert not set(bucket) & {0, 1, 2, 6}
        # The split moves block boundaries only: the indexer page, which is never
        # released, still sets the pool's block in both layouts, so a page costs
        # the same block bytes per resident group and a tiered pool can be sized
        # to hold as many pages as the legacy one. Leaders pack across index
        # groups; a follower unit never shares a block with another.
        layers = _hisparse_layers(8, {0, 1, 2, 6}, indexer_head_size=288)
        legacy = _hisparse_groups(False, layers)
        tiered = _hisparse_groups(True, layers)
        block = _block_bytes(legacy)
        assert _block_bytes(tiered) == block == 4 * layers["model.layers.0.self_attn"].spec.page_size_bytes
        resident = {
            role: [
                _layer_indices(g)
                for g in _page_groups(tiered, HiSparseDeviceManager)
                if hisparse_residency_class(g) == role
            ]
            for role in ("leader", "follower")
        }
        assert resident["leader"] == [[0, 1, 2, 6]]
        assert resident["follower"] == [[3, 4, 5, 7]]
        assert _block_bytes([g for g in tiered if g.role is KVCacheGroupRole.HISPARSE_INDEXER]) == block
        layouts = {tiered: _hisparse_groups(tiered, layers) for tiered in (False, True)}
        # The host source group and the indexer group do not depend on the split.
        assert [g.layer_names for g in layouts[True][:2]] == [g.layer_names for g in layouts[False][:2]]
        assert layouts[True][0].kv_cache_specs == layouts[False][0].kv_cache_specs
        assert _block_bytes(layouts[True]) == _block_bytes(layouts[False])


@pytest.mark.parametrize(
    "kv,indexer_head_size,indexer_dtype,leaders_per_block",
    [
        # bf16 KV; the indexer page holds 5.4 KV pages.
        (("bfloat16", None), 40, torch.bfloat16, 5),
        # C8 KV (656-byte rows) under the production indexer page of GLM-5.2
        # with indexer_kv_dtype int8: 4.16 KV pages per block.
        (("int8", 656), 35, torch.int8, 4),
    ],
)
def test_hisparse_role_tiered_layout_glm_shape(kv, indexer_head_size, indexer_dtype, leaders_per_block):
    # GLM-5.2 shape: 78 layers, top-k produced at layers 0, 1, 2 and every
    # fourth layer from 6, so every index group after the first three has
    # three followers. Legacy gives each index group a block (20 groups);
    # tiered packs leaders up to the block and keeps each follower unit in a
    # block of its own, with the same block bytes. The C8 geometry of the
    # production model packs four leaders to a block (6 + 19 groups).
    layers = _hisparse_layers(
        78,
        GLM_LEADERS,
        indexer_head_size=indexer_head_size,
        kv=kv,
        indexer_dtype=indexer_dtype,
    )
    legacy = _hisparse_groups(False, layers)
    tiered = _hisparse_groups(True, layers)
    block = _block_bytes(legacy)
    assert _block_bytes(tiered) == block
    page = layers["model.layers.0.self_attn"].spec.page_size_bytes
    assert leaders_per_block * page < block < (leaders_per_block + 1) * page

    def resident(groups, role=None):
        return [
            _layer_indices(g)
            for g in _page_groups(groups, HiSparseDeviceManager)
            if role is None or hisparse_residency_class(g) == role
        ]

    assert len(resident(legacy)) == 20
    leaders = 21
    leader_groups = [leaders_per_block] * (leaders // leaders_per_block) + [leaders % leaders_per_block]
    if leader_groups[-1] == 0:
        leader_groups.pop()
    # Resident groups only; the indexer adds one in both layouts.
    assert len(resident(tiered)) == len(leader_groups) + 19
    assert sorted(map(len, resident(tiered, "leader")), reverse=True) == leader_groups
    assert sorted(map(len, resident(tiered, "follower")), reverse=True) == [3] * 19
    assert {i for b in resident(tiered, "leader") for i in b} == GLM_LEADERS
    assert (
        sum(g.role is KVCacheGroupRole.HISPARSE_INDEXER for g in tiered)
        == sum(g.role is KVCacheGroupRole.HISPARSE_INDEXER for g in legacy)
        == 1
    )

    def device_groups(groups):
        return [g for g in groups if not g.host_resident]

    # A page costs more blocks in the tiered layout: the follower units leave
    # the rest of their blocks empty (resident and hot groups mirror each
    # other; the indexer is one group in both layouts).
    assert len(device_groups(tiered)) == 2 * (len(leader_groups) + 19) + 1
    assert len(device_groups(legacy)) == 2 * 20 + 1


@pytest.mark.parametrize("freq", [2, 3, 5])
def test_hisparse_role_tiered_layout_fills_blocks_for_any_follower_ratio(freq):
    # Every freq-th layer produces top-k (freq - 1 followers per leader).
    # Whatever the ratio, the block stays the indexer page, a follower unit
    # never straddles two blocks, leaders fill all but their last block, and
    # the indexer stays one group.
    layers = _hisparse_layers(78, set(range(0, 78, freq)), indexer_head_size=64)
    legacy = _hisparse_groups(False, layers)
    tiered = _hisparse_groups(True, layers)
    page = layers["model.layers.0.self_attn"].spec.page_size_bytes
    block = _block_bytes(tiered)
    assert block == _block_bytes(legacy)
    leader_pages = block // page
    resident = {
        role: [
            _layer_indices(g)
            for g in _page_groups(tiered, HiSparseDeviceManager)
            if hisparse_residency_class(g) == role
        ]
        for role in ("leader", "follower")
    }
    units: list[list[int]] = []
    for i in range(78):
        if i % freq == 0:
            units.append([])
        else:
            units[-1].append(i)
    units = [unit for unit in units if unit]
    assert sorted(i for b in resident["follower"] for i in b) == sorted(i for unit in units for i in unit)
    for bucket in resident["follower"]:
        covered = [unit for unit in units if unit[0] in bucket]
        assert sorted(i for unit in covered for i in unit) == bucket
    assert [len(b) for b in resident["leader"][:-1]] == [leader_pages] * (len(resident["leader"]) - 1)
    assert 0 < len(resident["leader"][-1]) <= leader_pages
    assert sum(g.role is KVCacheGroupRole.HISPARSE_INDEXER for g in tiered) == 1


def test_hisparse_role_tiered_layout_without_followers_matches_legacy():
    # Without index sharing there is nothing to split: same blocks, same
    # classes, one indexer group.
    layers = _hisparse_layers(6, set(range(6)))
    legacy = _hisparse_groups(False, layers)
    tiered = _hisparse_groups(True, layers)
    assert [(g.layer_names, g.manager_cls) for g in legacy] == [(g.layer_names, g.manager_cls) for g in tiered]
    assert all(
        hisparse_residency_class(g) == "leader"
        for g in _page_groups(tiered, HiSparseDeviceManager) + _page_groups(tiered, HiSparseHotManager)
    )
    assert sum(g.role is KVCacheGroupRole.HISPARSE_INDEXER for g in tiered) == 1
    # Core re-resolves block sizes; the class travels with the spec.
    spec = AscendHiSparsePageSpec(block_size=64, page_size=1024, residency_class="follower")
    assert spec.copy_with_new_block_size(128).residency_class == "follower"
    hot = AscendHiSparseHotPageSpec(block_size=64, page_size=1024, residency_class="follower")
    assert hot.copy_with_new_block_size(128).residency_class == "follower"
    with pytest.raises(ValueError, match="residency_class"):
        AscendHiSparsePageSpec(block_size=64, page_size=1024, residency_class="other")


def _hybrid_layers(num_layers: int, leaders: set[int]) -> dict[str, KVCacheLayerConfig]:
    """The hybrid shape: a recurrent state, native SFA indexer pages and sparse
    MLA layers, each managed by the manager its spec declares."""
    specs: dict[str, KVCacheSpec] = {
        f"model.layers.{i}.self_attn": MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
            cache_role=SparseCacheRole.SPARSE,
            is_index_group_leader=i in leaders,
        )
        for i in range(num_layers)
    }
    specs.update(
        {
            f"model.layers.{i}.self_attn.indexer": AscendSFAIndexerCacheSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.bfloat16,
                cache_role=SparseCacheRole.INDEXER,
            )
            for i in range(num_layers)
        }
    )
    specs["model.layers.0.mamba"] = MambaSpec(block_size=64, shapes=((32,),), dtypes=(torch.float32,))
    return make_layer_cache_configs(specs)


def test_hybrid_sfa_layout_keeps_classes_apart_and_packs_leaders_together(monkeypatch):
    leaders = {0, 1, 2, 6}
    layers = _hybrid_layers(8, leaders)
    # Core's scorer needs the full engine config. It prefers the stride that
    # fills a block, which packs the leaders of both index groups together;
    # counting the device groups does the same here.
    monkeypatch.setattr(
        layout_module.kv_cache_planning,
        "_max_memory_usage_bytes_from_groups",
        lambda builder, config, groups: sum(1 for group in groups if not group.host_resident),
    )

    def hybrid_groups(tiered):
        config = _hisparse_config(tiered)
        specs = tuple(layer.spec for layer in layers.values())
        return get_hisparse_layout(specs).make_groups(config, layers)

    plain = hybrid_groups(False)
    tiered = hybrid_groups(True)
    for groups in (plain, tiered):
        resident = _page_groups(groups, HiSparseDeviceManager)
        hot = _page_groups(groups, HiSparseHotManager)
        # Hot mirrors resident: same classes, same layers, every sparse layer once.
        assert [_layer_indices(g) for g in hot] == [_layer_indices(g) for g in resident]
        assert sorted(i for g in resident for i in _layer_indices(g)) == list(range(8))
        assert [hisparse_residency_class(h) for h in hot] == [hisparse_residency_class(r) for r in resident]
    # Flag off is the legacy layout: Core's untagged pages keep every index
    # group together, and the host, indexer and recurrent groups do not move.
    plain_resident = _page_groups(plain, HiSparseDeviceManager)
    assert all(type(spec) is HiSparsePageSpec for g in plain_resident for spec in g.kv_cache_specs.values())
    assert any(set(_layer_indices(g)) & leaders and set(_layer_indices(g)) - leaders for g in plain_resident), (
        "the legacy layout keeps a leader with its followers"
    )
    others = [(g.layer_names, g.manager_cls) for g in tiered if g.manager_cls not in _PAGE_MANAGERS]
    assert others == [(g.layer_names, g.manager_cls) for g in plain if g.manager_cls not in _PAGE_MANAGERS]
    # Flag on: a block holds one class. The four leader pages fill the block
    # the scorer picks, so the leaders of every index group share it, while
    # the follower units of index groups 2 and 6 ({3, 4, 5} and {7}) stay whole.
    tiered_resident = _page_groups(tiered, HiSparseDeviceManager)
    by_class = {
        cls: [set(_layer_indices(g)) for g in tiered_resident if hisparse_residency_class(g) == cls]
        for cls in (HISPARSE_LEADER_CLASS, HISPARSE_FOLLOWER_CLASS)
    }
    assert by_class == {HISPARSE_LEADER_CLASS: [{0, 1, 2, 6}], HISPARSE_FOLLOWER_CLASS: [{3, 4, 5, 7}]}


def test_hisparse_residency_config_is_one_switch():
    """The key is the one switch of the layout; the release policy keeps its
    measured defaults and rejects anything else."""
    vllm_config = SimpleNamespace(additional_config={"hisparse_residency_config": {"role_tiered_offload": True}})
    assert HisparseResidencyConfig.from_vllm_config(vllm_config) == HisparseResidencyConfig(role_tiered_offload=True)
    vllm_config.additional_config["hisparse_residency_config"] = {"role_tiered_offload": True, "leader_pin": False}
    # pydantic rejects keys the config does not declare.
    with pytest.raises(ValueError):
        HisparseResidencyConfig.from_vllm_config(vllm_config)
    vllm_config.additional_config["hisparse_residency_config"] = True
    with pytest.raises(ValueError):
        HisparseResidencyConfig.from_vllm_config(vllm_config)
    # Through AscendConfig the switch is validated against HiSparse being on.
    ascend_config = AscendConfig(
        sparse_kv_offload_config=SparseKVOffloadConfig(),
        hisparse_residency_config={"role_tiered_offload": True},
    )
    assert ascend_config.hisparse_residency_config == HisparseResidencyConfig(role_tiered_offload=True)
    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    AscendConfig(sparse_kv_offload_config=SparseKVOffloadConfig()).hisparse_residency_config.validate(vllm_config)
    # The tiered layout re-lays HiSparse groups: without HiSparse there is nothing to re-lay.
    with pytest.raises(ValueError, match="requires HiSparse"):
        ascend_config.hisparse_residency_config.validate(vllm_config)
    vllm_config.attention_config.hisparse_config = HiSparseConfig()
    ascend_config.hisparse_residency_config.validate(vllm_config)


def test_page_specs_carry_their_residency_class():
    core = HiSparsePageSpec(block_size=64, page_size=1024)
    leader = with_residency_class(core, HISPARSE_LEADER_CLASS)
    follower = with_residency_class(core, HISPARSE_FOLLOWER_CLASS)
    # Classes compare unequal, so layers of different classes never merge into one spec.
    assert follower == AscendHiSparsePageSpec(block_size=64, page_size=1024, residency_class="follower")
    assert follower != leader
    # Re-tagging a tagged page spec yields the other class.
    assert with_residency_class(follower, HISPARSE_LEADER_CLASS) == leader
    # Tagging keeps the page kind and geometry.
    assert type(leader) is AscendHiSparsePageSpec
    assert (leader.block_size, leader.page_size) == (core.block_size, core.page_size)
    hot = with_residency_class(
        HiSparseHotPageSpec(block_size=64, page_size=1024, block_stride_alignment=64),
        HISPARSE_FOLLOWER_CLASS,
    )
    assert type(hot) is AscendHiSparseHotPageSpec and isinstance(hot, HiSparseHotPageSpec)
    assert (hot.block_size, hot.page_size, hot.block_stride_alignment) == (64, 1024, 64)
    assert hot.residency_class == follower.residency_class == HISPARSE_FOLLOWER_CLASS
    # A group Core laid out has no class of its own: it reads as the leader class.
    layers = _hisparse_layers(8, {0, 1, 2, 6})
    (core_group,) = _page_groups(_hisparse_groups(False, layers), HiSparseDeviceManager)[:1]
    assert hisparse_residency_class(core_group) == HISPARSE_LEADER_CLASS
