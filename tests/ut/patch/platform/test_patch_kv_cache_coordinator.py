# SPDX-License-Identifier: Apache-2.0
"""Exercise native hybrid cache groups, hash lookahead and per-group PD lookup."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, MambaSpec, ManagerConfig, PrefixLookupGroup

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import (
    AscendHybridKVCacheCoordinator,
)

HASH_BLOCK_SIZE = 128

FA_SPEC = FullAttentionSpec(
    block_size=128,
    num_kv_heads=1,
    head_size=8,
    dtype=torch.float32,
)
MAMBA_SPEC = MambaSpec(
    block_size=1536,
    shapes=((1,),),
    dtypes=(torch.float32,),
)


def _hybrid_config(*, retention_interval: int | None = None, extra_mamba: bool = False) -> KVCacheConfig:
    groups = [
        KVCacheGroup.from_layers({"fa-layer": FullAttentionManager.layer_config(FA_SPEC)}),
        KVCacheGroup.from_layers(
            {
                "mamba-layer": MambaManager.layer_config(
                    replace(MAMBA_SPEC, block_size=HASH_BLOCK_SIZE), enable_prefix_caching=True
                )
            },
        ),
    ]
    if extra_mamba:
        groups.append(
            KVCacheGroup.from_layers(
                {
                    "other-mamba-layer": MambaManager.layer_config(
                        replace(MAMBA_SPEC, block_size=HASH_BLOCK_SIZE), enable_prefix_caching=True
                    )
                }
            )
        )
    return KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=retention_interval,
    )


def _make_coordinator(
    *,
    use_eagle: bool,
    kv_transfer_config=None,
    retention_interval: int | None = None,
    extra_mamba: bool = False,
):
    kv_cache_config = _hybrid_config(retention_interval=retention_interval, extra_mamba=extra_mamba)
    # The kv-transfer config is attached by the
    # get_kv_cache_config_from_groups builder in real engine startup.
    kv_cache_config.kv_transfer_config = kv_transfer_config
    return AscendHybridKVCacheCoordinator(
        kv_cache_config=kv_cache_config,
        max_model_len=4096,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        hash_block_size=HASH_BLOCK_SIZE,
        scheduler_block_size=HASH_BLOCK_SIZE,
        max_in_flight_tokens=4096,
        num_hash_lookahead_tokens=int(use_eagle),
    )


@pytest.mark.parametrize("retention_interval", [None, 0, 384])
def test_coordinator_uses_resolved_retention_interval(retention_interval):
    coordinator = _make_coordinator(use_eagle=False, retention_interval=retention_interval)
    assert coordinator.retention_interval == retention_interval


def test_cache_groups_share_block_pool_lookahead():
    coordinator = _make_coordinator(
        use_eagle=True,
        kv_transfer_config=SimpleNamespace(is_kv_producer=False, is_kv_consumer=True),
    )
    assert coordinator.block_pool.num_hash_lookahead_tokens == 1
    assert [group.group_ids for group in coordinator.attention_groups] == [[0], [1]]
    assert all(not hasattr(manager, "use_eagle") for manager in coordinator.single_type_managers)


def test_disabled_speculation_uses_zero_hash_lookahead():
    coordinator = _make_coordinator(use_eagle=False)
    assert coordinator.block_pool.num_hash_lookahead_tokens == 0
    assert all(not hasattr(manager, "use_eagle") for manager in coordinator.single_type_managers)


def test_mamba_cache_group_uses_prefix_caching():
    coordinator = _make_coordinator(use_eagle=True)
    assert coordinator.block_pool.num_hash_lookahead_tokens == 1
    assert coordinator.attention_groups[1].group_ids == [1]
    assert coordinator.attention_groups[1].manager_config.params.enable_prefix_caching


def _kv_transfer_config(*, is_kv_producer: bool, is_kv_consumer: bool):
    return SimpleNamespace(
        is_kv_producer=is_kv_producer,
        is_kv_consumer=is_kv_consumer,
    )


def test_coordinator_reads_producer_tag():
    coordinator = _make_coordinator(
        use_eagle=True,
        kv_transfer_config=_kv_transfer_config(is_kv_producer=True, is_kv_consumer=False),
    )
    assert coordinator.kv_cache_config.kv_transfer_config.is_kv_producer
    assert coordinator.block_pool.num_hash_lookahead_tokens == 1


def test_coordinator_non_producer_tag():
    coordinator = _make_coordinator(
        use_eagle=True,
        kv_transfer_config=_kv_transfer_config(is_kv_producer=False, is_kv_consumer=True),
    )
    assert coordinator.kv_cache_config.kv_transfer_config.is_kv_consumer
    assert coordinator.block_pool.num_hash_lookahead_tokens == 1


def test_coordinator_reads_standalone_drop_exemption():
    # No kv-transfer config attached: a standalone instance. Not a PD
    # producer, but every content-hash match is a verified local prompt
    # block, so the EAGLE drop is suppressed just like on the producer.
    coordinator = _make_coordinator(use_eagle=True, kv_transfer_config=None)
    assert coordinator.kv_cache_config.kv_transfer_config is None
    assert coordinator.block_pool.num_hash_lookahead_tokens == 1


@pytest.mark.parametrize("use_eagle", [True, False])
@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        None,
        _kv_transfer_config(is_kv_producer=True, is_kv_consumer=False),
        _kv_transfer_config(is_kv_producer=False, is_kv_consumer=True),
        _kv_transfer_config(is_kv_producer=True, is_kv_consumer=True),
    ],
)
def test_mamba_managers_use_block_pool_lookahead(kv_transfer_config, use_eagle):
    coordinator = _make_coordinator(
        use_eagle=use_eagle,
        kv_transfer_config=kv_transfer_config,
        extra_mamba=True,
    )
    for manager, group in zip(
        coordinator.single_type_managers[1:], coordinator.kv_cache_config.kv_cache_groups[1:], strict=True
    ):
        assert not hasattr(manager, "drop_eagle_checkpoint_block")
        assert manager.block_pool.num_hash_lookahead_tokens == int(use_eagle)
        assert group.manager_config.params.enable_prefix_caching


@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        SimpleNamespace(is_kv_producer=True, is_kv_consumer=False),
        None,
    ],
)
def test_kv_cache_config_builder_mounts_kv_transfer_config(monkeypatch, kv_transfer_config):
    from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder

    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    sentinel_config = SimpleNamespace()
    monkeypatch.setattr(DefaultKVCacheConfigBuilder, "get_kv_cache_config_from_groups", lambda *args: sentinel_config)
    vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k3")),
        kv_transfer_config=kv_transfer_config,
    )
    result = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(vllm_config, [], 0)
    assert result is sentinel_config
    assert result.kv_transfer_config is kv_transfer_config
    return


@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        SimpleNamespace(is_kv_producer=False, is_kv_consumer=True),
        None,
    ],
)
def test_public_builder_mounts_kv_transfer_config_on_default_path(monkeypatch, kv_transfer_config):
    from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder

    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    # A generic layout matches no Ascend divisor, so the public builder
    # returns through the upstream default materializer. The PD consumer
    # role must ride on that result too: the hybrid coordinator treats a
    # config without it as standalone and would skip the EAGLE replay block
    # drop used for external cache loads.
    sentinel_config = SimpleNamespace()
    vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="llama")),
        kv_transfer_config=kv_transfer_config,
    )
    monkeypatch.setattr(
        DefaultKVCacheConfigBuilder,
        "get_kv_cache_config_from_groups",
        lambda self, vllm_config, groups, num_blocks: sentinel_config,
    )
    result = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(
        vllm_config, [KVCacheGroupSpec(["fa-layer"], FA_SPEC, False)], 8
    )
    assert result is sentinel_config
    assert result.kv_transfer_config is kv_transfer_config


class _RecordingManager:
    """Reports a hit equal to the offered max_length (never shrinks it) and
    records the ``drop_eagle_block`` flag the coordinator passed."""

    supports_fine_grained_hash_lookup = False
    Params = type(None)
    calls: list[dict] = []

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes,
        max_length,
        kv_cache_group_ids,
        block_pool,
        alignment_tokens,
        drop_eagle_block=None,
        dcp_world_size=1,
        pcp_world_size=1,
        **kwargs,
    ):
        cls.calls.append(
            {"max_length": max_length, "drop_eagle_block": drop_eagle_block, "dcp_world_size": dcp_world_size}
        )
        return (([],), max_length)


class _RecordingFA(_RecordingManager):
    calls = []


class _RecordingMamba(_RecordingManager):
    calls = []


def _make_lookup_coordinator():
    coordinator = AscendHybridKVCacheCoordinator.__new__(AscendHybridKVCacheCoordinator)
    coordinator.dcp_world_size = 1
    coordinator.hash_block_size = HASH_BLOCK_SIZE
    coordinator.scheduler_block_size = None
    coordinator.lcm_block_size = MAMBA_SPEC.block_size
    coordinator.enable_partial_hash_hits = False
    coordinator.enable_caching = True
    coordinator.block_pool = object()
    coordinator.kv_cache_config = SimpleNamespace(kv_cache_groups=[object(), object()])
    coordinator.scheduler_block_size = HASH_BLOCK_SIZE
    coordinator.num_reprefillable_tokens = 0
    coordinator.kv_cache_config.kv_cache_groups = [
        SimpleNamespace(prefix_cacheable=True, kv_cache_specs={}) for _ in range(2)
    ]
    coordinator.single_type_managers = [
        SimpleNamespace(
            block_size=spec.block_size, block_pool=coordinator.block_pool, dcp_world_size=1, pcp_world_size=1
        )
        for spec in (FA_SPEC, MAMBA_SPEC)
    ]
    coordinator.attention_groups = [
        PrefixLookupGroup(ManagerConfig(_RecordingFA, None), FA_SPEC.block_size, [0]),
        PrefixLookupGroup(ManagerConfig(_RecordingMamba, None), MAMBA_SPEC.block_size, [1]),
    ]
    # Newer PD/partial-hit revisions cap the offered hit length at lookup
    # entry. That behavior is outside this regression's scope; install a
    # pass-through stub so the drop-gating logic runs with the original
    # length. On the baseline revision the method does not exist and no stub
    # is needed.
    if hasattr(AscendHybridKVCacheCoordinator, "_producer_hit_cap"):
        coordinator.pd_has_state_groups = False
        coordinator.enable_partial_hash_hits = False
        coordinator._producer_hit_cap = lambda length: length
    return coordinator


def test_standard_lookup_uses_native_manager_policy():
    coordinator = _make_lookup_coordinator()
    hashes = [bytes(32)] * (2048 // HASH_BLOCK_SIZE)
    coordinator.find_longest_cache_hit(block_hashes=hashes, max_cache_hit_length=2048)
    assert _RecordingFA.calls[-1]["drop_eagle_block"] is None
    assert _RecordingMamba.calls[-1]["drop_eagle_block"] is None


def test_per_group_lookup_uses_native_manager_policy():
    coordinator = _make_lookup_coordinator()
    hashes = [bytes(32)] * (2048 // HASH_BLOCK_SIZE)
    _, lengths = coordinator.find_longest_cache_hit_per_group(hashes, 2048)
    assert _RecordingFA.calls[-1]["drop_eagle_block"] is None
    assert _RecordingMamba.calls[-1]["drop_eagle_block"] is None
    assert lengths == (2048, 2048)


def test_per_group_lookup_matches_scheduler_call_convention():
    # RecomputeScheduler / DyntraLBScheduler / BalanceScheduler all call with
    # exactly two positional args: (request.block_hashes, request.num_tokens-1).
    coordinator = _make_lookup_coordinator()
    block_hashes = ["hash-0", "hash-1"]
    blocks, hit_lengths = coordinator.find_longest_cache_hit_per_group(block_hashes, 4095)
    assert len(blocks) == 2
    assert _RecordingFA.calls[-1]["max_length"] == 4095
    assert hit_lengths == (4095, 4095)


def test_per_group_lookup_preserves_replicated_draft_positions():
    coordinator = _make_lookup_coordinator()
    coordinator.dcp_world_size = 2
    draft_spec = replace(FA_SPEC, is_draft=True, dcp_sharded=False)
    target_manager, draft_manager = coordinator.single_type_managers
    target_manager.dcp_world_size = coordinator.dcp_world_size
    draft_manager.block_size = draft_spec.block_size
    coordinator.attention_groups[1] = PrefixLookupGroup(
        ManagerConfig(_RecordingMamba, None), draft_spec.block_size, [1]
    )
    coordinator.find_longest_cache_hit_per_group([], 2048)
    assert _RecordingFA.calls[-1]["dcp_world_size"] == 2
    assert _RecordingMamba.calls[-1]["dcp_world_size"] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
