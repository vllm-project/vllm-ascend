# SPDX-License-Identifier: Apache-2.0
"""Exercise native hybrid cache groups, hash lookahead and per-group PD lookup."""

from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

import pytest
import torch
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MambaSpec,
    ManagerConfig,
    MLAAttentionSpec,
    PrefixLookupGroup,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.request import Request

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, LegacyMambaSpec
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import (
    AscendHybridKVCacheCoordinator,
)
from vllm_ascend.utils import vllm_version_is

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
    if retention_interval == 384 and not vllm_version_is("0.35.0"):
        with pytest.raises(ValueError, match="must be 0 or None"):
            _make_coordinator(use_eagle=False, retention_interval=retention_interval)
        return
    coordinator = _make_coordinator(use_eagle=False, retention_interval=retention_interval)
    assert coordinator.retention_interval == retention_interval


@pytest.mark.parametrize("dcp_world_size", [1, 4])
def test_group_block_sizes_reflect_replicated_draft_geometry(dcp_world_size):
    target = replace(FA_SPEC, block_size=16, dcp_sharded=True)
    draft = replace(target, is_draft=True, dcp_sharded=False)
    config = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"target": FullAttentionManager.layer_config(target)}),
            KVCacheGroup.from_layers({"draft": FullAttentionManager.layer_config(draft)}),
        ],
    )
    coordinator = AscendHybridKVCacheCoordinator(
        kv_cache_config=config,
        max_model_len=1024,
        max_in_flight_tokens=1024,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=dcp_world_size,
        hash_block_size=16,
        scheduler_block_size=16 * dcp_world_size,
    )

    assert tuple(manager.block_size for manager in coordinator.single_type_managers) == (16 * dcp_world_size, 16)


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


@pytest.mark.parametrize("num_pages", [1, 5])
def test_lookahead_hash_preserves_hybrid_mtp_hit(num_pages):
    init_none_hash(sha256)
    config = _hybrid_config(retention_interval=0)
    config.num_blocks = 16
    config.kv_transfer_config = _kv_transfer_config(is_kv_producer=True, is_kv_consumer=True)
    coordinator = AscendHybridKVCacheCoordinator(
        config,
        max_model_len=1024,
        max_in_flight_tokens=1024,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        scheduler_block_size=HASH_BLOCK_SIZE,
        hash_block_size=HASH_BLOCK_SIZE,
        num_hash_lookahead_tokens=1,
    )
    prefix_len = num_pages * HASH_BLOCK_SIZE
    request = Request(
        request_id="warm",
        prompt_token_ids=list(range(prefix_len + 2)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(HASH_BLOCK_SIZE, sha256, 1),
    )
    coordinator.allocate_new_blocks(request.request_id, prefix_len, prefix_len)
    coordinator.cache_blocks(request, prefix_len)
    coordinator.free(request)

    # Sparse Mamba retention leaves the replay checkpoint at the last full page.
    max_hit = request.num_prompt_tokens - 1
    assert coordinator.find_longest_cache_hit(request.block_hashes, max_hit)[1] == prefix_len
    _, group_hits = coordinator.find_longest_cache_hit_per_group(request.block_hashes, max_hit)
    assert group_hits == (prefix_len, prefix_len)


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


def _compressed_prefix_request(request_id: str, token_ids: list[int], hash_block_size: int) -> Request:
    sampling_params = SamplingParams(max_tokens=1)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    return Request(
        request_id=request_id,
        prompt_token_ids=token_ids,
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(hash_block_size, sha256),
    )


def test_hybrid_coordinator_rejects_partial_compressed_prefix_hit() -> None:
    init_none_hash(sha256)
    physical_block_size = 128
    logical_block_size = physical_block_size * 4
    request_a_tokens = list(range(logical_block_size))
    request_b_tokens = request_a_tokens.copy()
    request_b_tokens[physical_block_size + 7] = 999_999

    request_a = _compressed_prefix_request("a", request_a_tokens, physical_block_size)
    request_b = _compressed_prefix_request("b", request_b_tokens, physical_block_size)
    compressed_spec = MLAAttentionSpec(
        block_size=logical_block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        model_version="deepseek_v4",
        tokens_per_state=4,
    )
    full_spec = FullAttentionSpec(
        block_size=physical_block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    coordinator = AscendHybridKVCacheCoordinator(
        kv_cache_config=KVCacheConfig(
            num_blocks=16,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(["compressed"], compressed_spec),
                KVCacheGroupSpec(["full"], full_spec),
            ],
        ),
        max_model_len=logical_block_size,
        max_in_flight_tokens=logical_block_size,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        hash_block_size=physical_block_size,
        scheduler_block_size=logical_block_size,
    )

    for manager in coordinator.single_type_managers:
        manager.allocate_new_blocks(
            request_a.request_id,
            num_tokens=logical_block_size,
            num_tokens_main_model=logical_block_size,
        )
        manager.cache_blocks(
            request_a,
            num_tokens=logical_block_size,
            replay_boundaries=(logical_block_size,),
        )

    per_group_blocks, per_group_hits = coordinator.find_longest_cache_hit_per_group(
        request_a.block_hashes,
        max_cache_hit_length=logical_block_size,
    )
    assert isinstance(per_group_hits, tuple)
    assert per_group_hits == (logical_block_size, logical_block_size)
    assert all(per_group_blocks)

    hit_result = coordinator.find_longest_cache_hit(
        request_b.block_hashes,
        max_cache_hit_length=logical_block_size,
    )
    hit_blocks, hit_length, _ = hit_result

    assert hit_length == 0
    assert hit_blocks == ([], [])


def test_hybrid_coordinator_truncates_every_full_attention_group() -> None:
    init_none_hash(sha256)
    hash_block_size = 2
    block_size = 2 * hash_block_size
    coordinator = AscendHybridKVCacheCoordinator(
        kv_cache_config=KVCacheConfig(
            num_blocks=32,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["full_a"],
                    FullAttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                ),
                KVCacheGroupSpec(
                    ["full_b"],
                    FullAttentionSpec(
                        block_size=2 * block_size,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                ),
                KVCacheGroupSpec(
                    ["mamba"],
                    LegacyMambaSpec(
                        block_size=block_size,
                        shapes=((1,),),
                        dtypes=(torch.float32,),
                        mamba_cache_mode="align",
                    ),
                ),
            ],
        ),
        max_model_len=8192,
        max_in_flight_tokens=8192,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        hash_block_size=hash_block_size,
        scheduler_block_size=2 * block_size,
    )
    request = _compressed_prefix_request(
        "a",
        [index // hash_block_size for index in range(24)],
        hash_block_size,
    )

    for group_id in (0, 1):
        group_block_size = block_size * (1 + group_id)
        num_full_blocks = len(request.prompt_token_ids) // group_block_size
        blocks = coordinator.block_pool.get_new_blocks(num_full_blocks)
        coordinator.block_pool.cache_full_blocks(
            request=request,
            blocks=blocks,
            num_cached_blocks=0,
            num_full_blocks=num_full_blocks,
            block_size=group_block_size,
            kv_cache_group_id=group_id,
        )

    mamba_block = coordinator.block_pool.get_new_blocks(1)[0]
    coordinator.block_pool.cache_partial_block(
        request=request,
        block=mamba_block,
        num_tokens=6,
        kv_cache_group_id=2,
        block_size=block_size,
    )

    hit_blocks, hit_length, _ = coordinator.find_longest_cache_hit(
        request.block_hashes,
        max_cache_hit_length=len(request.prompt_token_ids),
    )

    assert hit_length == 6
    assert [len(blocks) for blocks in hit_blocks] == [2, 1, 2]


DFLASH_BLOCK_SIZE = 4608
DFLASH_MATCH_UNIT = 64


def _plan_dflash_cache(unit=DFLASH_MATCH_UNIT, draft_block=DFLASH_BLOCK_SIZE):
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dflash"),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True,
            prefix_match_unit=unit,
            block_size=DFLASH_BLOCK_SIZE,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
        ),
        model_config=SimpleNamespace(
            supports_kv_cache_grouping=False, hf_config=SimpleNamespace(model_type="qwen3_5_text")
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        kv_transfer_config=None,
    )
    spec = AttentionSpec(block_size=DFLASH_BLOCK_SIZE, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    window = replace(spec, block_size=draft_block, page_size_padded=spec.page_size_bytes)
    state = MambaSpec(block_size=DFLASH_BLOCK_SIZE, shapes=((spec.page_size_bytes,),), dtypes=(torch.uint8,))
    layers = {
        "target": FullAttentionManager.layer_config(spec),
        "draft": replace(DFlashSlidingWindowManager.layer_config(window, sliding_window=4096), is_draft=True),
        "gdn": MambaManager.layer_config(state, enable_prefix_caching=True),
    }
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(config, layers, resolve_dcp_interleave=False)
    return config, KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)


class TestDFlashPrefixCache(TestCase):
    def _init_cache(self, draft_block=DFLASH_BLOCK_SIZE, lookahead=0, unit=DFLASH_MATCH_UNIT):
        config, cache = _plan_dflash_cache(unit, draft_block)
        sizes = resolve_kv_cache_block_sizes(cache, config)
        scheduler_block_size, hash_block_size = sizes
        alignment = resolve_cache_hit_alignment_tokens(cache, config, *sizes)
        if unit is not None:
            self.assertEqual(alignment, unit)
        self.coordinator = AscendHybridKVCacheCoordinator(
            kv_cache_config=cache,
            max_model_len=32768,
            max_in_flight_tokens=8192,
            enable_caching=True,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            num_hash_lookahead_tokens=lookahead,
        )
        self.pool = self.coordinator.block_pool
        self.draft = next(m for m in self.coordinator.single_type_managers if isinstance(m, DFlashSlidingWindowManager))
        self.assertIs(type(self.draft), DFlashSlidingWindowManager)
        self.assertEqual(self.draft.cache_hit_alignment_tokens, alignment)
        self.hashes = [i.to_bytes(8, "big") for i in range(1, 6400 // hash_block_size + 1)]
        self.request = SimpleNamespace(
            request_id="prompt",
            num_prompt_tokens=6000,
            block_hashes=self.hashes[: 6000 // hash_block_size],
            shared_prefix_boundary=0,
        )

    def _lookup(self, limit=6199, length=6200):
        (blocks,), hit = self.draft.find_longest_cache_hit(
            self.hashes[: length // self.pool.hash_block_size],
            limit,
            [self.draft.kv_cache_group_id],
            self.pool,
            self.draft.block_size,
            self.draft.manager_config,
            self.draft.cache_hit_alignment_tokens,
            num_request_tokens=length,
        )
        return blocks, hit

    def test_small_draft_pages_and_hash_lookahead(self):
        # A draft may have 128-token physical blocks while the target uses 4608.
        self._init_cache(draft_block=128, lookahead=2)
        self.request.num_prompt_tokens = 129
        self.request.block_hashes = self.hashes[:2]
        draft = self.draft
        self.assertEqual(draft.block_size, 128)
        draft.allocate_new_blocks("prompt", 129, 129)
        draft.cache_blocks(self.request, 127, replay_boundaries=())
        blocks, hit = self._lookup(limit=128, length=130)
        self.assertEqual(hit, 64)
        self.assertEqual(blocks, draft.req_to_blocks["prompt"][:1])

    def test_prefix_granularity(self):
        # Include non-powers of two and the native whole-block lookup.
        for unit in range(1, DFLASH_BLOCK_SIZE + 1):
            if DFLASH_BLOCK_SIZE % unit:
                continue
            with self.subTest(unit=unit):
                self._init_cache(unit=unit)
                draft = self.draft
                blocks = draft.allocate_new_blocks("prompt", 6000, 6000)
                draft.cache_blocks(self.request, 6000, replay_boundaries=())
                hit_blocks, hit = self._lookup()
                self.assertEqual(hit, 5999 // unit * unit)
                self.assertEqual(hit_blocks, blocks[:1] if hit == DFLASH_BLOCK_SIZE else blocks)

    def test_default_granularity(self):
        # Mixed pages can match at the GCD while scheduling still uses the LCM.
        for block, scheduler, alignment, hit in [
            (4608, 4608, 4608, 4608),
            (128, 4608, 128, 5888),
            (1024, 9216, 512, 5632),
        ]:
            with self.subTest(block=block):
                self._init_cache(draft_block=block, unit=None)
                self.assertEqual(self.coordinator.scheduler_block_size, scheduler)
                self.assertEqual(self.draft.cache_hit_alignment_tokens, alignment)
                self.draft.allocate_new_blocks("prompt", 6000, 6000)
                self.draft.cache_blocks(self.request, 6000, replay_boundaries=())
                self.assertEqual(self._lookup()[1], hit)

    def test_invalid_unit_and_regular_sliding_window(self):
        config, cache = _plan_dflash_cache(unit=100)
        with self.assertRaisesRegex(ValueError, "divisible"):
            resolve_kv_cache_block_sizes(cache, config)

        config.cache_config.prefix_match_unit = 64
        draft = next(g for g in cache.kv_cache_groups if "draft" in g.layer_names)
        draft.manager_config = SlidingWindowManager.config(sliding_window=4096)
        with self.assertRaisesRegex(ValueError, "SlidingWindowManager"):
            resolve_kv_cache_block_sizes(cache, config)

    def test_chunked_prompt_and_private_tail(self):
        self._init_cache()
        draft = self.draft
        source = draft.allocate_new_blocks("prompt", 6000, 6000)
        draft.cache_blocks(self.request, DFLASH_BLOCK_SIZE, retention_interval=0, replay_boundaries=())
        self.assertEqual(self._lookup()[1], DFLASH_BLOCK_SIZE)
        draft.cache_blocks(self.request, 6000, retention_interval=0, replay_boundaries=())
        # Newer pools mark newly published blocks unmaterialized until the next step.
        if hasattr(self.pool, "new_step_starts"):
            self.pool.new_step_starts()
        blocks, hit = self._lookup()
        self.assertEqual(hit, 5952)
        self.assertEqual(blocks, source)
        self.assertEqual(self._lookup(limit=5800)[1], 5760)
        draft.add_local_computed_blocks("next", blocks, hit, 0)
        draft.allocate_new_blocks("next", 6200, 6200)
        self.assertIs(draft.req_to_blocks["next"][0], source[0])
        self.assertIsNot(draft.req_to_blocks["next"][1], source[1])
        self.assertIs(self._lookup()[0][-1], source[1])

    def test_window_hole_and_unread_null_tail(self):
        self._init_cache()
        # A tail alone cannot prove the first block still needed by the draft.
        self.pool.cache_partial_block(
            self.request, self.pool.get_new_blocks(1)[0], 5952, self.draft.kv_cache_group_id, DFLASH_BLOCK_SIZE
        )
        self.assertEqual(self._lookup(), ([], 0))
        # A longer request moves the window past the missing block.
        blocks, hit = self._lookup(limit=5952, length=9000)
        self.assertEqual(hit, 5952)
        self.assertEqual([block.is_null for block in blocks], [True, False])
        blocks, hit = self._lookup(limit=5952, length=16000)
        self.assertEqual(hit, 5952)
        self.assertEqual(blocks, [self.pool.null_block] * 2)
        self.draft.add_local_computed_blocks("long", blocks, hit, 0)
        self.assertEqual(self.draft.allocate_new_blocks("long", 16000, 16000), self.draft.req_to_blocks["long"][2:])
        self.assertTrue(self.draft.req_to_blocks["long"][1].is_null)

    def test_long_prefill_releases_old_draft_pages(self):
        self._init_cache()
        draft = self.draft
        for end in range(8192, 32769, 8192):
            draft.remove_skipped_blocks("long", end - 8192)
            draft.allocate_new_blocks("long", end, end)
        draft.remove_skipped_blocks("long", 32768)
        blocks = draft.req_to_blocks["long"]
        self.assertEqual([i for i, block in enumerate(blocks) if not block.is_null], [6, 7])

    def test_connector_reconciles_shorter_draft_tail(self):
        self._init_cache()
        for manager in self.coordinator.single_type_managers:
            gid = manager.kv_cache_group_id
            block, tail = self.pool.get_new_blocks(2)
            self.pool.cache_full_blocks(self.request, [block], 0, 1, DFLASH_BLOCK_SIZE, gid)
            end = 5504 if manager is self.draft else 5952
            self.pool.cache_partial_block(self.request, tail, end, gid, DFLASH_BLOCK_SIZE)
        if hasattr(self.pool, "new_step_starts"):
            self.pool.new_step_starts()
        blocks, hits = self.coordinator.find_longest_cache_hit_per_group(self.hashes, 6199, 6200)
        # GDN has no checkpoint at 5504. All groups can resume at 4608.
        self.assertEqual(hits, (DFLASH_BLOCK_SIZE, DFLASH_BLOCK_SIZE, DFLASH_BLOCK_SIZE))
        self.assertTrue(all(len(group) == 1 for group in blocks))
