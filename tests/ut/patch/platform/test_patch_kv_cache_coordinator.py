# SPDX-License-Identifier: Apache-2.0
"""Exercise native hybrid cache groups, hash lookahead and per-group PD lookup."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import vllm.v1.core.kv_cache_coordinator as upstream
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    MambaSpec,
    ManagerConfig,
    MLAAttentionSpec,
    PrefixLookupGroup,
)
from vllm.v1.request import Request

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, LegacyMambaSpec
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import (
    AscendHybridKVCacheCoordinator,
    _verified_prefix,
    get_kv_cache_coordinator,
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
    if retention_interval == 384:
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


@pytest.mark.parametrize(("lookahead", "pages"), [(1, 2), (2, 1)])
def test_full_prompt_import_does_not_publish_unproven_draft_after_decode(lookahead, pages):
    from vllm_ascend.distributed.kv_transfer.utils.utils import remote_prefix_tokens

    init_none_hash(sha256)
    config = _hybrid_config()
    config.kv_cache_groups = config.kv_cache_groups[:1]
    coordinator = get_kv_cache_coordinator(
        config,
        max_model_len=1024,
        max_in_flight_tokens=1024,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        scheduler_block_size=HASH_BLOCK_SIZE,
        hash_block_size=HASH_BLOCK_SIZE,
        num_hash_lookahead_tokens=lookahead,
    )
    length = 2 * HASH_BLOCK_SIZE
    request = Request(
        request_id="full-prompt",
        prompt_token_ids=list(range(length)),
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        block_hasher=get_request_block_hasher(HASH_BLOCK_SIZE, sha256, lookahead),
    )
    request.kv_transfer_params = {"do_remote_prefill": True}
    assert remote_prefix_tokens(request, length, 0, HASH_BLOCK_SIZE, lookahead) == length
    # D overwrites only the last draft position. With two-token lookahead,
    # the penultimate imported position also depended on the producer sample.
    request.append_output_token_ids([1001, 1002])
    request.num_computed_tokens = length
    coordinator.allocate_new_blocks(request.request_id, length, length)
    coordinator.cache_blocks(request, length)
    assert coordinator.find_longest_cache_hit(request.block_hashes, length)[1] == pages * HASH_BLOCK_SIZE


def test_missing_handoff_metadata_cannot_authorize_a_draft_import():
    from vllm_ascend.distributed.kv_transfer.utils.utils import remote_prefix_tokens

    request = SimpleNamespace(kv_transfer_params=None, prompt_token_ids=list(range(129)))
    assert remote_prefix_tokens(request, 128, 0, 128, 1) == 0
    request.kv_transfer_params = {"_ascend_mtp_cache_limit": None}
    assert _verified_prefix(request, 128, 1, 128) == 128
    assert remote_prefix_tokens(request, 128, 0, None, 1) == 0
    assert request.kv_transfer_params["_ascend_defer_mtp_tail_cache"]


@pytest.mark.parametrize("replay", [False, True])
def test_hash_limit_is_not_a_partial_state_checkpoint(replay):
    # T = B - 1, H < B. An imported draft with an unverified final
    # position must not publish B even as decode crosses the page.
    page = 9 * HASH_BLOCK_SIZE
    limit = page - HASH_BLOCK_SIZE
    request = Request(
        request_id="late-proof",
        prompt_token_ids=list(range(page)),
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
    )
    request.kv_transfer_params = (
        {"_ascend_defer_mtp_tail_cache": True} if replay else {"_ascend_mtp_cache_limit": limit}
    )
    request.num_computed_tokens = limit + 1
    # Preserve an actual scheduled partial checkpoint, never synthesize
    # one from the publication limit on a later decode step.
    assert _verified_prefix(request, limit, 1, page) == limit
    assert _verified_prefix(request, page - 1, 1, page) == 0
    for step in range(1, 17):
        request.num_computed_tokens = page + step
        assert _verified_prefix(request, page + step, 1, page) == (page if replay else 0)


@pytest.mark.parametrize(
    ("num_pages", "tail", "lookahead"),
    [(1, "verified", 1), (5, "verified", 1), (1, "replay", 1), (1, "replay", 2), (2, "private", 1)],
)
def test_lookahead_hash_preserves_hybrid_mtp_hit(num_pages, tail, lookahead):
    init_none_hash(sha256)
    config = _hybrid_config(retention_interval=None if tail == "private" else 0)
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
        num_hash_lookahead_tokens=lookahead,
    )
    prefix_len = num_pages * HASH_BLOCK_SIZE
    request = Request(
        request_id="warm",
        prompt_token_ids=list(range(prefix_len + 2)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(HASH_BLOCK_SIZE, sha256, lookahead),
    )
    if tail == "private":
        # An aligned Mamba allocation only keeps the last state. Finish a
        # first chunk before allocating the second to create a real checkpoint.
        coordinator.allocate_new_blocks(request.request_id, HASH_BLOCK_SIZE, HASH_BLOCK_SIZE)
        coordinator.cache_blocks(request, HASH_BLOCK_SIZE)
    coordinator.allocate_new_blocks(request.request_id, prefix_len, prefix_len)
    if tail == "private":
        # The imported final draft position has no matching proof, even
        # after generation completes the second page.
        request.kv_transfer_params = {"_ascend_mtp_cache_limit": HASH_BLOCK_SIZE}
        request.num_computed_tokens = prefix_len + 1
    elif tail == "replay":
        request.kv_transfer_params = {"_ascend_defer_mtp_tail_cache": True}
        request.num_computed_tokens = prefix_len + lookahead
        request.num_in_flight_tokens = 1
        coordinator.cache_blocks(request, prefix_len)
        assert coordinator.find_longest_cache_hit(request.block_hashes, prefix_len)[1] == 0
        request.num_in_flight_tokens = 0
    coordinator.cache_blocks(request, prefix_len)
    coordinator.free(request)

    # Dense retention lets us distinguish the earlier verified checkpoint
    # from the later private page. Sparse runs retain the last full page.
    expected = HASH_BLOCK_SIZE if tail == "private" else prefix_len
    max_hit = request.num_prompt_tokens - 1
    assert coordinator.find_longest_cache_hit(request.block_hashes, max_hit)[1] == expected
    _, group_hits = coordinator.find_longest_cache_hit_per_group(request.block_hashes, max_hit)
    assert group_hits == (expected, expected)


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


@pytest.mark.parametrize(("retention", "sample"), [(None, 888), (0, 888), (0, 253)])
@pytest.mark.parametrize("release_method", ["free", "pop_blocks_for_free"])
@pytest.mark.parametrize("hybrid", [True, False])
def test_private_decode_release(retention, sample, release_method, hybrid):
    from vllm_ascend.distributed.kv_transfer.utils.utils import remote_prefix_tokens

    init_none_hash(sha256)
    config = _hybrid_config(retention_interval=retention)
    if not hybrid:
        config.kv_cache_groups = config.kv_cache_groups[1:]
    config.kv_transfer_config = _kv_transfer_config(is_kv_producer=True, is_kv_consumer=True)
    coordinator = get_kv_cache_coordinator(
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
    request = Request(
        request_id="probe",
        prompt_token_ids=list(range(254)),
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        block_hasher=get_request_block_hasher(128, sha256, 1),
    )
    request.kv_transfer_params = {"do_remote_prefill": True, "last_token_id": sample, "remote_hash_lookahead": 1}
    assert remote_prefix_tokens(request, 253, 0, 128, 1) == 253
    verified = sample == request.prompt_token_ids[253]
    assert request.kv_transfer_params.get("_ascend_mtp_cache_limit") == (None if verified else 128)
    coordinator.allocate_new_blocks(request.request_id, 253, 253)
    request.num_computed_tokens = 253
    coordinator.cache_blocks(request, 253)
    for n in (254, 255, 256):
        coordinator.allocate_new_blocks(request.request_id, n, n)
        coordinator.cache_blocks(request, n)
        request.num_computed_tokens = n
        request.append_output_token_ids(n)

    def query():
        return [
            coordinator.block_pool.get_cached_block(request.block_hashes[1], [i]) is not None
            for i in range(len(config.kv_cache_groups))
        ]

    if not verified:
        assert not any(query())
    # Newer Core publishes retained states before a connector stores them.
    if hasattr(upstream.KVCacheCoordinator, "cache_retained_blocks"):
        coordinator.cache_retained_blocks(request)
        assert query() == ([False, verified] if hybrid else [verified])
    getattr(coordinator, release_method)(request)
    assert len(request.block_hashes) == 2
    assert query() == ([False, verified] if hybrid else [verified])


def test_retried_import_keeps_private_tail_through_release():
    from vllm_ascend.distributed.kv_transfer.utils.utils import remote_prefix_tokens
    from vllm_ascend.patch.platform.patch_kv_cache_coordinator import _release_request

    request = SimpleNamespace(
        prompt_token_ids=list(range(130)),
        block_hashes=[b"a", b"b"],
        kv_transfer_params={"remote_hash_lookahead": 2},
        num_computed_tokens=258,
        num_in_flight_tokens=0,
    )
    assert remote_prefix_tokens(request, 129, 0, 128, 2) == 0
    assert remote_prefix_tokens(request, 129, 128, 128, 2) == 1
    assert _verified_prefix(request, 256, 2, 128) == 128
    assert _release_request(request, 2, 128).block_hashes == [b"a"]
    request.num_in_flight_tokens = 129
    assert _verified_prefix(request, 256, 2, 128) == 0
    assert request.block_hashes == [b"a", b"b"]
