# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the hybrid coordinator MTP + prefix-cache fix.

The patch ``0001-fix-mtp-prefix-cache-hit-hybrid-pd`` makes three changes to
``AscendHybridKVCacheCoordinator``:

1. ``eagle_group_ids`` fallback flags **only FullAttention** groups when no
   group carries ``is_eagle_group`` (Mamba/GDN groups must stay out because
   draft models have no mamba layers).
2. The standard ``find_longest_cache_hit`` skips the EAGLE last-block drop on
   the PD prefill producer and on standalone instances. The role is derived
   from ``kv_transfer_config`` (``is_kv_producer and not is_kv_consumer``),
   attached onto ``KVCacheConfig`` by the ``get_kv_cache_config_from_groups``
   builder in ``vllm_ascend.core.kv_cache_config_builder``, and read back by
   the coordinator - no role environment variable is involved.
3. ``find_longest_cache_hit_per_group`` applies the same drop gating and
   keeps the ``(block_hashes, max_cache_hit_length)`` call convention used by
   RecomputeScheduler / DyntraLB / BalanceScheduler.
4. The producer/standalone EAGLE block-drop suppression is applied inline
   inside ``Scheduler._mamba_block_aligned_split`` (see
   ``patch_mamba_block_aligned_split``): on a pure producer or a standalone
   instance the EAGLE block-drop bit (``use_eagle`` on vLLM 0.28.x,
   ``use_eagle_block_drop`` on newer revisions) is cleared for the duration
   of the original call. Otherwise the scheduler's one-page backoff
   suppresses the final full mamba-align chunk split and the boundary state
   is never materialized. Consumers / kv_both instances pass through
   unchanged. The scheduler-side behavior itself is exercised in
   ``test_patch_mamba_block_aligned_split``.

The lookahead regression exercises the real block pool and cache managers on
CPU. The role-specific tests use lightweight doubles to record drop decisions.
"""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import single_type_kv_cache_manager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec, MambaSpec, MLAAttentionSpec
from vllm.v1.request import Request

from tests.ut.kvpp_utils import release_pcp_kwargs
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, LegacyMambaSpec
from vllm_ascend.patch.platform import patch_kv_cache_coordinator as mod
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import (
    AscendHybridKVCacheCoordinator,
)
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.34.0"):
    from vllm.v1.core.kv_cache_coordinator import SpecGroup
else:
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
    from vllm.v1.kv_cache_interface import KVCacheGroup, ManagerConfig, PrefixLookupGroup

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
    **({"mamba_cache_mode": "align"} if vllm_version_is("0.34.0") else {}),
)


# ---------------------------------------------------------------------------
# Lightweight doubles for the real __init__ path (fix ① / role detection)
# ---------------------------------------------------------------------------


class _FakeBlockPool:
    def __init__(self, *args, **kwargs):
        pass


class _FakeFAManager:
    def __init__(self, block_size: int):
        self.block_size = block_size
        self.use_eagle = False


class _FakeMambaManager:
    def __init__(self, block_size: int):
        self.block_size = block_size
        self.use_eagle = False
        self.drop_eagle_checkpoint_block = False


def _fake_manager_factory(*, kv_cache_spec: KVCacheSpec, dcp_world_size: int, **_kwargs: object):
    block_size = kv_cache_spec.block_size * (dcp_world_size if kv_cache_spec.dcp_sharded else 1)
    if isinstance(kv_cache_spec, MambaSpec):
        return _FakeMambaManager(block_size)
    return _FakeFAManager(block_size)


def _hybrid_config(
    *, mamba_eagle: bool = False, retention_interval: int | None = None, extra_mamba: bool = False
) -> KVCacheConfig:
    if vllm_version_is("0.34.0"):
        groups = [
            KVCacheGroupSpec(["fa-layer"], FA_SPEC, False),
            KVCacheGroupSpec(["mamba-layer"], MAMBA_SPEC, mamba_eagle),
        ]
        if extra_mamba:
            groups.append(KVCacheGroupSpec(["other-mamba-layer"], MAMBA_SPEC, False))
    else:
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
    monkeypatch,
    *,
    use_eagle: bool,
    kv_transfer_config=None,
    mamba_eagle: bool = False,
    retention_interval: int | None = None,
    extra_mamba: bool = False,
):
    if vllm_version_is("0.34.0"):
        monkeypatch.setattr(mod, "BlockPool", _FakeBlockPool)
        monkeypatch.setattr(mod, "MambaManager", _FakeMambaManager)
        monkeypatch.setattr(mod, "get_manager_for_kv_cache_spec", _fake_manager_factory)
    kv_cache_config = _hybrid_config(
        mamba_eagle=mamba_eagle, retention_interval=retention_interval, extra_mamba=extra_mamba
    )
    # The kv-transfer config is attached by the
    # get_kv_cache_config_from_groups builder in real engine startup.
    kv_cache_config.kv_transfer_config = kv_transfer_config
    coordinator_options: dict[str, Any] = (
        {"use_eagle": use_eagle, "pcp_world_size": 1}
        if vllm_version_is("0.34.0")
        else {"max_in_flight_tokens": 4096, "num_hash_lookahead_tokens": int(use_eagle)}
    )
    return AscendHybridKVCacheCoordinator(
        kv_cache_config=kv_cache_config,
        max_model_len=4096,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        hash_block_size=HASH_BLOCK_SIZE,
        scheduler_block_size=HASH_BLOCK_SIZE,
        **coordinator_options,
    )


@pytest.mark.parametrize("retention_interval", [None, 0, 384])
def test_coordinator_uses_resolved_retention_interval(monkeypatch, retention_interval):
    if retention_interval == 384 and not vllm_version_is("0.34.0"):
        with pytest.raises(ValueError, match="must be 0 or None"):
            _make_coordinator(monkeypatch, use_eagle=False, retention_interval=retention_interval)
        return
    coordinator = _make_coordinator(monkeypatch, use_eagle=False, retention_interval=retention_interval)
    assert coordinator.retention_interval == retention_interval


@pytest.mark.skipif(not vllm_version_is("0.34.0"), reason="Tests the vLLM 0.34.0 Ascend coordinator")
@pytest.mark.parametrize("dcp_world_size", [1, 4])
def test_group_block_sizes_reflect_replicated_draft_geometry(dcp_world_size):
    target = replace(FA_SPEC, block_size=16)
    draft = replace(target, is_draft=True, dcp_sharded=False)
    kv_cache_config = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["target"], target),
            KVCacheGroupSpec(["draft"], draft),
        ],
    )
    coordinator = mod.get_kv_cache_coordinator(
        kv_cache_config,
        max_model_len=1024,
        dcp_world_size=dcp_world_size,
        hash_block_size=16,
        scheduler_block_size=16 * dcp_world_size,
    )

    assert coordinator.group_block_sizes == (16 * dcp_world_size, 16)


# ---------------------------------------------------------------------------
# Fix ①: eagle fallback must not flag mamba groups
# ---------------------------------------------------------------------------


def test_eagle_fallback_flags_only_full_attention_group(monkeypatch):
    coordinator = _make_coordinator(
        monkeypatch,
        use_eagle=True,
        kv_transfer_config=SimpleNamespace(is_kv_producer=False, is_kv_consumer=True),
    )
    if vllm_version_is("0.34.0"):
        assert coordinator.eagle_group_ids == {0}
        assert coordinator.single_type_managers[0].use_eagle is True
        assert coordinator.single_type_managers[1].use_eagle is False
    else:
        assert coordinator.block_pool.num_hash_lookahead_tokens == 1
        assert [group.group_ids for group in coordinator.attention_groups] == [[0], [1]]
        assert all(not hasattr(manager, "use_eagle") for manager in coordinator.single_type_managers)


def test_no_eagle_group_when_speculative_decoding_disabled(monkeypatch):
    coordinator = _make_coordinator(monkeypatch, use_eagle=False)
    if vllm_version_is("0.34.0"):
        assert coordinator.eagle_group_ids == set()
        assert all(not manager.use_eagle for manager in coordinator.single_type_managers)
    else:
        assert coordinator.block_pool.num_hash_lookahead_tokens == 0
        assert all(not hasattr(manager, "use_eagle") for manager in coordinator.single_type_managers)


def test_explicit_eagle_group_marker_takes_precedence(monkeypatch):
    # DeepSeek-V4-style annotation path: a flagged group must be respected
    # even when it is the mamba group (fallback must not overwrite it).
    coordinator = _make_coordinator(monkeypatch, use_eagle=True, mamba_eagle=True)
    if vllm_version_is("0.34.0"):
        assert coordinator.eagle_group_ids == {1}
    else:
        assert coordinator.block_pool.num_hash_lookahead_tokens == 1
        assert coordinator.attention_groups[1].group_ids == [1]
        assert coordinator.attention_groups[1].manager_config.params.enable_prefix_caching


# ---------------------------------------------------------------------------
# Fix ② role detection: kv_transfer_config (attached by the kv-cache-utils
# builder) -> coordinator
# ---------------------------------------------------------------------------


def _kv_transfer_config(*, is_kv_producer: bool, is_kv_consumer: bool):
    return SimpleNamespace(
        is_kv_producer=is_kv_producer,
        is_kv_consumer=is_kv_consumer,
    )


@pytest.mark.parametrize(("lookahead", "pages"), [(1, 2), (2, 1)])
def test_full_prompt_import_does_not_publish_unproven_draft_after_decode(lookahead, pages):
    from vllm_ascend.distributed.kv_transfer.utils.utils import remote_prefix_tokens

    init_none_hash(sha256)
    if vllm_version_is("0.34.0"):
        single_type_kv_cache_manager.register_all_kvcache_specs(None)
    config = _hybrid_config()
    config.kv_cache_groups = config.kv_cache_groups[:1]
    coordinator = mod.get_kv_cache_coordinator(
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
    assert mod._verified_prefix(request, limit, 1, page) == limit
    assert mod._verified_prefix(request, page - 1, 1, page) == 0
    for step in range(1, 17):
        request.num_computed_tokens = page + step
        assert mod._verified_prefix(request, page + step, 1, page) == (page if replay else 0)


@pytest.mark.parametrize(
    ("num_pages", "tail", "lookahead"),
    [(1, "verified", 1), (5, "verified", 1), (1, "replay", 1), (1, "replay", 2), (2, "private", 1)],
)
def test_lookahead_hash_preserves_hybrid_mtp_hit(num_pages, tail, lookahead):
    if vllm_version_is("0.34.0"):
        single_type_kv_cache_manager.register_all_kvcache_specs(None)
    init_none_hash(sha256)
    config = _hybrid_config(retention_interval=None if tail == "private" else 0)
    config.num_blocks = 16
    core_options: dict[str, Any] = {}
    if vllm_version_is("0.34.0"):
        config.kv_cache_groups = [
            KVCacheGroupSpec(["target", "draft"], FA_SPEC, is_eagle_group=True),
            KVCacheGroupSpec(["state"], replace(MAMBA_SPEC, block_size=HASH_BLOCK_SIZE)),
        ]
        core_options = {"use_eagle": False, "pcp_world_size": 1}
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
        **core_options,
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
    if vllm_version_is("0.34.0"):
        coordinator.free(request.request_id)
    else:
        coordinator.free(request)

    # Dense retention lets us distinguish the earlier verified checkpoint
    # from the later private page. Sparse runs retain the last full page.
    expected = HASH_BLOCK_SIZE if tail == "private" else prefix_len
    max_hit = request.num_prompt_tokens - 1
    assert coordinator.find_longest_cache_hit(request.block_hashes, max_hit)[1] == expected
    _, group_hits = coordinator.find_longest_cache_hit_per_group(request.block_hashes, max_hit)
    assert group_hits == (expected, expected)


def test_coordinator_reads_producer_tag(monkeypatch):
    coordinator = _make_coordinator(
        monkeypatch,
        use_eagle=True,
        kv_transfer_config=_kv_transfer_config(is_kv_producer=True, is_kv_consumer=False),
    )
    if vllm_version_is("0.34.0"):
        assert coordinator.skips_eagle_block_drop is True
    else:
        assert coordinator.kv_cache_config.kv_transfer_config.is_kv_producer
        assert coordinator.block_pool.num_hash_lookahead_tokens == 1


def test_coordinator_non_producer_tag(monkeypatch):
    coordinator = _make_coordinator(
        monkeypatch,
        use_eagle=True,
        kv_transfer_config=_kv_transfer_config(is_kv_producer=False, is_kv_consumer=True),
    )
    if vllm_version_is("0.34.0"):
        assert coordinator.skips_eagle_block_drop is False
    else:
        assert coordinator.kv_cache_config.kv_transfer_config.is_kv_consumer
        assert coordinator.block_pool.num_hash_lookahead_tokens == 1


def test_coordinator_reads_standalone_drop_exemption(monkeypatch):
    # No kv-transfer config attached: a standalone instance. Not a PD
    # producer, but every content-hash match is a verified local prompt
    # block, so the EAGLE drop is suppressed just like on the producer.
    coordinator = _make_coordinator(monkeypatch, use_eagle=True, kv_transfer_config=None)
    if vllm_version_is("0.34.0"):
        assert coordinator.skips_eagle_block_drop is True
    else:
        assert coordinator.kv_cache_config.kv_transfer_config is None
        assert coordinator.block_pool.num_hash_lookahead_tokens == 1


@pytest.mark.parametrize(
    ("kv_transfer_config", "expected"),
    [
        (_kv_transfer_config(is_kv_producer=True, is_kv_consumer=False), True),
        (_kv_transfer_config(is_kv_producer=False, is_kv_consumer=True), False),
        (_kv_transfer_config(is_kv_producer=True, is_kv_consumer=True), False),
        (_kv_transfer_config(is_kv_producer=False, is_kv_consumer=False), False),
        (None, True),
    ],
)
def test_skips_eagle_block_drop_role_semantics(kv_transfer_config, expected):
    assert mod._skips_eagle_block_drop(kv_transfer_config) is expected


@pytest.mark.parametrize(
    ("kv_transfer_config", "use_eagle", "mamba_eagle", "expected"),
    [
        pytest.param(None, True, True, False, id="standalone"),
        pytest.param(_kv_transfer_config(is_kv_producer=True, is_kv_consumer=False), True, True, False, id="producer"),
        pytest.param(_kv_transfer_config(is_kv_producer=False, is_kv_consumer=True), True, True, True, id="consumer"),
        pytest.param(
            _kv_transfer_config(is_kv_producer=True, is_kv_consumer=True), True, False, True, id="both-unmarked"
        ),
        pytest.param(_kv_transfer_config(is_kv_producer=True, is_kv_consumer=True), False, True, False, id="no-drop"),
    ],
)
def test_mamba_checkpoint_drop_follows_lookup_policy(monkeypatch, kv_transfer_config, use_eagle, mamba_eagle, expected):
    coordinator = _make_coordinator(
        monkeypatch,
        use_eagle=use_eagle,
        kv_transfer_config=kv_transfer_config,
        mamba_eagle=mamba_eagle,
        extra_mamba=True,
    )
    if vllm_version_is("0.34.0"):
        # Lookup EAGLE markers do not limit checkpoint writes: even an unmarked
        # target Mamba group must share the scheduler's replay boundary.
        for manager in coordinator.single_type_managers[1:]:
            assert manager.drop_eagle_checkpoint_block is expected
        assert not hasattr(coordinator.single_type_managers[0], "drop_eagle_checkpoint_block")
    else:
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
    if not vllm_version_is("0.34.0"):
        from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder

        from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

        sentinel_config = SimpleNamespace()
        monkeypatch.setattr(
            DefaultKVCacheConfigBuilder, "get_kv_cache_config_from_groups", lambda *args: sentinel_config
        )
        vllm_config = SimpleNamespace(
            attention_config=SimpleNamespace(hisparse_config=None),
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k3")),
            kv_transfer_config=kv_transfer_config,
        )
        result = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(vllm_config, [], 0)
        assert result is sentinel_config
        assert result.kv_transfer_config is kv_transfer_config
        return
    from vllm_ascend.core import kv_cache_config_builder as builder_module

    sentinel_config = SimpleNamespace()
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k3")),
        kv_transfer_config=kv_transfer_config,
    )
    monkeypatch.setattr(
        builder_module.DefaultKVCacheConfigBuilder,
        "get_kv_cache_config_from_groups",
        lambda *args, **kwargs: sentinel_config,
    )
    result = builder_module.get_ascend_kv_cache_config_from_groups(vllm_config, [], num_blocks=0)
    # The builder owns every config it materializes, so the coordinator-side
    # getattr in __init__ sees the attached role on every real engine path.
    assert result is sentinel_config
    assert result.kv_transfer_config is kv_transfer_config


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


# ---------------------------------------------------------------------------
# Recording fake managers for the lookup paths (fix ② / ③)
# ---------------------------------------------------------------------------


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


def _make_lookup_coordinator(*, producer: bool, standalone: bool = False):
    coordinator = AscendHybridKVCacheCoordinator.__new__(AscendHybridKVCacheCoordinator)
    coordinator.skips_eagle_block_drop = producer or standalone
    coordinator.dcp_world_size = 1
    coordinator.hash_block_size = HASH_BLOCK_SIZE
    coordinator.scheduler_block_size = None
    coordinator.lcm_block_size = MAMBA_SPEC.block_size
    coordinator.enable_partial_hash_hits = False
    coordinator.enable_caching = True
    coordinator.block_pool = object()
    coordinator.kv_cache_config = SimpleNamespace(kv_cache_groups=[object(), object()])
    # FA group is the EAGLE group; the mamba group never is.
    if vllm_version_is("0.34.0"):
        coordinator.attention_groups = [
            SpecGroup(FA_SPEC, [0], _RecordingFA, True),
            SpecGroup(MAMBA_SPEC, [1], _RecordingMamba, False),
        ]
    else:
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


# ---------------------------------------------------------------------------
# Fix ②: standard find_longest_cache_hit drop gating
# ---------------------------------------------------------------------------


def test_standard_lookup_drops_last_block_on_consumer():
    coordinator = _make_lookup_coordinator(producer=False)
    block_hashes = [] if vllm_version_is("0.34.0") else [bytes(32)] * (2048 // HASH_BLOCK_SIZE)
    coordinator.find_longest_cache_hit(block_hashes=block_hashes, max_cache_hit_length=2048)
    assert _RecordingFA.calls[-1]["drop_eagle_block"] is (True if vllm_version_is("0.34.0") else None)
    # Mamba group is never eagle.
    assert _RecordingMamba.calls[-1]["drop_eagle_block"] is (False if vllm_version_is("0.34.0") else None)


def test_standard_lookup_skips_drop_on_producer():
    coordinator = _make_lookup_coordinator(producer=True)
    coordinator.find_longest_cache_hit(block_hashes=[], max_cache_hit_length=2048)
    assert _RecordingFA.calls[-1]["drop_eagle_block"] is (False if vllm_version_is("0.34.0") else None)
    assert _RecordingMamba.calls[-1]["drop_eagle_block"] is (False if vllm_version_is("0.34.0") else None)


def test_standard_lookup_skips_drop_on_standalone():
    coordinator = _make_lookup_coordinator(producer=False, standalone=True)
    coordinator.find_longest_cache_hit(block_hashes=[], max_cache_hit_length=2048)
    assert _RecordingFA.calls[-1]["drop_eagle_block"] is (False if vllm_version_is("0.34.0") else None)
    assert _RecordingMamba.calls[-1]["drop_eagle_block"] is (False if vllm_version_is("0.34.0") else None)


# ---------------------------------------------------------------------------
# Fix ③: per-group lookup drop gating + call-site signature
# ---------------------------------------------------------------------------


def test_per_group_lookup_drops_last_block_on_consumer():
    coordinator = _make_lookup_coordinator(producer=False)
    block_hashes = [] if vllm_version_is("0.34.0") else [bytes(32)] * (2048 // HASH_BLOCK_SIZE)
    _, hit_lengths = coordinator.find_longest_cache_hit_per_group(block_hashes, 2048)
    assert _RecordingFA.calls[-1]["drop_eagle_block"] is (True if vllm_version_is("0.34.0") else None)
    assert _RecordingMamba.calls[-1]["drop_eagle_block"] is (False if vllm_version_is("0.34.0") else None)
    assert hit_lengths == (2048, 2048)


def test_per_group_lookup_skips_drop_on_producer():
    coordinator = _make_lookup_coordinator(producer=True)
    _, hit_lengths = coordinator.find_longest_cache_hit_per_group([], 2048)
    assert _RecordingFA.calls[-1]["drop_eagle_block"] is (False if vllm_version_is("0.34.0") else None)
    assert _RecordingMamba.calls[-1]["drop_eagle_block"] is (False if vllm_version_is("0.34.0") else None)
    assert hit_lengths == (2048, 2048)


def test_per_group_lookup_skips_drop_on_standalone():
    coordinator = _make_lookup_coordinator(producer=False, standalone=True)
    _, hit_lengths = coordinator.find_longest_cache_hit_per_group([], 2048)
    assert _RecordingFA.calls[-1]["drop_eagle_block"] is (False if vllm_version_is("0.34.0") else None)
    assert _RecordingMamba.calls[-1]["drop_eagle_block"] is (False if vllm_version_is("0.34.0") else None)
    assert hit_lengths == (2048, 2048)


def test_per_group_lookup_matches_scheduler_call_convention():
    # RecomputeScheduler / DyntraLBScheduler / BalanceScheduler all call with
    # exactly two positional args: (request.block_hashes, request.num_tokens-1).
    coordinator = _make_lookup_coordinator(producer=True)
    block_hashes = ["hash-0", "hash-1"]
    blocks, hit_lengths = coordinator.find_longest_cache_hit_per_group(block_hashes, 4095)
    assert len(blocks) == 2
    assert _RecordingFA.calls[-1]["max_length"] == 4095
    assert hit_lengths == (4095, 4095)


def test_per_group_lookup_preserves_replicated_draft_positions():
    coordinator = _make_lookup_coordinator(producer=True)
    coordinator.dcp_world_size = 2
    draft_spec = replace(FA_SPEC, is_draft=True, dcp_sharded=False)
    if vllm_version_is("0.34.0"):
        coordinator.attention_groups = [
            SpecGroup(FA_SPEC, [0], _RecordingFA, False),
            SpecGroup(draft_spec, [1], _RecordingMamba, True),
        ]
    else:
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
    if vllm_version_is("0.34.0"):
        single_type_kv_cache_manager.register_all_kvcache_specs(None)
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
        **release_pcp_kwargs(use_eagle=False),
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
    if vllm_version_is("0.34.0"):
        single_type_kv_cache_manager.register_all_kvcache_specs(None)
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
        **release_pcp_kwargs(use_eagle=False),
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        hash_block_size=hash_block_size,
        scheduler_block_size=block_size if vllm_version_is("0.34.0") else 2 * block_size,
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
